"""Single-node training and evaluation for the public FRKD classification tasks."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader, DistributedSampler

from frkd.config import apply_overrides, load_config
from frkd.data import NImageNetEventDataset, PairedManifestDataset
from frkd.losses import FRKDLoss, FRKDLossConfig
from frkd.models import build_student


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate FRKD classification")
    parser.add_argument("--config", required=True, help="Path to a public CONFIG file")
    parser.add_argument("--student-root", default="")
    parser.add_argument("--student-manifest", default="")
    parser.add_argument("--teacher-cache", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--backbone-checkpoint", default="")
    parser.add_argument("--checkpoint", default="")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


def distributed_context() -> tuple[bool, int, int, torch.device]:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    distributed = world_size > 1
    if distributed:
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
        return True, dist.get_rank(), world_size, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 1, device


def set_seed(seed: int, rank: int) -> None:
    value = int(seed) + rank
    random.seed(value)
    np.random.seed(value)
    torch.manual_seed(value)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(value)


def _dataset(config: dict, split: str, training: bool):
    needs_logits = training and float(config.get("LAMBDA_KL", 0.0)) > 0.0
    needs_features = training and float(config.get("LAMBDA_FR", 0.0)) > 0.0
    common = {
        "teacher_cache_path": config.get("TEACHER_CACHE") or None,
        "need_teacher_logits": needs_logits,
        "need_teacher_features": needs_features,
        "image_size": tuple(config.get("IMAGE_SIZE", (224, 224))),
        "train_augmentation": bool(config.get("TRAIN_AUGMENTATION", True)),
    }
    dataset_name = str(config["DATASET_NAME"]).lower()
    if dataset_name == "nimagenet1k":
        return NImageNetEventDataset(
            config["STUDENT_ROOT"],
            split,
            metadata_path=config.get("DATASET_METADATA_PATH") or None,
            sensor_size=tuple(config.get("EVENT_SENSOR_SIZE", (480, 640))),
            sample_points=int(config.get("EVENT_FRAME_SAMPLE_POINTS", 30000)),
            histogram_mode=str(
                config.get("EVENT_HIST_MODE", "scaled_coordinates")
            ),
            log_compress=bool(config.get("EVENT_HIST_LOG_COMPRESS", False)),
            normalization=str(config.get("EVENT_HIST_NORMALIZE", "none")),
            normalization_quantile=float(
                config.get("EVENT_HIST_NORMALIZE_QUANTILE", 0.99)
            ),
            **common,
        )
    if dataset_name in {"treesatai_s2", "sunrgbd_depth"}:
        return PairedManifestDataset(
            config["STUDENT_MANIFEST"],
            split,
            data_root=config.get("STUDENT_ROOT") or None,
            modality=str(config.get("STUDENT_MODALITY", "rgb")),
            depth_max_metres=float(config.get("DEPTH_MAX_METRES", 8.0)),
            **common,
        )
    raise ValueError("DATASET_NAME must be nimagenet1k, treesatai_s2, or sunrgbd_depth")


def _loader(
    dataset,
    config: dict,
    training: bool,
    distributed: bool,
) -> tuple[DataLoader, DistributedSampler | None]:
    sampler = DistributedSampler(dataset, shuffle=training) if distributed else None
    workers_key = "NUM_WORKERS" if training else "NUM_WORKERS_VAL"
    workers = int(config.get(workers_key, config.get("NUM_WORKERS", 8 if training else 4)))
    batch_key = "BATCH_SIZE" if training else "VAL_BATCH_SIZE"
    loader = DataLoader(
        dataset,
        batch_size=int(config.get(batch_key, config.get("BATCH_SIZE", 64))),
        shuffle=training and sampler is None,
        sampler=sampler,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=training,
        persistent_workers=workers > 0,
    )
    return loader, sampler


def _objective(config: dict) -> FRKDLoss:
    return FRKDLoss(
        FRKDLossConfig(
            task_weight=float(config.get("LAMBDA_TASK", 1.0)),
            kl_weight=float(config.get("LAMBDA_KL", 1.0)),
            fr_weight=float(config.get("LAMBDA_FR", 1.0)),
            kd_temperature=float(config.get("KD_TEMP", 2.0)),
            fr_temperature=float(config.get("FR_TEMPERATURE", 1.0)),
            fr_standardize=str(config.get("FR_STANDARDIZE", "batch_dim")),
            fr_normalization=str(config.get("FR_REL_NORM", "teacher_scale")),
            fr_distance=str(config.get("FR_REL_DISTANCE", "geodesic")),
            fr_gather=bool(config.get("FR_REL_GATHER", False)),
            multi_label=bool(config.get("MULTI_LABEL", False)),
        )
    )


def _autocast(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _scaler(device: torch.device, enabled: bool):
    active = device.type == "cuda" and enabled
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=active)
    return torch.cuda.amp.GradScaler(enabled=active)


def _schedule(optimizer, config: dict, steps_per_epoch: int):
    epochs = int(config["NUM_EPOCHS"])
    warmup_steps = int(config.get("LR_WARMUP_EPOCHS", 0)) * steps_per_epoch
    total_steps = max(epochs * steps_per_epoch, 1)
    start_factor = float(config.get("LR_WARMUP_START_FACTOR", 0.1))
    minimum_ratio = float(config.get("MIN_LR", 0.0)) / float(config["LEARNING_RATE"])

    def factor(step: int) -> float:
        if warmup_steps and step < warmup_steps:
            progress = step / max(warmup_steps, 1)
            return start_factor + (1.0 - start_factor) * progress
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def _reduce(values: torch.Tensor, distributed: bool) -> torch.Tensor:
    if distributed:
        dist.all_reduce(values, op=dist.ReduceOp.SUM)
    return values


@torch.no_grad()
def evaluate(model, loader, device: torch.device, distributed: bool) -> dict[str, float]:
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in loader:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        logits, _, _ = model(inputs)
        count = targets.shape[0]
        top_k = min(5, logits.shape[1])
        predictions = logits.topk(top_k, dim=1).indices
        totals[0] += (predictions[:, 0] == targets).sum()
        totals[1] += (predictions == targets[:, None]).any(dim=1).sum()
        totals[2] += count
    totals = _reduce(totals, distributed)
    denominator = max(totals[2].item(), 1.0)
    return {
        "top1": 100.0 * totals[0].item() / denominator,
        "top5": 100.0 * totals[1].item() / denominator,
    }


def _state_dict(model) -> dict[str, torch.Tensor]:
    return model.module.state_dict() if isinstance(model, DistributedDataParallel) else model.state_dict()


def _load_model(model, path: str | Path, device: torch.device) -> dict:
    checkpoint = torch.load(Path(path).expanduser(), map_location=device)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(
        {str(key).removeprefix("module."): value for key, value in state.items()}
    )
    return checkpoint if isinstance(checkpoint, dict) else {}


def main() -> None:
    args = parse_args()
    if args.evaluate and not args.checkpoint:
        raise ValueError("--checkpoint is required for evaluation")
    config = apply_overrides(load_config(args.config), args.set)
    for key, value in (
        ("STUDENT_ROOT", args.student_root),
        ("STUDENT_MANIFEST", args.student_manifest),
        ("TEACHER_CACHE", args.teacher_cache),
        ("OUTPUT_DIR", args.output_dir),
        ("BACKBONE_PRETRAINED_CHECKPOINT", args.backbone_checkpoint),
    ):
        if value:
            config[key] = value

    distributed, rank, _, device = distributed_context()
    set_seed(int(config.get("SEED", 3407)), rank)
    model_config = dict(config)
    if args.checkpoint:
        model_config["PRETRAINED"] = False
        model_config["BACKBONE_PRETRAINED_CHECKPOINT"] = ""
    model = build_student(model_config).to(device)
    if args.checkpoint:
        _load_model(model, args.checkpoint, device)
    if distributed:
        model = DistributedDataParallel(model, device_ids=[device.index])

    validation_split = str(config.get("VALIDATION_SPLIT", "val"))
    validation_data = _dataset(config, validation_split, training=False)
    validation_loader, _ = _loader(validation_data, config, False, distributed)
    if args.evaluate:
        metrics = evaluate(model, validation_loader, device, distributed)
        if rank == 0:
            print(json.dumps(metrics, sort_keys=True))
        return

    if not config.get("OUTPUT_DIR"):
        raise ValueError("OUTPUT_DIR or --output-dir is required for training")
    output_dir = Path(config["OUTPUT_DIR"]).expanduser().resolve()
    if rank == 0:
        output_dir.mkdir(parents=True, exist_ok=True)
    if distributed:
        dist.barrier()

    training_data = _dataset(config, "train", training=True)
    training_loader, training_sampler = _loader(training_data, config, True, distributed)
    objective = _objective(config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["LEARNING_RATE"]),
        weight_decay=float(config["WEIGHT_DECAY"]),
    )
    accumulation = max(int(config.get("GRAD_ACCUM_STEPS", 1)), 1)
    steps_per_epoch = max(math.ceil(len(training_loader) / accumulation), 1)
    scheduler = _schedule(optimizer, config, steps_per_epoch)
    scaler = _scaler(device, bool(config.get("AMP", True)))
    best_top1 = float("-inf")

    for epoch in range(int(config["NUM_EPOCHS"])):
        if training_sampler is not None:
            training_sampler.set_epoch(epoch)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running = torch.zeros(2, dtype=torch.float64, device=device)
        for batch_index, batch in enumerate(training_loader):
            inputs = batch["input"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            teacher_logits = batch["teacher_logits"].to(device, non_blocking=True)
            teacher_features = batch["teacher_features"].to(device, non_blocking=True)
            with _autocast(device, bool(config.get("AMP", True))):
                student_logits, student_features, _ = model(inputs)
            total, _ = objective(
                student_logits,
                student_features,
                teacher_logits,
                teacher_features,
                targets,
            )
            scaler.scale(total / accumulation).backward()
            update = (batch_index + 1) % accumulation == 0 or batch_index + 1 == len(
                training_loader
            )
            if update:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
            running[0] += total.detach().double() * inputs.shape[0]
            running[1] += inputs.shape[0]

        running = _reduce(running, distributed)
        metrics = evaluate(model, validation_loader, device, distributed)
        metrics["train_loss"] = running[0].item() / max(running[1].item(), 1.0)
        metrics["epoch"] = epoch + 1
        if rank == 0:
            print(json.dumps(metrics, sort_keys=True), flush=True)
            checkpoint = {
                "model": _state_dict(model),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "epoch": epoch + 1,
                "top1": metrics["top1"],
            }
            torch.save(checkpoint, output_dir / "last.pt")
            if metrics["top1"] > best_top1:
                best_top1 = metrics["top1"]
                torch.save(checkpoint, output_dir / "best.pt")

    if distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
