"""DSEC semantic-segmentation and depth-transfer training."""

from __future__ import annotations

import argparse
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from frkd.config import apply_overrides, load_config
from frkd.data import DSECDepthDataset, DSECSemanticDataset
from frkd.models.backbones import build_dense_backbone
from frkd.models.decoders import DepthHead, UPerLikeHead
from frkd.training.metrics import DepthMetric, SegmentationMetric


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train or evaluate an FRKD-initialized DSEC model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-root", default="")
    parser.add_argument("--output-dir", default="")
    parser.add_argument("--backbone-checkpoint", default="")
    parser.add_argument("--checkpoint", default="", help="Dense model checkpoint")
    parser.add_argument("--evaluate", action="store_true")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    return parser.parse_args()


class SemanticModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        specification = build_dense_backbone(config)
        self.backbone = specification.model
        self.head = UPerLikeHead(specification.channels, int(config["NUM_CLASSES"]))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs), tuple(inputs.shape[-2:]))


class DepthModel(nn.Module):
    def __init__(self, config: dict) -> None:
        super().__init__()
        specification = build_dense_backbone(config)
        self.backbone = specification.model
        self.head = DepthHead(specification.channels, decoder_channels=512)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(inputs), tuple(inputs.shape[-2:]))


def _autocast(device: torch.device, enabled: bool):
    if device.type != "cuda" or not enabled:
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def _scaler(device: torch.device, enabled: bool):
    active = device.type == "cuda" and enabled
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=active)
    return torch.cuda.amp.GradScaler(enabled=active)


def _depth_loss(
    prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor
) -> torch.Tensor:
    prediction = prediction.squeeze(1)
    valid = valid_mask.bool()
    if not bool(valid.any()):
        return prediction.new_zeros(())
    return F.smooth_l1_loss(prediction[valid], target[valid])


def _load_dense_checkpoint(model: nn.Module, path: str | Path, device: torch.device) -> None:
    checkpoint = torch.load(Path(path).expanduser(), map_location=device)
    state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
    model.load_state_dict(
        {str(key).removeprefix("module."): value for key, value in state.items()}
    )


@torch.no_grad()
def _evaluate_semantic(model, loader, device, config) -> dict[str, float]:
    model.eval()
    metric = SegmentationMetric(int(config["NUM_CLASSES"]), int(config["IGNORE_INDEX"]))
    for batch in loader:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        metric.update(model(inputs).cpu(), targets.cpu())
    return metric.compute()


@torch.no_grad()
def _evaluate_depth(model, loader, device) -> dict[str, float]:
    model.eval()
    metric = DepthMetric()
    for batch in loader:
        inputs = batch["input"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        valid = batch["valid_mask"].to(device, non_blocking=True)
        metric.update(model(inputs).cpu(), targets.cpu(), valid.cpu())
    return metric.compute()


def main() -> None:
    args = parse_args()
    config = apply_overrides(load_config(args.config), args.set)
    if args.data_root:
        config["DATA_ROOT"] = args.data_root
    if args.output_dir:
        config["OUTPUT_DIR"] = args.output_dir
    if args.backbone_checkpoint:
        config["DENSE_BACKBONE_INIT_CKPT"] = args.backbone_checkpoint
    if not config.get("DATA_ROOT"):
        raise ValueError("DATA_ROOT or --data-root is required")
    if args.evaluate and not args.checkpoint:
        raise ValueError("--checkpoint is required for evaluation")
    if (
        not args.evaluate
        and not args.checkpoint
        and not config.get("DENSE_BACKBONE_INIT_CKPT")
    ):
        raise ValueError(
            "--backbone-checkpoint is required for final FRKD transfer training"
        )

    seed = int(config.get("SEED", 3407))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    task = str(config["TASK_NAME"]).lower()
    if task == "dsec_semantic":
        model = SemanticModel(config)
        dataset_class = DSECSemanticDataset
    elif task == "dsec_depth":
        model = DepthModel(config)
        dataset_class = DSECDepthDataset
    else:
        raise ValueError("TASK_NAME must be dsec_semantic or dsec_depth")
    model = model.to(device)
    if args.checkpoint:
        _load_dense_checkpoint(model, args.checkpoint, device)

    train_data = dataset_class(config["DATA_ROOT"], "train", config)
    validation_data = dataset_class(config["DATA_ROOT"], "val", config)
    workers = int(config.get("NUM_WORKERS", 4))
    validation_workers = int(config.get("VAL_NUM_WORKERS", workers))
    train_loader = DataLoader(
        train_data,
        batch_size=int(config["BATCH_SIZE"]),
        shuffle=True,
        num_workers=workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=workers > 0,
    )
    validation_loader = DataLoader(
        validation_data,
        batch_size=int(config.get("VAL_BATCH_SIZE", config["BATCH_SIZE"])),
        shuffle=False,
        num_workers=validation_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=validation_workers > 0,
    )
    evaluator = (
        (lambda: _evaluate_semantic(model, validation_loader, device, config))
        if task == "dsec_semantic"
        else (lambda: _evaluate_depth(model, validation_loader, device))
    )
    if args.evaluate:
        print(json.dumps(evaluator(), sort_keys=True))
        return
    if not config.get("OUTPUT_DIR"):
        raise ValueError("OUTPUT_DIR or --output-dir is required for training")
    output_dir = Path(config["OUTPUT_DIR"]).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(config["LEARNING_RATE"]),
        weight_decay=float(config["WEIGHT_DECAY"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(config["NUM_EPOCHS"])
    )
    scaler = _scaler(device, bool(config.get("AMP", True)))
    best_score = float("-inf") if task == "dsec_semantic" else float("inf")

    for epoch in range(int(config["NUM_EPOCHS"])):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in train_loader:
            inputs = batch["input"].to(device, non_blocking=True)
            targets = batch["target"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with _autocast(device, bool(config.get("AMP", True))):
                predictions = model(inputs)
                if task == "dsec_semantic":
                    loss = F.cross_entropy(
                        predictions, targets, ignore_index=int(config["IGNORE_INDEX"])
                    )
                else:
                    valid = batch["valid_mask"].to(device, non_blocking=True)
                    loss = _depth_loss(predictions, targets, valid)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total_loss += float(loss.item()) * inputs.shape[0]
            total_samples += inputs.shape[0]
        scheduler.step()
        metrics = evaluator()
        metrics["epoch"] = epoch + 1
        metrics["train_loss"] = total_loss / max(total_samples, 1)
        print(json.dumps(metrics, sort_keys=True), flush=True)
        checkpoint = {"model": model.state_dict(), "epoch": epoch + 1}
        torch.save(checkpoint, output_dir / "last.pt")
        score = float(metrics["mIoU"] if task == "dsec_semantic" else metrics["AbsRel"])
        improved = score > best_score if task == "dsec_semantic" else score < best_score
        if improved:
            best_score = score
            torch.save(checkpoint, output_dir / "best.pt")


if __name__ == "__main__":
    main()
