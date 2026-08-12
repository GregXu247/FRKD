#!/usr/bin/env python3
"""Extract DINOv3 relation features for the teacher images in a paired manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract DINOv3 teacher features from a paired manifest."
    )
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--teacher-root",
        type=Path,
        default=None,
        help="Root used to resolve teacher_path; defaults to the manifest directory.",
    )
    parser.add_argument(
        "--model", required=True, help="Hugging Face-compatible DINOv3 directory or model ID."
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--head",
        type=Path,
        default=None,
        help="Optional raw-feature linear head; when supplied, also write logits.npy.",
    )
    parser.add_argument(
        "--splits",
        nargs="*",
        default=[],
        help="Optional split values to include; the default includes every record.",
    )
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--logit-chunk-size", type=int, default=4096)
    parser.add_argument(
        "--device-map-auto",
        action="store_true",
        help="Let Transformers distribute the teacher across available devices.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import numpy as np
        import torch
        from PIL import Image
        from torch.utils.data import DataLoader, Dataset
        from torchvision import transforms
        from transformers import AutoModel
    except ImportError as exc:
        raise RuntimeError("install the project dependencies before extracting features") from exc

    if args.batch_size <= 0 or args.num_workers < 0 or args.logit_chunk_size <= 0:
        raise ValueError(
            "batch size and logit chunk size must be positive; worker count must be non-negative"
        )
    manifest_path = args.manifest.expanduser().resolve()
    teacher_root = (
        args.teacher_root.expanduser().resolve()
        if args.teacher_root is not None
        else manifest_path.parent
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    classes = [str(value) for value in manifest.get("classes", [])]
    selected_splits = {str(value) for value in args.splits}
    records = [
        record
        for record in manifest.get("records", [])
        if not selected_splits or str(record.get("split")) in selected_splits
    ]
    if not records or not classes:
        raise ValueError("manifest must contain classes and at least one selected record")
    sample_ids = [str(record.get("teacher_id", record["sample_id"])) for record in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("selected teacher IDs must be unique")
    labels = np.asarray([int(record["label_idx"]) for record in records], dtype=np.int64)
    if bool(((labels < 0) | (labels >= len(classes))).any()):
        raise ValueError("manifest label indices fall outside the class list")
    splits = np.asarray([str(record["split"]) for record in records])

    class TeacherImages(Dataset):
        def __init__(self) -> None:
            self.transform = transforms.Compose(
                [
                    transforms.Resize(
                        (224, 224), interpolation=transforms.InterpolationMode.BICUBIC
                    ),
                    transforms.CenterCrop(224),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=(0.485, 0.456, 0.406),
                        std=(0.229, 0.224, 0.225),
                    ),
                ]
            )

        def __len__(self) -> int:
            return len(records)

        def __getitem__(self, index: int):
            path = Path(str(records[index]["teacher_path"])).expanduser()
            if not path.is_absolute():
                path = teacher_root / path
            with Image.open(path) as image:
                tensor = self.transform(image.convert("RGB"))
            return tensor, index

    device = torch.device(args.device)
    model_kwargs = {"trust_remote_code": True, "dtype": torch.bfloat16}
    if args.device_map_auto:
        model_kwargs["device_map"] = "auto"
    model = AutoModel.from_pretrained(args.model, **model_kwargs)
    if args.device_map_auto:
        input_device = next(model.parameters()).device
    else:
        model = model.to(device)
        input_device = device
    model.eval()
    hidden_size = getattr(model.config, "hidden_size", None)
    if hidden_size is None:
        hidden_size = getattr(model.config, "embed_dim", None)
    if hidden_size is None or int(hidden_size) <= 0:
        raise ValueError("cannot determine the DINOv3 token dimension from the model config")
    feature_dim = 2 * int(hidden_size)

    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    features = np.lib.format.open_memmap(
        output / "features.npy",
        mode="w+",
        dtype=np.float16,
        shape=(len(records), feature_dim),
    )
    loader = DataLoader(
        TeacherImages(),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=input_device.type == "cuda",
        persistent_workers=args.num_workers > 0,
    )
    with torch.inference_mode():
        for images, indices in loader:
            outputs = model(images.to(input_device, non_blocking=True))
            tokens = outputs.last_hidden_state
            relation_features = torch.cat(
                [tokens[:, 0], tokens[:, 1:].mean(dim=1)], dim=1
            ).float().cpu()
            if relation_features.shape[1] != feature_dim:
                raise ValueError(
                    f"model produced {relation_features.shape[1]} features; expected {feature_dim}"
                )
            features[indices.numpy()] = relation_features.numpy().astype(np.float16)
    features.flush()
    np.save(output / "labels.npy", labels, allow_pickle=False)
    np.save(output / "splits.npy", splits, allow_pickle=False)
    (output / "sample_ids.json").write_text(
        json.dumps(sample_ids, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (output / "classes.json").write_text(
        json.dumps(classes, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if args.head is not None:
        payload = torch.load(args.head.expanduser(), map_location="cpu")
        if isinstance(payload, dict):
            for key in ("state_dict", "model", "classifier"):
                if isinstance(payload.get(key), dict):
                    payload = payload[key]
                    break
        if not isinstance(payload, dict):
            raise ValueError("teacher head checkpoint does not contain a state dictionary")
        state = {
            str(key).removeprefix("module.").removeprefix("classifier."): value
            for key, value in payload.items()
        }
        weight = state.get("weight")
        bias = state.get("bias")
        if (
            weight is None
            or bias is None
            or tuple(weight.shape) != (len(classes), feature_dim)
            or tuple(bias.shape) != (len(classes),)
        ):
            raise ValueError(
                f"teacher head must have weight [{len(classes)}, {feature_dim}] and "
                f"bias [{len(classes)}]"
            )
        weight_array = weight.detach().float().cpu().numpy()
        bias_array = bias.detach().float().cpu().numpy()
        logits = np.lib.format.open_memmap(
            output / "logits.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(records), len(classes)),
        )
        for start in range(0, len(records), args.logit_chunk_size):
            stop = min(start + args.logit_chunk_size, len(records))
            values = np.asarray(features[start:stop], dtype=np.float32)
            logits[start:stop] = values @ weight_array.T + bias_array
        logits.flush()
    print(f"Wrote {len(records)} teacher feature rows of width {feature_dim} to {output}.")


if __name__ == "__main__":
    main()
