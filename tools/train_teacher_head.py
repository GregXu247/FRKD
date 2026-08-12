#!/usr/bin/env python3
"""Fit the fixed linear teacher head and emit logits without evaluation artifacts."""

from __future__ import annotations

import argparse
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a linear head on cached DINOv3 features using one fixed recipe."
    )
    parser.add_argument("--features-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-split", default="train")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=4096)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--chunk-size", type=int, default=4096)
    return parser.parse_args()


def _statistics(features, indices, chunk_size, np):
    total = np.zeros(features.shape[1], dtype=np.float64)
    square_total = np.zeros(features.shape[1], dtype=np.float64)
    count = 0
    for start in range(0, len(indices), chunk_size):
        values = np.asarray(features[indices[start : start + chunk_size]], dtype=np.float32)
        total += values.sum(axis=0, dtype=np.float64)
        square_total += np.square(values, dtype=np.float32).sum(axis=0, dtype=np.float64)
        count += len(values)
    mean = total / count
    variance = np.maximum(square_total / count - np.square(mean), 0.0)
    standard_deviation = np.sqrt(variance)
    standard_deviation[standard_deviation < 1e-6] = 1.0
    return mean.astype(np.float32), standard_deviation.astype(np.float32)


def main() -> None:
    args = parse_args()
    try:
        import json
        import numpy as np
        import torch
        import torch.nn.functional as F
    except ImportError as exc:
        raise RuntimeError("install the project dependencies before fitting a teacher head") from exc

    if args.epochs <= 0 or args.batch_size <= 0 or args.chunk_size <= 0:
        raise ValueError("epochs, batch size, and chunk size must be positive")
    feature_directory = args.features_dir.expanduser().resolve()
    features = np.load(feature_directory / "features.npy", mmap_mode="r", allow_pickle=False)
    labels = np.load(feature_directory / "labels.npy", mmap_mode="r", allow_pickle=False)
    splits = np.load(feature_directory / "splits.npy", mmap_mode="r", allow_pickle=False)
    classes = json.loads((feature_directory / "classes.json").read_text(encoding="utf-8"))
    if features.ndim != 2 or labels.shape != (features.shape[0],) or splits.shape != labels.shape:
        raise ValueError("teacher feature arrays have inconsistent shapes")
    training_indices = np.flatnonzero(splits == str(args.train_split))
    if len(training_indices) == 0:
        raise ValueError(f"no feature rows have split={args.train_split!r}")
    if labels.min() < 0 or labels.max() >= len(classes):
        raise ValueError("teacher feature labels fall outside the class list")
    mean, standard_deviation = _statistics(
        features, training_indices, args.chunk_size, np
    )

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    head = torch.nn.Linear(features.shape[1], len(classes)).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    generator = torch.Generator().manual_seed(args.seed)
    mean_tensor = torch.from_numpy(mean).to(device)
    deviation_tensor = torch.from_numpy(standard_deviation).to(device)
    for _ in range(args.epochs):
        permutation = torch.randperm(len(training_indices), generator=generator).numpy()
        shuffled = training_indices[permutation]
        head.train()
        for start in range(0, len(shuffled), args.batch_size):
            indices = shuffled[start : start + args.batch_size]
            values = torch.from_numpy(
                np.asarray(features[indices], dtype=np.float32)
            ).to(device)
            targets = torch.from_numpy(np.asarray(labels[indices], dtype=np.int64)).to(device)
            values = (values - mean_tensor) / deviation_tensor
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(head(values), targets)
            loss.backward()
            optimizer.step()
        scheduler.step()

    weight = head.weight.detach().float().cpu().numpy()
    bias = head.bias.detach().float().cpu().numpy()
    raw_weight = weight / standard_deviation[None, :]
    raw_bias = bias - raw_weight @ mean
    output = args.output.expanduser().resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"output must be absent or empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "weight": torch.from_numpy(raw_weight).float(),
            "bias": torch.from_numpy(raw_bias).float(),
        },
        output / "head.pt",
    )
    logits = np.lib.format.open_memmap(
        output / "logits.npy",
        mode="w+",
        dtype=np.float32,
        shape=(features.shape[0], len(classes)),
    )
    for start in range(0, features.shape[0], args.chunk_size):
        stop = min(start + args.chunk_size, features.shape[0])
        values = np.asarray(features[start:stop], dtype=np.float32)
        logits[start:stop] = values @ raw_weight.T + raw_bias
    logits.flush()
    print(
        f"Wrote a {len(classes)}-class teacher head and {features.shape[0]} logit rows "
        f"to {output}."
    )


if __name__ == "__main__":
    main()
