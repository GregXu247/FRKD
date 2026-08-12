#!/usr/bin/env python3
"""Build an ``frkd_teacher_cache_v1`` cache from NumPy arrays and sample IDs.

The input feature and logit arrays must use the same row order as the JSON
sample-ID list.  The output contains raw array files and a compact lookup
manifest.  Input locations are deliberately omitted from that manifest.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build an FRKD teacher cache from features, logits, and sample IDs."
    )
    parser.add_argument(
        "--features",
        type=Path,
        required=True,
        help="Two-dimensional NumPy .npy feature array with shape [N, D].",
    )
    parser.add_argument(
        "--logits",
        type=Path,
        required=True,
        help="Two-dimensional NumPy .npy logit array with shape [N, K].",
    )
    parser.add_argument(
        "--sample-ids",
        type=Path,
        required=True,
        help="JSON list of N unique sample IDs, in array row order.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="New output directory. It must not already contain files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help=(
            "Optional paired manifest used to select and order cache items. "
            "Teacher IDs are selected from records in --split."
        ),
    )
    parser.add_argument(
        "--split",
        default="train",
        help="Record split selected when --manifest is supplied (default: train).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=4096,
        help="Rows converted and written at once (default: 4096).",
    )
    return parser.parse_args()


def _load_sample_ids(path: Path) -> list[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("sample_ids")
    if not isinstance(payload, list):
        raise ValueError("sample ID JSON must be a list or an object with sample_ids")
    sample_ids = [str(value) for value in payload]
    if not sample_ids or any(not value for value in sample_ids):
        raise ValueError("sample IDs must be non-empty strings")
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("sample IDs must be unique")
    return sample_ids


def _selected_ids(path: Path, split: str) -> list[str]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records = manifest.get("records")
    if not isinstance(records, list):
        raise ValueError("paired manifest must contain a records list")
    selected: list[str] = []
    seen: set[str] = set()
    for record in records:
        if not isinstance(record, dict) or str(record.get("split")) != split:
            continue
        sample_id = str(record.get("sample_id", ""))
        teacher_id = str(record.get("teacher_id", sample_id))
        if not teacher_id:
            raise ValueError("selected manifest record has an empty teacher ID")
        if teacher_id not in seen:
            seen.add(teacher_id)
            selected.append(teacher_id)
    if not selected:
        raise ValueError(f"paired manifest contains no teacher IDs for split={split!r}")
    return selected


def _iter_chunks(indices: list[int], chunk_size: int) -> Iterable[list[int]]:
    for start in range(0, len(indices), chunk_size):
        yield indices[start : start + chunk_size]


def _write_array(
    source: np.ndarray,
    indices: list[int],
    destination: Path,
    dtype: np.dtype[Any],
    chunk_size: int,
) -> None:
    with destination.open("wb") as stream:
        for chunk_indices in _iter_chunks(indices, chunk_size):
            values = np.asarray(source[chunk_indices], dtype=dtype)
            if not np.isfinite(values).all():
                raise ValueError(f"input array contains non-finite values: {source.shape}")
            values.tofile(stream)


def _require_empty_output(path: Path) -> None:
    if path.exists():
        if not path.is_dir():
            raise FileExistsError(f"output exists and is not a directory: {path}")
        if any(path.iterdir()):
            raise FileExistsError(f"output directory is not empty: {path}")
    else:
        path.mkdir(parents=True)


def _expected_bytes(shape: tuple[int, int], dtype: np.dtype[Any]) -> int:
    return int(shape[0] * shape[1] * dtype.itemsize)


def build_cache(args: argparse.Namespace) -> None:
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "building a teacher cache requires PyTorch; install the project dependencies first"
        ) from exc

    if args.chunk_size <= 0:
        raise ValueError("--chunk-size must be positive")
    features = np.load(args.features.expanduser(), mmap_mode="r", allow_pickle=False)
    logits = np.load(args.logits.expanduser(), mmap_mode="r", allow_pickle=False)
    if features.ndim != 2:
        raise ValueError(f"features must have shape [N, D], got {features.shape}")
    if logits.ndim != 2:
        raise ValueError(f"logits must have shape [N, K], got {logits.shape}")
    if features.shape[0] != logits.shape[0]:
        raise ValueError(
            f"features and logits have different row counts: {features.shape[0]} and "
            f"{logits.shape[0]}"
        )

    sample_ids = _load_sample_ids(args.sample_ids.expanduser())
    if len(sample_ids) != features.shape[0]:
        raise ValueError(
            f"sample ID count {len(sample_ids)} does not match array rows {features.shape[0]}"
        )
    id_to_index = {sample_id: index for index, sample_id in enumerate(sample_ids)}
    if args.manifest is None:
        output_ids = sample_ids
    else:
        output_ids = _selected_ids(args.manifest.expanduser(), str(args.split))
        missing = [sample_id for sample_id in output_ids if sample_id not in id_to_index]
        if missing:
            preview = ", ".join(missing[:5])
            raise ValueError(
                f"{len(missing)} selected teacher IDs are absent from the input arrays; "
                f"first entries: {preview}"
            )
    indices = [id_to_index[sample_id] for sample_id in output_ids]

    output = args.output.expanduser().resolve()
    _require_empty_output(output)
    feature_dtype = np.dtype("float16")
    logit_dtype = np.dtype("float32")
    feature_shape = (len(indices), int(features.shape[1]))
    logit_shape = (len(indices), int(logits.shape[1]))
    feature_path = output / "features.bin"
    logit_path = output / "logits.bin"
    _write_array(features, indices, feature_path, feature_dtype, args.chunk_size)
    _write_array(logits, indices, logit_path, logit_dtype, args.chunk_size)

    if feature_path.stat().st_size != _expected_bytes(feature_shape, feature_dtype):
        raise RuntimeError("feature cache size does not match its declared shape")
    if logit_path.stat().st_size != _expected_bytes(logit_shape, logit_dtype):
        raise RuntimeError("logit cache size does not match its declared shape")

    manifest = {
        "format": "frkd_teacher_cache_v1",
        "sample_to_index": {
            sample_id: index for index, sample_id in enumerate(output_ids)
        },
        "sample_ids": output_ids,
        "num_items": len(output_ids),
        "logits": {
            "data_path": logit_path.name,
            "dtype": logit_dtype.name,
            "shape": list(logit_shape),
        },
        "features": {
            "data_path": feature_path.name,
            "dtype": feature_dtype.name,
            "shape": list(feature_shape),
        },
    }
    torch.save(manifest, output / "manifest.pt")
    print(
        f"Wrote frkd_teacher_cache_v1 with {len(output_ids)} items, "
        f"{feature_shape[1]} feature dimensions, and {logit_shape[1]} classes to {output}."
    )


def main() -> None:
    build_cache(parse_args())


if __name__ == "__main__":
    main()
