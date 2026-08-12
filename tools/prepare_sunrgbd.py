#!/usr/bin/env python3
"""Create a paired SUN RGB-D 19-class classification manifest.

The command reads the official SUN RGB-D metadata and train/test split files.
Each output record pairs an RGB teacher image with the corresponding depth
student image. Asset paths are stored relative to the supplied data root, so
the manifest does not disclose machine-specific dataset locations.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io


SCENE_CLASSES = sorted(
    [
        "bathroom",
        "bedroom",
        "classroom",
        "computer_room",
        "conference_room",
        "corridor",
        "dining_area",
        "dining_room",
        "discussion_area",
        "furniture_store",
        "home_office",
        "kitchen",
        "lab",
        "lecture_theatre",
        "library",
        "living_room",
        "office",
        "rest_space",
        "study_space",
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Create a paired RGB/depth manifest for the SUN RGB-D 19-class "
            "scene-classification task."
        )
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing the extracted SUNRGBD dataset directory.",
    )
    parser.add_argument(
        "--toolbox-root",
        type=Path,
        default=None,
        help=(
            "Extracted SUNRGBDtoolbox directory. Defaults to "
            "<data-root>/SUNRGBDtoolbox."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Destination JSON manifest. Existing files are not overwritten.",
    )
    return parser.parse_args()


def _matlab_text(value: Any) -> str:
    """Convert a scalar-like value returned by scipy.io.loadmat to text."""
    while isinstance(value, np.ndarray):
        if value.size == 0:
            return ""
        if value.dtype.kind in {"U", "S"}:
            return "".join(str(item) for item in value.ravel())
        value = value.ravel()[0]
    if isinstance(value, bytes):
        return value.decode("utf-8")
    return str(value)


def _dataset_relative_path(value: Any) -> Path:
    """Map a metadata path to its path beneath the supplied data root."""
    text = _matlab_text(value).strip().replace("\\", "/").rstrip("/")
    marker = "/SUNRGBD/"
    if marker in text:
        text = "SUNRGBD/" + text.split(marker, 1)[1]
    elif text.startswith("/SUNRGBD/"):
        text = text[1:]
    elif not text.startswith("SUNRGBD/"):
        raise ValueError(f"metadata path is not inside SUNRGBD: {text!r}")
    path = Path(text)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"unsafe metadata path: {text!r}")
    return path


def _sequence_name(value: Any) -> str:
    return _dataset_relative_path(value).as_posix()


def _manifest_path(asset: Path, data_root: Path) -> str:
    relative = Path(os.path.relpath(asset, start=data_root))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"asset is outside the supplied SUN RGB-D root: {asset}")
    return relative.as_posix()


def _require_file(path: Path, description: str) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"{description} not found: {path}")


def build_manifest(data_root: Path, toolbox_root: Path, output: Path) -> dict[str, Any]:
    metadata_path = toolbox_root / "Metadata" / "SUNRGBDMeta.mat"
    split_path = toolbox_root / "traintestSUNRGBD" / "allsplit.mat"
    _require_file(metadata_path, "SUN RGB-D metadata")
    _require_file(split_path, "SUN RGB-D split metadata")

    metadata = scipy.io.loadmat(
        metadata_path, squeeze_me=True, struct_as_record=False
    )["SUNRGBDMeta"]
    split_data = scipy.io.loadmat(split_path)
    train_sequences = {
        _sequence_name(value) for value in np.asarray(split_data["alltrain"]).ravel()
    }
    test_sequences = {
        _sequence_name(value) for value in np.asarray(split_data["alltest"]).ravel()
    }
    overlap = train_sequences.intersection(test_sequences)
    if overlap:
        raise ValueError(f"official train/test splits overlap for {len(overlap)} sequences")

    class_to_index = {name: index for index, name in enumerate(SCENE_CLASSES)}
    records: list[dict[str, Any]] = []
    skipped_scene = 0
    missing_pairs: list[str] = []
    seen_ids: set[str] = set()

    for entry in np.asarray(metadata).ravel():
        sample_id = _sequence_name(entry.sequenceName)
        if sample_id in train_sequences:
            split = "train"
        elif sample_id in test_sequences:
            split = "test"
        else:
            continue

        scene_path = data_root / sample_id / "scene.txt"
        if not scene_path.is_file():
            missing_pairs.append(sample_id)
            continue
        scene_name = scene_path.read_text(encoding="utf-8").strip()
        if scene_name not in class_to_index:
            skipped_scene += 1
            continue

        teacher_path = data_root / _dataset_relative_path(entry.rgbpath)
        student_path = data_root / _dataset_relative_path(entry.depthpath)
        if not teacher_path.is_file() or not student_path.is_file():
            missing_pairs.append(sample_id)
            continue
        if sample_id in seen_ids:
            raise ValueError(f"duplicate sample_id in metadata: {sample_id!r}")
        seen_ids.add(sample_id)

        records.append(
            {
                "sample_id": sample_id,
                "teacher_id": sample_id,
                "image_path": _manifest_path(student_path, data_root),
                "teacher_path": _manifest_path(teacher_path, data_root),
                "label_idx": class_to_index[scene_name],
                "split": split,
            }
        )

    if missing_pairs:
        preview = ", ".join(missing_pairs[:5])
        raise FileNotFoundError(
            f"{len(missing_pairs)} selected sequences are missing a scene, RGB, or depth "
            f"file; first entries: {preview}"
        )
    if not records:
        raise RuntimeError("no paired SUN RGB-D records were found")

    train_count = sum(record["split"] == "train" for record in records)
    test_count = sum(record["split"] == "test" for record in records)
    print(
        f"Prepared {len(records)} paired records "
        f"(train={train_count}, test={test_count}, excluded_other_scenes={skipped_scene})."
    )
    return {
        "format": "frkd_paired_manifest_v1",
        "classes": SCENE_CLASSES,
        "records": records,
    }


def main() -> None:
    args = parse_args()
    data_root = args.data_root.expanduser().resolve()
    toolbox_root = (
        args.toolbox_root.expanduser().resolve()
        if args.toolbox_root is not None
        else data_root / "SUNRGBDtoolbox"
    )
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(data_root, toolbox_root, output)
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
