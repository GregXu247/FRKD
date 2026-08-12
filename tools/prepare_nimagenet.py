#!/usr/bin/env python3
"""Create a paired N-ImageNet/ImageNet manifest without copying either dataset."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path


IMAGE_SUFFIXES = {".jpeg", ".jpg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pair N-ImageNet event files with clean ImageNet images by class and stem."
    )
    parser.add_argument("--event-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val"],
        help="Split directories to include (default: train val).",
    )
    return parser.parse_args()


def _relative(path: Path, root: Path) -> str:
    relative = Path(os.path.relpath(path, root))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"asset is outside its declared dataset root: {path}")
    return relative.as_posix()


def _classes(root: Path, split: str) -> list[str]:
    split_root = root / split
    if not split_root.is_dir():
        raise FileNotFoundError(f"split directory not found: {split_root}")
    result = sorted(path.name for path in split_root.iterdir() if path.is_dir())
    if not result:
        raise ValueError(f"no class directories found in {split_root}")
    return result


def _image_index(class_directory: Path) -> dict[str, Path]:
    images: dict[str, Path] = {}
    for path in sorted(class_directory.iterdir()):
        if not path.is_file() or path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        if path.stem in images:
            raise ValueError(
                f"multiple clean images share stem {path.stem!r} in {class_directory}"
            )
        images[path.stem] = path
    return images


def build_manifest(
    event_root: Path, image_root: Path, output: Path, splits: list[str]
) -> dict:
    classes = _classes(event_root, splits[0])
    class_to_index = {name: index for index, name in enumerate(classes)}
    records: list[dict] = []
    seen: set[str] = set()
    for split in splits:
        event_classes = _classes(event_root, split)
        image_classes = _classes(image_root, split)
        if event_classes != classes or image_classes != classes:
            raise ValueError(
                f"class directories for split={split!r} do not match the first event split"
            )
        for class_name in classes:
            event_directory = event_root / split / class_name
            image_directory = image_root / split / class_name
            images = _image_index(image_directory)
            events = sorted(event_directory.glob("*.npz"))
            if not events:
                raise ValueError(f"no NPZ events found in {event_directory}")
            event_stems = {path.stem for path in events}
            missing = sorted(event_stems - images.keys())
            if missing:
                raise FileNotFoundError(
                    f"{len(missing)} events in {event_directory} have no clean image; "
                    f"first entries: {missing[:5]}"
                )
            for event_path in events:
                sample_id = f"{class_name}/{event_path.stem}"
                if sample_id in seen:
                    raise ValueError(f"duplicate sample ID: {sample_id}")
                seen.add(sample_id)
                records.append(
                    {
                        "sample_id": sample_id,
                        "teacher_id": sample_id,
                        "image_path": _relative(event_path.resolve(), event_root),
                        "teacher_path": _relative(
                            images[event_path.stem].resolve(), image_root
                        ),
                        "label_idx": class_to_index[class_name],
                        "split": split,
                    }
                )
    if not records:
        raise ValueError("no paired records were found")
    return {
        "format": "frkd_paired_manifest_v1",
        "classes": classes,
        "records": records,
    }


def main() -> None:
    args = parse_args()
    output = args.output.expanduser().resolve()
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = build_manifest(
        args.event_root.expanduser().resolve(),
        args.image_root.expanduser().resolve(),
        output,
        [str(value) for value in args.splits],
    )
    output.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Wrote {len(manifest['records'])} paired records to {output}.")


if __name__ == "__main__":
    main()
