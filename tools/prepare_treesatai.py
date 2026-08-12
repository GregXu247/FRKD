#!/usr/bin/env python3
"""Prepare the final TreeSatAI S2 species-20 paired manifest.

The command reads the official aerial class archives, Sentinel-2 archive, and
train/test filename lists. It renders aerial teacher RGB images and B08/B04/B03
student images, then writes one portable paired manifest.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import tempfile
import zipfile
from contextlib import ExitStack
from pathlib import Path, PurePosixPath

import numpy as np
from PIL import Image


FORMAT = "frkd_paired_manifest_v1"
VAL_FRACTION = 0.10
SPLIT_SEED = 1234
LOWER_PERCENTILE = 2.0
UPPER_PERCENTILE = 98.0
EXPECTED_TOTAL = 50_381
EXPECTED_SPLIT_COUNTS = {"train": 45_337, "test": 5_044}

CLASSES = (
    "abies_alba",
    "acer_pseudoplatanus",
    "alnus_spec",
    "betula_spec",
    "cleared",
    "fagus_sylvatica",
    "fraxinus_excelsior",
    "larix_decidua",
    "larix_kaempferi",
    "picea_abies",
    "pinus_nigra",
    "pinus_strobus",
    "pinus_sylvestris",
    "populus_spec",
    "prunus_spec",
    "pseudotsuga_menziesii",
    "quercus_petraea",
    "quercus_robur",
    "quercus_rubra",
    "tilia_spec",
)

# The final pipeline uses aerial channels [3, 1, 2] and Sentinel-2 channels
# [3, 2, 1]. The latter correspond to B08/B04/B03 in the published S2 order.
AERIAL_RGB_INDICES = (3, 1, 2)
S2_NRG_INDICES = (3, 2, 1)
S2_EXPECTED_SHAPE = (6, 6, 12)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create a portable TreeSatAI S2 species-20 paired manifest."
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        required=True,
        help="Directory containing official archives, directly or under downloads/.",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--assets-dir",
        type=Path,
        default=None,
        help="Rendered asset directory; defaults to <output-stem>_assets.",
    )
    parser.add_argument("--progress-every", type=int, default=5000)
    return parser.parse_args()


def _archive_name(class_name: str) -> str:
    return f"aerial_60m_{class_name}.zip"


def _downloads_dir(root: Path) -> Path:
    required = {"train_filenames.lst", "test_filenames.lst", "s2.zip"}
    required.update(_archive_name(class_name) for class_name in CLASSES)
    matches = [
        candidate
        for candidate in (root, root / "downloads")
        if candidate.is_dir()
        and all((candidate / filename).is_file() for filename in required)
    ]
    if len(matches) != 1:
        raise FileNotFoundError(
            "expected one complete set of TreeSatAI archives at the data root or downloads/"
        )
    return matches[0]


def _is_flat_tiff(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(name)
        and not path.is_absolute()
        and len(path.parts) == 1
        and path.name not in {".", ".."}
        and path.suffix.lower() in {".tif", ".tiff"}
    )


def _read_split(path: Path) -> list[str]:
    names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    names = [name for name in names if name]
    if any(not _is_flat_tiff(name) for name in names):
        raise ValueError(f"invalid filename in {path}")
    if len(names) != len(set(names)):
        raise ValueError(f"duplicate filename in {path}")
    return [PurePosixPath(name).stem for name in names]


def _scan_aerial(downloads: Path) -> dict[str, dict]:
    records: dict[str, dict] = {}
    for label_idx, class_name in enumerate(CLASSES):
        archive_path = downloads / _archive_name(class_name)
        with zipfile.ZipFile(archive_path, "r") as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                if not _is_flat_tiff(info.filename):
                    raise ValueError(
                        f"aerial archive contains an invalid entry: {info.filename!r}"
                    )
                sample_id = PurePosixPath(info.filename).stem
                if sample_id in records:
                    raise ValueError(f"duplicate aerial sample ID: {sample_id!r}")
                records[sample_id] = {
                    "label_idx": label_idx,
                    "archive_path": archive_path,
                    "member": info.filename,
                }
    return records


def _scan_s2(archive: zipfile.ZipFile) -> dict[str, str]:
    prefix = "s2/60m/"
    members: dict[str, str] = {}
    for info in archive.infolist():
        if info.is_dir() or not info.filename.startswith(prefix):
            continue
        name = info.filename[len(prefix) :]
        if not _is_flat_tiff(name):
            raise ValueError(f"invalid S2/60m archive entry: {info.filename!r}")
        sample_id = PurePosixPath(name).stem
        if sample_id in members:
            raise ValueError(f"duplicate S2 sample ID: {sample_id!r}")
        members[sample_id] = info.filename
    return members


def _tiff(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    try:
        import tifffile
    except ImportError as exc:
        raise RuntimeError("TreeSatAI preparation requires tifffile") from exc
    with archive.open(member, "r") as stream:
        return np.asarray(tifffile.imread(io.BytesIO(stream.read())))


def _s2_image(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    image = _tiff(archive, member)
    if image.shape != S2_EXPECTED_SHAPE or image.dtype != np.uint16:
        raise ValueError(
            f"unexpected S2 asset {member}: shape={image.shape}, dtype={image.dtype}"
        )
    return image[..., S2_NRG_INDICES]


def _aerial_image(archive: zipfile.ZipFile, member: str) -> np.ndarray:
    image = _tiff(archive, member)
    if image.ndim != 3 or image.shape[-1] != 4 or image.dtype != np.uint8:
        raise ValueError(
            f"unexpected aerial asset {member}: shape={image.shape}, dtype={image.dtype}"
        )
    return np.ascontiguousarray(image[..., AERIAL_RGB_INDICES])


def _validation_ids(train_ids: list[str], aerial: dict[str, dict]) -> set[str]:
    labels = np.asarray([aerial[sample_id]["label_idx"] for sample_id in train_ids])
    rng = np.random.default_rng(SPLIT_SEED)
    validation: set[str] = set()
    for label_idx in range(len(CLASSES)):
        positions = np.flatnonzero(labels == label_idx)
        if len(positions) == 0:
            raise ValueError(f"training split has no sample for {CLASSES[label_idx]}")
        rng.shuffle(positions)
        count = max(1, int(round(len(positions) * VAL_FRACTION)))
        validation.update(train_ids[position] for position in positions[:count])
    return validation


def _existing_rgb(path: Path, size: tuple[int, int]) -> bool:
    if not path.exists():
        return False
    if path.is_symlink() or not path.is_file():
        raise FileExistsError(f"refusing to replace a non-regular asset: {path}")
    try:
        with Image.open(path) as image:
            valid = image.mode == "RGB" and image.size == size
    except OSError as exc:
        raise FileExistsError(f"refusing to replace an unreadable asset: {path}") from exc
    if not valid:
        raise FileExistsError(f"refusing to replace an incompatible asset: {path}")
    return True


def _write_rgb(path: Path, pixels: np.ndarray) -> bool:
    if pixels.ndim != 3 or pixels.shape[-1] != 3 or pixels.dtype != np.uint8:
        raise ValueError("rendered assets must be H x W x 3 uint8 arrays")
    if _existing_rgb(path, (pixels.shape[1], pixels.shape[0])):
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="frkd-image-", suffix=".png", dir=path.parent
    )
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        Image.fromarray(pixels, mode="RGB").save(temporary, format="PNG")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return True


def _relative(path: Path, root: Path) -> str:
    relative = Path(os.path.relpath(path, root))
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"rendered asset is outside the declared asset root: {path}")
    return relative.as_posix()


def _write_manifest(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite existing manifest: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix="frkd-manifest-", suffix=".json", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def prepare(args: argparse.Namespace) -> None:
    if args.progress_every < 0:
        raise ValueError("--progress-every must be non-negative")
    root = args.data_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    assets = (
        args.assets_dir.expanduser().resolve()
        if args.assets_dir is not None
        else output.parent / f"{output.stem}_assets"
    )
    downloads = _downloads_dir(root)
    train_ids = _read_split(downloads / "train_filenames.lst")
    test_ids = _read_split(downloads / "test_filenames.lst")
    if len(train_ids) != EXPECTED_SPLIT_COUNTS["train"] or len(test_ids) != EXPECTED_SPLIT_COUNTS["test"]:
        raise ValueError("official TreeSatAI split counts do not match the published release")
    if set(train_ids).intersection(test_ids):
        raise ValueError("official TreeSatAI train and test splits overlap")
    aerial = _scan_aerial(downloads)
    if len(aerial) != EXPECTED_TOTAL or set(aerial) != set(train_ids).union(test_ids):
        raise ValueError("aerial archives do not match the official split lists")
    validation_ids = _validation_ids(train_ids, aerial)
    train_set = set(train_ids)
    ordered_ids = train_ids + test_ids

    with zipfile.ZipFile(downloads / "s2.zip", "r") as s2_archive:
        s2_members = _scan_s2(s2_archive)
        if set(s2_members) != set(aerial):
            raise ValueError("Sentinel-2 and aerial sample ID sets do not match")
        s2_values = np.empty((len(ordered_ids), 6, 6, 3), dtype=np.uint16)
        for position, sample_id in enumerate(ordered_ids):
            s2_values[position] = _s2_image(s2_archive, s2_members[sample_id])
            if args.progress_every and (position + 1) % args.progress_every == 0:
                print(f"Read Sentinel-2 samples: {position + 1}/{len(ordered_ids)}")

        all_zero = np.all(s2_values == 0, axis=(1, 2, 3))
        fit_positions = np.asarray(
            [
                position
                for position, sample_id in enumerate(ordered_ids)
                if sample_id in train_set
                and sample_id not in validation_ids
                and not all_zero[position]
            ],
            dtype=np.int64,
        )
        fit_pixels = s2_values[fit_positions].reshape(-1, 3)
        low = np.percentile(fit_pixels, LOWER_PERCENTILE, axis=0).astype(np.float32)
        high = np.percentile(fit_pixels, UPPER_PERCENTILE, axis=0).astype(np.float32)
        if not np.all(high > low):
            raise ValueError("degenerate Sentinel-2 percentile range")

        records: list[dict] = []
        with ExitStack() as stack:
            aerial_archives = {
                path: stack.enter_context(zipfile.ZipFile(path, "r"))
                for path in sorted({record["archive_path"] for record in aerial.values()})
            }
            for position, sample_id in enumerate(ordered_ids):
                if all_zero[position]:
                    continue
                source = aerial[sample_id]
                student_pixels = np.clip(
                    (s2_values[position].astype(np.float32) - low) / (high - low),
                    0.0,
                    1.0,
                )
                student_pixels = np.rint(student_pixels * 255.0).astype(np.uint8)
                student_path = assets / "student_s2" / f"{sample_id}.png"
                teacher_path = assets / "teacher_rgb" / f"{sample_id}.png"
                _write_rgb(student_path, student_pixels)
                _write_rgb(
                    teacher_path,
                    _aerial_image(
                        aerial_archives[source["archive_path"]], source["member"]
                    ),
                )
                split = (
                    "val"
                    if sample_id in validation_ids
                    else "train"
                    if sample_id in train_set
                    else "official_test"
                )
                records.append(
                    {
                        "sample_id": sample_id,
                        "teacher_id": sample_id,
                        "image_path": _relative(student_path, assets),
                        "teacher_path": _relative(teacher_path, assets),
                        "label_idx": source["label_idx"],
                        "split": split,
                    }
                )
                if args.progress_every and (position + 1) % args.progress_every == 0:
                    print(f"Rendered paired samples: {position + 1}/{len(ordered_ids)}")

    _write_manifest(
        output,
        {"format": FORMAT, "classes": list(CLASSES), "records": records},
    )
    counts = {
        split: sum(record["split"] == split for record in records)
        for split in ("train", "val", "official_test")
    }
    print(
        f"Wrote {len(records)} paired records to {output} "
        f"(train={counts['train']}, val={counts['val']}, "
        f"official_test={counts['official_test']}, excluded_empty={int(all_zero.sum())})."
    )


def main() -> None:
    prepare(parse_args())


if __name__ == "__main__":
    main()
