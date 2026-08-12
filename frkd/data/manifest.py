"""Manifest-backed paired-modality classification datasets."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from .teacher_cache import load_teacher_cache


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def _jet_lut() -> np.ndarray:
    values = np.linspace(0.0, 1.0, 256)

    def channel(center: float) -> np.ndarray:
        return np.clip(1.5 - np.abs(4.0 * (values - center)), 0.0, 1.0)

    return np.rint(
        np.stack([channel(0.75), channel(0.5), channel(0.25)], axis=1) * 255.0
    ).astype(np.uint8)


JET_LUT = _jet_lut()


def decode_sunrgbd_depth(raw_depth: np.ndarray, maximum_metres: float) -> np.ndarray:
    """Decode SUN RGB-D's bit-rotated millimetre depth into the unit interval."""
    encoded = raw_depth.astype(np.uint32)
    millimetres = ((encoded >> 3) | (encoded << 13)) & 0xFFFF
    metres = millimetres.astype(np.float32) / 1000.0
    return np.clip(metres, 0.0, maximum_metres) / maximum_metres


class PairedManifestDataset(Dataset):
    """Read student inputs and paired teacher targets from a JSON manifest.

    Relative image paths are resolved against the manifest directory.  Every
    training record must have a matching item in the teacher cache when teacher
    logits or features are requested.
    """

    def __init__(
        self,
        manifest_path: str | Path,
        split: str,
        *,
        data_root: str | Path | None = None,
        modality: str = "rgb",
        teacher_cache_path: str | Path | None = None,
        need_teacher_logits: bool = False,
        need_teacher_features: bool = False,
        image_size: tuple[int, int] = (224, 224),
        train_augmentation: bool = True,
        depth_max_metres: float = 8.0,
    ) -> None:
        self.manifest_path = Path(manifest_path).expanduser().resolve()
        self.data_root = (
            Path(data_root).expanduser().resolve()
            if data_root is not None
            else self.manifest_path.parent
        )
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        self.classes = [str(name) for name in manifest["classes"]]
        self.task_type = str(manifest.get("task_type", "singlelabel")).lower()
        if self.task_type not in {"singlelabel", "multilabel"}:
            raise ValueError("manifest task_type must be singlelabel or multilabel")
        self.records = [
            record for record in manifest["records"] if str(record.get("split")) == split
        ]
        if not self.records:
            raise ValueError(f"manifest contains no records for split={split!r}")

        self.modality = str(modality).lower()
        self.depth_max_metres = float(depth_max_metres)
        self.need_teacher_logits = bool(need_teacher_logits)
        self.need_teacher_features = bool(need_teacher_features)
        self.teacher_cache = None
        if self.need_teacher_logits or self.need_teacher_features:
            if teacher_cache_path is None:
                raise ValueError("teacher_cache_path is required for distillation")
            self.teacher_cache = load_teacher_cache(teacher_cache_path)

        height, width = (int(image_size[0]), int(image_size[1]))
        operations: list[object] = [
            transforms.Resize(
                (height, width), interpolation=transforms.InterpolationMode.BICUBIC
            )
        ]
        if split == "train" and train_augmentation:
            operations.append(transforms.RandomHorizontalFlip(p=0.5))
        operations.extend(
            [
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self.transform = transforms.Compose(operations)

    def __len__(self) -> int:
        return len(self.records)

    def _resolve_image_path(self, value: str) -> Path:
        path = Path(value).expanduser()
        if not path.is_absolute():
            path = self.data_root / path
        return path

    def _load_image(self, path: Path) -> Image.Image:
        if self.modality == "depth_jet":
            with Image.open(path) as image:
                depth = np.asarray(image)
            normalized = decode_sunrgbd_depth(depth, self.depth_max_metres)
            indices = np.clip(np.rint(normalized * 255.0), 0, 255).astype(np.int64)
            return Image.fromarray(JET_LUT[indices], mode="RGB")
        with Image.open(path) as image:
            return image.convert("RGB")

    def _target(self, record: dict) -> torch.Tensor:
        if self.task_type == "multilabel":
            target = torch.as_tensor(record["multi_hot"], dtype=torch.float32)
            if target.shape != (len(self.classes),):
                raise ValueError("multi_hot length must equal the number of classes")
            return target
        return torch.tensor(int(record["label_idx"]), dtype=torch.long)

    def __getitem__(self, index: int) -> dict[str, object]:
        record = self.records[index]
        sample_id = str(record["sample_id"])
        teacher_id = str(record.get("teacher_id", sample_id))
        image = self.transform(self._load_image(self._resolve_image_path(record["image_path"])))
        teacher_logits = torch.empty(0)
        teacher_features = torch.empty(0)
        if self.teacher_cache is not None:
            item = self.teacher_cache.get(teacher_id)
            if item is None:
                raise KeyError(f"teacher cache has no item for {teacher_id!r}")
            if self.need_teacher_logits:
                if item.get("logits") is None:
                    raise KeyError(f"teacher cache item {teacher_id!r} has no logits")
                teacher_logits = item["logits"].float()
            if self.need_teacher_features:
                if item.get("features") is None:
                    raise KeyError(f"teacher cache item {teacher_id!r} has no features")
                teacher_features = item["features"].float()
        return {
            "input": image,
            "target": self._target(record),
            "sample_id": sample_id,
            "teacher_logits": teacher_logits,
            "teacher_features": teacher_features,
        }
