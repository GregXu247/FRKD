"""N-ImageNet event-histogram dataset used by FRKD."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset
from torchvision import transforms

from .teacher_cache import load_teacher_cache


class NImageNetEventDataset(Dataset):
    """Load N-ImageNet NPZ events and render the three-channel histogram input."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        teacher_cache_path: str | Path | None = None,
        need_teacher_logits: bool = False,
        need_teacher_features: bool = False,
        metadata_path: str | Path | None = None,
        image_size: tuple[int, int] = (224, 224),
        sensor_size: tuple[int, int] = (480, 640),
        sample_points: int = 30000,
        histogram_mode: str = "scaled_coordinates",
        log_compress: bool = False,
        normalization: str = "none",
        normalization_quantile: float = 0.99,
        train_augmentation: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.split = split
        split_root = self.root / split
        if metadata_path:
            metadata = json.loads(Path(metadata_path).expanduser().read_text(encoding="utf-8"))
            self.classes = [str(name) for name in metadata["classes"]]
        else:
            self.classes = sorted(path.name for path in split_root.iterdir() if path.is_dir())
        self.class_to_index = {name: index for index, name in enumerate(self.classes)}
        self.samples = [
            (path, self.class_to_index[class_name])
            for class_name in self.classes
            for path in sorted((split_root / class_name).glob("*.npz"))
        ]
        if not self.samples:
            raise ValueError(f"no NPZ samples found under {split_root}")

        self.image_size = tuple(int(value) for value in image_size)
        self.sensor_size = tuple(int(value) for value in sensor_size)
        self.sample_points = int(sample_points)
        self.histogram_mode = str(histogram_mode).lower()
        self.log_compress = bool(log_compress)
        self.normalization = str(normalization).lower()
        self.normalization_quantile = float(normalization_quantile)
        self.augmentation = None
        if split == "train" and train_augmentation:
            self.augmentation = transforms.Compose(
                [
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomAffine(
                        degrees=10.0, translate=(0.1, 0.1), scale=(0.9, 1.1)
                    ),
                    transforms.RandomErasing(p=0.1, scale=(0.02, 0.1)),
                ]
            )

        self.need_teacher_logits = bool(need_teacher_logits)
        self.need_teacher_features = bool(need_teacher_features)
        self.teacher_cache = None
        if self.need_teacher_logits or self.need_teacher_features:
            if teacher_cache_path is None:
                raise ValueError("teacher_cache_path is required for distillation")
            self.teacher_cache = load_teacher_cache(teacher_cache_path)

    def __len__(self) -> int:
        return len(self.samples)

    def _normalize(self, channel: torch.Tensor) -> torch.Tensor:
        if self.normalization == "none":
            return channel
        nonzero = channel[channel > 0]
        if nonzero.numel() == 0:
            return channel
        if self.normalization == "max":
            scale = nonzero.max()
        elif self.normalization == "p99":
            scale = torch.quantile(nonzero, self.normalization_quantile)
        else:
            raise ValueError("normalization must be none, max, or p99")
        return (channel / scale.clamp_min(1e-6)).clamp(0.0, 1.0)

    def _render(self, x: np.ndarray, y: np.ndarray, polarity: np.ndarray) -> torch.Tensor:
        sensor_height, sensor_width = self.sensor_size
        output_height, output_width = self.image_size
        if self.sample_points > 0 and len(x) > self.sample_points:
            selected = np.random.choice(len(x), self.sample_points, replace=False)
            x, y, polarity = x[selected], y[selected], polarity[selected]
        if self.histogram_mode == "scaled_coordinates":
            x_index = torch.from_numpy(
                np.clip(
                    np.floor(x / max(sensor_width - 1, 1) * (output_width - 1)),
                    0,
                    output_width - 1,
                ).astype(np.int64)
            )
            y_index = torch.from_numpy(
                np.clip(
                    np.floor(y / max(sensor_height - 1, 1) * (output_height - 1)),
                    0,
                    output_height - 1,
                ).astype(np.int64)
            )
            accumulation_size = self.image_size
        elif self.histogram_mode == "sensor_grid_resize":
            x_index = torch.from_numpy(
                np.clip(np.floor(x), 0, sensor_width - 1).astype(np.int64)
            )
            y_index = torch.from_numpy(
                np.clip(np.floor(y), 0, sensor_height - 1).astype(np.int64)
            )
            accumulation_size = self.sensor_size
        else:
            raise ValueError(
                "histogram_mode must be scaled_coordinates or sensor_grid_resize"
            )
        positive = torch.from_numpy((polarity.astype(np.int64) > 0).astype(np.float32))
        negative = 1.0 - positive
        positive_frame = torch.zeros(accumulation_size, dtype=torch.float32)
        negative_frame = torch.zeros_like(positive_frame)
        positive_frame.index_put_((y_index, x_index), positive, accumulate=True)
        negative_frame.index_put_((y_index, x_index), negative, accumulate=True)
        if self.log_compress:
            positive_frame = torch.log1p(positive_frame)
            negative_frame = torch.log1p(negative_frame)
        positive_frame = self._normalize(positive_frame)
        negative_frame = self._normalize(negative_frame)
        frames = torch.stack(
            [positive_frame, negative_frame, (positive_frame - negative_frame).abs()]
        )
        if frames.shape[-2:] != self.image_size:
            frames = F.interpolate(
                frames.unsqueeze(0),
                size=self.image_size,
                mode="bilinear",
                align_corners=False,
            ).squeeze(0)
        return frames

    @staticmethod
    def _events(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        with np.load(path, allow_pickle=True) as payload:
            if "event_data" in payload:
                events = payload["event_data"]
                return events["x"], events["y"], events["p"]
            return payload["x"], payload["y"], payload["p"]

    def __getitem__(self, index: int) -> dict[str, object]:
        path, target = self.samples[index]
        sample_id = f"{path.parent.name}/{path.stem}"
        image = self._render(*self._events(path))
        if self.augmentation is not None:
            image = self.augmentation(image)
        teacher_logits = torch.empty(0)
        teacher_features = torch.empty(0)
        if self.teacher_cache is not None:
            item = self.teacher_cache.get(sample_id)
            if item is None:
                raise KeyError(f"teacher cache has no item for {sample_id!r}")
            if self.need_teacher_logits:
                teacher_logits = item["logits"].float()
            if self.need_teacher_features:
                teacher_features = item["features"].float()
        return {
            "input": image,
            "target": torch.tensor(target, dtype=torch.long),
            "sample_id": sample_id,
            "teacher_logits": teacher_logits,
            "teacher_features": teacher_features,
        }
