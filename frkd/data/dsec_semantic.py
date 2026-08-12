from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .dsec_common import (
    BaseDSECDataset,
    resolve_sequence_names,
    resize_mask,
)


DEFAULT_SEMANTIC_TRAIN_SEQS = [
    "zurich_city_00_a",
    "zurich_city_01_a",
    "zurich_city_02_a",
    "zurich_city_04_a",
    "zurich_city_05_a",
    "zurich_city_06_a",
]
DEFAULT_SEMANTIC_VAL_SEQS = [
    "zurich_city_07_a",
    "zurich_city_08_a",
]


def decode_semantic_train_ids(encoded_label: np.ndarray, num_classes: int, ignore_index: int = 255) -> np.ndarray:
    """Decode DSEC ``19classes``/``11classes`` PNGs, which already store train IDs."""
    encoded = np.asarray(encoded_label)
    decoded = np.full(encoded.shape, ignore_index, dtype=np.uint8)
    valid = (encoded >= 0) & (encoded < num_classes)
    decoded[valid] = encoded[valid].astype(np.uint8, copy=False)
    return decoded


class DSECSemanticDataset(BaseDSECDataset):
    def __init__(self, root: str, split: str, config: dict):
        super().__init__(root=root, split=split, config=config)
        label_subdir_key = "DSEC_SEMANTIC_TRAIN_LABEL_SUBDIR" if split == "train" else "DSEC_SEMANTIC_VAL_LABEL_SUBDIR"
        self.labels_root = self.root / str(config.get(label_subdir_key, "train"))
        self.num_classes = int(config.get("DSEC_SEMANTIC_NUM_CLASSES", 19))
        self.ignore_index = int(config.get("IGNORE_INDEX", 255))
        default_sequences = DEFAULT_SEMANTIC_TRAIN_SEQS if split == "train" else DEFAULT_SEMANTIC_VAL_SEQS
        config_key = "DSEC_SEMANTIC_TRAIN_SEQUENCES" if split == "train" else "DSEC_SEMANTIC_VAL_SEQUENCES"
        self.sequences = resolve_sequence_names(Path.cwd(), config.get(config_key), default_sequences)
        self.samples = self._build_samples()

    def _apply_train_augmentation(self, event_tensor: torch.Tensor, label: torch.Tensor):
        if torch.rand(()) < float(self.config.get("DSEC_SEMANTIC_FLIP_P", 0.5)):
            event_tensor = torch.flip(event_tensor, dims=[2])
            label = torch.flip(label, dims=[1])

        pad_h, pad_w = tuple(self.config.get("DSEC_SEMANTIC_PAD_SIZE", (500, 700)))
        crop_h, crop_w = tuple(self.model_input_size)
        cur_h, cur_w = event_tensor.shape[-2:]
        pad_bottom = max(0, pad_h - cur_h)
        pad_right = max(0, pad_w - cur_w)
        if pad_bottom > 0 or pad_right > 0:
            event_tensor = F.pad(event_tensor, (0, pad_right, 0, pad_bottom), mode="constant", value=0.0)
            label = F.pad(label, (0, pad_right, 0, pad_bottom), mode="constant", value=int(self.config.get("IGNORE_INDEX", 255)))

        aug_h, aug_w = event_tensor.shape[-2:]
        top = 0 if aug_h == crop_h else int(torch.randint(0, aug_h - crop_h + 1, (1,)).item())
        left = 0 if aug_w == crop_w else int(torch.randint(0, aug_w - crop_w + 1, (1,)).item())
        event_tensor = event_tensor[:, top : top + crop_h, left : left + crop_w]
        label = label[top : top + crop_h, left : left + crop_w]
        return event_tensor, label

    def _build_samples(self):
        samples = []
        for sequence in self.sequences:
            seq_root = self.labels_root / sequence
            label_dir = seq_root / f"{self.num_classes}classes"
            timestamp_path = seq_root / f"{sequence}_semantic_timestamps.txt"
            timestamps = [int(x) for x in timestamp_path.read_text(encoding="utf-8").splitlines() if x.strip()]
            label_paths = sorted(label_dir.glob("*.png"))
            if len(timestamps) != len(label_paths):
                raise RuntimeError(
                    f"DSEC-Semantic sequence {sequence} mismatch: {len(timestamps)} timestamps vs {len(label_paths)} labels"
                )
            for ts, label_path in zip(timestamps, label_paths):
                samples.append({"sequence": sequence, "timestamp_us": ts, "label_path": label_path})
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        event_tensor = self.build_event_tensor(sample["sequence"], sample["timestamp_us"])
        encoded_label = np.array(Image.open(sample["label_path"]), dtype=np.uint8)
        mapped = decode_semantic_train_ids(encoded_label, self.num_classes, self.ignore_index)
        label = torch.from_numpy(mapped.astype(np.int64))
        base_size = tuple(event_tensor.shape[-2:])
        if tuple(label.shape) != base_size:
            label = resize_mask(label, output_size=base_size, mode="nearest").long()
        if self.split == "train" and bool(
            self.config.get("DSEC_SEMANTIC_ENABLE_AUG", True)
        ):
            event_tensor, label = self._apply_train_augmentation(event_tensor, label)
        else:
            output_size = tuple(self.model_input_size)
            if tuple(event_tensor.shape[-2:]) != output_size:
                event_tensor = F.interpolate(
                    event_tensor.unsqueeze(0), size=output_size, mode="bilinear", align_corners=False
                ).squeeze(0)
                label = resize_mask(label, output_size=output_size, mode="nearest").long()
        return {
            "input": event_tensor,
            "target": label,
            "sequence": sample["sequence"],
            "timestamp_us": sample["timestamp_us"],
        }
