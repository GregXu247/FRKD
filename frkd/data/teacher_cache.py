"""Memory-mapped teacher targets used during FRKD training."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class TeacherMemmapCache:
    """Read logits and relation features from an ``frkd_teacher_cache_v1`` directory."""

    def __init__(self, root: str | Path) -> None:
        self.root = Path(root).expanduser().resolve()
        manifest_path = self.root / "manifest.pt"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"teacher cache manifest not found: {manifest_path}")
        manifest = torch.load(manifest_path, map_location="cpu")
        if not isinstance(manifest, dict) or manifest.get("format") != "frkd_teacher_cache_v1":
            raise ValueError(f"unsupported teacher cache format in {manifest_path}")
        self.sample_to_index = {
            str(key): int(value)
            for key, value in manifest.get("sample_to_index", {}).items()
        }
        self.num_items = int(manifest.get("num_items", 0))
        if self.num_items != len(self.sample_to_index):
            raise ValueError("teacher cache item count does not match its ID index")
        self.logits_meta = self._validate_array_metadata(manifest.get("logits"), "logits")
        self.features_meta = self._validate_array_metadata(
            manifest.get("features"), "features"
        )
        self._logits: np.memmap | None = None
        self._features: np.memmap | None = None

    def _validate_array_metadata(self, metadata: object, name: str) -> dict:
        if not isinstance(metadata, dict):
            raise ValueError(f"teacher cache has no {name} array metadata")
        shape = tuple(int(value) for value in metadata.get("shape", ()))
        if len(shape) != 2 or shape[0] != self.num_items or shape[1] <= 0:
            raise ValueError(f"invalid teacher cache {name} shape: {shape}")
        data_path = Path(str(metadata.get("data_path", "")))
        if data_path.is_absolute() or ".." in data_path.parts:
            raise ValueError(f"unsafe teacher cache {name} data path")
        dtype = np.dtype(str(metadata.get("dtype", "")))
        path = self.root / data_path
        expected_bytes = int(np.prod(shape) * dtype.itemsize)
        if not path.is_file() or path.stat().st_size != expected_bytes:
            raise ValueError(f"teacher cache {name} data size does not match its metadata")
        return {"path": path, "shape": shape, "dtype": dtype}

    @staticmethod
    def _open(metadata: dict) -> np.memmap:
        return np.memmap(
            metadata["path"],
            mode="r",
            dtype=metadata["dtype"],
            shape=metadata["shape"],
        )

    def get(self, sample_id: str) -> dict[str, torch.Tensor] | None:
        index = self.sample_to_index.get(str(sample_id))
        if index is None:
            return None
        if self._logits is None:
            self._logits = self._open(self.logits_meta)
        if self._features is None:
            self._features = self._open(self.features_meta)
        return {
            "logits": torch.from_numpy(np.array(self._logits[index], copy=True)),
            "features": torch.from_numpy(np.array(self._features[index], copy=True)),
        }


def load_teacher_cache(path: str | Path) -> TeacherMemmapCache:
    return TeacherMemmapCache(path)
