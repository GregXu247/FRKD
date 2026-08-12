from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image
from torch.utils.data import Dataset


try:
    import hdf5plugin  # type: ignore  # noqa: F401
except Exception:  # pragma: no cover - runtime-only dependency
    hdf5plugin = None


def ensure_hdf5_events_readable():
    if hdf5plugin is None:
        raise RuntimeError(
            "DSEC events.h5 requires hdf5plugin for compressed reads. "
            "Install hdf5plugin in the active environment before training DSEC tasks."
        )


def _load_lines(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


REPO_ROOT = Path(__file__).resolve().parents[2]


def resolve_sequence_names(root: Path, config_value, fallback_sequences: list[str]) -> list[str]:
    if config_value is None:
        return list(fallback_sequences)
    if isinstance(config_value, (list, tuple)):
        return [str(x) for x in config_value]
    path = Path(config_value)
    if not path.is_absolute():
        candidate = root / path
        if candidate.exists():
            path = candidate
        else:
            repo_root_candidate = REPO_ROOT / path
            path = repo_root_candidate
    return _load_lines(path)


@lru_cache(maxsize=128)
def load_calibration(calib_path: str) -> dict:
    with open(calib_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


class DSECEventReader:
    def __init__(self, root: Path, side: str = "left"):
        ensure_hdf5_events_readable()
        self.root = Path(root)
        self.side = side
        self._handles: dict[str, h5py.File] = {}

    def _file(self, sequence: str) -> h5py.File:
        handle = self._handles.get(sequence)
        if handle is None:
            path = self.root / sequence / "events" / self.side / "events.h5"
            handle = h5py.File(path, "r")
            self._handles[sequence] = handle
        return handle

    def get_window(self, sequence: str, timestamp_us: int, num_points: int):
        handle = self._file(sequence)
        t_offset = int(handle["t_offset"][()])
        local_ts = max(0, int(timestamp_us) - t_offset)
        ms_to_idx = handle["ms_to_idx"]
        max_ms = len(ms_to_idx) - 1
        ms_idx = min(max(local_ts // 1000, 0), max_ms)
        end_idx = int(ms_to_idx[ms_idx])
        if ms_idx + 1 <= max_ms:
            end_idx = int(ms_to_idx[ms_idx + 1])
        start_idx = max(0, end_idx - int(num_points))
        if end_idx <= start_idx:
            return (
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.int64),
                np.zeros((0,), dtype=np.uint8),
                np.zeros((0,), dtype=np.uint32),
            )
        events = handle["events"]
        x = np.asarray(events["x"][start_idx:end_idx], dtype=np.int64)
        y = np.asarray(events["y"][start_idx:end_idx], dtype=np.int64)
        p = np.asarray(events["p"][start_idx:end_idx], dtype=np.uint8)
        t = np.asarray(events["t"][start_idx:end_idx], dtype=np.uint32)
        return x, y, p, t


def events_to_histogram(
    x: np.ndarray,
    y: np.ndarray,
    p: np.ndarray,
    sensor_size: tuple[int, int],
    output_size: tuple[int, int],
    hist_mode: str = "scaled_coordinates",
    log_compress: bool = True,
    normalize_mode: str = "p99",
    normalize_quantile: float = 0.99,
    tanh_scale: float = 0.0,
) -> torch.Tensor:
    sensor_h, sensor_w = sensor_size
    out_h, out_w = output_size
    mode = str(hist_mode).lower()
    if mode not in ("scaled_coordinates", "sensor_grid_resize"):
        raise ValueError(
            f"Unsupported DSEC_HIST_MODE='{hist_mode}'. Supported: "
            "scaled_coordinates, sensor_grid_resize"
        )

    if mode == "scaled_coordinates":
        pos_frame = torch.zeros((out_h, out_w), dtype=torch.float32)
        neg_frame = torch.zeros((out_h, out_w), dtype=torch.float32)
        if x.size > 0:
            xx = np.clip(np.floor(x / max(sensor_w - 1, 1) * (out_w - 1)), 0, out_w - 1).astype(np.int64)
            yy = np.clip(np.floor(y / max(sensor_h - 1, 1) * (out_h - 1)), 0, out_h - 1).astype(np.int64)
            yy_t = torch.from_numpy(yy)
            xx_t = torch.from_numpy(xx)
            pos = torch.from_numpy((p > 0).astype(np.float32))
            neg = torch.from_numpy((p == 0).astype(np.float32))
            pos_frame.index_put_((yy_t, xx_t), pos, accumulate=True)
            neg_frame.index_put_((yy_t, xx_t), neg, accumulate=True)
    else:
        pos_frame = torch.zeros((sensor_h, sensor_w), dtype=torch.float32)
        neg_frame = torch.zeros((sensor_h, sensor_w), dtype=torch.float32)
        if x.size > 0:
            xx = np.clip(x, 0, sensor_w - 1).astype(np.int64)
            yy = np.clip(y, 0, sensor_h - 1).astype(np.int64)
            yy_t = torch.from_numpy(yy)
            xx_t = torch.from_numpy(xx)
            pos = torch.from_numpy((p > 0).astype(np.float32))
            neg = torch.from_numpy((p == 0).astype(np.float32))
            pos_frame.index_put_((yy_t, xx_t), pos, accumulate=True)
            neg_frame.index_put_((yy_t, xx_t), neg, accumulate=True)
    if log_compress:
        pos_frame = torch.log1p(pos_frame)
        neg_frame = torch.log1p(neg_frame)

    def _normalize(frame: torch.Tensor) -> torch.Tensor:
        mode = str(normalize_mode).lower()
        if mode in ("", "none", "off", "false"):
            return frame
        nonzero = frame[frame > 0]
        if nonzero.numel() == 0:
            return frame
        if mode in ("p99", "quantile"):
            scale = torch.quantile(nonzero, min(max(float(normalize_quantile), 0.5), 1.0))
        elif mode == "max":
            scale = nonzero.max()
        else:
            raise ValueError(f"Unsupported normalize_mode='{normalize_mode}'")
        return torch.clamp(frame / scale.clamp_min(1e-6), 0.0, 1.0)

    pos_frame = _normalize(pos_frame)
    neg_frame = _normalize(neg_frame)
    frame = torch.stack([pos_frame, neg_frame, torch.abs(pos_frame - neg_frame)], dim=0)
    if frame.shape[-2:] != (out_h, out_w):
        frame = F.interpolate(frame.unsqueeze(0), size=(out_h, out_w), mode="bilinear", align_corners=False).squeeze(0)
    if tanh_scale > 0:
        frame = torch.tanh(frame * tanh_scale)
    return frame


def events_to_voxel(
    x: np.ndarray,
    y: np.ndarray,
    t: np.ndarray,
    p: np.ndarray,
    sensor_size: tuple[int, int],
    output_size: tuple[int, int],
    time_steps: int,
) -> torch.Tensor:
    sensor_h, sensor_w = sensor_size
    out_h, out_w = output_size
    voxel = torch.zeros((time_steps, sensor_h, sensor_w), dtype=torch.float32)
    if x.size == 0:
        return F.interpolate(voxel.unsqueeze(0), size=(out_h, out_w), mode="bilinear", align_corners=False).squeeze(0)
    t = t.astype(np.float32)
    t_norm = (t - t[0]) / max(float(t[-1] - t[0]), 1e-6) * (time_steps - 1)
    t_idx = np.clip(np.floor(t_norm).astype(np.int64), 0, time_steps - 1)
    values = torch.from_numpy((p.astype(np.float32) * 2.0) - 1.0)
    indices = torch.stack(
        [
            torch.from_numpy(t_idx),
            torch.from_numpy(np.clip(y, 0, sensor_h - 1).astype(np.int64)),
            torch.from_numpy(np.clip(x, 0, sensor_w - 1).astype(np.int64)),
        ]
    )
    voxel.index_put_(tuple(indices), values, accumulate=True)
    voxel = F.interpolate(voxel.unsqueeze(0), size=(out_h, out_w), mode="bilinear", align_corners=False).squeeze(0)
    return torch.tanh(voxel)


def maybe_crop_event_tensor(event_tensor: torch.Tensor, crop_box):
    if not crop_box:
        return event_tensor
    top, left, bottom, right = [int(v) for v in crop_box]
    return event_tensor[:, top:bottom, left:right]


class BaseDSECDataset(Dataset):
    def __init__(self, root: str, split: str, config: dict):
        self.root = Path(root)
        self.split = split
        self.config = config
        self.event_reader = DSECEventReader(self.root, side=str(config.get("DSEC_EVENT_SIDE", "left")))
        self.input_representation = str(config.get("INPUT_REPRESENTATION", "event_histogram")).lower()
        self.model_input_size = tuple(config.get("DENSE_INPUT_SIZE", (224, 224)))
        self.input_size = tuple(config.get("DENSE_BASE_INPUT_SIZE", self.model_input_size))
        self.sensor_size = tuple(config.get("EVENT_SENSOR_SIZE", (480, 640)))
        self.num_points = int(config.get("DSEC_EVENT_FRAME_SAMPLE_POINTS", 360000))
        self.time_steps = int(config.get("TIME_STEPS", 10))
        self.hist_mode = str(
            config.get("DSEC_HIST_MODE", "scaled_coordinates")
        ).lower()
        self.log_compress = bool(config.get("EVENT_HIST_LOG_COMPRESS", True))
        self.normalize_mode = str(config.get("EVENT_HIST_NORMALIZE", "p99"))
        self.normalize_quantile = float(config.get("EVENT_HIST_NORMALIZE_QUANTILE", 0.99))
        self.tanh_scale = float(config.get("EVENT_HIST_TANH_SCALE", 0.0))
        self.event_crop_box = config.get("DSEC_EVENT_CROP_BOX", None)

    def build_event_tensor(self, sequence: str, timestamp_us: int) -> torch.Tensor:
        x, y, p, t = self.event_reader.get_window(sequence, timestamp_us, self.num_points)
        if self.input_representation == "event_histogram":
            event_tensor = events_to_histogram(
                x=x,
                y=y,
                p=p,
                sensor_size=self.sensor_size,
                output_size=self.input_size,
                hist_mode=self.hist_mode,
                log_compress=self.log_compress,
                normalize_mode=self.normalize_mode,
                normalize_quantile=self.normalize_quantile,
                tanh_scale=self.tanh_scale,
            )
        elif self.input_representation == "voxel":
            event_tensor = events_to_voxel(
                x=x,
                y=y,
                t=t,
                p=p,
                sensor_size=self.sensor_size,
                output_size=self.input_size,
                time_steps=self.time_steps,
            )
        else:
            raise ValueError(f"Unsupported DSEC input representation '{self.input_representation}'")
        return maybe_crop_event_tensor(event_tensor, self.event_crop_box)


def resize_mask(mask: torch.Tensor, output_size: tuple[int, int], mode: str = "nearest") -> torch.Tensor:
    resized = F.interpolate(mask.unsqueeze(0).unsqueeze(0).float(), size=output_size, mode=mode)
    return resized.squeeze(0).squeeze(0)
