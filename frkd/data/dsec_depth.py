from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .dsec_common import BaseDSECDataset, load_calibration, resolve_sequence_names, resize_mask


DEFAULT_DEPTH_TRAIN_SEQS = [
    "interlaken_00_c",
    "interlaken_00_d",
    "interlaken_00_e",
    "interlaken_00_f",
    "interlaken_00_g",
    "thun_00_a",
    "zurich_city_00_a",
    "zurich_city_00_b",
    "zurich_city_01_a",
    "zurich_city_01_b",
    "zurich_city_01_c",
    "zurich_city_01_d",
    "zurich_city_01_e",
    "zurich_city_01_f",
    "zurich_city_02_a",
    "zurich_city_02_b",
    "zurich_city_02_c",
    "zurich_city_02_d",
    "zurich_city_02_e",
    "zurich_city_03_a",
    "zurich_city_04_a",
    "zurich_city_04_b",
    "zurich_city_04_c",
    "zurich_city_04_d",
    "zurich_city_04_e",
    "zurich_city_04_f",
    "zurich_city_05_a",
    "zurich_city_05_b",
    "zurich_city_06_a",
    "zurich_city_07_a",
    "zurich_city_08_a",
]
DEFAULT_DEPTH_VAL_SEQS = [
    "zurich_city_09_a",
    "zurich_city_09_b",
    "zurich_city_09_c",
    "zurich_city_09_d",
    "zurich_city_09_e",
    "zurich_city_10_a",
    "zurich_city_10_b",
    "zurich_city_11_a",
    "zurich_city_11_b",
    "zurich_city_11_c",
]


class DSECDepthDataset(BaseDSECDataset):
    def __init__(self, root: str, split: str, config: dict):
        super().__init__(root=root, split=split, config=config)
        default_sequences = DEFAULT_DEPTH_TRAIN_SEQS if split == "train" else DEFAULT_DEPTH_VAL_SEQS
        config_key = "DSEC_DEPTH_TRAIN_SEQUENCES" if split == "train" else "DSEC_DEPTH_VAL_SEQUENCES"
        self.sequences = resolve_sequence_names(Path.cwd(), config.get(config_key), default_sequences)
        self.disparity_source = str(config.get("DSEC_DEPTH_LABEL_SOURCE", "event")).lower()
        self.disparity_scale = float(config.get("DSEC_DEPTH_DISPARITY_SCALE", 256.0))
        self.samples = self._build_samples()

    def _sequence_baseline_and_fx(self, sequence: str) -> tuple[float, float]:
        calib = load_calibration(str(self.root / sequence / "calibration" / "cam_to_cam.yaml"))
        fx = float(calib["intrinsics"]["camRect0"]["camera_matrix"][0])
        baseline = abs(float(calib["extrinsics"]["T_21"][0][3]))
        return baseline, fx

    def _build_samples(self):
        samples = []
        for sequence in self.sequences:
            disp_root = self.root / sequence / "disparity" / self.disparity_source
            timestamps = [
                int(x)
                for x in (self.root / sequence / "disparity" / "timestamps.txt").read_text(encoding="utf-8").splitlines()
                if x.strip()
            ]
            disp_paths = sorted(disp_root.glob("*.png"))
            if len(timestamps) != len(disp_paths):
                raise RuntimeError(
                    f"DSEC depth sequence {sequence} mismatch: {len(timestamps)} timestamps vs {len(disp_paths)} labels"
                )
            baseline, fx = self._sequence_baseline_and_fx(sequence)
            for ts, disp_path in zip(timestamps, disp_paths):
                samples.append(
                    {
                        "sequence": sequence,
                        "timestamp_us": ts,
                        "label_path": disp_path,
                        "baseline": baseline,
                        "fx": fx,
                    }
                )
        return samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        sample = self.samples[idx]
        event_tensor = self.build_event_tensor(sample["sequence"], sample["timestamp_us"])
        disp = np.array(Image.open(sample["label_path"]), dtype=np.float32) / self.disparity_scale
        valid = disp > 0
        depth = np.zeros_like(disp, dtype=np.float32)
        depth[valid] = (sample["fx"] * sample["baseline"]) / np.clip(disp[valid], a_min=1e-6, a_max=None)
        depth_t = torch.from_numpy(depth)
        valid_t = torch.from_numpy(valid.astype(np.uint8))
        output_size = tuple(event_tensor.shape[-2:])
        if tuple(depth_t.shape) != output_size:
            depth_t = resize_mask(depth_t, output_size=output_size, mode="bilinear")
            valid_t = resize_mask(valid_t, output_size=output_size, mode="nearest").bool()
        else:
            valid_t = valid_t.bool()
        return {
            "input": event_tensor,
            "target": depth_t.float(),
            "valid_mask": valid_t,
            "sequence": sample["sequence"],
            "timestamp_us": sample["timestamp_us"],
        }
