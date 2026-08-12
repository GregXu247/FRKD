from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from frkd.data.manifest import PairedManifestDataset
from frkd.data.nimagenet import NImageNetEventDataset
from frkd.data.teacher_cache import TeacherMemmapCache


class DataTest(unittest.TestCase):
    def test_teacher_cache_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            features = np.asarray([[1, 2, 3], [4, 5, 6]], dtype=np.float16)
            logits = np.asarray([[0.1, 0.9], [0.8, 0.2]], dtype=np.float32)
            features.tofile(root / "features.bin")
            logits.tofile(root / "logits.bin")
            torch.save(
                {
                    "format": "frkd_teacher_cache_v1",
                    "sample_to_index": {"a": 0, "b": 1},
                    "sample_ids": ["a", "b"],
                    "num_items": 2,
                    "logits": {
                        "data_path": "logits.bin",
                        "dtype": "float32",
                        "shape": [2, 2],
                    },
                    "features": {
                        "data_path": "features.bin",
                        "dtype": "float16",
                        "shape": [2, 3],
                    },
                },
                root / "manifest.pt",
            )
            item = TeacherMemmapCache(root).get("b")
            self.assertIsNotNone(item)
            torch.testing.assert_close(item["features"], torch.tensor([4, 5, 6]).half())
            torch.testing.assert_close(item["logits"], torch.tensor([0.8, 0.2]))

    def test_paired_manifest_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            Image.new("RGB", (8, 8), (64, 128, 192)).save(root / "image.png")
            manifest = {
                "format": "frkd_paired_manifest_v1",
                "classes": ["class-a"],
                "records": [
                    {
                        "sample_id": "a",
                        "teacher_id": "a",
                        "image_path": "image.png",
                        "teacher_path": "image.png",
                        "label_idx": 0,
                        "split": "train",
                    }
                ],
            }
            path = root / "manifest.json"
            path.write_text(json.dumps(manifest), encoding="utf-8")
            dataset = PairedManifestDataset(
                path, "train", image_size=(16, 16), train_augmentation=False
            )
            item = dataset[0]
            self.assertEqual(tuple(item["input"].shape), (3, 16, 16))
            self.assertEqual(int(item["target"]), 0)

    def test_nimagenet_scaled_coordinate_histogram(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            sample_directory = root / "train" / "class-a"
            sample_directory.mkdir(parents=True)
            np.savez(
                sample_directory / "sample.npz",
                x=np.asarray([0, 639, 320]),
                y=np.asarray([0, 479, 240]),
                p=np.asarray([1, 0, 1]),
            )
            dataset = NImageNetEventDataset(
                root,
                "train",
                image_size=(8, 8),
                sample_points=0,
                train_augmentation=False,
            )
            image = dataset[0]["input"]
            self.assertEqual(tuple(image.shape), (3, 8, 8))
            self.assertEqual(float(image[0].sum()), 2.0)
            self.assertEqual(float(image[1].sum()), 1.0)
            self.assertEqual(float(image[2].sum()), 3.0)


if __name__ == "__main__":
    unittest.main()
