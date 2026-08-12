from __future__ import annotations

import unittest
from pathlib import Path

from frkd.config import load_config


ROOT = Path(__file__).resolve().parents[1]


class PublicConfigTest(unittest.TestCase):
    def test_all_configs_are_standalone_and_path_neutral(self) -> None:
        paths = sorted((ROOT / "configs").glob("*.py"))
        self.assertEqual(len(paths), 8)
        for path in paths:
            with self.subTest(config=path.name):
                config = load_config(path)
                self.assertEqual(config["SEED"], 3407)
                for key, value in config.items():
                    if key.endswith(("ROOT", "MANIFEST", "CACHE", "OUTPUT_DIR", "CKPT")):
                        self.assertEqual(value, "", f"{path.name}: {key}")
                    if isinstance(value, str):
                        self.assertNotIn("/home/", value)
                        self.assertNotIn("/data/", value)

    def test_classification_configs_use_the_final_frkd_objective(self) -> None:
        for path in sorted((ROOT / "configs").glob("*frkd_*.py")):
            config = load_config(path)
            if "DATASET_NAME" not in config:
                continue
            with self.subTest(config=path.name):
                self.assertEqual(config["LAMBDA_KL"], 1.0)
                self.assertEqual(config["LAMBDA_FR"], 1.0)
                self.assertEqual(config["FR_TEMPERATURE"], 1.0)
                self.assertEqual(config["FR_STANDARDIZE"], "batch_dim")
                self.assertEqual(config["FR_REL_DISTANCE"], "geodesic")
                self.assertEqual(config["FR_REL_NORM"], "teacher_scale")


if __name__ == "__main__":
    unittest.main()
