import unittest
from pathlib import Path

from archigan.config import ModelConfig, TrainConfig


class ConfigTests(unittest.TestCase):
    def test_rejects_unsupported_cube_size(self) -> None:
        with self.assertRaisesRegex(ValueError, "32³"):
            ModelConfig(cube_size=64)

    def test_serializes_output_path(self) -> None:
        config = TrainConfig(output_dir=Path("runs/test"), epochs=1)
        self.assertEqual(config.to_dict()["output_dir"], "runs/test")


if __name__ == "__main__":
    unittest.main()
