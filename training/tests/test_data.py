import tempfile
import unittest
from pathlib import Path

import numpy as np

from archigan.data import SyntheticBuildings, VoxelDataset, normalize_voxels


class DataTests(unittest.TestCase):
    def test_pads_legacy_30_cube(self) -> None:
        result = normalize_voxels(np.ones((30, 30, 30)), 32)
        self.assertEqual(result.shape, (32, 32, 32))
        self.assertEqual(result[0].sum(), 0)
        self.assertEqual(result[1:-1, 1:-1, 1:-1].min(), 1)

    def test_loads_nested_numpy_files(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            nested = Path(directory) / "class" / "train"
            nested.mkdir(parents=True)
            np.save(nested / "sample.npy", np.ones((32, 32, 32), dtype=np.uint8))
            dataset = VoxelDataset(Path(directory))
            self.assertEqual(len(dataset), 1)
            self.assertEqual(tuple(dataset[0].shape), (1, 32, 32, 32))

    def test_synthetic_buildings_are_repeatable(self) -> None:
        first = SyntheticBuildings(count=2, seed=7)[1]
        second = SyntheticBuildings(count=2, seed=7)[1]
        self.assertTrue(np.array_equal(first.numpy(), second.numpy()))
        self.assertGreater(first.sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
