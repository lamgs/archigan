from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.io import loadmat
from torch.utils.data import Dataset

SUPPORTED_SUFFIXES = {".mat", ".npy", ".npz"}


class VoxelDataset(Dataset[torch.Tensor]):
    """Load openly sourced voxel grids without assuming the old ShapeNet layout."""

    def __init__(self, root: Path, cube_size: int = 32, threshold: float = 0.5) -> None:
        self.root = root.expanduser().resolve()
        self.cube_size = cube_size
        self.threshold = threshold
        if not self.root.is_dir():
            raise ValueError(f"Dataset directory does not exist: {self.root}")
        self.files = sorted(
            path
            for path in self.root.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        )
        if not self.files:
            suffixes = ", ".join(sorted(SUPPORTED_SUFFIXES))
            raise ValueError(f"No supported voxel files ({suffixes}) found below {self.root}")

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, index: int) -> torch.Tensor:
        array = load_voxel_array(self.files[index])
        array = normalize_voxels(array, self.cube_size, self.threshold)
        return torch.from_numpy(array[None])


class SyntheticBuildings(Dataset[torch.Tensor]):
    """Deterministic primitive buildings for installation and training smoke tests."""

    def __init__(self, count: int = 32, cube_size: int = 32, seed: int = 42) -> None:
        if count < 1:
            raise ValueError("count must be positive")
        self.count = count
        self.cube_size = cube_size
        self.seed = seed

    def __len__(self) -> int:
        return self.count

    def __getitem__(self, index: int) -> torch.Tensor:
        if index < 0 or index >= self.count:
            raise IndexError(index)
        rng = np.random.default_rng(self.seed + index)
        size = self.cube_size
        volume = np.zeros((size, size, size), dtype=np.float32)
        width = int(rng.integers(size // 4, size // 2 + 1))
        depth = int(rng.integers(size // 4, size // 2 + 1))
        height = int(rng.integers(size // 3, size - 3))
        x0 = int(rng.integers(2, size - width - 1))
        y0 = int(rng.integers(2, size - depth - 1))
        volume[x0 : x0 + width, y0 : y0 + depth, :height] = 1.0
        if index % 2 == 0 and height > 8:
            inset = max(1, min(width, depth) // 5)
            volume[
                x0 + inset : x0 + width - inset,
                y0 + inset : y0 + depth - inset,
                height : min(size, height + size // 5),
            ] = 1.0
        return torch.from_numpy(volume[None])


def load_voxel_array(path: Path) -> np.ndarray:
    suffix = path.suffix.lower()
    if suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            key = "voxels" if "voxels" in archive else next(iter(archive.files), None)
            if key is None:
                raise ValueError(f"Empty npz archive: {path}")
            return np.asarray(archive[key])
    if suffix == ".mat":
        values: dict[str, Any] = loadmat(path)
        key = "instance" if "instance" in values else "voxels" if "voxels" in values else None
        if key is None:
            raise ValueError(f"MAT file must contain 'instance' or 'voxels': {path}")
        return np.asarray(values[key])
    raise ValueError(f"Unsupported voxel file: {path}")


def normalize_voxels(array: np.ndarray, cube_size: int, threshold: float = 0.5) -> np.ndarray:
    array = np.asarray(array).squeeze()
    if array.shape == (cube_size - 2, cube_size - 2, cube_size - 2):
        array = np.pad(array, 1)
    expected = (cube_size, cube_size, cube_size)
    if array.shape != expected:
        raise ValueError(f"Expected {expected} or {(cube_size - 2,) * 3}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Voxel grid contains NaN or infinite values")
    return np.ascontiguousarray(array >= threshold, dtype=np.float32)
