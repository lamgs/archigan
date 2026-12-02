from __future__ import annotations

import torch
from torch import nn

from .config import ModelConfig


class Generator(nn.Module):
    """Map a latent vector to a 32³ occupancy-probability grid."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        channels = config.base_channels
        self.latent_dim = config.latent_dim
        self.network = nn.Sequential(
            _generator_block(config.latent_dim, channels * 8, 4, 1, 0),
            _generator_block(channels * 8, channels * 4, 4, 2, 1),
            _generator_block(channels * 4, channels * 2, 4, 2, 1),
            nn.ConvTranspose3d(channels * 2, 1, 4, 2, 1, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, latent: torch.Tensor) -> torch.Tensor:
        if latent.ndim != 2 or latent.shape[1] != self.latent_dim:
            raise ValueError(f"Expected latent shape [batch, {self.latent_dim}]")
        return self.network(latent[:, :, None, None, None])


class Discriminator(nn.Module):
    """Score 32³ occupancy grids, returning logits rather than probabilities."""

    def __init__(self, config: ModelConfig) -> None:
        super().__init__()
        channels = config.base_channels
        self.cube_size = config.cube_size
        self.network = nn.Sequential(
            _discriminator_block(1, channels),
            _discriminator_block(channels, channels * 2),
            _discriminator_block(channels * 2, channels * 4),
            _discriminator_block(channels * 4, channels * 8),
            nn.Conv3d(channels * 8, 1, 2, 1, 0, bias=False),
        )

    def forward(self, voxels: torch.Tensor) -> torch.Tensor:
        expected = (self.cube_size, self.cube_size, self.cube_size)
        if voxels.ndim == 4:
            voxels = voxels[:, None]
        if voxels.ndim != 5 or tuple(voxels.shape[-3:]) != expected:
            raise ValueError(f"Expected voxel shape [batch, 1, {self.cube_size}, {self.cube_size}, {self.cube_size}]")
        return self.network(voxels).flatten()


def initialize_dcgan(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv3d, nn.ConvTranspose3d)):
        nn.init.normal_(module.weight, 0.0, 0.02)
    elif isinstance(module, nn.BatchNorm3d):
        nn.init.normal_(module.weight, 1.0, 0.02)
        nn.init.zeros_(module.bias)


def _generator_block(
    input_channels: int,
    output_channels: int,
    kernel_size: int,
    stride: int,
    padding: int,
) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose3d(
            input_channels,
            output_channels,
            kernel_size,
            stride,
            padding,
            bias=False,
        ),
        nn.BatchNorm3d(output_channels),
        nn.ReLU(inplace=True),
    )


def _discriminator_block(input_channels: int, output_channels: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv3d(input_channels, output_channels, 4, 2, 1, bias=False),
        nn.BatchNorm3d(output_channels),
        nn.LeakyReLU(0.2, inplace=True),
    )
