from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class ModelConfig:
    cube_size: int = 32
    latent_dim: int = 256
    base_channels: int = 32

    def __post_init__(self) -> None:
        if self.cube_size != 32:
            raise ValueError("The restored DCGAN currently supports 32³ voxels only")
        if self.latent_dim < 1 or self.base_channels < 1:
            raise ValueError("latent_dim and base_channels must be positive")


@dataclass(frozen=True)
class TrainConfig:
    output_dir: Path
    epochs: int = 100
    batch_size: int = 16
    generator_lr: float = 2.5e-4
    discriminator_lr: float = 1e-4
    beta1: float = 0.5
    beta2: float = 0.999
    discriminator_accuracy_threshold: float = 0.9
    checkpoint_every: int = 5
    sample_every: int = 1
    sample_count: int = 8
    workers: int = 0
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        positive_ints = {
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "checkpoint_every": self.checkpoint_every,
            "sample_every": self.sample_every,
            "sample_count": self.sample_count,
        }
        for name, value in positive_ints.items():
            if value < 1:
                raise ValueError(f"{name} must be positive")
        if self.workers < 0:
            raise ValueError("workers cannot be negative")
        if not 0 <= self.discriminator_accuracy_threshold <= 1:
            raise ValueError("discriminator_accuracy_threshold must be between 0 and 1")

    def to_dict(self) -> dict[str, Any]:
        values = asdict(self)
        values["output_dir"] = str(self.output_dir)
        return values
