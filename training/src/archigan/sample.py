from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .checkpoints import load_checkpoint
from .config import ModelConfig
from .models import Generator


def generate_samples(
    checkpoint_path: Path,
    output_path: Path,
    count: int,
    threshold: float,
    seed: int,
    device_name: str,
) -> Path:
    device = resolve_device(device_name)
    checkpoint = load_checkpoint(checkpoint_path, device)
    model_config = ModelConfig(**checkpoint["model_config"])
    generator = Generator(model_config).to(device)
    generator.load_state_dict(checkpoint["generator"])
    generator.eval()
    random = torch.Generator(device=device).manual_seed(seed)
    with torch.inference_mode():
        latent = torch.randn(count, model_config.latent_dim, generator=random, device=device)
        probabilities = generator(latent).cpu().numpy()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        voxels=(probabilities >= threshold).astype(np.uint8),
        probabilities=probabilities.astype(np.float16),
        threshold=np.float32(threshold),
    )
    return output_path


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is unavailable")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise ValueError("MPS was requested but is unavailable")
    return device


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Sample voxel buildings from an ArchiGAN checkpoint")
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--output", type=Path, default=Path("samples.npz"))
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.count < 1:
        raise SystemExit("--count must be positive")
    path = generate_samples(
        args.checkpoint,
        args.output,
        args.count,
        args.threshold,
        args.seed,
        args.device,
    )
    print(path)


if __name__ == "__main__":
    main()
