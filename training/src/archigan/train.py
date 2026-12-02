from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Protocol

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.utils.data import DataLoader, Dataset

from .checkpoints import load_checkpoint, save_checkpoint
from .config import ModelConfig, TrainConfig
from .data import SyntheticBuildings, VoxelDataset
from .models import Discriminator, Generator, initialize_dcgan
from .sample import resolve_device


class ScalarWriter(Protocol):
    def add_scalar(self, tag: str, value: float, step: int) -> None: ...
    def close(self) -> None: ...


class NullWriter:
    def add_scalar(self, tag: str, value: float, step: int) -> None:
        pass

    def close(self) -> None:
        pass


def train(
    dataset: Dataset[torch.Tensor],
    model_config: ModelConfig,
    train_config: TrainConfig,
    resume: Path | None = None,
    tensorboard: bool = False,
) -> Path:
    seed_everything(train_config.seed)
    device = resolve_device(train_config.device)
    train_config.output_dir.mkdir(parents=True, exist_ok=True)
    (train_config.output_dir / "config.json").write_text(
        json.dumps(
            {"model": model_config.__dict__, "training": train_config.to_dict()},
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    loader_generator = torch.Generator().manual_seed(train_config.seed)
    loader = DataLoader(
        dataset,
        batch_size=train_config.batch_size,
        shuffle=True,
        num_workers=train_config.workers,
        pin_memory=device.type == "cuda",
        generator=loader_generator,
        drop_last=len(dataset) >= train_config.batch_size,
    )
    generator = Generator(model_config).to(device)
    discriminator = Discriminator(model_config).to(device)
    generator.apply(initialize_dcgan)
    discriminator.apply(initialize_dcgan)
    generator_optimizer = Adam(
        generator.parameters(),
        lr=train_config.generator_lr,
        betas=(train_config.beta1, train_config.beta2),
    )
    discriminator_optimizer = Adam(
        discriminator.parameters(),
        lr=train_config.discriminator_lr,
        betas=(train_config.beta1, train_config.beta2),
    )
    criterion = nn.BCEWithLogitsLoss()
    writer = create_writer(train_config.output_dir, tensorboard)
    start_epoch = 0
    step = 0

    if resume:
        checkpoint = load_checkpoint(resume, device)
        if checkpoint["model_config"] != model_config.__dict__:
            raise ValueError("Resume checkpoint model configuration does not match")
        generator.load_state_dict(checkpoint["generator"])
        discriminator.load_state_dict(checkpoint["discriminator"])
        generator_optimizer.load_state_dict(checkpoint["generator_optimizer"])
        discriminator_optimizer.load_state_dict(checkpoint["discriminator_optimizer"])
        start_epoch = int(checkpoint["epoch"]) + 1
        step = int(checkpoint["step"])

    fixed_random = torch.Generator(device=device).manual_seed(train_config.seed)
    fixed_latent = torch.randn(
        train_config.sample_count,
        model_config.latent_dim,
        generator=fixed_random,
        device=device,
    )
    latest = train_config.output_dir / "checkpoints" / "latest.pt"
    try:
        for epoch in range(start_epoch, train_config.epochs):
            totals = {"generator": 0.0, "discriminator": 0.0, "accuracy": 0.0}
            batches = 0
            for real in loader:
                real = real.to(device, non_blocking=True)
                batch_size = real.shape[0]
                real_targets = torch.ones(batch_size, device=device)
                fake_targets = torch.zeros(batch_size, device=device)

                latent = torch.randn(batch_size, model_config.latent_dim, device=device)
                fake = generator(latent)
                real_logits = discriminator(real)
                fake_logits = discriminator(fake.detach())
                discriminator_loss = criterion(real_logits, real_targets) + criterion(
                    fake_logits, fake_targets
                )
                accuracy = discriminator_accuracy(real_logits, fake_logits)
                if accuracy < train_config.discriminator_accuracy_threshold:
                    discriminator_optimizer.zero_grad(set_to_none=True)
                    discriminator_loss.backward()
                    discriminator_optimizer.step()

                set_requires_grad(discriminator, False)
                generator_optimizer.zero_grad(set_to_none=True)
                latent = torch.randn(batch_size, model_config.latent_dim, device=device)
                generated = generator(latent)
                generator_loss = criterion(discriminator(generated), real_targets)
                generator_loss.backward()
                generator_optimizer.step()
                set_requires_grad(discriminator, True)

                totals["generator"] += generator_loss.item()
                totals["discriminator"] += discriminator_loss.item()
                totals["accuracy"] += accuracy
                batches += 1
                step += 1

            if batches == 0:
                raise ValueError("Dataset produced no training batches")
            metrics = {name: value / batches for name, value in totals.items()}
            for name, value in metrics.items():
                writer.add_scalar(f"train/{name}", value, epoch)
            print(
                f"epoch={epoch + 1}/{train_config.epochs} "
                f"g_loss={metrics['generator']:.4f} "
                f"d_loss={metrics['discriminator']:.4f} "
                f"d_accuracy={metrics['accuracy']:.3f}"
            )

            if (epoch + 1) % train_config.sample_every == 0:
                save_epoch_samples(generator, fixed_latent, train_config.output_dir, epoch + 1)
            if (epoch + 1) % train_config.checkpoint_every == 0 or epoch + 1 == train_config.epochs:
                save_checkpoint(
                    latest,
                    epoch=epoch,
                    step=step,
                    generator=generator,
                    discriminator=discriminator,
                    generator_optimizer=generator_optimizer,
                    discriminator_optimizer=discriminator_optimizer,
                    model_config=model_config,
                    train_config=train_config,
                )
                numbered = latest.with_name(f"epoch-{epoch + 1:04d}.pt")
                numbered.write_bytes(latest.read_bytes())
    finally:
        writer.close()
    return latest


def discriminator_accuracy(real_logits: torch.Tensor, fake_logits: torch.Tensor) -> float:
    real_correct = (real_logits >= 0).float()
    fake_correct = (fake_logits < 0).float()
    return torch.cat((real_correct, fake_correct)).mean().item()


def set_requires_grad(module: nn.Module, enabled: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(enabled)


def save_epoch_samples(
    generator: Generator,
    latent: torch.Tensor,
    output_dir: Path,
    epoch: int,
) -> None:
    generator.eval()
    with torch.inference_mode():
        samples = generator(latent).cpu().numpy().astype(np.float16)
    generator.train()
    path = output_dir / "samples" / f"epoch-{epoch:04d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, probabilities=samples, voxels=(samples >= 0.5).astype(np.uint8))


def create_writer(output_dir: Path, enabled: bool) -> ScalarWriter:
    if not enabled:
        return NullWriter()
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        raise RuntimeError("Install the logging extra: pip install -e '.[logging]'") from error
    return SummaryWriter(output_dir / "tensorboard")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the restored ArchiGAN voxel DCGAN")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", type=Path, help="Directory containing .npy, .npz, or .mat voxel grids")
    source.add_argument(
        "--synthetic-samples",
        type=int,
        metavar="COUNT",
        help="Use deterministic primitive buildings for a smoke test",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/archigan"))
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--latent-dim", type=int, default=256)
    parser.add_argument("--base-channels", type=int, default=32)
    parser.add_argument("--generator-lr", type=float, default=2.5e-4)
    parser.add_argument("--discriminator-lr", type=float, default=1e-4)
    parser.add_argument("--discriminator-threshold", type=float, default=0.9)
    parser.add_argument("--checkpoint-every", type=int, default=5)
    parser.add_argument("--sample-every", type=int, default=1)
    parser.add_argument("--sample-count", type=int, default=8)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, cuda:0, or mps")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--tensorboard", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    model_config = ModelConfig(latent_dim=args.latent_dim, base_channels=args.base_channels)
    train_config = TrainConfig(
        output_dir=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
        generator_lr=args.generator_lr,
        discriminator_lr=args.discriminator_lr,
        discriminator_accuracy_threshold=args.discriminator_threshold,
        checkpoint_every=args.checkpoint_every,
        sample_every=args.sample_every,
        sample_count=args.sample_count,
        workers=args.workers,
        seed=args.seed,
        device=args.device,
    )
    dataset: Dataset[torch.Tensor]
    if args.synthetic_samples is not None:
        dataset = SyntheticBuildings(args.synthetic_samples, model_config.cube_size, args.seed)
    else:
        dataset = VoxelDataset(args.data, model_config.cube_size)
    checkpoint = train(dataset, model_config, train_config, args.resume, args.tensorboard)
    print(f"checkpoint={checkpoint}")


if __name__ == "__main__":
    main()
