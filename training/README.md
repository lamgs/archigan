# ArchiGAN training

ArchiGAN evaluates and adapts models for architectural design from text and
3D reconstruction from images and drawings. Sift consumes compatible outputs
through a documented boundary. Start with the [editable benchmark](editable/README.md)
and the [research sequence](../docs/IMPLEMENTATION_PLAN.md#research-in-parallel).
The voxel trainer below is the historical baseline.

This directory restores a supported, real training path for the repository's
original voxel DCGAN. It is deliberately separate from the Sift web runtime:
training needs Python and PyTorch, while Sift remains a local-first Next.js app.

This is training from scratch, not post-training an unrelated open-weight model.
The architecture is compatible in spirit with the historical code under
`legacy/`, but checkpoints are intentionally self-describing and use the modern
implementation here.

## Install

Use a Python 3.10+ virtual environment. Install the PyTorch build appropriate
for your CUDA/ROCm/Apple platform, then install this package:

```bash
cd training
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[logging,dev]"
```

For NVIDIA training, verify `python -c "import torch; print(torch.cuda.is_available())"`
before starting a long run.

## Prove the pipeline works

This tiny run uses deterministic synthetic building primitives. It tests the
model, optimizer, checkpoint, and sample paths; it does not produce a useful
model.

```bash
archigan-train \
  --synthetic-samples 8 \
  --epochs 1 \
  --batch-size 2 \
  --latent-dim 32 \
  --base-channels 8 \
  --checkpoint-every 1 \
  --output runs/smoke
```

## Train on your data

Point `--data` at a directory tree containing `.npy`, `.npz`, or `.mat` voxel
grids. Arrays must be 32×32×32, or the historical 30×30×30 format (which is
zero-padded). NPZ files should use `voxels`; MAT files should use `instance` or
`voxels`. Values are thresholded at 0.5. Only use data whose license permits
training and redistribution of any resulting weights.

```bash
archigan-train \
  --data /path/to/open-voxel-dataset \
  --epochs 200 \
  --batch-size 16 \
  --device cuda \
  --tensorboard \
  --output runs/buildings-v1
```

Resume without changing the model dimensions:

```bash
archigan-train \
  --data /path/to/open-voxel-dataset \
  --epochs 300 \
  --device cuda \
  --resume runs/buildings-v1/checkpoints/latest.pt \
  --output runs/buildings-v1
```

Generate portable voxel samples from a checkpoint:

```bash
archigan-sample runs/buildings-v1/checkpoints/latest.pt \
  --output runs/buildings-v1/generated.npz \
  --count 32
```

TensorBoard logs live under `<output>/tensorboard`; checkpoints and fixed-latent
samples live under `<output>/checkpoints` and `<output>/samples`.

## What this does not yet do

- condition generation on text, drawings, or building parameters;
- import generated voxels into Sift as editable parametric geometry;
- fine-tune an external open-weight 3D model;
- provide a curated training dataset or confer rights to any dataset.

The next useful modeling step is conditional training: pair each voxel with a
small validated architectural parameter vector first, then consider text
conditioning. For an external open-weight model, create a separate adapter whose
training recipe and checkpoint license match that model instead of trying to
load its weights into this DCGAN.
