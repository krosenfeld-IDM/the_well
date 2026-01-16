# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

The Well is a large-scale collection (15TB) of machine learning datasets containing numerical simulations of spatiotemporal physical systems. It provides benchmarking infrastructure for PDE surrogate models across 16 datasets spanning fluid dynamics, acoustic scattering, magnetohydrodynamics, and astrophysics.

## Common Commands

### Installation
```bash
pip install .                    # Core package
pip install .[benchmark]         # With benchmark dependencies (models, training)
pip install .[dev]               # With dev tools (pytest, ruff, pre-commit)
uv sync --all-extras --dev       # Using uv package manager
```

### Testing
```bash
pytest tests/                    # Run all tests
pytest tests/test_miniwell.py    # Run single test file
pytest tests/ -k "test_name"     # Run specific test
```

### Linting
```bash
ruff check .                     # Lint
ruff check . --fix               # Lint with auto-fix
ruff format .                    # Format
pre-commit run --all-files       # Run all pre-commit hooks
```

### Training Models
```bash
cd the_well/benchmark
python train.py experiment=fno server=local data=active_matter
```
Training uses Hydra for configuration. Override configs with `key=value` syntax.

### Downloading Data
```bash
the-well-download --base-path path/to/base --dataset active_matter --split train
```

## Architecture

### Package Structure
```
the_well/
├── data/           # Dataset loading and processing
├── benchmark/      # Training infrastructure
│   ├── models/     # Neural operator architectures
│   ├── trainer/    # Training loop
│   ├── metrics/    # Evaluation
│   └── configs/    # Hydra YAML configs
└── utils/          # Download utilities, registry
```

### Key Components

**Data Layer (`the_well.data`):**
- `WellDataset` - Main PyTorch Dataset class for loading simulation data
- `DeltaWellDataset` - Variant for delta/differential predictions
- `WellDataModule` - Manages train/val/test DataLoaders
- `ZScoreNormalization` - Standard normalization strategy
- `Augmentation` - Data augmentation (rotations, flips)

**Models (`the_well.benchmark.models`):**
All models inherit from `BaseModel(nn.Module, PyTorchModelHubMixin)`:
- FNO, TFNO, ReFNO, AFNO - Fourier Neural Operator variants
- UNetClassic, UNetConvNext - U-Net architectures
- DilatedResNet, AViT - ResNet and Vision Transformer variants

**Training (`the_well.benchmark.trainer`):**
- `Trainer` class handles distributed training, metrics, checkpointing, W&B logging

### Configuration System
Training configs live in `the_well/benchmark/configs/`:
- `experiment/` - Model experiment configs (fno.yaml, tfno.yaml, etc.)
- `data/` - Dataset-specific configs
- `server/` - Environment configs (local.yaml, cluster configs)
- `optimizer/`, `lr_scheduler/`, `trainer/` - Training hyperparameters

### Data Format
- HDF5 files with trajectory data and metadata
- Streaming supported from Hugging Face: `well_base_path="hf://datasets/polymathic-ai/"`
- Registry of dataset URLs in `the_well/utils/registry.yaml`

## Testing Notes
- Tests download sample data on first run (session-scoped fixtures)
- Test datasets: `active_matter`, `turbulent_radiative_layer_2D`
- CI runs on Python 3.10 and 3.13
