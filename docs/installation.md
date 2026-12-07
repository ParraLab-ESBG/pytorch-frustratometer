# Installation

```bash
pip install pytorch-frustratometer
```

Plotting tools (matplotlib, seaborn, joblib, biotite) are included in the standard install.

## From source with uv (recommended)

[uv](https://docs.astral.sh/uv/) will install PyTorch with CUDA 12.8 support and resolve `torch-cluster` automatically:

```bash
git clone https://github.com/ParraLab-ESBG/pytorch-frustratometer.git
cd pytorch-frustratometer
uv sync
```

> **CPU-only / different CUDA version**: remove or edit the `[tool.uv.sources]` and `[[tool.uv.index]]` blocks in `pyproject.toml` and install PyTorch manually following [pytorch.org/get-started](https://pytorch.org/get-started/locally/) before running `uv sync`.

Activate the environment and run:

```bash
source .venv/bin/activate
pytorch_frustratometer --help
```

Or run without activating:

```bash
uv run pytorch_frustratometer --structure my_protein.pdb
```

## From source with pip

Activate your Python 3.12 environment, then clone the repository:

```bash
git clone https://github.com/ParraLab-ESBG/pytorch-frustratometer.git
cd pytorch-frustratometer
```

For Linux with an NVIDIA GPU and a driver supporting CUDA 12.8:

```bash
python -m pip install -r requirements-cu128.txt
```

For CPU-only installation on Linux or Windows:

```bash
python -m pip install -r requirements-cpu.txt
```

Run these commands from the repository root. Both profiles install the project
in editable mode with matching PyTorch and prebuilt `torch-cluster` wheels.

[Back to the README](../README.md)
