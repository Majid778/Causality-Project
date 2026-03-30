# Causal Structure Recovery Benchmark

A benchmarking study comparing semantic representations (CLIP-derived concept scores via PCBM) against statistical representations (PCA, ICA) and a supervised upper bound for causal structure recovery. The study runs three discovery algorithms (PC, GES, NOTEARS) on four representation modalities across Causal3DIdent and CUB-200-2011.

## Setup

```bash
pip install -r requirements.txt
```

For GPU support with PyTorch:

```bash
pip install torch==2.11.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu124
pip install open-clip-torch==3.3.0 numpy pyyaml tqdm networkx pytest pytest-timeout
```

## Directory Structure

```
Project/
├── src/
│   ├── data/               # Dataset loaders and ground-truth DAGs
│   ├── representations/    # PCBM, PCA, ICA, supervised pipelines
│   ├── discovery/          # PC, GES, NOTEARS wrappers
│   ├── evaluation/         # SHD, ICC, bootstrap metrics
│   └── experiments/        # Experiment grid runner
├── scripts/                # CLI scripts (download, extract, run)
├── configs/                # YAML experiment configurations
│   ├── default.yaml        # Default parameters
│   └── paths.yaml          # Data path configuration
├── data/
│   ├── raw/                # Downloaded datasets (gitignored)
│   ├── embeddings/         # Cached .npy embeddings (gitignored)
│   └── results/            # Experiment outputs (gitignored)
├── tests/                  # Unit and integration tests
├── requirements.txt
└── pyproject.toml
```

## Running Tests

```bash
python -m pytest tests/ -v
```

## Downloading Datasets

```bash
python scripts/download_datasets.py --dataset all
```
