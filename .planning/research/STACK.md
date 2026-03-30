# Technology Stack

**Project:** Causal Structure Recovery Benchmark
**Researched:** 2026-03-30

## Recommended Stack

### Core Framework

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| Python | 3.11 | Runtime | Widest compatibility across causal-learn, PyTorch, scikit-learn. 3.12+ has edge-case issues with some scientific packages. 3.10 lacks newer typing features. | HIGH |
| PyTorch | 2.11.0 | Tensor ops, GPU compute, CLIP backbone | Current stable (Mar 23, 2026). Required by both open_clip and PCBM. Handles 250k image batch processing on local GPU. | HIGH |
| torchvision | 0.22.0 | Image transforms, dataset utilities | Paired with PyTorch 2.11. Provides standard image preprocessing transforms needed for CLIP input normalization. | HIGH |

### Embedding Extraction

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| open_clip_torch | 3.3.0 | CLIP RN50 embedding extraction | Actively maintained (Feb 2026), supports all OpenAI CLIP architectures including RN50 specified in the project. Prefer over `openai/CLIP` repo which is unmaintained (last commit 2022). open_clip provides a clean `create_model_and_transforms` API and pre-trained weight management. | HIGH |

### Concept Bottleneck Models

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| mertyg/post-hoc-cbm (vendored) | HEAD from GitHub | PCBM concept bank construction and projection | The canonical implementation from the ICLR 2023 paper. No PyPI package exists; vendor the relevant modules (`train_pcbm.py`, concept bank code) directly into the project. The core logic is straightforward: train linear SVMs per concept to get CAVs, then project embeddings onto the concept subspace. | MEDIUM |

### Causal Discovery

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| causal-learn | 0.1.4.5 | PC, GES, NOTEARS algorithms | Current stable (Mar 27, 2026). Single library covering all three discovery algorithms required by the project. Part of the PyWhy ecosystem, which is the standard for causal discovery in Python. Implements PC with Fisher-z conditional independence test, GES with BIC scoring, and NOTEARS continuous optimization. | HIGH |

### Statistical Decomposition

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| scikit-learn | 1.8.0 | PCA, FastICA | Current stable (Dec 2025). PCA and FastICA implementations are mature, well-tested, and handle the dimensionality reduction from CLIP embedding space (1024-dim for RN50) to target latent dimensions. No reason to use any other library for these standard decompositions. | HIGH |

### Evaluation and Statistics

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| scipy | >=1.14.0 | Bootstrap resampling, statistical tests | `scipy.stats.bootstrap` provides BCa confidence intervals out of the box. Use this for the 500-resample bootstrap protocol rather than hand-rolling resampling loops. | HIGH |
| numpy | >=1.26.0 | Array operations, SHD computation | Foundation for all numerical work. Pin to >=1.26 for NumPy 2.x compatibility with PyTorch 2.11. | HIGH |

### Graph Utilities

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| networkx | >=3.2 | DAG representation, SHD computation, graph comparison | causal-learn outputs CausalGraph objects backed by networkx. Use networkx directly for ground-truth DAG construction, adjacency matrix comparison, and SHD calculation. | HIGH |
| graphviz | >=0.20 | Publication-quality DAG rendering | Produces cleaner DAG layouts than matplotlib-based networkx drawing. Use for final paper figures. Requires system-level graphviz installation. | MEDIUM |

### Visualization

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| matplotlib | >=3.9.0 | Base plotting, heatmaps, bar charts | Standard for scientific Python. Required by seaborn. Use directly for adjacency matrix heatmaps and custom graph layouts. | HIGH |
| seaborn | >=0.13.2 | Statistical plots, styled heatmaps | Cleaner defaults than raw matplotlib for comparison tables and bootstrap distribution plots. Use `heatmap()` for SHD comparison matrices across representation-algorithm pairs. | HIGH |
| pandas | >=2.2.0 | Tabular results, experiment tracking | Organize benchmark results as DataFrames for easy pivoting, aggregation, and export to LaTeX tables. | HIGH |

### Data Handling

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| h5py | >=3.10.0 | Embedding cache storage | 250k CLIP embeddings (1024-dim float32) = ~1GB. Store pre-computed embeddings in HDF5 for fast reloading across experiments. Faster random access than .npy files for large arrays. | MEDIUM |
| tqdm | >=4.66.0 | Progress bars | Batch extraction over 250k images needs progress indication. Minimal dependency, large quality-of-life gain. | HIGH |

### Project Structure

| Technology | Version | Purpose | Why | Confidence |
|------------|---------|---------|-----|------------|
| pyyaml | >=6.0 | Experiment configuration | YAML configs for hyperparameters (alpha thresholds for PC, lambda for NOTEARS, number of components for PCA/ICA). Keeps experiments reproducible without code changes. | HIGH |

## Alternatives Considered

| Category | Recommended | Alternative | Why Not |
|----------|-------------|-------------|---------|
| CLIP extraction | open_clip_torch | openai/CLIP (GitHub) | Unmaintained since 2022. No PyPI package. open_clip is a strict superset with identical model weights available. |
| CLIP extraction | open_clip_torch | transformers (HuggingFace) | Adds a 500MB+ dependency for a task that open_clip handles in one function call. Overkill when you only need frozen feature extraction. |
| Causal discovery | causal-learn | gCastle (Huawei) | Smaller community, fewer algorithms, less documentation. causal-learn is the community standard via PyWhy. |
| Causal discovery | causal-learn | CausalNex (QuantumBlack) | Focused on Bayesian networks, does not implement PC or NOTEARS. Different scope. |
| ICA | scikit-learn FastICA | mne.preprocessing.ICA | MNE is a neuroscience package; pulling it in for ICA alone adds massive unnecessary dependencies. |
| Bootstrap | scipy.stats.bootstrap | arch (Kevin Sheppard) | arch is designed for financial time series bootstraps. scipy covers our use case (statistic on resampled data) without extra dependencies. |
| Embedding storage | h5py (HDF5) | .npy / .npz files | HDF5 allows named datasets (one file for both embeddings and metadata), partial loading, and compression. Worth the small extra dependency for a project managing multiple embedding types across two datasets. |
| Config | pyyaml | hydra-core | Hydra is excellent for large experiment sweeps but adds complexity (config groups, overrides, multirun) that a two-person course project does not need. Plain YAML + argparse is sufficient. |
| Visualization | graphviz | pygraphviz | pygraphviz requires C compilation and is notoriously difficult to install on Windows. graphviz Python package wraps the CLI tool cleanly. |

## What NOT to Use

| Library | Why Not |
|---------|---------|
| **Jupyter notebooks as primary code** | The project decision (PROJECT.md) is a Python package. Use notebooks only for exploration and figure generation, not as the pipeline. |
| **wandb / mlflow** | Experiment tracking overkill for a course project with a fixed set of ~12 experiment configurations (4 representations x 3 algorithms). A results CSV + pandas is sufficient. |
| **docker** | Local GPU compute, two-person team, one-month timeline. Containerization adds setup overhead without proportional benefit. |
| **dvc** | Data version control is valuable for long-running projects. Here, the datasets are fixed (Causal3DIdent, CUB-200) and the embeddings are deterministic given the frozen CLIP backbone. A `.gitignore` for data directories is enough. |
| **causalnex** | Does not implement the algorithms specified in the project (PC, GES, NOTEARS). |
| **pgmpy** | Overlaps with causal-learn but has weaker NOTEARS support and a less active maintainer community for causal discovery specifically. |

## Installation

```bash
# Create environment
conda create -n causal-bench python=3.11 -y
conda activate causal-bench

# Core ML
pip install torch==2.11.0 torchvision==0.22.0

# CLIP extraction
pip install open-clip-torch==3.3.0

# Causal discovery
pip install causal-learn==0.1.4.5

# Scientific Python
pip install scikit-learn==1.8.0 scipy numpy pandas

# Visualization
pip install matplotlib seaborn graphviz

# Utilities
pip install h5py tqdm pyyaml

# PCBM (vendor from source)
# Clone mertyg/post-hoc-cbm and copy relevant modules into src/
# Key files: concepts.py (concept bank), train_pcbm.py (projection logic)
```

**Note on PyTorch installation:** The command above installs CPU PyTorch. For local GPU compute, follow the PyTorch install selector at pytorch.org to get the correct CUDA-enabled wheel for your GPU driver version. Typically:

```bash
pip install torch==2.11.0 torchvision==0.22.0 --index-url https://download.pytorch.org/whl/cu124
```

## Version Pinning Strategy

Pin major.minor for reproducibility. The `requirements.txt` should use `==` for core dependencies (torch, causal-learn, open-clip-torch, scikit-learn) and `>=` for utilities (tqdm, pyyaml, h5py) where exact version matters less.

```
# requirements.txt
torch==2.11.0
torchvision==0.22.0
open-clip-torch==3.3.0
causal-learn==0.1.4.5
scikit-learn==1.8.0
scipy>=1.14.0
numpy>=1.26.0
pandas>=2.2.0
networkx>=3.2
matplotlib>=3.9.0
seaborn>=0.13.2
h5py>=3.10.0
tqdm>=4.66.0
pyyaml>=6.0
graphviz>=0.20
```

## Dataset Acquisition

### Causal3DIdent
Originally introduced by von Kugelgen et al. for causal disentanglement research. Contains ~250k rendered images of 7 object classes with 10 ground-truth causal latent variables. The ground-truth DAG over these 10 variables is the primary evaluation target.

**Download:** Available via the original paper's repository. No PyPI package; download the image archive and ground-truth factor CSV directly.

### CUB-200-2011
Caltech-UCSD Birds dataset with 11,788 images across 200 species, annotated with 312 binary attributes. Not in torchvision's standard datasets; use a community PyTorch Dataset wrapper or manual download.

**Download options:**
- Original: `http://www.vision.caltech.edu/visipedia-data/CUB-200-2011/CUB_200_2011.tgz`
- Mirror: `https://zenodo.org/record/8000562/files/CUB_200_2011.tgz`
- HuggingFace: `student/CUB_birds_200_2011`

The 10-attribute expert subgraph for qualitative analysis must be defined manually based on domain knowledge (the project specifies this as a requirement).

## Sources

- [causal-learn PyPI](https://pypi.org/project/causal-learn/) - version 0.1.4.5, verified Mar 30, 2026
- [causal-learn GitHub](https://github.com/py-why/causal-learn) - PyWhy ecosystem
- [open-clip-torch PyPI](https://pypi.org/project/open-clip-torch/) - version 3.3.0, verified Mar 30, 2026
- [PyTorch PyPI](https://pypi.org/project/torch/) - version 2.11.0, verified Mar 30, 2026
- [scikit-learn PyPI](https://pypi.org/project/scikit-learn/) - version 1.8.0, verified Mar 30, 2026
- [scipy.stats.bootstrap docs](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.bootstrap.html)
- [Post-hoc CBM GitHub](https://github.com/mertyg/post-hoc-cbm) - ICLR 2023 implementation
- [Causal3DIdent on Papers With Code](https://paperswithcode.com/dataset/causal3dident)
- [CUB-200-2011 community PyTorch wrapper](https://github.com/TDeVries/cub2011_dataset)
- [NetworkX DAG layout docs](https://networkx.org/documentation/stable/auto_examples/graph/plot_dag_layout.html)
