# Architecture Research

**Domain:** Causal discovery benchmarking (representation comparison for causal structure recovery)
**Researched:** 2026-03-30
**Confidence:** HIGH

## Standard Architecture

### System Overview

Causal discovery benchmarking systems follow a five-stage pipeline architecture. Each stage transforms data into a progressively more structured form, from raw observations to quantitative evaluation scores. The architecture below reflects patterns observed in OCDB, CausalBench, Salesforce CausalAI, and the PCBM reference implementation, adapted to this project's specific concern: comparing representation modalities for causal structure recovery.

```
┌─────────────────────────────────────────────────────────────────┐
│                     Stage 1: Data Ingestion                     │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────────┐  │
│  │ Causal3DIdent│  │  CUB-200     │  │  Ground-Truth DAGs   │  │
│  │  (images)    │  │  (images)    │  │  (adjacency matrices)│  │
│  └──────┬───────┘  └──────┬───────┘  └──────────┬───────────┘  │
│         │                 │                      │              │
├─────────┴─────────────────┴──────────────────────┴──────────────┤
│                   Stage 2: Feature Extraction                   │
│  ┌──────────────────────────────────────────────────────────┐   │
│  │              CLIP RN50 Backbone (frozen)                  │   │
│  │         images --> 1024-dim embedding vectors             │   │
│  └──────────────────────┬───────────────────────────────────┘   │
│                         │                                       │
├─────────────────────────┴───────────────────────────────────────┤
│                Stage 3: Representation Pipelines                │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │  PCBM    │  │   ICA    │  │   PCA    │  │  Supervised  │   │
│  │(semantic)│  │(stat ind)│  │(compress)│  │(upper bound) │   │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘  └──────┬───────┘   │
│       │              │             │               │            │
├───────┴──────────────┴─────────────┴───────────────┴────────────┤
│                 Stage 4: Causal Discovery                       │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐                      │
│  │    PC    │  │   GES    │  │ NOTEARS  │                      │
│  │(constrt) │  │ (score)  │  │(gradient)│                      │
│  └────┬─────┘  └────┬─────┘  └────┬─────┘                      │
│       │              │             │                             │
├───────┴──────────────┴─────────────┴────────────────────────────┤
│                   Stage 5: Evaluation                           │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────────┐   │
│  │   SHD    │  │   ICC    │  │Bootstrap │  │ Visualization│   │
│  │ scoring  │  │  metric  │  │(500 runs)│  │  (tables/fig)│   │
│  └──────────┘  └──────────┘  └──────────┘  └──────────────┘   │
└─────────────────────────────────────────────────────────────────┘
```

### Component Responsibilities

| Component | Responsibility | Typical Implementation |
|-----------|----------------|------------------------|
| Data Ingestion | Download, validate, and store raw datasets; load and parse ground-truth DAGs as adjacency matrices | Dataset-specific loaders returning numpy arrays; cached to disk after first download |
| Feature Extraction | Convert raw images to dense embedding vectors using a frozen backbone | Single-pass batch inference through CLIP RN50; save embeddings as `.npy` or `.pt` files |
| Representation Pipelines | Transform embeddings into representation matrices aligned with causal variables | Each pipeline is a function: `embeddings (N x 1024) --> representations (N x K)` where K = number of causal variables |
| Causal Discovery | Recover a graph (adjacency matrix) from representation data | causal-learn API: each algorithm takes a numpy array `(N x K)` and returns a graph object |
| Evaluation | Compare recovered graphs against ground truth; compute statistics | SHD as count of edge edits; ICC as custom metric; bootstrap by resampling rows of representation matrix |
| Visualization | Produce publication-ready tables and figures | matplotlib/seaborn for plots; pandas for LaTeX table generation |

## Recommended Project Structure

```
src/
├── data/                   # Stage 1: Data ingestion
│   ├── causal3dident.py    # Download, preprocess, load Causal3DIdent
│   ├── cub200.py           # Download, preprocess, load CUB-200-2011
│   └── ground_truth.py     # Ground-truth DAG definitions (adjacency matrices)
├── features/               # Stage 2: Feature extraction
│   └── clip_extractor.py   # Batch CLIP RN50 embedding extraction and caching
├── representations/        # Stage 3: Representation pipelines
│   ├── pcbm.py             # PCBM concept bank + projection
│   ├── ica.py              # FastICA wrapper
│   ├── pca.py              # PCA wrapper
│   └── supervised.py       # Linear probe (supervised upper bound)
├── discovery/              # Stage 4: Causal discovery
│   ├── runner.py           # Unified interface: run any algorithm on any representation
│   ├── pc_wrapper.py       # PC algorithm via causal-learn
│   ├── ges_wrapper.py      # GES via causal-learn
│   └── notears_wrapper.py  # NOTEARS via causal-learn
├── evaluation/             # Stage 5: Evaluation
│   ├── shd.py              # Structural Hamming Distance computation
│   ├── icc.py              # Irrelevant Concept Contribution metric
│   ├── bootstrap.py        # Bootstrap resampling engine (500 runs)
│   └── visualization.py    # Tables, heatmaps, graph plots
├── config.py               # Centralized configuration (paths, hyperparameters)
└── run_benchmark.py        # Orchestration script: run full pipeline end-to-end
scripts/
├── extract_embeddings.py   # CLI: extract and cache CLIP embeddings
├── run_discovery.py        # CLI: run discovery experiments
└── generate_tables.py      # CLI: produce final result tables
cache/                      # Cached embeddings and intermediate results
results/                    # Output directory for graphs, tables, metrics
```

### Structure Rationale

- **src/data/:** Isolated because dataset handling is messy (downloads, format conversions, missing files) and should not leak into analytical code. Each dataset gets its own module because Causal3DIdent and CUB-200 have fundamentally different structures and ground truths.
- **src/features/:** Separated from representations because embedding extraction is expensive (GPU, hours of compute) and must be cached independently. The cache boundary sits here: everything downstream reads from saved embeddings, never from raw images.
- **src/representations/:** Four parallel modules with a shared interface. Each takes embeddings in and produces an `(N x K)` matrix out. This uniformity is what makes the benchmark comparison valid; all four pipelines feed identical-shaped data to discovery algorithms.
- **src/discovery/:** Thin wrappers around causal-learn. The `runner.py` module provides a single function that accepts a representation matrix and algorithm name, returning an adjacency matrix. This keeps the combinatorial experiment logic (4 representations x 3 algorithms x 2 datasets) clean.
- **src/evaluation/:** Metrics and visualization are co-located because they share the same inputs (predicted graph, true graph) and are always run together.
- **scripts/:** Separate from `src/` because these are entry points, not importable modules. A team member can run `extract_embeddings.py` independently and hand off cached results.

## Architectural Patterns

### Pattern 1: Cache-at-Boundaries

**What:** Persist intermediate results at each stage boundary as serialized files (`.npy`, `.pkl`, `.json`). Each stage reads from cache if available, computes only if missing.
**When to use:** Always, in this project. CLIP extraction over 250k images takes hours. Bootstrap over 500 resamples takes significant time. Neither should re-run unnecessarily.
**Trade-offs:** Disk space for speed. Requires cache invalidation discipline (delete cache when upstream changes). For a research benchmark with a fixed pipeline, the trade-off is overwhelmingly positive.

**Example:**
```python
import numpy as np
from pathlib import Path

CACHE_DIR = Path("cache")

def get_embeddings(dataset_name: str, images, model) -> np.ndarray:
    cache_path = CACHE_DIR / f"{dataset_name}_clip_rn50.npy"
    if cache_path.exists():
        return np.load(cache_path)
    embeddings = extract_clip_embeddings(images, model)
    np.save(cache_path, embeddings)
    return embeddings
```

### Pattern 2: Uniform Representation Interface

**What:** Every representation pipeline exposes the same signature: `transform(embeddings: np.ndarray, n_components: int) -> np.ndarray`. The output is always `(N, K)` where K matches the number of ground-truth causal variables.
**When to use:** For any benchmark comparing multiple methods on the same downstream task. The uniform interface is what makes the 4x3x2 experiment grid tractable.
**Trade-offs:** Forces each pipeline to conform to a shared contract, which may feel constraining for PCBM (whose concept bank construction is more complex). The constraint is worth it because it eliminates shape-mismatch bugs in the discovery stage.

**Example:**
```python
from abc import ABC, abstractmethod
import numpy as np

class RepresentationPipeline(ABC):
    @abstractmethod
    def fit(self, embeddings: np.ndarray, **kwargs) -> "RepresentationPipeline":
        """Learn the transformation from embeddings."""
        ...

    @abstractmethod
    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Return (N, K) representation matrix."""
        ...
```

### Pattern 3: Experiment Grid Runner

**What:** A single orchestration function that iterates over all combinations of (dataset, representation, algorithm) and collects results into a structured table. This is the combinatorial core of the benchmark.
**When to use:** When the experimental design is a full factorial grid. This project has 2 datasets x 4 representations x 3 algorithms = 24 cells minimum, multiplied by 500 bootstrap runs for significance.
**Trade-offs:** Simple and exhaustive, but slow without parallelism. For this project's deadline pressure, simplicity wins over clever parallelism; run overnight if needed.

**Example:**
```python
import itertools

DATASETS = ["causal3dident", "cub200"]
REPRESENTATIONS = ["pcbm", "ica", "pca", "supervised"]
ALGORITHMS = ["pc", "ges", "notears"]

def run_benchmark():
    results = []
    for dataset, rep, algo in itertools.product(DATASETS, REPRESENTATIONS, ALGORITHMS):
        embeddings = load_cached_embeddings(dataset)
        rep_matrix = get_representation(rep, embeddings)
        predicted_graph = run_discovery(algo, rep_matrix)
        true_graph = load_ground_truth(dataset)
        shd = compute_shd(predicted_graph, true_graph)
        results.append({"dataset": dataset, "representation": rep,
                        "algorithm": algo, "shd": shd})
    return pd.DataFrame(results)
```

## Data Flow

### Primary Data Flow: Raw Images to SHD Scores

```
Raw Images (Causal3DIdent: 250k, CUB-200: 11k)
    │
    ▼  [GPU batch inference, ~hours]
CLIP RN50 Embeddings (N x 1024 float32)
    │
    ▼  [saved to cache/*.npy, ~1GB for Causal3DIdent]
    │
    ├──▶ PCBM: concept bank (CLIP text encoder) + projection ──▶ (N x K)
    ├──▶ ICA: FastICA fit_transform ──▶ (N x K)
    ├──▶ PCA: PCA fit_transform ──▶ (N x K)
    └──▶ Supervised: linear probe trained on ground-truth labels ──▶ (N x K)
         │
         ▼  [each is a numpy array, shape (N, K)]
    Representation Matrix
         │
         ├──▶ PC (causal-learn): pc(data) ──▶ CausalGraph.G.graph
         ├──▶ GES (causal-learn): ges(data) ──▶ CausalGraph.G.graph
         └──▶ NOTEARS (causal-learn): notears(data) ──▶ adjacency matrix
              │
              ▼  [convert to binary adjacency matrix (K x K)]
         Predicted DAG
              │
              ├──▶ SHD(predicted, ground_truth) ──▶ integer score
              ├──▶ ICC(predicted, concept_weights) ──▶ float score
              └──▶ Bootstrap(data, algorithm, 500) ──▶ confidence intervals
                   │
                   ▼
              Results Table (24 cells + CIs)
                   │
                   ▼
              Figures, LaTeX Tables, Report
```

### Key Data Flows

1. **Embedding extraction (bottleneck).** Raw images pass through frozen CLIP RN50 in batches (128-256 images). Output embeddings are saved as numpy arrays. This is the most expensive single step; Causal3DIdent at 250k images requires roughly 1-2 hours on a single GPU. The cache boundary here is non-negotiable: everything downstream reads from `.npy` files, never from images.

2. **Representation transform (cheap, fast, repeated).** Each of the four pipelines reads cached embeddings and produces an `(N, K)` matrix. PCA and ICA are seconds. PCBM requires building a concept bank first (CLIP text encoder pass over concept descriptions, then projection), which takes minutes. Supervised requires training a linear probe with ground-truth labels, also minutes. These are cheap enough to rerun during hyperparameter tuning.

3. **Discovery (moderate cost, repeated in bootstrap).** Each causal-learn algorithm takes the `(N, K)` representation matrix. PC and GES run in seconds for K=10 variables. NOTEARS solves a continuous optimization problem and may take longer. During bootstrap, each algorithm runs 500 times on resampled data; at seconds per run, this is hours total across the full grid.

4. **Evaluation (trivial cost).** SHD counts edge insertions, deletions, and reversals between predicted and true adjacency matrices. ICC computes concept contribution scores. Both are O(K^2) operations. The bootstrap aggregation (mean, CI computation) is similarly cheap.

### Graph Representation Convention

causal-learn returns graphs in a specific encoding that must be handled consistently:

| `graph[i,j]` | `graph[j,i]` | Meaning |
|---------------|---------------|---------|
| -1 | 1 | i --> j |
| 1 | -1 | j --> i |
| -1 | -1 | i --- j (undirected) |
| 1 | 1 | i <-> j (bidirected) |
| 0 | 0 | no edge |

For SHD computation, this encoding must be converted to a binary adjacency matrix. PC and GES return CPDAGs (with possible undirected edges); NOTEARS returns a weighted adjacency matrix that must be thresholded. Establishing a single `graph_to_adjacency(graph, threshold=0.3)` utility is important, because inconsistent conversion will silently corrupt SHD scores.

## Scaling Considerations

This is a research benchmark, not a production system. Scaling concerns are about compute time within the Apr 30 deadline, not user load.

| Concern | Current Scale | If It Breaks |
|---------|---------------|--------------|
| Embedding extraction (250k images) | 1-2 hrs on one GPU | Batch in chunks of 10k; cache partial results |
| Bootstrap (500 x 24 cells) | ~hours | Parallelize across cells with multiprocessing; each cell is independent |
| Memory (250k x 1024 float32) | ~1 GB | Fits in RAM comfortably; no special handling needed |
| NOTEARS convergence | Seconds to minutes per run | Set max_iter and timeout; use W_threshold to control sparsity |

### Scaling Priorities

1. **First bottleneck: CLIP extraction.** The 250k-image Causal3DIdent dataset is the long pole. Extract once, cache aggressively, never re-extract. If the GPU runs out of memory during batch inference, reduce batch size; the total time increases linearly but does not explode.
2. **Second bottleneck: Bootstrap resampling.** 500 resamples across 24 experiment cells means 12,000 discovery runs. PC and GES are fast (sub-second for 10 variables), but NOTEARS is slower. Consider running NOTEARS bootstrap with fewer resamples (200) if time is tight, or parallelizing with `multiprocessing.Pool`.

## Anti-Patterns

### Anti-Pattern 1: Recomputing Embeddings Per Experiment

**What people do:** Call CLIP inference inside the experiment loop, re-extracting embeddings for every (representation, algorithm) combination.
**Why it's wrong:** Turns a 1-hour one-time cost into a multi-day nightmare. The embeddings are identical across all representation pipelines; the backbone is frozen.
**Do this instead:** Extract once, save to disk, load from cache in all downstream stages.

### Anti-Pattern 2: Mixing Graph Encodings

**What people do:** Pass causal-learn's `CausalGraph.G.graph` matrix directly to SHD computation without converting to a standard binary adjacency matrix. Or threshold NOTEARS output inconsistently across experiments.
**Why it's wrong:** causal-learn uses a signed encoding ({-1, 0, 1}) that is not a standard adjacency matrix. PC/GES return CPDAGs with undirected edges. NOTEARS returns continuous weights. Comparing these without normalization produces meaningless SHD scores.
**Do this instead:** Write a single `normalize_graph()` function that all discovery wrappers call before returning. Output should always be a binary `(K, K)` numpy array where `A[i,j] = 1` means `i --> j`.

### Anti-Pattern 3: Hardcoding the Experiment Grid

**What people do:** Write separate scripts for each (dataset, representation, algorithm) combination, duplicating logic across 24 files.
**Why it's wrong:** With two team members and a tight deadline, duplicated scripts guarantee inconsistency. One person changes the SHD function; the other's scripts use the old version.
**Do this instead:** Single experiment runner with configuration-driven grid. One source of truth for each component.

### Anti-Pattern 4: Notebook-Only Development

**What people do:** Implement the entire pipeline in Jupyter notebooks, one per team member.
**Why it's wrong:** Notebooks cannot be imported, tested, or shared as modules. When Majid implements PCBM in a notebook and Hamdan needs to run discovery on it, they end up copying code. Merge conflicts in `.ipynb` files are unresolvable.
**Do this instead:** Python package with importable modules. Use notebooks only for exploratory analysis and final visualization, importing from the shared `src/` package.

## Integration Points

### External Libraries

| Library | Integration Pattern | Notes |
|---------|---------------------|-------|
| causal-learn (py-why) | Import `pc`, `ges` from search methods; NOTEARS from `causallearn.search.ScoreBased` | Returns `CausalGraph` objects; extract `.G.graph` for adjacency matrix. Pin version to avoid API changes. |
| OpenAI CLIP | `clip.load("RN50")` for backbone; `clip.tokenize()` for PCBM concept bank | Frozen inference only. Use `torch.no_grad()` context. Model loads ~350MB to GPU. |
| scikit-learn | `FastICA`, `PCA` from `sklearn.decomposition`; `LinearSVC` for supervised probe | Standard fit/transform API. Set `random_state` for reproducibility. |
| PyTorch | CLIP backbone runs on PyTorch; use for GPU batch inference | Only needed in Stage 2 (extraction). Everything downstream is numpy/sklearn. |

### Internal Boundaries

| Boundary | Communication | Notes |
|----------|---------------|-------|
| Data --> Features | File paths (images on disk) | Features module reads images in batches; data module provides paths and metadata |
| Features --> Representations | Cached numpy arrays on disk | The cache boundary. Representations never import from features; they load `.npy` files. |
| Representations --> Discovery | In-memory numpy arrays `(N, K)` | Passed as function arguments. No file I/O needed here; the data is small (N x 10). |
| Discovery --> Evaluation | Binary adjacency matrices `(K, K)` | Normalized before handoff. Evaluation functions take `(predicted, ground_truth)` pairs. |
| Evaluation --> Visualization | Pandas DataFrames | Results aggregated into a DataFrame with columns: dataset, representation, algorithm, shd, ci_low, ci_high |

## Build Order (Dependencies Between Components)

The pipeline has strict sequential dependencies, which determines what can be built when.

| Order | Component | Depends On | Can Be Parallelized With |
|-------|-----------|------------|--------------------------|
| 1 | Data ingestion (both datasets) | Nothing | Ground-truth DAG definitions |
| 1 | Ground-truth DAGs | Nothing | Data ingestion |
| 2 | CLIP embedding extraction | Data ingestion | Nothing (GPU-bound) |
| 3a | PCA pipeline | Cached embeddings | ICA pipeline |
| 3b | ICA pipeline | Cached embeddings | PCA pipeline |
| 3c | PCBM pipeline | Cached embeddings + concept bank | Supervised pipeline |
| 3d | Supervised pipeline | Cached embeddings + ground-truth labels | PCBM pipeline |
| 4 | Discovery wrappers (PC, GES, NOTEARS) | Any one representation pipeline | Each other |
| 5 | SHD evaluation | Discovery wrappers + ground-truth DAGs | ICC, bootstrap |
| 5 | ICC metric | Discovery wrappers | SHD, bootstrap |
| 5 | Bootstrap engine | Discovery wrappers + evaluation metrics | Nothing (wraps existing components) |
| 6 | Visualization | All evaluation results | Nothing |

**Implication for roadmap:** Stages 1-2 (data + embeddings) must be Phase 1, because everything downstream is blocked until embeddings are cached. Stages 3-4 (representations + discovery) form Phase 2, and can be split between team members: Majid builds PCBM + supervised while Hamdan builds ICA + PCA and the discovery wrappers. Stage 5 (evaluation) is Phase 3. Visualization is Phase 4 or part of Phase 3.

**Team parallelism opportunity:** After cached embeddings exist, the two team members can work almost independently. Majid: PCBM, supervised, bootstrap. Hamdan: ICA, PCA, PC/GES/NOTEARS wrappers, SHD. They reconverge at the experiment runner and evaluation stage.

## Sources

- [OCDB: Revisiting Causal Discovery with a Comprehensive Benchmark and Evaluation Framework](https://arxiv.org/html/2406.04598v1) - Three-layer benchmark architecture (data, model, execution)
- [CausalBench: Benchmarking causal discovery methods](https://github.com/ravivanpong/CausalBench) - Pipeline structure for causal discovery benchmarking
- [Salesforce CausalAI Library](https://github.com/salesforce/causalai) - Benchmarking module patterns for tabular data
- [causal-learn (py-why)](https://github.com/py-why/causal-learn) - PC, GES, NOTEARS API and graph encoding conventions
- [Post-hoc Concept Bottleneck Models](https://github.com/mertyg/post-hoc-cbm) - PCBM architecture: concept bank construction and projection pipeline
- [PC Algorithm Documentation](https://causal-learn.readthedocs.io/en/latest/search_methods_index/Constraint-based%20causal%20discovery%20methods/PC.html) - Graph matrix encoding format
- [Causal3DIdent Dataset](https://paperswithcode.com/dataset/causal3dident) - Dataset structure and ground-truth graph specification
- [CMU CLeaR Group](https://www.cmu.edu/dietrich/causality/causal-learn/) - causal-learn benchmarking context

---
*Architecture research for: Causal Structure Recovery Benchmark*
*Researched: 2026-03-30*
