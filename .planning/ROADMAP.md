# Roadmap: Causal Structure Recovery Benchmark

## Overview

This roadmap delivers a complete benchmarking pipeline that tests whether CLIP-derived semantic representations improve causal graph recovery over statistical baselines. The build proceeds bottom-up: data and embeddings first (everything depends on cached .npy files), then the four representation pipelines in parallel, then discovery algorithm wrappers, then evaluation metrics with bootstrap, then the full experiment grid, and finally visualization and the written report. Each phase produces a verifiable, standalone capability. The Apr 30 hard deadline means phases must execute sequentially without slack; CUB-200 work is embedded throughout but deprioritized if time runs short.

## Phases

**Phase Numbering:**
- Integer phases (1, 2, 3): Planned milestone work
- Decimal phases (2.1, 2.2): Urgent insertions (marked with INSERTED)

Decimal phases appear between their surrounding integers in numeric order.

- [x] **Phase 1: Data Foundation** - Download datasets, define ground-truth DAGs, extract and cache CLIP embeddings
- [ ] **Phase 2: Representation Pipelines** - Build all four representation modalities (PCBM, ICA, PCA, supervised) with a uniform interface
- [ ] **Phase 3: Causal Discovery** - Wrap PC, GES, and NOTEARS with graph normalization and configurable hyperparameters
- [ ] **Phase 4: Evaluation Framework** - Implement SHD, ICC, bootstrap resampling, and comparison table generation
- [ ] **Phase 5: Experiment Grid** - Run the full 4x3x2 experiment grid with ablations and result caching
- [ ] **Phase 6: Visualization and Report** - Generate all plots, CUB-200 qualitative analysis, and the final written report

## Phase Details

### Phase 1: Data Foundation
**Goal**: All datasets downloaded, preprocessed, and CLIP embeddings cached as .npy files ready for all downstream pipelines
**Depends on**: Nothing (first phase)
**Requirements**: DATA-01, DATA-02, DATA-03, DATA-04, DATA-05
**Success Criteria** (what must be TRUE):
  1. iCITRIS Causal3DIdent images downloaded with latents; ground-truth 9x9 DAG (10 edges) verified
  2. Original Causal3DIdent images downloaded (supplementary independence analysis)
  3. CUB-200-2011 images downloaded with attribute annotations accessible programmatically
  4. Ground-truth DAGs: 9x9 iCITRIS (10 edges), 9x9 original (2 edges), 10x10 CUB-200 expert (11 edges)
  5. CLIP RN50 embeddings for all datasets saved as .npy files and loadable in under 5 seconds
**Plans**: 2 plans

Plans:
- [x] 01-01-PLAN.md — Project skeleton, dataset downloaders, and ground-truth DAG definitions
- [x] 01-02-PLAN.md — CLIP RN50 embedding extraction and caching for both datasets

### Phase 2: Representation Pipelines
**Goal**: All five representation modalities transform cached CLIP embeddings into (N, K) matrices through a uniform interface
**Depends on**: Phase 1
**Requirements**: REPR-01, REPR-02, REPR-03, REPR-04, REPR-05, REPR-06
**Success Criteria** (what must be TRUE):
  1. PCBM pipeline produces an (N, K) concept score matrix from CLIP embeddings using a text-derived concept bank
  2. FastICA pipeline produces an (N, K) independent component matrix from CLIP embeddings
  3. PCA pipeline produces an (N, K) principal component matrix from CLIP embeddings
  4. Supervised linear probe produces an (N, K) matrix mapping to ground-truth latents (oracle ceiling)
  5. Random projection produces an (N, K) matrix via random orthonormal basis (null control)
  6. All five pipelines are callable through the same interface: input embeddings array, output (N, K) matrix
**Plans**: TBD

Plans:
- [ ] 02-01: TBD
- [ ] 02-02: TBD

### Phase 3: Causal Discovery
**Goal**: Three discovery algorithms accept any (N, K) representation matrix and return a normalized binary adjacency matrix
**Depends on**: Phase 2
**Requirements**: DISC-01, DISC-02, DISC-03, DISC-04, DISC-05
**Success Criteria** (what must be TRUE):
  1. PC algorithm wrapper runs on a representation matrix and returns a binary adjacency matrix (not causal-learn's signed encoding)
  2. GES wrapper runs on a representation matrix and returns a binary adjacency matrix
  3. NOTEARS wrapper runs on a representation matrix and returns a binary adjacency matrix
  4. Each wrapper exposes configurable hyperparameters (alpha for PC, penalty discount for GES, lambda for NOTEARS)
  5. Running any wrapper on a known synthetic dataset produces a plausible graph (sanity check passes)
**Plans**: TBD

Plans:
- [ ] 03-01: TBD

### Phase 4: Evaluation Framework
**Goal**: Evaluation functions compute SHD, edge P/R/F1, ICC, and subsampling bootstrap confidence intervals, producing formatted comparison tables
**Depends on**: Phase 3
**Requirements**: EVAL-01, EVAL-02, EVAL-03, EVAL-04, EVAL-05
**Success Criteria** (what must be TRUE):
  1. SHD function accepts a predicted adjacency matrix and ground-truth adjacency matrix and returns an integer distance
  2. Edge precision, recall, and F1 functions compute per-edge accuracy metrics against ground truth
  3. ICC metric quantifies information leakage from irrelevant concepts in PCBM representations
  4. Subsampling bootstrap runner executes 500 resamples with edge stability reporting and returns mean, std, and 95% confidence intervals
  5. Comparison table generator outputs a formatted table (mean +/- std) across all representation-algorithm combinations
**Plans**: TBD

Plans:
- [ ] 04-01: TBD

### Phase 5: Experiment Grid
**Goal**: The full 5 representation x 3 algorithm x 2 dataset experiment grid runs end-to-end with ablations and checkpointed results
**Depends on**: Phase 4
**Requirements**: EXPR-01, EXPR-02, EXPR-03
**Success Criteria** (what must be TRUE):
  1. A single config-driven command runs all 30 cells of the experiment grid (5 repr x 3 algo x 2 datasets); CUB-200 results are qualitative only
  2. Concept sufficiency ablation compares 10-factor vs 50-factor concept banks on PC stability and produces a comparison
  3. Results are checkpointed so that re-running skips completed cells without recomputation
**Plans**: TBD

Plans:
- [ ] 05-01: TBD

### Phase 6: Visualization and Report
**Goal**: All figures, tables, and the final written report are generated and ready for Apr 30 submission
**Depends on**: Phase 5
**Requirements**: VIZ-01, VIZ-02, VIZ-03, VIZ-04
**Success Criteria** (what must be TRUE):
  1. Side-by-side DAG plots show discovered vs ground-truth graphs with color-coded edges (TP green, FP red, FN gray, reversed orange)
  2. SHD heatmap visualizes the full representation x algorithm grid with clear ranking
  3. CUB-200 expert-subgraph analysis shows recovered edges with qualitative interpretation (framed as exploratory, not quantitative benchmark)
  4. Final report contains methods, results, and discussion sections with all figures and tables embedded
**Plans**: TBD

Plans:
- [ ] 06-01: TBD
- [ ] 06-02: TBD

## Progress

**Execution Order:**
Phases execute in numeric order: 1 -> 2 -> 3 -> 4 -> 5 -> 6

| Phase | Plans Complete | Status | Completed |
|-------|----------------|--------|-----------|
| 1. Data Foundation | 2/2 | Complete | 2026-04-02 |
| 2. Representation Pipelines | 0/2 | Not started | - |
| 3. Causal Discovery | 0/1 | Not started | - |
| 4. Evaluation Framework | 0/1 | Not started | - |
| 5. Experiment Grid | 0/1 | Not started | - |
| 6. Visualization and Report | 0/2 | Not started | - |
