# Requirements: Causal Structure Recovery Benchmark

**Defined:** 2026-03-30
**Core Value:** Produce a rigorous, reproducible benchmark quantifying whether CLIP-derived semantic representations improve causal graph recovery (SHD, edge P/R/F1) over statistical baselines, submitted by Apr 30.

## Requirements

### Data Pipeline

- [x] **DATA-01**: Download and preprocess Causal3DIdent dataset (252k images, 10 ground-truth latents)
- [x] **DATA-02**: Download and preprocess CUB-200-2011 dataset with 10-attribute expert subgraph
- [x] **DATA-03**: Define ground-truth DAG adjacency matrices (Causal3DIdent: verified against paper; CUB-200: expert-assumed, exploratory only)
- [x] **DATA-04**: Extract CLIP RN50 embeddings from Causal3DIdent and cache as .npy files with metadata verification
- [x] **DATA-05**: Extract CLIP RN50 embeddings from CUB-200 and cache as .npy files with metadata verification

### Representation Pipelines

- [ ] **REPR-01**: Implement PCBM (semantic) pipeline: concept bank construction + projection onto CLIP text-derived concept directions
- [ ] **REPR-02**: Implement ICA pipeline: FastICA on CLIP embeddings to extract statistically independent components
- [ ] **REPR-03**: Implement PCA pipeline: principal components retaining high-variance information
- [ ] **REPR-04**: Implement supervised linear probe pipeline: linear mapping to ground-truth latents (oracle ceiling, not a fair competitor)
- [ ] **REPR-05**: Implement random projection baseline: random orthonormal projection to K dimensions (null control)
- [ ] **REPR-06**: Uniform interface for all representations: input embeddings, output (N, K) matrix

### Causal Discovery

- [ ] **DISC-01**: Implement PC algorithm wrapper using causal-learn with Fisher-z test
- [ ] **DISC-02**: Implement GES wrapper using causal-learn with BIC scoring
- [ ] **DISC-03**: Implement NOTEARS wrapper using causal-learn continuous optimization
- [ ] **DISC-04**: Normalize causal-learn graph output ({-1,0,1} encoding) to binary adjacency matrices
- [ ] **DISC-05**: Configurable hyperparameters: alpha for PC, lambda for NOTEARS, penalty discount for GES

### Evaluation

- [ ] **EVAL-01**: Compute Structural Hamming Distance (SHD) against ground-truth DAG
- [ ] **EVAL-02**: Compute edge precision, recall, and F1 against ground-truth DAG
- [ ] **EVAL-03**: Compute Irrelevant Concept Contribution (ICC) metric for information leakage detection
- [ ] **EVAL-04**: Run 500 subsampling bootstrap resamples (not naive row bootstrap) with confidence intervals and edge stability reporting
- [ ] **EVAL-05**: Generate comparison tables with mean +/- std across bootstrap resamples

### Experiment Runner

- [ ] **EXPR-01**: Configuration-driven experiment runner for the full 5 repr x 3 algo x 2 dataset grid (quantitative on C3DIdent, qualitative on CUB-200)
- [ ] **EXPR-02**: Concept sufficiency ablation: 10-factor (minimum sufficient) vs 50-factor (redundant/noisy) concept banks on PC stability
- [ ] **EXPR-03**: Results caching and checkpointing (avoid re-running completed cells)

### Visualization and Reporting

- [ ] **VIZ-01**: Side-by-side DAG plots: discovered graph vs ground-truth with color-coded edges (TP, FP, FN, reversed)
- [ ] **VIZ-02**: SHD comparison heatmap across representation x algorithm grid
- [ ] **VIZ-03**: CUB-200 expert-subgraph qualitative analysis with interpretation
- [ ] **VIZ-04**: Final report with methods, results, and discussion sections

## Out of Scope

| Feature | Reason |
|---------|--------|
| Training CLIP from scratch | Using frozen CLIP RN50; project is about representation comparison not model training |
| C2BM reimplementation | Comparing against published results only |
| Interventional data | Observational discovery only per proposal |
| Web UI or interactive tools | Python package with scripts |
| Hyperparameter sensitivity sweeps | Dropped to focus on core pipeline within deadline (note: alpha and lambda sensitivity acknowledged as limitation) |
| Nonlinear concept baselines | Out of scope; linear PCBM sufficient for initial investigation |
| Automated concept bank generation | Out of scope; hand-designed concepts acknowledged as limitation |

## Traceability

| Requirement | Phase | Status |
|-------------|-------|--------|
| DATA-01 | Phase 1 | Complete |
| DATA-02 | Phase 1 | Complete |
| DATA-03 | Phase 1 | Complete |
| DATA-04 | Phase 1 | Complete |
| DATA-05 | Phase 1 | Complete |
| REPR-01 | Phase 2 | Pending |
| REPR-02 | Phase 2 | Pending |
| REPR-03 | Phase 2 | Pending |
| REPR-04 | Phase 2 | Pending |
| REPR-05 | Phase 2 | Pending |
| REPR-06 | Phase 2 | Pending |
| DISC-01 | Phase 3 | Pending |
| DISC-02 | Phase 3 | Pending |
| DISC-03 | Phase 3 | Pending |
| DISC-04 | Phase 3 | Pending |
| DISC-05 | Phase 3 | Pending |
| EVAL-01 | Phase 4 | Pending |
| EVAL-02 | Phase 4 | Pending |
| EVAL-03 | Phase 4 | Pending |
| EVAL-04 | Phase 4 | Pending |
| EVAL-05 | Phase 4 | Pending |
| EXPR-01 | Phase 5 | Pending |
| EXPR-02 | Phase 5 | Pending |
| EXPR-03 | Phase 5 | Pending |
| VIZ-01 | Phase 6 | Pending |
| VIZ-02 | Phase 6 | Pending |
| VIZ-03 | Phase 6 | Pending |
| VIZ-04 | Phase 6 | Pending |

**Coverage:**
- Total requirements: 29
- Mapped to phases: 29
- Unmapped: 0

---
*Requirements defined: 2026-03-30*
*Last updated: 2026-04-02 after Codex audit revisions (added REPR-05, REPR-06, EVAL-02, EVAL-05; reframed supervised as oracle ceiling; CUB-200 as exploratory)*
