# Feature Research

**Domain:** Causal discovery benchmarking (academic ML research project)
**Researched:** 2026-03-30
**Confidence:** HIGH

## Feature Landscape

### Table Stakes (Reviewers/Graders Expect These)

Missing any of these means the project reads as incomplete or methodologically unsound. A course project for ML808 that omits them will lose marks on rigor.

| Feature | Why Expected | Complexity | Notes |
|---------|--------------|------------|-------|
| Ground-truth DAG comparison with SHD | SHD is the standard primary metric in causal discovery benchmarking; reviewers will look for it first | LOW | causal-learn provides `count_accuracy` which returns SHD, FDR, TPR, precision, recall directly |
| Multiple discovery algorithms (PC, GES, NOTEARS) | Comparing a single algorithm proves nothing about representations; need at least constraint-based vs score-based vs continuous-optimization | MEDIUM | All three available in causal-learn; hyperparameter sensitivity (alpha for PC, lambda for NOTEARS) must be documented |
| Multiple representation baselines (PCA, ICA, supervised) | The central claim is that semantic representations outperform statistical ones; without proper baselines, the claim is unsubstantiated | MEDIUM | PCA and ICA from scikit-learn; supervised probe requires a small training loop |
| Statistical significance via bootstrap | A single SHD number is meaningless without variance estimates; 500 resamples is the stated requirement | MEDIUM | Bootstrap over data samples, re-run discovery each time; computationally expensive but parallelizable |
| Reproducibility artifacts (random seeds, cached embeddings, config files) | ML reproducibility is a known crisis area; graders and reviewers expect fixed seeds and deterministic pipelines | LOW | Set seeds for numpy, torch, and scikit-learn; cache CLIP embeddings to disk as .npy files |
| Comparison tables with mean and standard deviation | Raw numbers without variance are a red flag in any ML paper or report | LOW | Standard pandas DataFrame formatting; include both SHD and secondary metrics |
| Clear experimental protocol documentation | Reviewers need to know exactly what was run: hyperparameters, data splits, hardware, software versions | LOW | A methods section in the report plus a config file or argument parser in code |
| Data preprocessing pipeline (both datasets) | Causal3DIdent (250k images, 10 latents) and CUB-200 (with attribute subgraph) are the stated benchmarks; both must be fully processed | HIGH | Causal3DIdent is large; CUB-200 requires defining the 10-attribute expert subgraph manually |
| Ground-truth DAG specification | Without an explicit, justified ground-truth DAG, SHD is meaningless | LOW | Causal3DIdent has a published DAG; CUB-200 requires a hand-crafted expert subgraph with citations or domain justification |
| Visualization of discovered vs ground-truth graphs | Readers need to see the graphs, not just numbers; side-by-side DAG plots are expected in every causal discovery paper | MEDIUM | Use networkx or graphviz; highlight true positives, false positives, false negatives, reversed edges with color coding |

### Differentiators (Impressive Additions)

These are not required but would elevate the project from "competent benchmark" to "publishable contribution." Given the Apr 30 deadline, be selective.

| Feature | Value Proposition | Complexity | Notes |
|---------|-------------------|------------|-------|
| Irrelevant Concept Contribution (ICC) metric | Novel metric specific to this project's hypothesis; quantifies how much noise from irrelevant concepts degrades discovery | MEDIUM | Requires defining concept relevance, then measuring contribution of irrelevant concepts to discovered edges |
| Concept sufficiency ablation (10 vs 50 factor concept banks) | Directly tests whether richer concept banks improve PC stability; strengthens the "Concept Pre-processing Hypothesis" | MEDIUM | Run PC with both concept bank sizes, compare SHD stability across bootstrap resamples |
| Orientation F1 metric (beyond SHD) | SHD conflates missing edges, extra edges, and wrong orientations; orientation F1 separates directional accuracy, which is what causal discovery actually cares about | LOW | Decompose the adjacency matrix comparison into skeleton F1 and orientation F1; report both |
| Hyperparameter sensitivity analysis | Shows robustness of findings across alpha (PC), lambda (NOTEARS), penalty discount (GES); reviewers love this | MEDIUM | Grid over 3-5 values per algorithm; plot SHD as a function of hyperparameter |
| Negative control comparison | Recent work (2024-2025) argues causal discovery benchmarks should include random baselines to show algorithms beat chance | LOW | Generate random DAGs with same density as ground truth, compute expected SHD; one-liner comparison |
| Qualitative CUB-200 subgraph analysis | Demonstrates real-world applicability beyond synthetic data; shows the approach transfers | MEDIUM | Requires domain knowledge to interpret discovered bird-attribute relationships; narrative-heavy |
| Embedding dimensionality analysis | Shows whether results are robust to the dimension of the representation space, not just the type | MEDIUM | Sweep PCBM concept bank size and PCA/ICA component count; adds a nuance axis to the story |
| Wall-clock runtime comparison | Practical concern: does semantic preprocessing add prohibitive overhead compared to PCA/ICA? | LOW | Simple timing wrapper around each pipeline stage; tabulate |

### Anti-Features (Deliberately NOT Building)

| Feature | Why Requested | Why Problematic | Alternative |
|---------|---------------|-----------------|-------------|
| Interactive web dashboard for results | Looks flashy for demos | Massive time sink for a course project with a fixed deadline; graders read PDFs, not dashboards | Static matplotlib/seaborn plots in the report; save as high-res PNGs |
| Training CLIP from scratch or fine-tuning | Could "improve" embeddings | Completely changes the research question from "do semantic representations help?" to "can we train better models?"; out of scope | Frozen CLIP RN50 is the correct choice; the whole point is post-hoc representation comparison |
| C2BM reimplementation | Would allow direct numerical comparison | Published in 2025; reimplementing their architecture is a separate research project; compare against their reported numbers instead | Cite C2BM results; note differences in experimental setup |
| Interventional or experimental data collection | Would strengthen causal claims | Observational discovery is the stated scope; interventional data requires different algorithms and assumptions | Clearly state the observational-only limitation in the report |
| AutoML-style hyperparameter optimization | Could find "best" settings | Overfits to the benchmark; undermines the point that representations matter more than tuning; also expensive | Fixed, reasonable hyperparameters with a small manual sensitivity sweep |
| Support for arbitrary new datasets | Generalization is nice | Engineering effort that does not improve the paper; two datasets are sufficient for the stated claims | Hardcode Causal3DIdent and CUB-200 pipelines; modularize enough for team collaboration but no plugin architecture |
| Jupyter notebook as primary interface | Common in academic ML | Notebooks are hard to version, hard to test, hard to split across a two-person team | Python package with scripts; notebooks only for final visualization if desired |
| Causal inference (treatment effect estimation) | Related to causality | Entirely different task from causal discovery; conflating them weakens the paper | Stay focused on structure learning; mention inference as future work if relevant |

## Feature Dependencies

```
[CLIP Embedding Extraction]
    ├──requires──> [Dataset Download and Preprocessing]
    │
    ├──enables──> [PCBM Semantic Representation]
    │                 └──requires──> [Concept Bank Definition]
    │
    ├──enables──> [PCA Representation]
    ├──enables──> [ICA Representation]
    └──enables──> [Supervised Linear Probe]

[All Representation Pipelines]
    └──enables──> [Causal Discovery (PC, GES, NOTEARS)]
                       └──requires──> [Ground-Truth DAG Specification]
                       │
                       └──enables──> [SHD Evaluation]
                                         └──enables──> [Bootstrap Significance Testing]
                                         └──enables──> [Comparison Tables and Plots]

[Concept Bank Definition]
    └──enables──> [Concept Sufficiency Ablation]
    └──enables──> [ICC Metric]

[SHD Evaluation]
    └──enables──> [Orientation F1 Metric]
    └──enables──> [Hyperparameter Sensitivity Analysis]
    └──enables──> [Negative Control Comparison]
```

### Dependency Notes

- **CLIP Embedding Extraction requires Dataset Preprocessing.** Causal3DIdent images must be downloaded and organized before any embedding work. This is the critical path bottleneck because of the 250k images.
- **PCBM requires Concept Bank Definition.** The concept bank (set of concept vectors from CLIP) must be defined before projecting embeddings into concept space. For Causal3DIdent, concepts align with the 10 known latent factors; for CUB-200, concepts come from the 312 binary attributes.
- **All discovery algorithms require ground-truth DAG.** Without a ground-truth, SHD cannot be computed. Causal3DIdent's DAG is published. CUB-200's expert subgraph must be manually specified and justified.
- **Bootstrap requires complete discovery pipeline.** Each bootstrap resample re-runs the full discovery pipeline, so the pipeline must be correct and efficient before bootstrap begins.
- **ICC metric requires concept bank definition.** ICC measures contribution of irrelevant concepts, so it depends on having a defined partition of relevant vs irrelevant concepts.

## MVP Definition

### Launch With (Core Deliverable)

The minimum set of features that constitutes a complete, defensible course project submission.

- [ ] Dataset preprocessing for Causal3DIdent (10 ground-truth latents, published DAG) -- this is the primary benchmark with objective evaluation
- [ ] CLIP RN50 embedding extraction with caching -- shared input for all representation methods
- [ ] PCBM semantic representation pipeline -- the central method under investigation
- [ ] PCA and ICA baseline representations -- the "statistical" comparisons the hypothesis requires
- [ ] Supervised linear probe upper bound -- establishes ceiling performance
- [ ] PC, GES, NOTEARS discovery via causal-learn -- three algorithm families as stated in the project
- [ ] SHD evaluation against ground-truth DAG -- primary metric
- [ ] Bootstrap significance testing (500 resamples) -- required for statistical claims
- [ ] Comparison tables with mean/std -- standard reporting format
- [ ] DAG visualization (discovered vs ground-truth) -- expected in any causal discovery paper
- [ ] Reproducibility: fixed seeds, cached embeddings, documented hyperparameters -- baseline credibility

### Add After Core Works (Strengthening)

Features to add once the core pipeline produces correct results, in priority order.

- [ ] CUB-200 dataset pipeline with expert subgraph -- secondary dataset; adds real-world evidence but is qualitative
- [ ] Orientation F1 metric -- low effort, high value; decomposes SHD into more informative components
- [ ] ICC metric -- novel contribution; strengthens the "concept pre-processing" narrative
- [ ] Concept sufficiency ablation (10 vs 50 concepts) -- directly tests the hypothesis at different granularities
- [ ] Negative control (random graph baseline) -- simple sanity check that strengthens all results

### Future Consideration (If Time Permits)

Features to attempt only after everything above is solid.

- [ ] Hyperparameter sensitivity analysis across algorithms -- adds robustness evidence
- [ ] Wall-clock runtime comparison -- practical angle
- [ ] Embedding dimensionality sweep -- nuance on when statistical representations might suffice
- [ ] Qualitative CUB-200 narrative analysis -- requires domain expertise and careful writing

## Feature Prioritization Matrix

| Feature | Reviewer Value | Implementation Cost | Priority |
|---------|---------------|---------------------|----------|
| Dataset preprocessing (Causal3DIdent) | HIGH | HIGH | P1 |
| CLIP embedding extraction + caching | HIGH | MEDIUM | P1 |
| PCBM representation pipeline | HIGH | MEDIUM | P1 |
| PCA/ICA baselines | HIGH | LOW | P1 |
| Supervised linear probe | HIGH | MEDIUM | P1 |
| PC/GES/NOTEARS discovery | HIGH | MEDIUM | P1 |
| SHD evaluation | HIGH | LOW | P1 |
| Bootstrap significance (500x) | HIGH | MEDIUM | P1 |
| Comparison tables + std | HIGH | LOW | P1 |
| DAG visualization | HIGH | MEDIUM | P1 |
| Reproducibility artifacts | HIGH | LOW | P1 |
| CUB-200 pipeline | MEDIUM | HIGH | P2 |
| Orientation F1 | MEDIUM | LOW | P2 |
| ICC metric | MEDIUM | MEDIUM | P2 |
| Concept sufficiency ablation | MEDIUM | MEDIUM | P2 |
| Negative control | MEDIUM | LOW | P2 |
| Hyperparameter sensitivity | LOW | MEDIUM | P3 |
| Runtime comparison | LOW | LOW | P3 |
| Dimensionality sweep | LOW | MEDIUM | P3 |

**Priority key:**
- P1: Must have for submission. Missing any of these and the project is incomplete.
- P2: Should have. Each one strengthens the paper; add in order of value/cost ratio.
- P3: Nice to have. Only if the core is solid and time remains.

## Competitor/Reference Feature Analysis

| Feature | CausalBench (2024) | CausalProfiler (2025) | CausalRivers (2025) | Our Approach |
|---------|--------------------|-----------------------|---------------------|--------------|
| Ground-truth DAG | Synthetic + semi-synthetic | Randomly sampled causal models | Real-world river topology | Published Causal3DIdent DAG + hand-crafted CUB expert subgraph |
| Discovery algorithms | Multiple (varies) | Configurable | Multiple time-series methods | PC, GES, NOTEARS (constraint, score, continuous) |
| Evaluation metrics | SHD, F1, TPR, FDR | Configurable metrics | F1 per node category | SHD (primary), orientation F1, ICC (novel) |
| Representation comparison | Not a focus | Not a focus | Not a focus | Core contribution: semantic vs statistical representations |
| Reproducibility | Code release | Seed-controlled, versioned | Subgraph sampling | Fixed seeds, cached embeddings, config files |
| Statistical testing | Varies | Coverage guarantees | Subgraph sampling for variance | 500 bootstrap resamples |

The representation comparison angle is what distinguishes this project from existing causal discovery benchmarks, which focus on comparing algorithms rather than input representations.

## Sources

- [CausalRivers: Scaling up benchmarking of causal discovery (ICLR 2025)](https://arxiv.org/abs/2503.17452)
- [CausalProfiler: Synthetic Benchmarks for Causal ML (2025)](https://arxiv.org/abs/2511.22842)
- [Causal Representation Learning on High-Dimensional Data: Benchmarks and Metrics (2026)](https://arxiv.org/abs/2603.17405)
- [OCDB: Revisiting Causal Discovery with Comprehensive Benchmark (2024)](https://arxiv.org/html/2406.04598v1)
- [Post-Hoc Concept Bottleneck Models (ICLR 2023)](https://openreview.net/pdf?id=nA5AZ8CEyow)
- [Causally Reliable Concept Bottleneck Models (2025)](https://arxiv.org/abs/2503.04363)
- [Are You Doing Better Than Random Guessing? Negative Controls for Causal Discovery (2024)](https://arxiv.org/html/2412.10039)
- [Improving Reproducibility in ML Research (JMLR 2021)](https://www.jmlr.org/papers/volume22/20-303/20-303.pdf)
- [CausalBench: Flexible Benchmark Framework (2024)](https://arxiv.org/html/2409.08419v1)

---
*Feature research for: Causal discovery benchmarking (semantic vs statistical representations)*
*Researched: 2026-03-30*
