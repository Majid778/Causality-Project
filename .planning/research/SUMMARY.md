# Research Summary

**Project:** Causal Structure Recovery Benchmark
**Synthesized:** 2026-03-30

## Stack

**Core:** Python 3.11 + PyTorch 2.11 + open_clip_torch 3.3.0 (CLIP RN50) + causal-learn 0.1.4.5 (PC/GES/NOTEARS) + scikit-learn 1.8.0 (PCA/FastICA). Vendor PCBM code from mertyg/post-hoc-cbm (no PyPI package). Evaluation via numpy/scipy/pandas. Visualization via matplotlib + networkx.

**Key choice:** Use open_clip_torch over openai/CLIP (unmaintained since 2022). Vendor PCBM rather than pip install.

## Table Stakes Features

1. Ground-truth DAG comparison with SHD (primary metric)
2. Multiple discovery algorithms (PC, GES, NOTEARS) covering all three paradigms
3. Multiple representation baselines (PCBM, ICA, PCA, supervised)
4. Bootstrap significance testing (500 resamples)
5. Reproducibility artifacts (seeds, cached embeddings, configs)
6. Comparison tables with mean +/- std
7. Visualization of discovered vs ground-truth graphs
8. Clear experimental protocol documentation

## Differentiators

1. ICC (Irrelevant Concept Contribution) metric — novel to this project
2. Concept sufficiency ablation (10 vs 50 factor concept banks)
3. Orientation F1 alongside SHD
4. Hyperparameter sensitivity analysis (alpha, lambda, threshold)
5. Negative control (random DAG baseline)
6. CUB-200 qualitative subgraph analysis

## Architecture

Five-stage pipeline: Data Ingestion → CLIP Feature Extraction → Representation Pipelines (4 modalities) → Causal Discovery (3 algorithms) → Evaluation (SHD, ICC, bootstrap, visualization).

**Critical cache boundary:** CLIP embeddings must be extracted once and saved as .npy files. Everything downstream reads from cache.

**Parallelism opportunity:** After embeddings are cached, representation pipelines and discovery wrappers can be built independently.

## Top Pitfalls

1. **NOTEARS thresholding:** Dense weight matrices require arbitrary threshold; report results across multiple thresholds (0.1, 0.3, 0.5) to show ranking stability
2. **PC alpha sensitivity on non-Gaussian data:** Fisher-z assumes Gaussianity; CLIP embeddings and ICA components are not Gaussian. Test multiple alpha values and acknowledge assumption violation
3. **Concept bank design:** PCBM concept bank for Causal3DIdent must align with the 10 known latents; random concepts will leak spurious edges
4. **causal-learn graph encoding:** Returns signed {-1, 0, 1} pairs, not binary adjacency; must normalize before SHD computation
5. **Bootstrap invalidation:** Any pipeline change invalidates previous bootstrap results; run bootstrap only on finalized pipeline

## Build Order

1. Data download + CLIP embedding extraction + caching (everything depends on this)
2. Representation pipelines (PCBM, ICA, PCA, supervised) — parallelizable
3. Discovery algorithm wrappers + graph normalization
4. Evaluation metrics (SHD, ICC, orientation F1) + bootstrap framework
5. Experiment runner (4 repr x 3 algo grid) + ablations
6. CUB-200 pipeline (secondary dataset)
7. Visualization + report generation

## Risk Assessment

| Risk | Severity | Mitigation |
|------|----------|------------|
| Behind schedule (already past Apr 3 milestone) | HIGH | Prioritize Causal3DIdent pipeline; defer CUB-200 if needed |
| NOTEARS convergence issues at bootstrap scale | MEDIUM | Reduce bootstrap to 200 for NOTEARS if too slow |
| PCBM concept bank misalignment | MEDIUM | Verify concept-latent mapping before running full grid |
| Causal3DIdent download time (250k images) | LOW | Start download first; work on code structure while waiting |
