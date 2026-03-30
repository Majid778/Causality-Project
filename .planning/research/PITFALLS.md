# Pitfalls Research

**Domain:** Causal discovery benchmarking with learned representations (PCBM, PCA, ICA, supervised) evaluated via PC/GES/NOTEARS on Causal3DIdent and CUB-200
**Researched:** 2026-03-30
**Confidence:** HIGH (domain-specific literature thoroughly covers these failure modes)

## Critical Pitfalls

### Pitfall 1: NOTEARS Produces Dense Matrices Requiring Arbitrary Thresholding

**What goes wrong:**
NOTEARS optimizes a continuous relaxation of the acyclicity constraint and converges to dense weighted adjacency matrices where "zero" edges are represented by small non-zero values. The final DAG depends on a post-hoc thresholding step (setting weights below some omega to zero), and this threshold is arbitrary. Different thresholds yield different graphs, different SHD scores, and potentially different conclusions about which representation is best. The KKT conditions for the NOTEARS constrained optimization cannot be satisfied except in a trivial case, which means the augmented Lagrangian method does not converge to an exactly acyclic solution even with very high penalty parameters.

**Why it happens:**
The augmented Lagrangian approach in NOTEARS behaves more like a quadratic penalty method, which is prone to ill-conditioning. Researchers often use the default threshold from the original codebase without questioning whether it is appropriate for their data regime.

**How to avoid:**
Report results across multiple thresholds (e.g., 0.1, 0.3, 0.5) and show that the ranking of representations is stable across thresholds. Alternatively, use an L1 penalty strong enough to produce genuinely sparse solutions, reducing threshold sensitivity. Always report the threshold used and include a sensitivity analysis in the appendix.

**Warning signs:**
The weight matrix from NOTEARS has many small but non-zero entries (say, 30%+ of entries in the 0.01-0.3 range). SHD rankings between representations flip when threshold changes by 0.1. The acyclicity constraint value h(W) does not reach exactly zero.

**Phase to address:**
Discovery algorithm implementation phase. Build the threshold sensitivity sweep into the evaluation pipeline from the start, not as an afterthought.

---

### Pitfall 2: PC Algorithm Hypersensitivity to Alpha with Fisher-z on Non-Gaussian Data

**What goes wrong:**
The PC algorithm's output graph is highly sensitive to the significance level alpha for conditional independence tests. A smaller alpha retains more edges (denser graph, more false positives for edges), while a larger alpha removes more edges (sparser graph, more false negatives). The Fisher-z test, which is the default in causal-learn, assumes multivariate Gaussianity for valid p-values. CLIP embeddings and concept scores are unlikely to be Gaussian; neither are ICA components (which are explicitly non-Gaussian by construction). Running Fisher-z on non-Gaussian data produces miscalibrated p-values, meaning the alpha threshold does not control false discovery at the intended rate.

**Why it happens:**
causal-learn defaults to Fisher-z because it is fast and works well for Gaussian data. Researchers accept defaults without checking distributional assumptions. The sensitivity to alpha is well-known in the causal discovery community but often under-reported in benchmarking papers.

**How to avoid:**
Test multiple alpha values (0.01, 0.05, 0.1) and report the full grid. For non-Gaussian data, consider the kernel-based conditional independence test (KCI) in causal-learn, though it is much slower. At minimum, visualize the marginal distributions of your representation features and test for normality. If Fisher-z is used for speed, acknowledge the assumption violation and show that results are robust across alpha.

**Warning signs:**
PC returns a nearly complete graph at one alpha and a nearly empty graph at another. Q-Q plots of representation features show heavy tails or multimodality. Edge stability across alpha values is below 60%.

**Phase to address:**
Discovery algorithm implementation phase. Implement the alpha sweep and distribution diagnostics before running the full benchmark.

---

### Pitfall 3: Concept Bank Incompleteness Confounds the Representation Comparison

**What goes wrong:**
The entire benchmark rests on comparing PCBM (semantic) vs PCA/ICA (statistical) for causal recovery. If the concept bank is incomplete, meaning it lacks concepts that correspond to the ground-truth latent factors, PCBM is handicapped not because semantic representations are worse but because the concept vocabulary was insufficient. Causal3DIdent has 10 ground-truth latents (object position x/y/z, rotation alpha/beta, spotlight position x/y/z, hue, background hue). If the concept bank does not include concepts that align with all 10 factors (especially spatial and lighting concepts that CLIP may not encode well), the comparison is unfair.

**Why it happens:**
Concept bank design is often done casually: pick some intuitively relevant concepts, generate CLIP text embeddings, and proceed. Completeness, the property that the concept set forms a sufficient statistic for the target, is rarely verified. For Causal3DIdent specifically, spatial position and spotlight direction are abstract geometric properties that natural language descriptions may not capture in CLIP's embedding space.

**How to avoid:**
Design the concept bank systematically to cover all 10 ground-truth factors. For each factor, include multiple concept phrasings and verify that CLIP concept scores actually correlate with the ground-truth factor values (Causal3DIdent provides these). Compute correlation matrices between concept scores and ground-truth factors before running any discovery. If a factor has no correlated concept (correlation below 0.3), acknowledge this gap explicitly and consider it when interpreting SHD differences. The 10 vs 50 concept bank ablation in the project plan directly addresses this; make sure it is treated as a first-class analysis, not a side experiment.

**Warning signs:**
One or more ground-truth factors have no concept with Pearson correlation above 0.3. The concept bank has high redundancy (multiple concepts correlating with the same factor, none correlating with others). PCBM's recovered graph consistently misses edges involving specific latent factors.

**Phase to address:**
Representation extraction phase. Validate concept bank coverage against ground-truth factors before running discovery algorithms. This is a gate: do not proceed to discovery until coverage is verified.

---

### Pitfall 4: SHD as Sole Metric Masks Important Structural Differences

**What goes wrong:**
SHD counts edge insertions, deletions, and flips needed to transform the estimated graph into the ground truth. It treats all errors as equal: a reversed edge costs the same as a completely spurious edge, and a missing edge between weakly connected variables costs the same as a missing edge on the causal backbone. Two representations could have identical SHD but very different structural errors, one missing the main causal chain, the other adding a few spurious edges. SHD also biases toward sparse graphs because an empty graph may score better than a dense but partially correct one.

**Why it happens:**
SHD is simple to compute and widely used, so it feels like a safe default. The limitations are documented in the causal inference literature but rarely acted on in benchmarking papers.

**How to avoid:**
Report SHD as the primary metric (as required) but supplement with: (1) Structural Intervention Distance (SID), which captures whether the graphs imply the same interventional distributions; (2) F1 score decomposed into precision and recall over edges, which reveals whether errors are false positives vs false negatives; (3) orientation F1 specifically for directed edges (already in the project plan). Include per-edge analysis showing which ground-truth edges each method recovers and which it misses.

**Warning signs:**
Two methods have similar SHD but qualitatively different recovered graphs. A method scores well on SHD by producing a very sparse graph. The empty graph has lower SHD than some estimated graphs.

**Phase to address:**
Evaluation and analysis phase. Implement the full metric suite before running final comparisons, because retrofitting metrics after seeing results introduces reporting bias.

---

### Pitfall 5: Bootstrap Confidence Intervals on SHD Are Not What They Seem

**What goes wrong:**
The project plan calls for 500 bootstrap resamples for statistical significance. The standard approach is: resample data, re-run discovery, compute SHD for each resample, report confidence intervals. The problem is that SHD is a discrete, non-negative metric with complex dependence on the data. Bootstrap confidence intervals for SHD do not have the same coverage guarantees as for smooth continuous statistics. Worse, if the discovery algorithm is deterministic given the data (PC and GES are; NOTEARS depends on initialization), bootstrap variation comes entirely from data resampling, which conflates estimation uncertainty with structural stability. A narrow bootstrap CI on SHD does not mean the graph is correct; it means the algorithm consistently returns the same (possibly wrong) graph.

**Why it happens:**
Bootstrap is a general-purpose tool and applying it to graph metrics feels natural. The distinction between "the algorithm is stable" and "the algorithm is correct" is subtle. With 250k observations in Causal3DIdent, bootstrap resamples will be very similar to each other, producing artificially tight confidence intervals.

**How to avoid:**
Use bootstrap for edge stability analysis: report the fraction of resamples in which each edge appears, and use this as a confidence measure per edge rather than aggregating into a single SHD interval. Report both the point-estimate SHD and the edge-stability matrix. For significance testing between representations, use a paired bootstrap: for each resample, compute SHD for all representations and test the difference in SHD, not the individual SHDs. With 250k samples, consider subsampling bootstrap (draw smaller samples, e.g., 10k or 50k) to introduce meaningful variation.

**Warning signs:**
Bootstrap CIs for SHD are suspiciously narrow (width of 0-1 for all methods). Edge stability is either 0% or 100% for nearly all edges with no intermediate values. All 500 resamples produce the same graph.

**Phase to address:**
Evaluation and analysis phase. Design the bootstrap procedure during algorithm implementation, because the resampling strategy affects compute time (500 x 3 algorithms x 4 representations = 6000 discovery runs).

---

### Pitfall 6: Comparing Representations of Different Dimensionalities Without Controls

**What goes wrong:**
PCBM concept scores might have 10 or 50 dimensions (matching the concept bank size). PCA and ICA components are chosen by the researcher (10 to match ground truth? 50 to match PCBM? 512 to match CLIP embedding dimension?). Supervised representations have dimensionality equal to the number of target factors. Causal discovery algorithms are sensitive to dimensionality: more variables means more possible graphs, more conditional independence tests, and higher chance of both spurious edges (for constraint-based methods) and convergence issues (for NOTEARS). If PCBM uses 10 concepts and PCA uses 50 components, the comparison is confounded by dimensionality, not representation quality.

**Why it happens:**
The "natural" dimensionality differs across methods. PCA has explained variance to guide selection; ICA requires specifying the number of components; PCBM dimensionality equals concept bank size. Researchers match to "what seems right" for each method independently.

**How to avoid:**
Run all representations at matched dimensionalities. The primary comparison should use 10 dimensions across all methods (matching the 10 ground-truth factors in Causal3DIdent). Then run ablations varying dimensionality to show the effect. Report dimensionality explicitly in all results tables.

**Warning signs:**
SHD differences between methods shrink or reverse when dimensionality is equalized. One method's dimensionality is 5x another's in the main comparison table.

**Phase to address:**
Representation extraction phase. Fix dimensionality matching as a design decision before extracting representations.

---

### Pitfall 7: ICA Assumes Linear Mixing, Which Does Not Hold for Image Representations

**What goes wrong:**
Standard ICA (FastICA in scikit-learn) assumes observed data is a linear mixture of independent non-Gaussian sources. CLIP embeddings are produced by a deep neural network, a highly non-linear transformation. Applying linear ICA to CLIP embeddings recovers linearly independent components of a non-linear embedding, which has no guarantee of recovering anything meaningful about the underlying causal factors. The comparison then becomes: PCBM (designed for CLIP's embedding space) vs ICA (mismatched assumptions) vs PCA (no assumptions beyond variance), and ICA's poor performance would reflect assumption violation, not a genuine finding about statistical vs semantic representations.

**Why it happens:**
ICA is a natural "statistical independence" baseline, and the LiNGAM literature establishes a direct connection between ICA and causal discovery. The assumption mismatch with deep embeddings is easy to overlook.

**How to avoid:**
Acknowledge the linear mixing assumption explicitly. Consider applying ICA to a lower-dimensional PCA projection rather than raw CLIP embeddings. Report ICA's mixing-model fit diagnostics (e.g., kurtosis of recovered components, Amari distance if ground truth is available). Frame ICA as a "linear independence-seeking baseline" rather than claiming it tests whether independent components are better for causal discovery in general. If non-linear ICA is feasible within the timeline (e.g., using iVAE), include it as an additional comparison point.

**Warning signs:**
ICA components have very similar kurtosis to PCA components (suggesting the linear unmixing did not find meaningful structure). ICA performance is nearly identical to PCA on all metrics. ICA components do not correlate with any single ground-truth factor.

**Phase to address:**
Representation extraction phase. Run ICA diagnostics immediately after extraction, before proceeding to discovery.

---

## Technical Debt Patterns

| Shortcut | Immediate Benefit | Long-term Cost | When Acceptable |
|----------|-------------------|----------------|-----------------|
| Hardcoding NOTEARS threshold at 0.3 | Quick results | Conclusions may not hold at other thresholds; reviewers will flag this | Never for final results; acceptable for debugging |
| Using Fisher-z without normality check | Faster than kernel CI tests | Miscalibrated p-values invalidate PC's conditional independence logic | Acceptable if you report it as a limitation and show alpha robustness |
| Caching CLIP embeddings once without versioning | Saves GPU hours | If CLIP model or preprocessing changes, stale embeddings silently corrupt results | Acceptable if cache includes metadata (model name, preprocessing hash, extraction date) |
| Running bootstrap on full 250k samples | Tighter CIs | Artificially tight CIs that do not reflect meaningful uncertainty; wastes compute | Never; use subsampling bootstrap with 10k-50k per resample |
| Skipping concept-factor correlation check | Faster to iterate | Entire PCBM comparison may be invalid if concept bank lacks coverage | Never; this is a 10-minute validation that gates the whole project |

## Integration Gotchas

| Integration | Common Mistake | Correct Approach |
|-------------|----------------|------------------|
| causal-learn PC | Passing correlation matrix when data has non-linear dependencies | Pass raw data and let causal-learn compute statistics; verify with `indep_test` parameter |
| causal-learn NOTEARS | Using default `lambda1=0.1` without tuning for your data scale | Tune lambda1 via BIC on held-out data or sweep across values (0.01, 0.05, 0.1, 0.5) |
| causal-learn GES | Assuming BIC penalty automatically handles dimensionality | BIC penalty parameter `penaltyDiscount` may need adjustment; default assumes large-sample regime |
| OpenAI CLIP | Using different preprocessing for training vs extraction | Always use `clip.load()` which returns both model and preprocess transform; use the returned transform |
| scikit-learn FastICA | Leaving `max_iter=200` default on high-dimensional data | Increase to 1000+ and check `ica.n_iter_` against `max_iter` to verify convergence |

## Performance Traps

| Trap | Symptoms | Prevention | When It Breaks |
|------|----------|------------|----------------|
| Running NOTEARS on 250k samples directly | Out of memory or hours-long convergence | Subsample to 5k-10k or use sufficient statistics (covariance matrix) | Beyond ~20k samples with 10+ variables |
| 500 bootstrap x 3 algorithms x 4 representations sequentially | 6000 runs taking days | Parallelize across representations; cache embeddings; use subsampling | Immediately if not parallelized |
| Computing full CLIP embeddings without batching | GPU OOM on 250k images | Batch at 256-512 images, save incrementally to disk | Beyond ~1k images on typical GPU |
| Storing bootstrap graphs as dense matrices | Memory grows quadratically with variables | Store only edge lists or sparse adjacency; compute SHD on the fly | Beyond ~50 variables or ~1000 resamples |

## "Looks Done But Isn't" Checklist

- [ ] **NOTEARS results:** Often missing threshold sensitivity analysis. Verify results hold at 3+ thresholds.
- [ ] **PC results:** Often missing alpha sensitivity analysis. Verify results hold at alpha = 0.01, 0.05, 0.1.
- [ ] **Concept bank:** Often missing coverage validation. Verify every ground-truth factor has at least one correlated concept (r > 0.3).
- [ ] **Bootstrap CIs:** Often missing edge-level stability. Verify you report per-edge bootstrap frequencies, not just aggregate SHD intervals.
- [ ] **ICA extraction:** Often missing convergence check. Verify `n_iter_ < max_iter` and components have non-Gaussian kurtosis.
- [ ] **Dimensionality matching:** Often missing explicit statement. Verify all representations compared at the same number of dimensions.
- [ ] **SHD metric:** Often missing supplementary metrics. Verify you report at least edge F1, orientation accuracy, and ideally SID.
- [ ] **CUB-200 analysis:** Often missing ground-truth caveat. Verify you state the expert subgraph is assumed, not proven, causal.
- [ ] **Reproducibility:** Often missing random seeds. Verify NOTEARS, ICA, and bootstrap all use fixed seeds with reported values.

## Recovery Strategies

| Pitfall | Recovery Cost | Recovery Steps |
|---------|---------------|----------------|
| NOTEARS threshold sensitivity discovered late | LOW | Re-run NOTEARS at multiple thresholds; results are deterministic given the weight matrix, so only thresholding needs re-running |
| Concept bank lacks coverage for some factors | MEDIUM | Redesign concept bank, re-extract concept scores, re-run discovery. ~1 day if CLIP embeddings are cached |
| Fisher-z invalidity discovered late | MEDIUM | Re-run PC with kernel CI test (KCI) on a subsample for validation; keep Fisher-z results with caveats |
| Dimensionality mismatch invalidates comparison | LOW | Re-run PCA/ICA at matched dimensionality; extraction is fast, discovery re-runs are the bottleneck |
| Bootstrap CIs are meaningless (too tight) | MEDIUM | Switch to subsampling bootstrap or edge-stability reporting; requires re-running 500 resamples on smaller samples |
| ICA did not converge | LOW | Increase max_iter, try different algorithms (deflation vs parallel), reduce dimensionality first with PCA |
| SHD alone tells an incomplete story | LOW | Add SID, F1, orientation F1 computations; these operate on already-estimated graphs, no re-running discovery |

## Pitfall-to-Phase Mapping

| Pitfall | Prevention Phase | Verification |
|---------|------------------|--------------|
| NOTEARS thresholding | Algorithm implementation | Results table shows SHD at 3+ thresholds; ranking is stable |
| PC alpha sensitivity | Algorithm implementation | Results table shows SHD at 3+ alpha values; ranking is stable |
| Concept bank incompleteness | Representation extraction | Correlation matrix between concepts and ground-truth factors; no factor uncovered |
| SHD metric limitations | Evaluation design | Results include SHD, edge F1, orientation F1, and ideally SID |
| Bootstrap validity | Evaluation design | Edge-stability matrix reported; subsampling bootstrap used; CIs have non-trivial width |
| Dimensionality confound | Representation extraction | All methods compared at d=10 in primary analysis |
| ICA assumption mismatch | Representation extraction | ICA diagnostics (convergence, kurtosis) reported; limitation stated |

## Sources

- [DAGs with No Fears: A Closer Look at Continuous Optimization](https://ar5iv.labs.arxiv.org/html/2010.09133) (NOTEARS convergence issues)
- [On the Convergence of Continuous Constrained Optimization for Structure Learning](https://arxiv.org/abs/2011.11150) (KKT conditions failure)
- [Structural Intervention Distance for Evaluating Causal Graphs](https://direct.mit.edu/neco/article/27/3/771/8069) (SHD limitations, SID alternative)
- [Separation-Based Distance Measures for Causal Graphs](https://arxiv.org/html/2402.04952v3) (SHD bias toward sparse graphs)
- [Post-hoc Concept Bottleneck Models, ICLR 2023](https://openreview.net/pdf?id=nA5AZ8CEyow) (PCBM methodology, concept bank design)
- [Towards Achieving Concept Completeness for Textual Concept Bottleneck Models](https://arxiv.org/html/2502.11100) (concept completeness problem)
- [PC algorithm documentation, causal-learn](https://causal-learn.readthedocs.io/en/latest/search_methods_index/Constraint-based%20causal%20discovery%20methods/PC.html) (alpha sensitivity, Fisher-z defaults)
- [Fisher-z test, causal-learn](https://causal-learn.readthedocs.io/en/latest/independence_tests_index/fisherz.html) (Gaussianity assumption)
- [GES documentation, causal-learn](https://causal-learn.readthedocs.io/en/latest/search_methods_index/Score-based%20causal%20discovery%20methods/GES.html) (BIC scoring)
- [Bayesian ICA for Causal Discovery](https://arxiv.org/abs/2601.11815) (ICA-causal discovery connection, confounding)
- [Comparing Causal Bayesian Networks Estimated from Data](https://pmc.ncbi.nlm.nih.gov/articles/PMC10969691/) (bootstrap for graph comparison)
- [Quantifying Structure in CLIP Embeddings](https://arxiv.org/html/2506.13831v1) (spurious correlations in CLIP space)
- [OCDB: Revisiting Causal Discovery with a Comprehensive Benchmark](https://arxiv.org/html/2406.04598v1) (benchmarking pitfalls)
- [CausalCompass: Evaluating Robustness of Time-Series Causal Discovery](https://arxiv.org/html/2602.07915v1) (robustness assessment gap)
- [Beware of the Simulated DAG! Causal Discovery Benchmarks May Be Easy To Game](https://openreview.net/pdf?id=wEOlVzVhMW_) (benchmark gaming)

---
*Pitfalls research for: Causal discovery benchmarking with learned representations*
*Researched: 2026-03-30*
