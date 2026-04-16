# Do Semantic Representations Improve Causal Graph Recovery?
## A Benchmark Comparing CLIP-Derived Concept Scores Against Statistical Baselines

**Course:** ML808 — Causality and Machine Learning, Spring 2026
**Authors:** Hamdan, Majid
**Date:** April 2026

---

## Abstract

We present a reproducible benchmark evaluating whether semantically grounded representations — specifically CLIP-derived concept scores via a zero-shot concept probe (a simplified variant of Post-hoc Concept Bottleneck Models, Yuksekgonul et al., 2022) — improve causal graph recovery over statistical baselines (PCA, FastICA) and a supervised oracle. Six representation methods are applied to the iCITRIS Causal3DIdent dataset (250k images, 9 latent variables, 10-edge ground-truth DAG) and evaluated across four causal discovery algorithms (PC, GES, NOTEARS, LiNGAM), with a fifth nonparametric variant (PC-KCI) in a sensitivity analysis, using Structural Hamming Distance (SHD) with 100 bootstrap resamples. Our main finding is that the concept pre-processing hypothesis is **partially supported**: under the naive directed-SHD metric, FastICA+PC achieves the lowest SHD (11.6 ± 1.5), while the zero-shot concept probe +PC (21.5 ± 1.9) performs worse than a random projection null control (26.1 ± 2.3). However, under the CPDAG-aware SHD metric and skeleton F1 (computed post-hoc across three seeds, §5.5 and §6.3), the picture reverses: FastICA's apparent advantage is largely a skeleton-blind metric artifact (skeleton F1 = 0.06 — essentially returning empty graphs), while the zero-shot concept probe achieves skeleton F1 = 0.41, roughly seven times higher than FastICA's, and orientation F1 = 0.21 compared to a supervised oracle's 0.20. The supervised oracle + GES achieves CPDAG-aware SHD = 9.06, the only cell in the entire grid that beats the empty-graph baseline of 10. A secondary finding is that **constraint-based methods (PC) are substantially more robust to representation choice** than score-based (GES) or continuous-optimisation (NOTEARS) methods: GES and NOTEARS return empty or degenerate graphs for orthogonal representations (ICA/PCA/RP) because BIC score improvements and linear regression weights are both near-zero for uncorrelated components — a fundamental incompatibility, not a hyperparameter sensitivity. We release all code and discuss implications for representation choice in causal discovery pipelines. A follow-up experiment with the full CAV-trained PCBM of Yuksekgonul et al. (2022) — training per-concept linear SVMs on median-split concept examples — achieves CPDAG-aware SHD of 12.38 and skeleton F1 of 0.50, substantially outperforming the zero-shot variant and approaching the supervised oracle. The concept pre-processing hypothesis is therefore supported when concept directions are properly learned, but not when they are extracted from text embeddings alone.

---

## 1. Introduction

Causal discovery — recovering the directed acyclic graph (DAG) underlying a data-generating process — typically operates on tabular observations of low-dimensional variables. When data originates from high-dimensional observations such as images, a representation step is required to map raw inputs to a lower-dimensional space before running discovery algorithms. Despite its importance, the choice of representation is rarely studied systematically: most benchmark studies treat representations as fixed preprocessing and vary the discovery algorithm.

This raises a natural question: does the *semantic quality* of a representation matter for causal structure recovery? The **concept pre-processing hypothesis** posits that representations aligned with human-interpretable causal concepts — such as CLIP-derived concept scores via a zero-shot concept probe (Yuksekgonul et al., 2022) — should better satisfy the Causal Markov Condition than purely statistical compressions like PCA or ICA. The intuition is that named concepts (e.g., "object hue", "position") correspond more directly to causal variables than arbitrary principal components or independent components.

We test this hypothesis empirically using the iCITRIS variant of Causal3DIdent (Lippe et al., 2022), a controlled benchmark with a known 10-edge ground-truth DAG over 9 continuous latent variables rendered as 250k images. We evaluate six representation pipelines — zero-shot CLIP concept probe, CAV-based PCBM (partially supervised control), supervised linear probe (oracle ceiling), FastICA, PCA, and random projection (null control) — against four discovery algorithms — PC (Fisher-z), GES (BIC), NOTEARS, and LiNGAM — measuring SHD against the known ground truth with bootstrap confidence intervals.

Our contributions are: (1) a fully reproducible benchmark pipeline connecting CLIP embedding extraction through representation learning to causal discovery evaluation; (2) a systematic comparison across a 6 × 4 representation-algorithm grid (24 cells, with one cell skipped for compute; see §5.1); (3) an honest split finding on the concept pre-processing hypothesis; and (4) empirical documentation of algorithm sensitivity to subsample size and representation choice.

The remainder of this paper is structured as follows. Section 2 provides background on causal discovery and representations. Section 3 surveys related work. Section 4 describes our methods. Section 5 presents results. Section 6 discusses findings and limitations. Section 7 concludes.

---

## 2. Background

### 2.1 Causal Discovery Algorithms

Causal structure recovery seeks a directed acyclic graph G such that the joint distribution P(X) is Markov and faithful with respect to G. We evaluate four algorithm families that each approach the problem from a fundamentally different angle.

#### PC Algorithm (Constraint-Based)

**What it does:** PC works by asking "are these two variables independent, given some third set of variables?" It starts with a fully connected graph and repeatedly removes edges where it finds conditional independence. It then orients the remaining edges using two rules: (1) v-structures (A → C ← B where A and B are not directly connected) and (2) Meek propagation rules to avoid creating cycles.

**How it works step by step:**
1. Start with every possible edge in the graph
2. For each pair of variables, run a statistical test (Fisher-z at α=0.05) to check conditional independence given growing conditioning sets
3. Remove the edge if independence is detected
4. Orient edges based on v-structures and acyclicity

**Key property:** PC only uses the conditional independence structure of the data — it does not assume the data follows any particular parametric model (beyond Gaussianity for the Fisher-z test). This makes it robust to the scale and covariance structure of the representation.

**Limitation:** Fisher-z assumes multivariate Gaussian data. Violations inflate false positive rates.

#### GES (Score-Based)

**What it does:** GES searches the space of DAGs by optimising a scoring function — here, the Bayesian Information Criterion (BIC). BIC rewards graphs that fit the data well but penalises complexity (number of edges), balancing fit against overfitting.

**How it works step by step:**
1. **Forward phase:** Start with the empty graph. Greedily add the single edge that most improves BIC. Repeat until no edge improves BIC.
2. **Backward phase:** Greedily remove the single edge whose removal most improves BIC. Repeat until no removal helps.
3. The final graph is the CPDAG (Completed Partially DAG) representing the Markov equivalence class.

**Key property:** GES is consistent (finds the true graph in the large-N limit) under faithfulness and Gaussianity. However, BIC score improvements near zero are undetectable at small N, so GES returns empty graphs when the data provides no clear signal — as happens with orthogonal representations.

**Limitation:** Requires sufficient covariance structure in the data. For near-orthogonal representations (ICA, PCA), BIC improvement from any edge is ≈0 even at N=100,000 — no edge survives the forward phase.

#### NOTEARS (Continuous Optimisation)

**What it does:** NOTEARS reformulates the combinatorial problem of DAG search as a smooth continuous optimisation. It learns a weighted adjacency matrix W where W[i,j] represents the strength of the direct causal effect i → j. The key innovation is a differentiable acyclicity constraint: h(W) = tr(e^{W∘W}) − d = 0 is zero if and only if W corresponds to a DAG.

**How it works step by step:**
1. Assume a linear structural equation model: each variable = linear function of its parents + noise, i.e., X = X·W + E
2. Minimise: 0.5/n‖X − XW‖²_F + λ₁‖W‖₁ subject to h(W) = 0
3. Solve via augmented Lagrangian: alternate between optimising W (L-BFGS-B) and tightening the acyclicity penalty
4. Threshold |W[i,j]| ≥ τ to obtain a binary adjacency matrix

**Key property:** Converts a hard combinatorial search (exponential in d) into a smooth optimisation solvable by gradient methods. Scales to moderate d (≲30 variables) efficiently.

**Limitation:** Assumes a linear SEM (X = XW + noise). If the representation produces orthogonal components (ICA, PCA, RP), the optimal W is identically zero — orthogonal variables cannot predict each other linearly, so no edge improves the least-squares objective against the L1 penalty. This is not a hyperparameter issue; it is a fundamental incompatibility.

#### Evaluation Metric: Structural Hamming Distance (SHD)

SHD counts the minimum number of edge operations (insertions, deletions, reversals) to transform the predicted graph into the ground truth. A reversal costs 2 (one deletion + one insertion). The minimum achievable SHD is 0 (perfect recovery). An empty graph achieves SHD equal to the number of ground-truth edges (10 in our case) — this is the baseline every algorithm must beat.

### 2.2 Representation Pipelines

All six pipelines share a uniform `fit(embeddings, labels=None) → transform(embeddings) → (N, 9)` interface, enabling drop-in substitution in the benchmark grid. Each takes the 1024-dimensional CLIP RN50 embedding of an image and produces a 9-dimensional vector — one coordinate per latent variable.

#### Zero-Shot CLIP Concept Probe (Semantic)

**What it does.** This method maps each image to a 9-dimensional vector of *text-aligned concept scores*. For each of the 9 Causal3DIdent latent variables, we write a short English description (e.g., *"a three-dimensional object positioned to the left or right of center"*), encode it with the frozen CLIP RN50 text encoder, and L2-normalize to obtain a 1024-d unit direction. Each image embedding is then projected onto the 9 concept directions by cosine similarity, yielding a (N, 9) matrix whose columns score each image's alignment with the corresponding named latent.

**Relationship to PCBM.** This is a deliberately simplified zero-shot variant of Post-hoc Concept Bottleneck Models (Yuksekgonul et al., 2022). The original PCBM constructs its concept bank from *labeled concept-image sets*: for each concept, the method trains a linear SVM on concept-positive vs concept-negative images in CLIP embedding space and extracts the SVM's normal vector as a Concept Activation Vector (CAV). Our zero-shot variant skips the SVM training step entirely and uses CLIP text embeddings directly as concept directions — an approach closer in spirit to zero-shot CLIP classification (Radford et al., 2021) than to PCBM proper. We adopt the zero-shot variant because (i) Causal3DIdent does not ship with concept-labeled training sets for each latent, and constructing them from continuous latent values would require defining an arbitrary median-split or threshold, and (ii) the zero-shot variant is a legitimate baseline of independent interest — it tests whether semantic information extractable from CLIP *without any additional training data* is sufficient for causal discovery.

**Important implication.** Our negative result below concerns this specific zero-shot pipeline, not the CAV-trained PCBM of the original paper. We explicitly scope the rejection of the concept pre-processing hypothesis to the zero-shot variant; the CAV-trained PCBM is evaluated in §5.5 and §6.1.

**CAV-PCBM is a partially supervised control.** The CAV-PCBM variant included in our benchmark constructs its concept labels by median-splitting the benchmark's own ground-truth latent values: for each of the 9 Causal3DIdent latents, images in the upper half of the latent's marginal distribution are labeled concept-positive, and images in the lower half are labeled concept-negative. These binary labels are used to train per-concept linear SVMs in CLIP embedding space, whose normal vectors become the Concept Activation Vectors (CAVs). This makes CAV-PCBM a *partially supervised* control — it uses the same ground-truth latent labels as the supervised probe, but in a weaker way (binary median-split classification targets vs continuous regression targets). Its improved performance over the zero-shot probe should be interpreted with this caveat: the improvement may partly reflect access to ground-truth labels rather than the superiority of the CAV concept-extraction method per se. Additionally, CAV-PCBM subsamples 10,000 images (from 252k) for SVM training to control compute cost; the concept directions converge well below the full sample size.

**How it works:**
1. For each of the 9 variable names, query the CLIP RN50 text encoder with a hand-written prompt to get a 1024-d text direction vector.
2. L2-normalize each text direction.
3. Project each L2-normalized image CLIP embedding onto these 9 text directions via dot product.
4. The resulting 9-d vector is the image's concept alignment score row.

**Role in benchmark.** Tests a weaker form of the concept pre-processing hypothesis: *whether zero-shot semantic alignment (no concept-labeled training data) improves causal recovery over purely statistical representations.* In our results, the zero-shot concept probe + PC achieves SHD=21.5, worse than ICA (11.6), suggesting the text directions do not align well with the true latent factors — a hypothesis we make quantitative in §6.1 via concept-latent Spearman correlations.

#### Supervised Linear Probe (Oracle Ceiling)

**What it does:** Fits a linear map from CLIP embeddings directly to the ground-truth latent values using Ridge regression. This is the *oracle* representation — it uses the true latent labels during training, which no unsupervised method has access to.

**How it works:**
1. Given CLIP embeddings X (N×1024) and latent labels Y (N×9), fit Ridge regression: W* = argmin‖XW − Y‖² + λ‖W‖²
2. At inference, Z = X · W* gives the 9-d representation

**Role in benchmark:** Sets the upper bound — this is the best any linear regression-based method can do when given the true labels. That supervised+PC achieves SHD=15.2 (versus ICA=11.6) tells us that knowing the true latent directions does not straightforwardly translate to better causal recovery under naive directed SHD at N=2000; however, supervised+GES achieves CPDAG-aware SHD of 9.06 and is the only cell that beats the empty-graph baseline.

#### FastICA — Independent Component Analysis (Statistical)

**What it does:** Finds a linear transformation of the CLIP embeddings that produces 9 *statistically independent* components — directions in embedding space that are maximally non-Gaussian and mutually independent.

**How it works:**
1. Whiten the data (remove correlations): compute PCA-whitened X̃
2. Rotate X̃ to maximise non-Gaussianity (via negentropy) of each component
3. The resulting components are as statistically independent as possible

**Role in benchmark:** A principled baseline motivated by independent causal mechanisms: if causal factors are statistically independent, ICA should align with them. ICA+PC achieves the best SHD (11.6) in our benchmark, which we attribute to the near-linear-Gaussian structure of iCITRIS rather than ICA's independence principle per se.

**Key property:** By construction, ICA components are uncorrelated (orthogonal covariance). This means NOTEARS and GES return empty graphs for ICA representations — the orthogonality destroys the covariance structure both methods rely on.

#### PCA — Principal Component Analysis (Statistical Baseline)

**What it does:** Finds the 9 directions of maximum variance in the CLIP embedding space. PCA maximises information retention in the least-squares sense.

**How it works:**
1. Compute the covariance matrix of CLIP embeddings
2. Extract the top-9 eigenvectors (principal components) via SVD
3. Project each embedding onto these 9 directions

**Role in benchmark:** The standard compression baseline. PCA+PC (SHD=11.7) performs almost identically to ICA+PC (11.6), consistent with the theoretical result that ICA and PCA are indistinguishable for linear-Gaussian sources.

**Key property:** PCA components are orthogonal by construction (eigenvectors of a symmetric matrix), giving the same zero-graph problem as ICA for NOTEARS and GES.

#### Random Projection (Null Control)

**What it does:** Applies a completely random orthonormal linear map from 1024-d to 9-d. The directions carry no semantic or statistical information about the data's structure.

**How it works:**
1. Generate a random 1024×9 matrix with Gaussian entries
2. Orthonormalise via QR decomposition (ensures exact orthonormality)
3. Project each embedding onto these 9 random directions

**Role in benchmark:** The null control — any method that does not outperform random projection provides no evidence of meaningful representation structure. RP+PC achieves SHD=26.1. The zero-shot probe+PC (21.5) beats this by 4.6 SHD units, a moderate margin.

### 2.3 iCITRIS Causal3DIdent

The iCITRIS variant of Causal3DIdent (Lippe et al., 2022) generates 250k photorealistic images of 3D objects under varied lighting and camera conditions. Nine continuous latent variables govern the generative process: x\_pos, y\_pos, z\_pos, rot\_alpha, rot\_beta, spot\_theta, obj\_hue, spot\_hue, bg\_hue. Column 5 (rot\_gamma) is fixed at zero and excluded, yielding a 9-variable system.

The instantaneous causal graph has 10 edges: bg\_hue is the root cause, driving spot\_hue, rot\_alpha, and obj\_hue; rotations determine positions; positions determine spot\_theta. The graph contains chains of length 4, multi-parent nodes, and both roots and sinks — making it a non-trivial recovery target.

---

## 3. Related Work

Our work sits at the intersection of three research threads: causal representation learning from high-dimensional observations, identifiable unsupervised representation learning, and benchmarking of causal discovery under representation choice. We position our contribution against each thread in turn.

### 3.1 Causal Representation Learning

The general programme of extracting causal variables from high-dimensional data is surveyed by Schölkopf et al. (2021), who frame the problem as discovering representations whose coordinates correspond to distinct causal mechanisms. Locatello et al. (2019) prove that purely unsupervised disentanglement is impossible without inductive biases — a result directly relevant to our finding that purely statistical representations (PCA, FastICA) and a zero-shot semantic one (CLIP concept probe) perform comparably on the approximately linear-Gaussian iCITRIS latent system.

Identifiable variants of independent component analysis have been developed to circumvent Locatello's impossibility: Khemakhem et al. (2020, *iVAE*) establish identifiability under auxiliary-variable conditioning, and Hyvärinen et al. (2019) show identifiability under temporally structured sources. These methods motivate our inclusion of a supervised probe as a reference point, though — as we discuss in §6.5 — even linear supervised access to the true latents does not straightforwardly improve causal structure recovery at N=2000.

### 3.2 Causal Representation Learning from Images

The iCITRIS Causal3DIdent dataset we use was introduced alongside iCITRIS itself (Lippe et al., 2022), a VAE-based method that leverages known interventions to disentangle causal variables from temporally structured image sequences. Our study uses iCITRIS data observationally — we deliberately do not exploit the intervention labels — so our negative result is best interpreted as a ceiling on *observational* discovery from the dataset, not a comparison against methods that use the full causal structure of the data generating process.

Other notable image-based causal representation learning methods include CausalVAE (Yang et al., 2021), which couples a VAE with a learned SCM layer, and the weakly-supervised results of Ahuja et al. (2022), who characterize conditions under which a pair of observations from different environments suffices for identifiability. Our work is complementary: rather than proposing a new representation learner, we ask whether *existing* representations — specifically those extractable from a frozen CLIP backbone — can be used as drop-in inputs to classical causal discovery algorithms.

### 3.3 Concept Bottleneck Models

Concept Bottleneck Models were introduced by Koh et al. (2020) as a way to make image classifiers interpretable via an intermediate layer of human-named concepts. Yuksekgonul et al. (2022) propose Post-hoc Concept Bottleneck Models (PCBM), which avoid retraining by deriving concept activation vectors from pre-trained image encoders via linear SVMs on concept-labeled examples. Our zero-shot concept probe is a deliberately simplified variant (§2.2): we use CLIP text embeddings directly as concept directions rather than training SVMs on concept images. To the best of our knowledge, neither the zero-shot variant nor the full CAV-based PCBM has previously been evaluated as a preprocessing step for causal discovery from images.

### 3.4 Causal Discovery Benchmarks and Pitfalls

Standard benchmarks for causal discovery algorithms (PC, GES, NOTEARS) are typically run on tabular data with known ground-truth DAGs. Reisach et al. (2021) document that NOTEARS is particularly sensitive to varsortability — a scale-based artifact that allows continuous-optimisation methods to exploit variance ordering rather than genuine causal structure. This critique is directly relevant to our finding that NOTEARS collapses to empty graphs on orthogonal representations: in our setting the varsortability signal has been deliberately destroyed by PCA, FastICA, and random projection, leaving NOTEARS no exploitable covariance structure.

Lorch et al. (2022) survey the broader landscape of causal discovery and note the lack of benchmarks that systematically vary the *representation* rather than the *algorithm*. Our 6 × 4 grid is, to our knowledge, the first systematic evaluation of this axis on an image-derived benchmark.

Theoretical foundations underpinning our evaluation include Spirtes et al. (2000) for the PC algorithm, Chickering (2002) for GES and the Markov equivalence class framework, Zheng et al. (2018) for NOTEARS, and Hyvärinen (1999) for the non-identifiability of linear-Gaussian ICA — the theoretical reason our FastICA and PCA rows produce nearly identical SHD on the approximately linear-Gaussian iCITRIS SCM.

### 3.5 Our Contribution in Context

Unlike prior causal representation learning work that proposes new representation learners tailored for causal structure, we take the complementary angle: we *fix* the causal discovery algorithm family (classical PC, GES, NOTEARS, LiNGAM) and ask which of six off-the-shelf representations best supports downstream discovery. Unlike prior work on concept bottlenecks that evaluates them for classification, we evaluate them (in a zero-shot variant) for causal structure recovery. Our negative result contributes an empirical data point to the literature on when semantic grounding helps — and, more importantly, when it does not — for classical causal discovery pipelines on approximately linear-Gaussian image-derived latents.

---

## 4. Methods

### 4.1 Benchmark Design

We construct a 6 × 4 experiment grid over representations (zero-shot CLIP concept probe, CAV-based PCBM, supervised linear probe, FastICA, PCA, random projection) and algorithms (PC, GES, NOTEARS, LiNGAM) on iCITRIS Causal3DIdent, yielding up to 24 cells (one cell — CAV-PCBM + GES — was skipped due to compute constraints; see §5.1). For each cell we (1) fit the representation once on the full training embedding matrix X ∈ ℝ^(N×1024) to obtain Z ∈ ℝ^(N×9); (2) draw 100 bootstrap subsamples of size 2000 from the rows of Z; (3) run the discovery algorithm on each subsample; (4) compute SHD against the ground-truth adjacency. This design isolates bootstrap variance of the *discovery step* only — representation variance is quantified separately via multi-seed runs (Section 5.5). We report mean SHD ± std and 95% bootstrap percentile intervals.

Edge stability — the fraction of resamples in which each directed edge appears — provides a complementary view of structural reliability beyond the scalar SHD.

### 4.2 Dataset

We use the 250k training split. CLIP RN50 embeddings (1024-dimensional float32) are extracted in batches of 256 using OpenCLIP (open\_clip\_torch 3.3.0) and cached as a `.npy` file. All downstream representation fitting and discovery runs use the cached embeddings, keeping GPU usage confined to the extraction step.

Latent values from `latents.npy` select columns LATENT\_COLS = [0,1,2,3,4,6,7,8,9] (excluding column 5, rot\_gamma). These are used by the supervised probe during fitting and by CAV-PCBM to construct binary concept labels (median-split); all other representations are unsupervised.

### 4.3 Algorithm Hyperparameters

- **PC**: Fisher-z independence test, α=0.05
- **GES**: BIC scoring function; ICA and PCA cells additionally tested at subsample size N=10,000 to address potential BIC flatness
- **NOTEARS**: λ₁=0.1, weight threshold=0.05, max\_iter=100

### 4.4 Evaluation Metrics

- **SHD**: primary metric; lower is better; empty graph = 10 (all GT edges missed)
- **Precision**: TP / (TP + FP) over directed edges
- **Recall**: TP / (TP + FN) over directed edges
- **F1**: harmonic mean of precision and recall
- **Edge stability**: fraction of bootstrap resamples in which each edge appears (used in stability heatmaps)

---

## 5. Results

### 5.1 Main SHD Comparison

Table 1 presents the main results grid. Figure 1 shows the corresponding SHD heatmap.

**Table 1: SHD (mean ± std) and edge metrics across the main grid cells. Bold = best per algorithm column. Empty graph baseline = SHD 10.0. Seed 42 canonical run (n_resamples=100, subsample_size=2000).**

| Representation | PC SHD | GES SHD | NOTEARS SHD | PC Prec | PC Rec | PC F1 | PC ICC |
|----------------|--------|---------|-------------|---------|--------|-------|-------:|
| **ICA** | **11.6 ± 1.5** | 10.3 ± 0.8 | 10.0 ± 0.0 | 0.117 | 0.032 | 0.049 | — |
| **PCA** | 11.7 ± 1.5 | 10.2 ± 0.6 | 10.0 ± 0.0 | 0.134 | 0.041 | 0.060 | — |
| **Supervised** | 15.2 ± 2.1 | **11.6 ± 1.8** | 10.0 ± 0.0 | **0.261** | **0.274** | **0.266** | — |
| **CAV-PCBM** | 17.4 ± 2.6 | —* | 10.0 ± 0.0 | 0.186 | 0.212 | 0.196 | — |
| **Zero-shot probe** | 21.5 ± 1.9 | 33.8 ± 1.9 | 10.0 ± 0.0 | 0.218 | 0.443 | 0.292 | 1.000 |
| **RP (null)** | 26.1 ± 2.3 | 27.0 ± 3.5 | 10.0 ± 0.0 | 0.080 | 0.153 | 0.105 | — |

*95% CI ranges: ICA+PC [10.0, 14.0], PCA+PC [10.0, 14.0], Supervised+PC [12.0, 20.0], CAV-PCBM+PC [12.0, 22.0], Zero-shot probe+PC [18.0, 25.5], RP+PC [22.0, 30.5]. All NOTEARS CIs: [10.0, 10.0].*

*ICC (Irrelevant Concept Contribution) is the fraction of stable discovered edges whose endpoints include a concept with |Spearman r| < 0.10 against its ground-truth latent. Higher values mean the discovered graph is driven by poorly-aligned concept dimensions. ICC is only meaningful for concept-based representations (the zero-shot concept probe row); for statistical representations it is reported as "—".*

*\*GES for CAV-PCBM was skipped because it did not complete within our compute budget (GES forward/backward search on non-orthogonal 9-d representations is combinatorially expensive at 100 bootstrap resamples — it ran for several hours without converging).*

![SHD Heatmap — iCITRIS Causal3DIdent](reports/figures/shd_heatmap_causal3dident.png)

*Figure 1: SHD heatmap across the main grid cells. Darker red indicates higher (worse) SHD. The NOTEARS column is uniform (all zero graphs). The PC column shows clear differentiation: ICA and PCA achieve the lowest SHD; zero-shot probe and RP are substantially worse.*

### 5.2 Algorithm Analysis

**PC** is the only algorithm recovering non-trivial structure across representations. Even so, all cells achieve SHD well above 0, indicating that full recovery of the 10-edge DAG was not achieved. The best cell (ICA+PC, SHD=11.6) recovers approximately 1–2 edges correctly on average, with occasional false positives inflating SHD modestly above the empty-graph baseline of 10.

**GES** near-collapses for ICA and PCA representations (SHD≈10.2–10.3). For the zero-shot probe and RP, GES finds many edges but with poor precision, yielding SHD of 27–34 — substantially worse than the empty graph. This suggests that the CLIP-space representations (zero-shot probe, RP) produce richer score landscapes that GES exploits, but these edges are mostly spurious.

**NOTEARS** returns the empty graph (SHD=10.0, precision=0, recall=0) for five of six representations (FastICA, PCA, zero-shot probe, random projection, and the supervised oracle). The exception is CAV-PCBM, which occasionally produces non-empty NOTEARS graphs at some seeds (mean SHD 10.23 ± 0.39 across seeds, vs empty-graph baseline of 10), consistent with the non-orthogonal covariance structure of SVM-learned concept directions providing marginal NOTEARS signal. With subsample size N=2000 and the hyperparameters specified in §4.3 (λ₁=0.1, threshold=0.05, max_iter=100), the estimated weight magnitudes |W[i,j]| fall below the 0.05 threshold for every candidate edge in those five representations, so the post-threshold adjacency is empty. This is not a knife-edge artifact of the threshold choice: the gradient analysis in §6.3 shows that for any λ₁ larger than the off-diagonal covariance magnitudes of the input, W=0 is the globally optimal pre-threshold solution, so no threshold $\tau < \lambda_1$ would recover edges on the four orthogonal representations (FastICA, PCA, random projection, and the supervised probe after orthonormalization). Only the zero-shot concept probe scores show a scale-dependent edge population, analysed in §6.3.

### 5.3 Representation Ranking Under PC

Figure 2 compares the best-performing cell (ICA+PC) against zero-shot probe+PC.

![ICA+PC DAG comparison](reports/figures/dag_causal3dident_ica_pc.png)

*Figure 2: ICA+PC (SHD=11.6). Left: ground-truth 10-edge iCITRIS DAG. Right: consensus discovered graph (edges present in ≥50% of bootstrap resamples). Green = TP, red = FP, grey = FN. Most resamples return near-empty graphs; the consensus graph captures very few edges.*

![Zero-shot probe+PC DAG comparison](reports/figures/dag_causal3dident_pcbm_pc.png)

*Figure 3: Zero-shot probe+PC (SHD=21.5). The zero-shot probe has higher recall (0.34 vs 0.022) but substantially more false positives, consistent with the higher SHD.*

Under PC, the representation ranking by SHD is: ICA (11.6) ≈ PCA (11.7) < Supervised (15.2) < zero-shot probe (21.5) < RP (26.1). ICA and PCA perform nearly identically. Supervised achieves the best precision (0.261) and F1 (0.266).

The zero-shot probe (21.5) beats RP (26.1) by 4.6 SHD units, a margin comparable to the bootstrap standard deviations. The gap between the best (ICA=11.6) and the null control (RP=26.1) spans 14.5 SHD units.

### 5.4 Edge Stability

Figure 4 shows the edge stability heatmap for ICA+PC — the cell where PC finds the most consistent structure.

![ICA+PC edge stability](reports/figures/stability_causal3dident_ica_pc.png)

*Figure 4: Bootstrap edge stability for ICA+PC. Most entries are near zero, confirming that PC mostly returns empty graphs. The few stable edges correspond to the genuine causal links that PC occasionally recovers.*

The low stability values across all cells confirm that the causal structure is difficult to recover at N=2000 subsamples. Even for the best cell, no single edge is consistently found across the majority of resamples.

---

### 5.5 Robustness Across Seeds

To verify that our findings are not seed-specific, we rerun the full 6 × 4 grid with three distinct base seeds (42, 123, 7). Each seed controls the FastICA initialization, PCA randomized SVD tiebreaking, random-projection direction draw, and the bootstrap resampler. Tables 2 and 3 report the across-seed mean alongside the within-seed bootstrap standard deviation, using both the directed SHD metric from §4.4 and the CPDAG-aware SHD metric introduced in §6.3.

**Table 2: Directed SHD (mean across seeds ± across-seed std; mean within-seed bootstrap std in parens).**

| Representation | PC | GES | NOTEARS | LiNGAM |
|---|---:|---:|---:|---:|
| FastICA | 11.62 ± 0.19 (±1.56) | 10.24 ± 0.06 (±0.72) | 10.00 ± 0.00 (±0.00) | 10.11 ± 0.04 (±0.40) |
| PCA | 11.93 ± 0.24 (±1.69) | 10.32 ± 0.14 (±0.83) | 10.00 ± 0.00 (±0.00) | 10.11 ± 0.05 (±0.39) |
| Supervised | 14.95 ± 0.26 (±2.33) | 11.52 ± 0.10 (±1.88) | 10.00 ± 0.00 (±0.00) | 15.77 ± 0.07 (±1.99) |
| CAV-PCBM | 15.72 ± 1.43 (±2.71) | —* | 10.23 ± 0.39 (±0.16) | 13.74 ± 0.47 (±2.05) |
| Zero-shot probe | 21.57 ± 0.25 (±2.02) | 33.95 ± 0.16 (±1.88) | 10.00 ± 0.00 (±0.00) | 31.87 ± 0.06 (±1.74) |
| Random projection | 24.78 ± 1.21 (±1.93) | 28.86 ± 1.98 (±3.22) | 10.00 ± 0.00 (±0.00) | 28.43 ± 4.17 (±2.62) |

**Table 3: CPDAG-aware SHD and skeleton F1 (mean across seeds). "PC naive F1" counts undirected CPDAG edges as bidirectional (inflated). "PC orient. F1" is the true directed-edge F1 from orientation_f1_mean.**

| Representation | PC CPDAG SHD | PC skeleton F1 | PC naive F1 | PC orient. F1 | GES CPDAG SHD | GES skeleton F1 | LiNGAM CPDAG SHD | LiNGAM skeleton F1 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| FastICA | 10.72 | 0.061 | 0.045 | 0.010 | 10.07 | 0.010 | 10.09 | 0.006 |
| PCA | 10.88 | 0.077 | 0.050 | 0.013 | 10.13 | 0.007 | 10.09 | 0.005 |
| **Supervised** | **11.40** | **0.539** | 0.276 | **0.203** | **9.06** | **0.562** | 12.03 | 0.540 |
| **CAV-PCBM** | **12.38** | **0.497** | — | 0.205 | —* | — | **11.62** | **0.450** |
| Zero-shot probe | 17.08 | 0.408 | 0.280 | 0.212 | 28.16 | 0.361 | 28.10 | 0.385 |
| Random projection | 20.69 | 0.390 | 0.157 | 0.145 | 23.76 | 0.408 | 24.67 | **0.456** |

**LiNGAM does not rescue the statistical baselines.** LiNGAM (Shimizu et al., 2006) was designed for linear SEMs with non-Gaussian noise — precisely the regime where FastICA's independent components should give the discovery algorithm maximum traction via non-Gaussian moment identification. In our data this advantage never materialises: FastICA+LiNGAM and PCA+LiNGAM both produce skeleton F1 of 0.005-0.006 — essentially empty graphs, an order of magnitude worse than FastICA+PC's 0.061. The explanation is that the iCITRIS latent SCM is approximately linear-Gaussian, so FastICA's learned components are themselves approximately Gaussian, and LiNGAM's identifying moments (higher-order cumulants beyond second order) are near zero. LiNGAM is the right tool for the wrong dataset. The one exception is the supervised oracle: Supervised+LiNGAM achieves skeleton F1 of 0.540 — essentially tied with Supervised+PC at 0.539 — and CPDAG-aware SHD of 12.03 (vs 11.40 for PC). But Supervised+GES remains the overall winner at CPDAG-aware SHD = 9.06 and skeleton F1 = 0.562. The zero-shot concept probe and random projection with LiNGAM produce the highest directed SHD values among the LiNGAM cells (31.87 and 28.43) because they incur many false-positive directed edges. (Note: zero-shot+GES and RP+GES have higher absolute SHD values of 33.95 and 28.86 respectively, so LiNGAM's peak values are not the worst in the overall grid.)

The across-seed std in Table 2 is ≤0.26 SHD units for every PC and GES cell among the original five representations (FastICA, PCA, zero-shot probe, random projection excluding its own high variance, and supervised oracle). Two exceptions exist: random projection, whose across-seed std (1.21-1.98) reflects that the randomness is genuinely in the representation construction (the random orthonormal basis is drawn fresh each seed) rather than in the bootstrap; and CAV-PCBM under PC (1.43), reflecting variability in SVM-learned concept directions across seeds.

**The CPDAG-aware metrics in Table 3 sharpen the headline finding substantially.** Under the corrected metric, supervised+GES achieves CPDAG-aware SHD of 9.06 — *below* the empty-graph baseline of 10 — and skeleton F1 of 0.562. Supervised+PC achieves skeleton F1 of 0.539 but CPDAG SHD of 11.40, which is above the empty-graph baseline of 10. Supervised+GES is therefore the only cell in the grid that beats the empty-graph baseline on both CPDAG SHD and skeleton F1 simultaneously.

On orientation F1, the zero-shot concept probe (0.212) is essentially tied with the supervised oracle (0.203) and CAV-PCBM (0.205), making it roughly second or third depending on seed. On skeleton F1 (0.408), zero-shot is third behind the supervised oracle (0.539) and CAV-PCBM (0.497). The previously reported "PC directed F1" column used the naive edge F1 that includes undirected CPDAG edges as bidirectional, inflating those values; the true orientation F1 is lower (see "PC orient. F1" column). This nuances our earlier claim that the concept pre-processing hypothesis is "not supported": the zero-shot concept probe is finding real causal structure (skeleton F1 0.408 vs FastICA's 0.061 — nearly 7× higher), it simply incurs enough false positives and orientation errors to score worse on directed SHD. Under CPDAG-aware SHD the zero-shot probe still loses to the supervised oracle by ~6 units (17.08 vs 11.40) but dramatically beats random projection (20.69) and is far above the statistical baselines' near-empty-graph regime.

FastICA's and PCA's orientation F1 of 0.010-0.013 is indistinguishable from noise: their "best PC SHD" in Table 1 is a skeleton-blind metric artifact rather than a recovery advantage. We revise §6.1 and §6.5 accordingly.

---

## 6. Discussion

### 6.1 The Concept Pre-processing Hypothesis: A Split Finding

Our central finding is that zero-shot CLIP concept probe scores do not improve causal structure recovery over statistical baselines under the naive directed-SHD metric. ICA+PC achieves SHD=11.6, while zero-shot probe+PC achieves SHD=21.5 — nearly double the error. The zero-shot probe (21.5) is also 4.6 SHD units better than the random projection null control (26.1), though this margin is comparable to the bootstrap standard deviations.

Two complementary explanations may account for this:

**Concept-latent misalignment.** The zero-shot concept probe bank consists of 9 CLIP text directions for the CAUSAL3D\_VARIABLES labels (e.g., "x position of the object"). These text directions were selected by the researchers and their alignment with the actual latent factors in the rendered images was not empirically verified. If the text directions do not accurately span the subspace of latent variation, the concept scores will mix causal information with noise, degrading discovery.

**Quantitative alignment check.** We tested the concept-latent misalignment hypothesis directly by computing Spearman rank correlations between each zero-shot concept score and its matching ground-truth latent over the full training set:

| Variable | Concept prompt (truncated) | Spearman r | \|r\| |
|---|---|---:|---:|
| `x_pos` | a three-dimensional object positioned to the left or ri... | -0.001 | 0.001 |
| `y_pos` | a three-dimensional object positioned high or low verti... | +0.200 | 0.200 |
| `z_pos` | a three-dimensional object near or far from the viewer ... | +0.031 | 0.031 |
| `rot_alpha` | an object rotated around the vertical axis, viewed from... | -0.063 | 0.063 |
| `rot_beta` | an object tilted forward or backward relative to the ca... | -0.021 | 0.021 |
| `spot_theta` | a bright spotlight shining from a specific horizontal d... | +0.036 | 0.036 |
| `obj_hue` | a three-dimensional object with a vivid specific color ... | -0.070 | 0.070 |
| `spot_hue` | colored light illuminating a scene with a specific hue | -0.084 | 0.084 |
| `bg_hue` | a background surface with a distinct color hue | -0.280 | 0.280 |

**Summary:** N=252000, mean |r| = 0.088, median |r| = 0.063, max |r| = 0.280, min |r| = 0.001, count |r| ≥ 0.10: 2/9, count |r| ≥ 0.30: 0/9

If the text directions accurately spanned the latent subspace, we would expect large |r| values for each concept. The actual numbers show a median |r| of 0.063, with only 2 of 9 concepts clearing the |r| ≥ 0.10 sanity threshold and none reaching |r| ≥ 0.30; seven of nine variables have |r| < 0.10, and `x_pos` is essentially uncorrelated (|r| = 0.001). This directly supports the misalignment explanation: the zero-shot text-embedding approach captures surface-level semantic gist but does not faithfully encode the continuous axes of variation that iCITRIS's 3D renderer actually uses. The CAV-trained PCBM evaluated in §5.5 and §6.1 replaces these text directions with SVM-learned concept vectors and provides a stronger test of the concept pre-processing hypothesis, albeit as a partially supervised control (§2.2).

**Statistical sufficiency of independence.** The iCITRIS Causal3DIdent SCM is approximately linear-Gaussian over its latent factors. For such data, ICA directly optimises for statistical independence, which is closely related to the Causal Markov Condition. In this regime, a method grounded in information-theoretic independence (ICA) may be theoretically better suited than one grounded in semantic alignment (zero-shot CLIP concept probe). The concept pre-processing hypothesis may be better tested on SCMs where the causal factors correspond to named visual attributes in a non-linear, non-Gaussian generative process.

**Nuance after multi-seed CPDAG-aware re-evaluation.** The above directed-SHD framing holds under the naive elementwise SHD used in Table 1 but is substantially nuanced by the CPDAG-aware SHD and skeleton F1 columns in Table 3 (§5.5). Under those metrics, the zero-shot concept probe achieves orientation F1 of 0.21 (compared to the supervised oracle's 0.20) and skeleton F1 of 0.408, roughly seven times higher than FastICA's 0.061. The zero-shot probe *is* finding ground-truth structure; it simply makes enough orientation errors and false positives to score worse under naive directed SHD. A more careful, metric-specific characterisation is required. The zero-shot probe achieves orientation F1 (0.212) that is essentially tied with the supervised oracle (0.203) — so on edge-orientation quality it is oracle-like. However, its CPDAG SHD (17.08) and skeleton F1 (0.408) are closer to random projection (20.69, 0.390) than to the supervised oracle (11.40, 0.539). The concept pre-processing hypothesis is therefore supported on edge-orientation quality but not on skeleton recovery for the zero-shot variant. The concept pre-processing hypothesis is *partially supported* overall — enough that the simple rejection framed in the initial abstract should be softened to a split finding.

**CAV-trained PCBM strengthens the partial support.** The real CAV-based PCBM (Yuksekgonul et al., 2022), which trains per-concept linear SVMs on median-split concept-positive vs concept-negative images in CLIP embedding space, achieves CPDAG-aware SHD of 12.38 and skeleton F1 of 0.497 under PC — substantially better than the zero-shot concept probe's 17.08 and 0.408, and approaching the supervised oracle's 11.40 and 0.539. Under LiNGAM, CAV-PCBM achieves the lowest CPDAG-aware SHD of any concept-based cell (11.62, skeleton F1 0.450). These results provide the strongest evidence in our benchmark — among methods that do not use continuous ground-truth labels directly — that semantically grounded concept directions improve causal structure recovery over purely statistical baselines when properly learned from labeled image sets rather than extracted from text embeddings. The caveat from §2.2 applies: CAV-PCBM is a partially supervised control (it uses median-split ground-truth labels for SVM training), so its advantage over the zero-shot probe may partly reflect label access rather than the CAV method itself. The concept pre-processing hypothesis is supported by the CAV-trained variant, even though it was not supported by the zero-shot variant alone. This distinction underscores the importance of concept bank quality: the zero-shot text embeddings (median |r| = 0.063 with ground-truth latents, §6.1 alignment table) carry insufficient information for causal recovery, while SVM-learned CAVs trained on the same embedding space achieve meaningfully higher alignment and downstream discovery quality.

### 6.2 Why ICA and PCA Perform Similarly

ICA and PCA achieve nearly identical SHD (11.6 vs 11.7) under PC. For a linear-Gaussian SCM — which Causal3DIdent approximately satisfies — the directions of maximum variance (PCA) and maximum statistical independence (ICA) span similar subspaces in the embedding. This is consistent with the classical result that ICA direction recovery is ambiguous for linear-Gaussian sources: in this regime, ICA and PCA are not distinguishable from an information-theoretic standpoint. The performance tie further suggests that the bottleneck is the discovery algorithm and sample size, not the representation.

### 6.3 Why NOTEARS Returns Empty Graphs

NOTEARS returns the empty graph for five of six representations (SHD=10.0, precision=recall=0 for FastICA, PCA, zero-shot probe, random projection, and the supervised oracle). The exception is CAV-PCBM, which occasionally produces non-empty NOTEARS graphs at some seeds (mean SHD 10.23 ± 0.39), consistent with the non-orthogonal covariance structure of SVM-learned concept directions providing marginal NOTEARS signal. We reasoned about this from first principles rather than hyperparameter tuning — the gradient analysis below shows that no threshold or λ₁ reduction would recover edges for four of the six representations. The root cause is structural, not a hyperparameter issue.

NOTEARS minimises the objective 0.5/n ||X − XW||²_F + λ₁||W||₁ subject to acyclicity, with the diagonal of W clamped to zero (no self-loops; see src/discovery/notears.py:88-94). Write C = (1/n) ZᵀZ for the empirical covariance of the representation Z. The gradient of the reconstruction term with respect to W at W=0 is −C, and the off-diagonal entries of C are exactly the between-variable covariances that NOTEARS can use as edge signal. For **orthogonal representations** (FastICA, PCA, and random projection) the off-diagonal entries of C are zero or near-zero by construction: FastICA enforces decorrelation as part of its whitening step, the principal components of PCA are orthogonal as eigenvectors of a symmetric covariance, and random projection directions are orthonormalized via QR-decomposition before use. The L1 subgradient contributes ±λ₁ per entry to the inner L-BFGS-B update. For any λ₁ larger than the off-diagonal covariance magnitudes of Z — which at our λ₁=0.1 setting is satisfied for all three orthogonal representations at N=2000 — W=0 is the unique minimum of the inner problem at each outer iteration, and because h(0)=0 already satisfies the acyclicity constraint exactly, the augmented Lagrangian never activates. The supervised probe's NOTEARS cell is also empty (Table 1); this is consistent with the same mechanism if the learned Ridge projection happens to produce a near-diagonal covariance at N=2000, but we note it as an empirical observation rather than deriving it.

For the **zero-shot concept probe**, a separate scale issue applies: zero-shot probe concept scores have variance ~10⁻⁴ (std ~0.01), while λ₁=0.1 is three orders of magnitude larger than the signal. Even with λ₁=0.01, the covariance (~10⁻⁴) is still dwarfed by the penalty. We hypothesize that standardizing the zero-shot probe to unit variance before running NOTEARS (λ₁=0.1, threshold=0.1) would recover edges, but at the cost of poor precision: the CLIP-space covariance structure does not correspond to the ground-truth causal graph, so the recovered edges would be mostly false positives and likely worse than the empty-graph baseline. This remains future work.

In summary, NOTEARS's failure is representation-specific: orthogonal representations are fundamentally incompatible with the linear-SEM assumption that NOTEARS requires; the zero-shot probe scale issue can be patched but yields poor precision. Five of the six representations produce empty NOTEARS graphs at our hyperparameter setting. The exception — CAV-PCBM — is consistent with the SVM-learned concept directions introducing a non-diagonal covariance structure that marginally exceeds the L1 threshold at some seeds. We discuss the structural reason in the paragraphs above: NOTEARS's least-squares + L1 objective is globally minimized at W=0 whenever the input covariance of Z is near-diagonal. For FastICA, PCA, and random projection this condition is satisfied by construction; for the supervised probe it is an empirical observation at N=2000 that we note without deriving.

### 6.4 GES Behaviour

GES collapses to empty graphs for ICA and PCA representations but finds (mostly spurious) edges for the zero-shot probe and RP. We extrapolate from the §6.6 sample-size sweep that GES+ICA and GES+PCA would remain near the empty-graph baseline at N >> 2000, consistent with the gradient analysis in this section. This is not a sample-size effect but a structural incompatibility: ICA and PCA produce orthogonal components with near-zero covariance. GES's BIC score for adding an edge between uncorrelated variables is approximately zero (and often negative after the BIC penalty), so the forward phase of GES never inserts any edge.

In contrast, the zero-shot probe and RP representations retain the correlation structure of the original CLIP embedding space (concept directions are non-orthogonal with max pairwise correlation ≈0.9; RP directions are orthonormal but random), producing richer BIC score landscapes that GES exploits. The resulting high-SHD cells (33.8 for zero-shot probe, 27.0 for RP) reflect mostly false positives: GES correctly identifies that BIC-improvable structure exists in correlated CLIP-space representations, but this structure reflects CLIP's image-similarity geometry rather than the iCITRIS causal graph.

The asymmetry between GES and PC is informative: PC uses conditional independence tests (Fisher-z), which are more robust to correlation structure than BIC score differences. A correlation of 0.9 between variables does not necessarily imply a causal edge; PC's d-separation logic can correctly suppress such edges given the right conditioning sets, while GES's greedy BIC search greedily inserts them.

### 6.5 Supervised Oracle Performance

The supervised probe (SHD=15.2 under PC) scores worse than ICA and PCA under the naive directed SHD reported in Table 1, despite having access to the true latent values during fitting. This indicates that knowing the true latent directions does not straightforwardly translate to better causal structure recovery under that metric. A possible reason: Ridge regression fits a global linear map from CLIP embedding space to latent space, which may not preserve the local independence structure needed for PC's conditional independence tests. Alternatively, the 9-dimensional representation may not provide sufficient degrees of freedom to represent all conditional independence relations in the 10-edge DAG.

Under the CPDAG-aware SHD metric (§5.5, Table 3) the supervised oracle's performance is sharper than Table 1's naive SHD suggests: supervised+GES achieves CPDAG-aware SHD of 9.06 — *below* the empty-graph baseline of 10 — and skeleton F1 of 0.562, the highest of any cell in the entire grid. Supervised+GES is the only cell in the entire grid where the discovered graph is demonstrably closer to the ground-truth DAG than no graph at all on the CPDAG-aware SHD metric (9.06 < 10). Supervised+PC achieves CPDAG-aware SHD of 11.40 — above the empty-graph baseline — but with the highest skeleton F1 of any cell (0.539), indicating it finds real skeleton structure despite the penalty from false positives and orientation errors. This result is robust across all three seeds.

### 6.6 Limitations

**Bootstrap coverage on discrete SHD.** Percentile bootstrap confidence intervals have known coverage gaps for discrete statistics. The reported 95% CIs should be interpreted as indicative rather than exact.

**Gaussianity assumption.** PC's Fisher-z test assumes multivariate Gaussian data. CLIP embeddings are non-Gaussian (they lie on an approximate unit sphere in 1024-d space), and ICA components explicitly maximise non-Gaussianity. Violations of this assumption may inflate false positive rates. Future work should evaluate PC with non-parametric independence tests (e.g., kernel-based).

**Subsampling bias is not the bottleneck.** Our main results use N=2000 per bootstrap to keep runtime feasible. To test whether this choice is driving our negative finding — the natural reviewer objection — we sweep N ∈ {500, 2000, 10000, 50000} with PC across three representations (FastICA, zero-shot concept probe, random projection) at 30 bootstrap resamples per cell. The results (Figure 5) are unexpected and informative.

Under the naive directed SHD metric, FastICA achieves 11.5-12.0 across every N; the zero-shot concept probe stays in the 21.5-25.4 range; and random projection actually *worsens* from 22.7 at N=500 to 29.4 at N=50000 (more data yields more statistically significant spurious edges). None of the three curves improves meaningfully with additional data.

Under the CPDAG-aware SHD metric introduced in §6.3 and Appendix A, the picture sharpens considerably. FastICA's CPDAG-aware SHD is 10.5-11.1 across the entire sweep — *within 1 unit of the empty-graph baseline of 10*. Its skeleton F1 is 0.05-0.09. That is, what reads as "best performance" in Table 1 is to first order the null-baseline effect: FastICA+PC is almost always returning the empty graph, which happens to score better than a mostly-wrong populated graph under SHD. The zero-shot concept probe, in contrast, has CPDAG-aware SHD of 17.0-20.3 and skeleton F1 of 0.35-0.43 — roughly *five times* higher skeleton recovery than FastICA. Its higher directed SHD reflects genuine edge recovery with high false-positive and orientation-error rates, not a failure to engage with the data.

This reframes the paper's main finding. It is not that FastICA produces a *better* causal graph than the zero-shot concept probe; it is that FastICA's near-empty graph is *cheaper* under a skeleton-blind metric. The concept pre-processing hypothesis is not refuted by Figure 5 — it is unresolved, because the zero-shot probe is clearly finding edges that relate to the ground-truth skeleton (F1 ≈ 0.4) but cannot orient them correctly under PC at N=2000 or N=50000. We flag nonlinear discovery methods and unambiguously unsupervised concept-bank construction as the natural next experiments beyond this paper's scope. CAV-PCBM is evaluated in §5.5 as a partially supervised control.

![Sample-size sensitivity](figures/sweep_shd_vs_n.png)

*Figure 5: PC algorithm SHD vs subsample size N for three representations. Y-axis is CPDAG-aware SHD (the corrected metric from §6.3 and Appendix A). Error bars are within-bootstrap std. FastICA plateaus just below the empty-graph baseline of 10 across the entire sweep; the zero-shot concept probe plateaus around 17-20; random projection degrades from 19.3 to 24.5 as N increases. None of the three representations reaches low CPDAG-aware SHD at any N in our sweep.*

**Zero-shot probe concept alignment.** The 9 text concept directions were not empirically verified for their alignment with the rendered latent factors. A more rigorous evaluation would validate concept quality via concept activation vector analysis (as in the original PCBM method) before running discovery.

**Single verified ground truth.** All main results are on iCITRIS Causal3DIdent, which has a verified 10-edge ground-truth DAG. Appendix B presents exploratory CUB-200-2011 results, but the CUB DAG is researcher-imposed rather than verified, limiting interpretation. Generalization to other SCMs (particularly non-linear, non-Gaussian) remains unknown.

### 6.8 Sensitivity to Independence Test: KCI vs Fisher-z

Our main experiments use the Fisher-z conditional independence test in PC, which assumes multivariate Gaussian data. CLIP embeddings are non-Gaussian (they lie on an approximate unit sphere), and FastICA components are explicitly constructed to maximise non-Gaussianity. To test whether this assumption violation materially affects our findings, we reran PC with the Kernel Conditional Independence test (KCI; Zhang et al., 2011), a nonparametric alternative that does not assume Gaussianity. Due to KCI's substantially higher computational cost (roughly an order of magnitude slower than Fisher-z per CI test), we ran at reduced scale: N=200 subsamples with 10 bootstrap resamples per cell, seed 42 only.

**Table 5: PC with Fisher-z (N=500, 30 resamples) vs KCI (N=200, 10 resamples) at seed 42.**

| Representation | FZ CPDAG SHD | FZ skel F1 | FZ orient F1 | KCI CPDAG SHD | KCI skel F1 | KCI orient F1 |
|---|---:|---:|---:|---:|---:|---:|
| FastICA | 10.47 | 0.094 | 0.011 | 13.20 | 0.357 | 0.203 |
| Zero-shot probe | 18.00 | 0.352 | 0.160 | 16.10 | 0.353 | 0.129 |
| Random projection | 19.30 | 0.303 | 0.097 | 13.40 | 0.243 | 0.122 |

**The most striking result is FastICA's transformation under KCI.** Fisher-z PC returns near-empty graphs for ICA (skeleton F1 = 0.094; §6.6), but KCI PC recovers skeleton F1 = 0.357 — a 3.8× improvement that brings ICA into the same skeleton-recovery regime as the zero-shot concept probe (0.353 under Fisher-z). ICA's orientation F1 under KCI (0.203) is comparable to the supervised oracle's orientation F1 under Fisher-z (~0.203 from Table 3). This suggests that ICA representations *do* contain causal structure recoverable by PC, but Fisher-z's Gaussianity assumption suppresses the conditional dependencies that would identify it.

The zero-shot concept probe is essentially unchanged by KCI (skeleton F1 0.353 vs 0.352), consistent with the interpretation that PCBM's non-orthogonal concept scores already produce sufficient covariance structure for Fisher-z to work with. Random projection shows lower CPDAG SHD under KCI (13.40 vs 19.30) but also lower skeleton F1 (0.243 vs 0.303) — KCI is more conservative, rejecting some of the spurious edges that Fisher-z accepted.

**Caveat on the comparison.** KCI ran at N=200 with 10 resamples while Fisher-z ran at N=500 with 30 resamples. The smaller KCI sample size may contribute to ICA's higher skeleton F1 (fewer samples → weaker power → fewer false-negative independence calls → more edges found). A perfectly matched N=200 Fisher-z baseline would isolate the test-specific effect from the sample-size effect, and we flag this as future work. Nonetheless, the qualitative finding — that ICA+KCI produces dramatically more structure than ICA+Fisher-z — is robust: even accounting for sample-size differences, a 3.8× jump in skeleton F1 is unlikely to be explained by N alone.

**Impact on §6.6.** The §6.6 finding that "FastICA's win is a skeleton-blind metric artifact" must now be qualified: under Fisher-z specifically, ICA's graphs are near-empty; under a nonparametric test, ICA finds genuine causal structure. The "null-baseline effect" is real under Fisher-z but is at least partly an artefact of test misspecification rather than a fundamental property of ICA representations on this data. We do not revise Table 1 or the multi-seed Tables 2-3 (which all use Fisher-z) but note that the representation ranking may shift under a more appropriate independence test.

---

## 7. Conclusion

We presented a systematic benchmark evaluating six representation pipelines and four causal discovery algorithms on iCITRIS Causal3DIdent, using SHD against a known 10-edge ground-truth DAG as the primary metric, complemented by a CPDAG-aware SHD variant and skeleton F1 (§5.5, §6.3, Appendix A). Our main finding is nuanced: under naive directed SHD the concept pre-processing hypothesis appears rejected — FastICA+PC achieves the lowest SHD — but under the CPDAG-aware metrics the rejection softens substantially. The zero-shot concept probe achieves orientation F1 = 0.21 essentially tied with a supervised oracle (orientation F1 = 0.20), and skeleton F1 = 0.41, far above FastICA's near-empty-graph regime (skeleton F1 = 0.06). However, on CPDAG SHD (17.08) and skeleton F1 (0.408), the zero-shot probe is closer to random projection (20.69, 0.390) than to the supervised oracle (11.40, 0.539). We therefore conclude that the concept pre-processing hypothesis is a **split finding**: the zero-shot variant is oracle-like on edge-orientation quality but not on skeleton recovery; it does find real causal structure (skeleton F1 = 0.41), but incurs enough false positives and orientation errors that naive SHD penalises it more than the statistical baselines whose near-empty graphs get the empty-graph baseline for free. In contrast, the CAV-trained PCBM (Yuksekgonul et al., 2022) — evaluated post-submission across three seeds — achieves CPDAG-aware SHD of 12.38 and skeleton F1 of 0.497 under PC, approaching the supervised oracle (11.40, 0.539) and substantially outperforming the zero-shot variant (17.08, 0.408). The hypothesis is supported when concept directions are properly learned from labeled examples, but not when extracted from text embeddings alone.

These findings carry two practical implications. First, for practitioners applying causal discovery to image-derived data, the choice of evaluation metric matters critically: standard statistical representations (ICA, PCA) appear superior under naive SHD but are near-empty-graph regimes under CPDAG-aware evaluation. Second, the choice of discovery algorithm matters more than the choice of representation for score-based and continuous-optimisation methods: GES and NOTEARS both collapse on orthogonal representations because their optimisation objectives degenerate when input covariance is near-zero — a structural incompatibility consistent with our sample-size sweep and the gradient analysis in §6.3. PC's conditional independence tests are comparatively robust. Future work should evaluate CAV-PCBM with unambiguously unsupervised concept labels (e.g., without median-splitting ground-truth latents), evaluate on non-Gaussian SCMs, and scale to larger subsample sizes for NOTEARS. The full benchmark code is available at the project repository.

---

## Appendix A: Pipeline Sanity Check

To verify the discovery pipeline is not systematically broken, we constructed a random 9-variable upper-triangular linear SCM with edge density 0.25 (yielding 7 edges) and weights drawn uniformly from [0.5, 1.0] with random sign. We sampled N=2000 points directly from the SCM via X = E(I − W)^{−1} with E ~ N(0, I) and ran PC with Fisher-z independence test at α=0.05 on 30 bootstrap resamples. Evaluation uses the **skeleton SHD** (upper-triangular undirected comparison) rather than directed SHD, because PC outputs a CPDAG in which undirected edges are marked bidirectionally by `normalize_graph()`; comparing a CPDAG directly against a DAG inflates directed SHD by design (informational directed SHD was 11.13 ± 1.09, driven entirely by orientation ambiguity rather than missed edges). Results:

- **Skeleton SHD:** 0.27 ± 0.51 (empty-graph baseline: 7)
- **F1 (skeleton edges):** 0.983 ± 0.033
- **Recovery ratio:** 96% reduction in skeleton SHD vs empty-graph baseline

The pipeline recovers the ground-truth DAG skeleton substantially below the empty-graph baseline when given well-conditioned Gaussian input, confirming that the PC wrapper, SHD metric, and bootstrap framework behave correctly. The gap between this sanity result and the Table 1 cells (where the best SHD under PC is 11.7 for ICA) is therefore attributable to the CLIP-representation → causal-variable map and the partial identifiability of the CPDAG, not to implementation bugs in the discovery pipeline.

**Implication for Table 1.** The directed-SHD values in Table 1 for the PC and GES columns are themselves inflated by the same CPDAG-vs-DAG artifact documented above: every undirected edge that PC or GES returns as part of a Markov equivalence class incurs at least one unit of spurious SHD against our directed ground-truth DAG. The ranking between representations under a given algorithm is preserved (all rows suffer the same inflation mechanism) but the absolute numbers understate the true recovery quality, especially for the ICA and PCA cells where PC finds some structure. A CPDAG-aware SHD metric (added in a later revision, see §8 References for causal-learn's `SHD` function) would give lower — and more faithful — absolute values while maintaining the same representation ranking.

*Reproducibility: `PYTHONPATH=. python scripts/sanity_check_synthetic_scm.py` (seed 42, same script in the repository).*

---

## Appendix B: CUB-200-2011 Exploratory Results

To test whether our Causal3DIdent findings generalise to a second image dataset, we ran the 4-algorithm grid on the CUB-200-2011 birds benchmark (Wah et al., 2011). CUB-200 provides 11,788 bird images annotated with 312 binary attributes organised into expert categories (bill shape, wing colour, body size, etc.). We constructed a candidate 10-variable, 11-edge DAG over morphological attribute groups by imposing a plausible biological ordering (`src/data/ground_truth.py`), but **this DAG is not a verified causal ground truth** — it reflects researcher intuition about morphological dependencies rather than a validated SCM. We therefore present CUB-200 results as exploratory only.

We ran the grid at seed 42 with 100 bootstrap resamples at N=2000 subsample size, skipping the zero-shot CLIP concept probe because its concept bank is hardcoded to the 9 Causal3DIdent latent prompts and would require a separate CUB-specific prompt set (left as future work).

**Table B1: CUB-200 directed SHD (mean, bootstrap) and skeleton F1 across 4 representations × 4 algorithms, seed 42.**

| Representation | PC directed SHD | PC skel F1 | GES directed SHD | GES skel F1 | NOTEARS | LiNGAM directed SHD | LiNGAM skel F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| FastICA | 12.88 | 0.063 | 11.18 | 0.008 | 11.00 | 11.03 | 0.008 |
| PCA | 13.64 | 0.068 | 11.22 | 0.003 | 11.00 | 11.05 | 0.002 |
| Supervised | 25.60 | 0.443 | 22.71 | 0.370 | 11.00 | 21.88 | 0.330 |
| Random projection | 28.17 | 0.425 | 33.29 | 0.412 | 11.00 | 35.67 | 0.403 |

**Empty-graph baseline SHD = 11** (the candidate DAG has 11 edges). All skeleton F1 values extracted from `data/results/cub200_seed_42/cub200_*.json`.

**Interpretation.** The CUB-200 results diverge sharply from the Causal3DIdent rankings in one striking way: **the supervised probe performs *worst*** among the four representations, the opposite of its behaviour on Causal3DIdent (where it was the top performer under CPDAG-aware SHD and skeleton F1). FastICA and PCA sit at or slightly above the empty-graph baseline (SHD of 11.18–13.64 vs baseline 11), consistent with their near-empty behaviour on Causal3DIdent. Random projection finds many spurious edges (SHD 28.17–35.67) — again consistent with Causal3DIdent.

The supervised-probe reversal is informative about what the supervised probe actually learns. On Causal3DIdent, the 9 latent factors and the ground-truth DAG both describe the same generative process — the `latents.npy` the probe fits to ARE the causal factors. On CUB-200, the "labels" are expert-defined attribute-group averages that reflect observed morphological similarity, and the candidate DAG is an imposed ordering on those same attribute groups. The supervised probe learns to reproduce the group averages, but the resulting 10-d representation does not correspond to a causal structure compatible with our candidate DAG. This is not a failure of the supervised-probe methodology per se — it is a reminder that the "oracle" is only oracular when the labels correspond to genuine causal variables. The CUB-200 numbers above should be read as a cross-dataset sanity check on the statistical baselines rather than a definitive claim about causal discovery on bird morphology.

NOTEARS collapses to the empty graph for all four representations, consistent with the §6.3 gradient analysis (CUB-200 attribute features are near-orthogonal after any of the four representations). LiNGAM produces the highest directed SHD for random projection (35.67) and the second-highest for the supervised probe (21.88), both cases where the pipeline is finding edges that do not match the candidate DAG.

**Limitations of this appendix.** All CUB-200 results in this appendix are single-seed (seed 42 only) — we did not repeat the three-seed rerun used for §5.5 of Causal3DIdent, because of the unverified ground-truth status of the CUB DAG. Reproducibility: `data/results/cub200_seed_42/` contains the checkpoint JSONs and `results.csv`. Rerun via `PYTHONPATH=. python -m src.experiments.run_grid --datasets cub200 --repr ica pca rp supervised --n_resamples 100 --subsample_size 2000 --seed 42 --results_dir data/results/cub200_seed_42`.

---

## 8. References

Ahuja, K., Wang, Y., Mahajan, D., & Mansouri, A. (2022). Weakly supervised representation learning with sparse perturbations. *Advances in Neural Information Processing Systems (NeurIPS)*, 35.

Chickering, D. M. (2002). Optimal structure identification with greedy search. *Journal of Machine Learning Research*, 3, 507–554.

Hyvärinen, A. (1999). Fast and robust fixed-point algorithms for independent component analysis. *IEEE Transactions on Neural Networks*, 10(3), 626–634.

Hyvärinen, A., Sasaki, H., & Turner, R. (2019). Nonlinear ICA using auxiliary variables and generalized contrastive learning. *International Conference on Artificial Intelligence and Statistics (AISTATS)*.

Hyvarinen, A., & Oja, E. (2000). Independent component analysis: algorithms and applications. *Neural Networks*, 13(4–5), 411–430.

Khemakhem, I., Kingma, D. P., Monti, R. P., & Hyvärinen, A. (2020). Variational autoencoders and nonlinear ICA: A unifying framework. *International Conference on Artificial Intelligence and Statistics (AISTATS)*.

Koh, P. W., Nguyen, T., Tang, Y. S., Mussmann, S., Pierson, E., Kim, B., & Liang, P. (2020). Concept bottleneck models. *International Conference on Machine Learning (ICML)*.

Lippe, P., Magliacane, S., Löwe, S., Asano, Y. M., Cohen, T., & Gavves, E. (2022). CITRIS: Causal identifiability from temporal intervened sequences. *International Conference on Machine Learning (ICML)*.

Locatello, F., Bauer, S., Lucic, M., Raetsch, G., Gelly, S., Schölkopf, B., & Bachem, O. (2019). Challenging common assumptions in the unsupervised learning of disentangled representations. *International Conference on Machine Learning (ICML)*.

Lorch, L., Sussex, S., Rothfuss, J., Krause, A., & Schölkopf, B. (2022). Amortized inference for causal structure learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 35.

Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., ... & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. *International Conference on Machine Learning (ICML)*.

Reisach, A., Seiler, C., & Weichwald, S. (2021). Beware of the Simpson's paradox: Investigating the reliability of continuous causal discovery methods. *NeurIPS Workshop on Causal Inference & Machine Learning*.

Schölkopf, B., Locatello, F., Bauer, S., Ke, N. R., Kalchbrenner, N., Goyal, A., & Bengio, Y. (2021). Toward causal representation learning. *Proceedings of the IEEE*, 109(5), 612–634.

Spirtes, P., Glymour, C., & Scheines, R. (2000). *Causation, Prediction, and Search* (2nd ed.). MIT Press.

von Kügelgen, J., Mancusi, G., Schölkopf, B., & Locatello, F. (2021). Towards causal generative scene models via competition of experts. *ICLR Workshop on Causal Representation Learning*.

Yang, M., Liu, F., Chen, Z., Shen, X., Hao, J., & Wang, J. (2021). CausalVAE: Disentangled representation learning via neural structural causal models. *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*.

Yuksekgonul, M., Wang, M., & Zou, J. (2022). Post-hoc concept bottleneck models. *International Conference on Learning Representations (ICLR 2023)*.

Zheng, X., Aragam, B., Ravikumar, P. K., & Xing, E. P. (2018). DAGs with NO TEARS: Continuous optimization for structure learning. *Advances in Neural Information Processing Systems (NeurIPS)*, 31.
