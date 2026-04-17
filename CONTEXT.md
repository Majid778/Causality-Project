# Causality Project — Context Handoff Document

**Date:** April 16, 2026
**Branch:** `scenario-c-polish` at commit `89248df`
**Due date:** April 30, 2026
**Course:** ML808 — Causality and Machine Learning, Spring 2026, MBZUAI

---

## What This Project Is

A causal discovery benchmark comparing 6 image representations x 4 discovery algorithms on iCITRIS Causal3DIdent (252k images, 9-variable 10-edge ground-truth DAG). The main finding is a **split finding**: under naive SHD, statistical baselines (ICA/PCA) appear best, but under CPDAG-aware SHD + skeleton F1, that advantage is a metric artifact (near-empty graphs). CAV-based PCBM (CPDAG SHD 12.38, skeleton F1 0.50) approaches the supervised oracle and substantially outperforms the zero-shot probe.

## Current State

### Paper
- **LaTeX source:** `reports/report_latex/main.tex` (1049 lines)
- **Built PDF:** `reports/report_latex/main.pdf` (14 pages: 10 main+refs, 4 appendix)
- **Rubric compliant:** 10-page limit met, appendices allowed beyond
- **Codex audit grade:** 95/100 (after Scenario C fixes)
- **Compiles with:** `tectonic -X compile main.tex` (installed via brew)

### Branches
```
main
 └── ModelTesting (original paper)
      └── audit-fixes (Scenario A: 23 commits — text fixes, Related Work, ICC, metrics, multi-seed, sample-size sweep, LaTeX port)
           └── scenario-b-stretch (Scenario B: 14 commits — LiNGAM, CUB-200, CAV-PCBM, KCI, ViT-B/16 infra)
                └── scenario-c-polish (Scenario C: 6 commits — Codex fixes, compression to 10 pages) ← CURRENT
```

### Key Results (all artifact-backed in data/results/)
| Representation | PC CPDAG SHD | PC Skeleton F1 | PC Orient F1 |
|---|---|---|---|
| **Supervised oracle** | **11.40** | **0.539** | 0.203 |
| **CAV-PCBM** | **12.38** | **0.497** | 0.205 |
| Zero-shot probe | 17.08 | 0.408 | 0.212 |
| Random projection | 20.69 | 0.390 | 0.145 |
| PCA | 10.88 | 0.077 | 0.013 |
| FastICA | 10.72 | 0.061 | 0.010 |

Supervised+GES CPDAG SHD = 9.06 is the only cell below the empty-graph baseline (10).

## Two Experiments That Were Skipped

### 1. ViT-B/16 Backbone Sensitivity Check (B5)
**What:** Extract CLIP ViT-B/16 embeddings for 252k Causal3DIdent images, rerun PC x (ICA, zero-shot probe, RP) to test whether the negative finding is RN50-specific.

**Why skipped:** This laptop is CPU-only (no CUDA). ViT-B/16 extraction on 252k images at ~2-5 img/sec takes 14-35 hours on CPU.

**Infrastructure ready:** Code is committed. To run:
```bash
# Step 1: Extract ViT-B/16 embeddings (GPU machine needed, ~30-60min on GPU)
PYTHONPATH=. python scripts/extract_embeddings.py --dataset causal3dident --model ViT-B-16 --pretrained openai

# Step 2: Run the grid on ViT-B/16 embeddings
python -m src.experiments.run_grid --datasets causal3dident --backbone vitb16 --repr ica pcbm rp --algo pc --n_resamples 100 --subsample_size 2000 --seed 42 --results_dir data/results/vitb16

# Step 3: Add Appendix C (backbone sensitivity) to main.tex with the results
```

**Files involved:**
- `src/data/embeddings.py` — generalized to accept `model_name` and `pretrained` params
- `scripts/extract_embeddings.py` — accepts `--model` and `--pretrained` CLI args
- `src/experiments/run_grid.py` — accepts `--backbone {rn50, vitb16}` CLI flag
- Output: `data/embeddings/causal3dident_clip_vitb16.npy`

### 2. CAV-PCBM + GES Cell (B1 partial)
**What:** Run CAV-PCBM with GES algorithm. This is the one cell in the 6x4 grid that was skipped (Table 1 shows "---*" for CAV-PCBM GES).

**Why skipped:** GES forward/backward search on non-orthogonal 9-d representations with 100 bootstrap resamples ran for >8 hours on a single seed without completing. The BIC search space is combinatorially expensive when representations have rich covariance structure.

**To attempt on a faster machine:**
```bash
# Try with fewer resamples first to gauge timing
python -m src.experiments.run_grid --datasets causal3dident --repr pcbm_cav --algo ges --n_resamples 10 --subsample_size 2000 --seed 42 --results_dir data/results/seed_42

# If that completes in <30 min, scale up:
python -m src.experiments.run_grid --datasets causal3dident --repr pcbm_cav --algo ges --n_resamples 100 --subsample_size 2000 --seed 42 --results_dir data/results/seed_42
```

**Note:** The paper currently discloses the skip honestly with a footnote. If the cell completes, update Table 1 and remove the footnote.

## Code Architecture

```
src/
  data/           — loaders (causal3dident, cub200, embeddings, ground_truth)
  representations/ — 6 methods (pcbm, pcbm_cav, supervised, ica, pca, random_projection)
  discovery/       — 5 algorithms (pc, ges, notears, lingam) + normalize.py
  evaluation/      — bootstrap.py, metrics.py (shd, shd_cpdag_aware, skeleton_f1, orientation_f1, icc)
  experiments/     — grid.py (run_cell, run_all_cells), run_grid.py (CLI entry point)
scripts/
  extract_embeddings.py, sample_size_sweep.py, plot_sample_size_sweep.py,
  aggregate_multi_seed.py, report_concept_alignment.py, sanity_check_synthetic_scm.py
tests/             — 146 tests, all passing in .venv
data/
  embeddings/      — causal3dident_clip_rn50.npy (252k x 1024)
  results/         — per-cell checkpoint JSONs, multi_seed_aggregate.csv, sweep/, kci/, cub200_seed_42/
  raw/             — causal3dident/trainset/, cub200/CUB_200_2011/
```

## Key Decisions Made During Audit

1. **PCBM relabeled as "zero-shot CLIP concept probe"** — the implementation uses text embeddings, not the Yuksekgonul CAV-from-SVM method. All narrative text distinguishes the two.

2. **CAV-PCBM disclosed as partially supervised** — uses median-split of benchmark latents for SVM concept labels. Same ground-truth access as supervised probe but weaker (binary vs continuous).

3. **CPDAG-aware SHD added as primary corrected metric** — naive SHD double-counts undirected edges from PC/GES against a DAG ground truth. The synthetic sanity check (Appendix A) demonstrated this: skeleton F1 = 0.983 but directed SHD = 11.13 for a perfectly recovered graph.

4. **"Split finding" framing** — zero-shot probe is oracle-like on orientation F1 only, not on CPDAG SHD or skeleton F1. CAV-PCBM supports the hypothesis; zero-shot does not.

5. **SVM training subsampled to 10k** — CAVBasedPCBM.fit() subsamples 10k from 252k for SVM training to control compute. Concept directions converge well below full sample.

## What to Do on the Main PC

1. `git fetch origin && git checkout scenario-c-polish`
2. Run the two skipped experiments above (ViT-B/16 needs GPU)
3. Update the report with results
4. Rebuild PDF: `cd reports/report_latex && tectonic -X compile main.tex`
5. Verify page count: `pdfinfo main.pdf | grep Pages` (must be ≤10 for main+refs)
6. Submit by April 30

## Test Suite

```bash
cd /path/to/Causality-Project
.venv/bin/pytest tests/ -x --tb=no -q
# Expected: 146 passed, 3 skipped
```
