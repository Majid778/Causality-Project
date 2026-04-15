"""Test that ICC is correctly computed for PCBM cells and is non-NaN."""
import math

import numpy as np
import pytest

from src.experiments.grid import run_cell


def test_pcbm_run_cell_returns_non_nan_icc():
    """run_cell must pass raw CLIP embeddings + raw 10-col latents to
    concept_latent_correlations so ICC is a real number, not NaN."""
    rng = np.random.default_rng(0)
    N = 64
    # Fake CLIP-like embeddings — 1024-dim
    X = rng.standard_normal((N, 1024)).astype(np.float32)
    # Fake raw latents — 10 columns as in Causal3DIdent
    raw_latents = rng.standard_normal((N, 10)).astype(np.float32)
    # Minimal 9x9 DAG with one edge so bootstrap_metrics has something to score
    gt_adj = np.zeros((9, 9), dtype=int)
    gt_adj[0, 1] = 1

    cell = run_cell(
        repr_name="pcbm",
        algo_name="pc",
        X=X,
        gt_adj=gt_adj,
        raw_latents=raw_latents,
        dataset="test",
        n_resamples=3,
        subsample_size=32,
    )

    assert "icc" in cell, "cell missing 'icc' key"
    assert not math.isnan(cell["icc"]), (
        "ICC came back NaN — concept_latent_correlations call path is still broken "
        "(run_cell must pass raw embeddings X and raw 10-col latents, not Z and filtered labels)"
    )


def test_non_pcbm_cell_has_nan_icc():
    """Non-PCBM cells (ICA/PCA/RP/supervised) should still produce NaN ICC
    because ICC is only meaningful for concept-based representations."""
    rng = np.random.default_rng(0)
    N = 64
    X = rng.standard_normal((N, 1024)).astype(np.float32)
    gt_adj = np.zeros((9, 9), dtype=int)
    gt_adj[0, 1] = 1

    cell = run_cell(
        repr_name="ica",
        algo_name="pc",
        X=X,
        gt_adj=gt_adj,
        dataset="test",
        n_resamples=3,
        subsample_size=32,
    )
    assert math.isnan(cell["icc"]), "Non-PCBM cells should still report NaN ICC"
