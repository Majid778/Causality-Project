"""Tests for the experiment grid runner (synthetic data only).

All tests use small synthetic arrays (N=50, D=5) with n_resamples=2
and repr_names=["pca"] / algo_names=["pc"] to keep the suite fast.
No real embeddings or model weights are loaded.
"""

import json
import math
import tempfile
from pathlib import Path

import numpy as np
import pytest

from src.experiments.grid import (
    run_cell,
    run_all_cells,
    build_results_table,
    REPR_NAMES,
    ALGO_NAMES,
)

# ---------------------------------------------------------------------------
# Shared fixtures (module-level for speed)
# ---------------------------------------------------------------------------

D = 5   # small dimension
N = 50

_rng = np.random.default_rng(42)
X_SYN = _rng.standard_normal((N, D)).astype(np.float64)
L_SYN = _rng.standard_normal((N, D)).astype(np.float32)   # fake labels
GT_SYN = np.zeros((D, D), dtype=int)
GT_SYN[0, 1] = GT_SYN[1, 2] = 1

_REQUIRED_KEYS = {
    "dataset", "repr", "algo",
    "shd_mean", "shd_std", "shd_ci_low", "shd_ci_high",
    "precision_mean", "recall_mean", "f1_mean",
    "icc", "edge_stability", "n_resamples",
}

# ---------------------------------------------------------------------------
# run_cell tests
# ---------------------------------------------------------------------------

def test_run_cell_required_keys():
    cell = run_cell("pca", "pc", X_SYN, GT_SYN, n_resamples=2, dataset="test")
    assert _REQUIRED_KEYS <= set(cell.keys()), (
        f"Missing keys: {_REQUIRED_KEYS - set(cell.keys())}"
    )


def test_run_cell_icc_nan_for_non_pcbm():
    cell = run_cell("ica", "pc", X_SYN, GT_SYN, n_resamples=2)
    assert math.isnan(cell["icc"]), "ICC should be nan for non-PCBM repr"


def test_run_cell_edge_stability_shape():
    cell = run_cell("pca", "pc", X_SYN, GT_SYN, n_resamples=2)
    stability = cell["edge_stability"]
    # edge_stability is a 2D list serialised from (D, D) numpy array
    assert isinstance(stability, list)
    assert len(stability) == D, (
        f"Expected {D} rows, got {len(stability)}"
    )
    assert all(len(row) == D for row in stability), "Each row must have D entries"


def test_run_cell_supervised_raises_without_labels():
    with pytest.raises(ValueError, match="labels required"):
        run_cell("supervised", "pc", X_SYN, GT_SYN, n_resamples=2, labels=None)


def test_run_cell_supervised_with_labels():
    cell = run_cell("supervised", "pc", X_SYN, GT_SYN,
                    labels=L_SYN, n_resamples=2)
    assert _REQUIRED_KEYS <= set(cell.keys())
    assert cell["repr"] == "supervised"

# ---------------------------------------------------------------------------
# run_all_cells tests
# ---------------------------------------------------------------------------

def test_run_all_cells_creates_checkpoints():
    with tempfile.TemporaryDirectory() as tmpdir:
        run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["pca"],
            algo_names=["pc"],
        )
        ckpt = Path(tmpdir) / "synth_pca_pc.json"
        assert ckpt.exists(), "Checkpoint file was not created"
        with open(ckpt) as f:
            data = json.load(f)
        assert data["repr"] == "pca"
        assert data["algo"] == "pc"


def test_run_all_cells_checkpointing_skips_rerun():
    """Second call should load from cache (no re-run)."""
    with tempfile.TemporaryDirectory() as tmpdir:
        # First run
        results1 = run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["pca"],
            algo_names=["pc"],
        )
        # Overwrite checkpoint with a sentinel value
        ckpt = Path(tmpdir) / "synth_pca_pc.json"
        with open(ckpt) as f:
            data = json.load(f)
        data["shd_mean"] = -999.0
        with open(ckpt, "w") as f:
            json.dump(data, f)

        # Second run — must load cached value (sentinel), not recompute
        results2 = run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["pca"],
            algo_names=["pc"],
        )
        assert results2[0]["shd_mean"] == -999.0, (
            "Second run should have loaded from cache, not recomputed"
        )


def test_run_all_cells_skips_supervised_without_labels():
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["supervised", "pca"],
            algo_names=["pc"],
            labels=None,
        )
        reprs_run = {r["repr"] for r in results}
        assert "supervised" not in reprs_run, (
            "supervised should be skipped when labels=None"
        )
        assert "pca" in reprs_run


def test_run_all_cells_returns_list_of_dicts():
    with tempfile.TemporaryDirectory() as tmpdir:
        results = run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["pca"],
            algo_names=["pc"],
        )
        assert isinstance(results, list)
        assert len(results) == 1
        assert "dataset" in results[0]
        assert "repr" in results[0]
        assert "algo" in results[0]

# ---------------------------------------------------------------------------
# build_results_table tests
# ---------------------------------------------------------------------------

def test_build_results_table_returns_dataframe():
    import pandas as pd
    with tempfile.TemporaryDirectory() as tmpdir:
        run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["pca"],
            algo_names=["pc"],
        )
        df = build_results_table(tmpdir)
        assert isinstance(df, pd.DataFrame)
        assert len(df) == 1


def test_build_results_table_columns():
    required_cols = {
        "dataset", "repr", "algo",
        "shd_mean", "precision_mean", "recall_mean", "f1_mean",
        "icc", "n_resamples",
    }
    with tempfile.TemporaryDirectory() as tmpdir:
        run_all_cells(
            X_SYN, GT_SYN, tmpdir,
            dataset="synth",
            n_resamples=2,
            repr_names=["pca"],
            algo_names=["pc"],
        )
        df = build_results_table(tmpdir)
        assert required_cols <= set(df.columns), (
            f"Missing columns: {required_cols - set(df.columns)}"
        )

# ---------------------------------------------------------------------------
# constants test
# ---------------------------------------------------------------------------

def test_repr_algo_constants():
    assert len(REPR_NAMES) == 6, f"Expected 6 repr names, got {len(REPR_NAMES)}"
    assert len(ALGO_NAMES) == 5, f"Expected 5 algo names, got {len(ALGO_NAMES)}"
    assert set(REPR_NAMES) == {"pcbm", "pcbm_cav", "supervised", "ica", "pca", "rp"}
    assert set(ALGO_NAMES) == {"pc", "pc_kci", "ges", "notears", "lingam"}
