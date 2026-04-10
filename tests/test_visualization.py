"""Tests for src/visualization/figures.py — synthetic data only.

No real embeddings or results files are read. Temporary directories are used
for all output paths.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.visualization.figures import (
    generate_all_figures,
    plot_dag_comparison,
    plot_edge_stability_heatmap,
    plot_shd_heatmap,
)

# ---------------------------------------------------------------------------
# Shared fixtures (module-level for speed)
# ---------------------------------------------------------------------------

D = 5
_rng = np.random.default_rng(42)
STAB_SYN  = _rng.random((D, D)).astype(np.float64)
GT_SYN    = np.zeros((D, D), dtype=int)
GT_SYN[0, 1] = GT_SYN[1, 2] = 1
NAMES_SYN = ["a", "b", "c", "d", "e"]

# Minimal results DataFrame — 2 repr × 3 algo = 6 rows
DF_SYN = pd.DataFrame([
    {
        "dataset": "synth",
        "repr": r,
        "algo": a,
        "shd_mean":       float(i + j),
        "shd_std":        0.5,
        "shd_ci_low":     float(i + j) - 1.0,
        "shd_ci_high":    float(i + j) + 1.0,
        "precision_mean": 0.5,
        "recall_mean":    0.5,
        "f1_mean":        0.5,
        "icc":            float("nan"),
        "n_resamples":    2,
    }
    for i, r in enumerate(["pca", "ica"])
    for j, a in enumerate(["pc", "ges", "notears"])
])

# Synthetic checkpoint JSON content
_CHECKPOINT = {
    "dataset": "synth",
    "repr": "pca",
    "algo": "pc",
    "shd_mean": 5.0,
    "shd_std": 1.0,
    "shd_ci_low": 4.0,
    "shd_ci_high": 6.0,
    "precision_mean": 0.5,
    "recall_mean": 0.5,
    "f1_mean": 0.5,
    "icc": float("nan"),
    "n_resamples": 2,
    "edge_stability": STAB_SYN.tolist(),
}

# ---------------------------------------------------------------------------
# plot_shd_heatmap tests
# ---------------------------------------------------------------------------

def test_plot_shd_heatmap_creates_file():
    with tempfile.TemporaryDirectory() as tmp:
        out = plot_shd_heatmap(DF_SYN, tmp, dataset="synth")
        assert out.exists(), "Heatmap PNG was not created"
        assert out.stat().st_size > 0, "Heatmap PNG is empty"


def test_plot_shd_heatmap_returns_path():
    with tempfile.TemporaryDirectory() as tmp:
        out = plot_shd_heatmap(DF_SYN, tmp, dataset="synth")
        assert isinstance(out, Path)

# ---------------------------------------------------------------------------
# plot_dag_comparison tests
# ---------------------------------------------------------------------------

def test_plot_dag_comparison_creates_file():
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "dag.png"
        out = plot_dag_comparison(STAB_SYN, GT_SYN, NAMES_SYN, "test", out_path)
        assert out.exists(), "DAG PNG was not created"
        assert out.stat().st_size > 0, "DAG PNG is empty"


def test_plot_dag_comparison_all_zeros_pred():
    """Zero stability → no discovered edges → should not crash."""
    stab_zeros = np.zeros((D, D), dtype=float)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "dag_zeros.png"
        out = plot_dag_comparison(stab_zeros, GT_SYN, NAMES_SYN, "zeros", out_path)
        assert out.exists()


def test_plot_dag_comparison_all_ones_pred():
    """Full stability → all edges discovered → should not crash."""
    stab_ones = np.ones((D, D), dtype=float)
    np.fill_diagonal(stab_ones, 0.0)
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "dag_ones.png"
        out = plot_dag_comparison(stab_ones, GT_SYN, NAMES_SYN, "dense", out_path)
        assert out.exists()

# ---------------------------------------------------------------------------
# plot_edge_stability_heatmap tests
# ---------------------------------------------------------------------------

def test_plot_edge_stability_heatmap_creates_file():
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "stability.png"
        out = plot_edge_stability_heatmap(STAB_SYN, NAMES_SYN, "test", out_path)
        assert out.exists(), "Stability heatmap PNG was not created"
        assert out.stat().st_size > 0, "Stability heatmap PNG is empty"


def test_plot_edge_stability_heatmap_returns_path():
    with tempfile.TemporaryDirectory() as tmp:
        out_path = Path(tmp) / "stability.png"
        out = plot_edge_stability_heatmap(STAB_SYN, NAMES_SYN, "test", out_path)
        assert isinstance(out, Path)

# ---------------------------------------------------------------------------
# generate_all_figures tests
# ---------------------------------------------------------------------------

def _write_checkpoint(results_dir, checkpoint):
    """Write a synthetic checkpoint JSON for use in generate_all_figures tests."""
    fname = f"{checkpoint['dataset']}_{checkpoint['repr']}_{checkpoint['algo']}.json"
    p = Path(results_dir) / fname
    # json.dump can't serialize float NaN directly; convert to None for JSON
    safe = {k: (None if isinstance(v, float) and v != v else v)
            for k, v in checkpoint.items()}
    with open(p, "w") as f:
        json.dump(safe, f)
    return p


def test_generate_all_figures_returns_list():
    with tempfile.TemporaryDirectory() as results_dir, \
         tempfile.TemporaryDirectory() as output_dir:
        _write_checkpoint(results_dir, _CHECKPOINT)
        result = generate_all_figures(
            results_dir, output_dir, GT_SYN, NAMES_SYN, dataset="synth"
        )
        assert isinstance(result, list)


def test_generate_all_figures_creates_files():
    with tempfile.TemporaryDirectory() as results_dir, \
         tempfile.TemporaryDirectory() as output_dir:
        _write_checkpoint(results_dir, _CHECKPOINT)
        created = generate_all_figures(
            results_dir, output_dir, GT_SYN, NAMES_SYN, dataset="synth"
        )
        assert len(created) > 0, "No figures were created"
        for p in created:
            assert Path(p).exists(), f"Figure file missing: {p}"
            assert Path(p).stat().st_size > 0, f"Figure file empty: {p}"

# ---------------------------------------------------------------------------
# imports test
# ---------------------------------------------------------------------------

def test_imports():
    from src.visualization import (
        plot_shd_heatmap,
        plot_dag_comparison,
        plot_edge_stability_heatmap,
        generate_all_figures,
    )
    assert all(callable(f) for f in [
        plot_shd_heatmap, plot_dag_comparison,
        plot_edge_stability_heatmap, generate_all_figures,
    ])
