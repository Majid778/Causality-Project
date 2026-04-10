"""Unit tests for evaluation metrics and bootstrap framework.

Uses only synthetic numpy data — no real embeddings, no causal-learn calls
in bootstrap tests (uses a stub wrapper_fn for speed).
"""

import numpy as np
import pytest

from src.evaluation.metrics import shd, edge_metrics, orientation_f1, icc
from src.evaluation.bootstrap import bootstrap_metrics, edge_stability

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

# Simple 4-node chain GT: 0->1->2->3
GT = np.zeros((4, 4), dtype=int)
GT[0, 1] = GT[1, 2] = GT[2, 3] = 1

rng = np.random.default_rng(42)
X_small = rng.standard_normal((100, 4)).astype(np.float64)


def _stub_fn(X: np.ndarray) -> np.ndarray:
    """Fast wrapper stub: returns GT with ~30% chance of flipping one edge.

    Determinism based on first element to give variance across resamples
    without real discovery calls.
    """
    d = X.shape[1]
    pred = GT.copy()
    r = np.random.default_rng(int(abs(X[0, 0]) * 1e6) % 2 ** 31)
    if r.random() < 0.3:
        i, j = r.integers(0, d, size=2)
        pred = pred.copy()
        pred[i, j] = 1 - pred[i, j]
    return pred


# ===========================================================================
# shd — 4 tests
# ===========================================================================


def test_shd_identical():
    assert shd(GT, GT) == 0


def test_shd_one_extra_edge():
    pred = GT.copy()
    pred[2, 0] = 1  # extra edge not in GT
    assert shd(pred, GT) == 1


def test_shd_one_missing_edge():
    pred = GT.copy()
    pred[0, 1] = 0  # remove one GT edge
    assert shd(pred, GT) == 1


def test_shd_reversed_edge():
    """Reversing one edge contributes 2 (deletion + insertion)."""
    pred = GT.copy()
    pred[0, 1] = 0  # remove GT edge 0→1
    pred[1, 0] = 1  # add reversed edge 1→0
    assert shd(pred, GT) == 2


# ===========================================================================
# edge_metrics — 5 tests
# ===========================================================================


def test_edge_metrics_perfect():
    m = edge_metrics(GT, GT)
    assert m["precision"] == 1.0
    assert m["recall"] == 1.0
    assert m["f1"] == 1.0
    assert m["fp"] == 0
    assert m["fn"] == 0


def test_edge_metrics_empty_pred():
    """All-zero pred: precision=0, recall=0, f1=0, no ZeroDivisionError."""
    m = edge_metrics(np.zeros_like(GT), GT)
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1"] == 0.0
    assert m["tp"] == 0
    assert m["fn"] == int(GT.sum())


def test_edge_metrics_known_values():
    """TP=3, FP=1, FN=1 → precision=recall=f1=0.75."""
    gt = np.array([[0, 1, 1, 1, 1],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0],
                   [0, 0, 0, 0, 0]])
    pred = np.array([[0, 1, 1, 1, 0],
                     [0, 0, 0, 0, 1],
                     [0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0],
                     [0, 0, 0, 0, 0]])
    m = edge_metrics(pred, gt)
    assert m["tp"] == 3
    assert m["fp"] == 1
    assert m["fn"] == 1
    assert abs(m["precision"] - 0.75) < 1e-9
    assert abs(m["recall"] - 0.75) < 1e-9
    assert abs(m["f1"] - 0.75) < 1e-9


def test_edge_metrics_returns_int_tp_fp_fn():
    m = edge_metrics(GT, GT)
    assert isinstance(m["tp"], int)
    assert isinstance(m["fp"], int)
    assert isinstance(m["fn"], int)


def test_edge_metrics_gt_no_edges():
    """GT has no edges: any pred edges → fp>0, fn=0, precision=0, recall=0."""
    gt_empty = np.zeros((4, 4), dtype=int)
    pred = GT.copy()
    m = edge_metrics(pred, gt_empty)
    assert m["fn"] == 0
    assert m["fp"] == int(GT.sum())
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0


# ===========================================================================
# orientation_f1 — 3 tests
# ===========================================================================


def test_orientation_f1_perfect():
    """pred == gt (all directed): f1 == 1.0."""
    assert orientation_f1(GT, GT) == 1.0


def test_orientation_f1_all_reversed():
    """All GT edges reversed in pred: f1 == 0.0."""
    pred = GT.T.copy()  # reverse all directed edges
    assert orientation_f1(pred, GT) == 0.0


def test_orientation_f1_no_directed_pred():
    """Pred has only undirected (symmetric) edges: f1 == 0.0."""
    # Make pred undirected version of GT: both i→j and j→i
    pred = (GT + GT.T).clip(0, 1)
    # pred[i,j]=1 and pred[j,i]=1 → no directed edges in pred
    assert orientation_f1(pred, GT) == 0.0


# ===========================================================================
# icc — 4 tests
# ===========================================================================


def test_icc_no_quality_returns_nan():
    assert np.isnan(icc(GT, concept_quality=None))


def test_icc_all_strong_concepts():
    """All concept quality >= 0.5: no irrelevant dims → icc == 0.0."""
    cq = np.array([0.8, 0.9, 0.7, 0.85])
    assert icc(GT, concept_quality=cq, quality_threshold=0.1) == 0.0


def test_icc_all_weak_concepts():
    """All concept quality < 0.1 → all discovered edges involve weak concepts → icc == 1.0."""
    cq = np.array([0.05, 0.02, 0.01, 0.03])
    icc_val = icc(GT, concept_quality=cq, quality_threshold=0.1)
    assert icc_val == 1.0


def test_icc_empty_pred():
    """No discovered edges: icc == 0.0 (not NaN, not ZeroDivisionError)."""
    cq = np.array([0.8, 0.9, 0.7, 0.85])
    icc_val = icc(np.zeros_like(GT), concept_quality=cq, quality_threshold=0.1)
    assert icc_val == 0.0


# ===========================================================================
# bootstrap_metrics — 4 tests
# ===========================================================================


_REQUIRED_KEYS = {
    "shd_mean", "shd_std", "shd_ci_low", "shd_ci_high",
    "precision_mean", "recall_mean", "f1_mean",
    "edge_stability", "n_resamples",
}


def test_bootstrap_returns_required_keys():
    result = bootstrap_metrics(X_small, _stub_fn, GT, n_resamples=10, random_state=0)
    assert _REQUIRED_KEYS <= set(result.keys())


def test_bootstrap_edge_stability_shape():
    result = bootstrap_metrics(X_small, _stub_fn, GT, n_resamples=10, random_state=0)
    es = result["edge_stability"]
    assert es.shape == (4, 4)
    assert np.all(es >= 0.0)
    assert np.all(es <= 1.0)


def test_bootstrap_shd_ci_ordered():
    """CI bounds are ordered: ci_low <= shd_mean <= ci_high."""
    result = bootstrap_metrics(X_small, _stub_fn, GT, n_resamples=20, random_state=42)
    assert result["shd_ci_low"] <= result["shd_mean"] <= result["shd_ci_high"]


def test_bootstrap_reproducible():
    """Same random_state → identical shd_mean."""
    r1 = bootstrap_metrics(X_small, _stub_fn, GT, n_resamples=20, random_state=7)
    r2 = bootstrap_metrics(X_small, _stub_fn, GT, n_resamples=20, random_state=7)
    assert r1["shd_mean"] == r2["shd_mean"]


# ===========================================================================
# Import test — 1 test
# ===========================================================================


def test_all_six_importable_from_package():
    from src.evaluation import (
        shd, edge_metrics, orientation_f1, icc,
        bootstrap_metrics, edge_stability,
    )
    assert all(f is not None for f in
               [shd, edge_metrics, orientation_f1, icc, bootstrap_metrics, edge_stability])
