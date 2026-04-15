"""Tests for CPDAG-aware SHD, skeleton F1, and orientation F1 metrics.

The motivation for CPDAG-aware SHD: PC and GES output CPDAGs. When our
normalize_graph wraps PC's output, undirected edges are emitted as both
(i, j) and (j, i) entries. A naive elementwise SHD double-counts these
against a directed DAG ground truth, inflating the metric. CPDAG-aware
SHD treats an undirected pred edge with the correct skeleton as a
single "unknown orientation" rather than 2 errors.
"""
import numpy as np
import pytest

from src.evaluation.metrics import (
    shd_cpdag_aware,
    skeleton_f1,
    orientation_f1,
)


def test_cpdag_aware_shd_same_skeleton_undirected_not_double_counted():
    """A pred CPDAG with an UNDIRECTED edge (both adj[i,j] and adj[j,i] = 1)
    that matches the GT skeleton should count as at most 1 SHD unit, not 2."""
    gt = np.array([[0, 1, 0],
                   [0, 0, 0],
                   [0, 0, 0]], dtype=int)
    # Pred: undirected edge between 0 and 1 — skeleton matches GT
    pred_cpdag = np.array([[0, 1, 0],
                           [1, 0, 0],
                           [0, 0, 0]], dtype=int)
    val = shd_cpdag_aware(pred_cpdag, gt)
    # Elementwise naive SHD would say 1 (one mismatch at [1,0]).
    # CPDAG-aware should say 0 (correct skeleton, unknown orientation) or 1
    # (penalize orientation uncertainty) — but NEVER more than 1.
    assert val <= 1, f"Expected <=1, got {val}"


def test_cpdag_aware_shd_perfect_recovery_is_zero():
    """A pred matching the GT exactly must yield SHD = 0."""
    gt = np.array([[0, 1, 0],
                   [0, 0, 1],
                   [0, 0, 0]], dtype=int)
    pred = gt.copy()
    assert shd_cpdag_aware(pred, gt) == 0


def test_cpdag_aware_shd_missing_edge_counts_one():
    """A missing edge (neither i→j nor j→i in pred) should count as +1."""
    gt = np.array([[0, 1],
                   [0, 0]], dtype=int)
    pred = np.array([[0, 0],
                     [0, 0]], dtype=int)
    assert shd_cpdag_aware(pred, gt) == 1


def test_cpdag_aware_shd_extra_edge_counts_one():
    """An extra edge (in pred but not in GT, either direction) should count +1."""
    gt = np.array([[0, 0],
                   [0, 0]], dtype=int)
    pred = np.array([[0, 1],
                     [0, 0]], dtype=int)
    assert shd_cpdag_aware(pred, gt) == 1


def test_cpdag_aware_shd_reversed_directed_edge_counts_one():
    """A directed edge in pred that reverses the GT direction counts +1."""
    gt = np.array([[0, 1],
                   [0, 0]], dtype=int)
    pred_reversed = np.array([[0, 0],
                              [1, 0]], dtype=int)
    val = shd_cpdag_aware(pred_reversed, gt)
    assert val == 1, f"Expected 1 for reversed directed edge, got {val}"


def test_skeleton_f1_ignores_direction():
    """Skeleton F1 should be 1.0 when the pred skeleton equals the GT skeleton,
    regardless of orientation."""
    gt = np.array([[0, 1, 0],
                   [0, 0, 1],
                   [0, 0, 0]], dtype=int)
    pred_reversed = np.array([[0, 0, 0],
                              [1, 0, 0],
                              [0, 1, 0]], dtype=int)
    assert skeleton_f1(pred_reversed, gt) == pytest.approx(1.0)


def test_skeleton_f1_empty_is_zero_for_nonempty_gt():
    gt = np.array([[0, 1], [0, 0]], dtype=int)
    pred = np.zeros_like(gt)
    assert skeleton_f1(pred, gt) == 0.0


def test_orientation_f1_reversed_is_zero():
    gt = np.array([[0, 1], [0, 0]], dtype=int)
    pred_reversed = np.array([[0, 0], [1, 0]], dtype=int)
    assert orientation_f1(pred_reversed, gt) == pytest.approx(0.0)
