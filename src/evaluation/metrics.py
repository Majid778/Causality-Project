"""Causal graph evaluation metrics.

All functions compare a predicted binary adjacency matrix against a ground-truth
binary adjacency matrix where adj[i, j] = 1 means variable i causes variable j.

SHD convention: each edge difference (insertion, deletion, or reversal component)
counts as 1. A reversed edge (GT: i→j, pred: j→i) contributes 2 — one deletion
of the GT edge and one insertion of the reverse. This is the elementwise L1
distance between the two binary matrices.
"""

import numpy as np


def shd(pred_adj: np.ndarray, gt_adj: np.ndarray) -> int:
    """Structural Hamming Distance between predicted and ground-truth DAGs.

    Counts the number of edge-level differences: insertions, deletions, and
    reversal components (a reversal counts as 2: delete one, add one).

    Args:
        pred_adj: (d, d) binary int predicted adjacency matrix.
        gt_adj:   (d, d) binary int ground-truth adjacency matrix.

    Returns:
        Non-negative integer SHD. 0 means perfect recovery.
    """
    return int(np.sum(pred_adj != gt_adj))


def edge_metrics(pred_adj: np.ndarray, gt_adj: np.ndarray) -> dict:
    """Precision, recall, and F1 on directed edges.

    Treats each (i, j) entry independently. Diagonal is ignored implicitly
    since both matrices should have zero diagonal.

    Args:
        pred_adj: (d, d) binary int predicted adjacency matrix.
        gt_adj:   (d, d) binary int ground-truth adjacency matrix.

    Returns:
        Dict with keys: tp (int), fp (int), fn (int),
        precision (float), recall (float), f1 (float).
        Returns 0.0 for precision/recall/f1 when denominator is zero
        (no ZeroDivisionError).
    """
    pred = pred_adj.astype(bool)
    gt = gt_adj.astype(bool)

    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if (precision + recall) > 0 else 0.0)

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def orientation_f1(pred_adj: np.ndarray, gt_adj: np.ndarray) -> float:
    """F1 on directed edges (excluding undirected/symmetric edges in pred).

    An edge is "directed" in pred if pred[i,j]=1 AND pred[j,i]=0.
    Undirected edges (pred[i,j]=pred[j,i]=1) are not counted as oriented.
    The ground truth is always a DAG (all edges directed).

    Args:
        pred_adj: (d, d) binary int predicted adjacency matrix.
        gt_adj:   (d, d) binary int ground-truth adjacency matrix (DAG).

    Returns:
        F1 score in [0.0, 1.0]. Returns 0.0 when no directed edges
        exist in pred or gt (no ZeroDivisionError).
    """
    pred_directed = (pred_adj == 1) & (pred_adj.T == 0)
    gt_directed = (gt_adj == 1) & (gt_adj.T == 0)

    tp = int((pred_directed & gt_directed).sum())
    fp = int((pred_directed & ~gt_directed).sum())
    fn = int((~pred_directed & gt_directed).sum())

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return (2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0.0)


def icc(
    pred_adj: np.ndarray,
    concept_quality: np.ndarray | None = None,
    quality_threshold: float = 0.1,
) -> float:
    """Irrelevant Concept Contribution — PCBM-specific metric.

    Measures the fraction of discovered edges that involve at least one
    concept dimension with weak semantic alignment to its ground-truth latent
    (|Pearson r| < quality_threshold). High ICC indicates the causal discovery
    is being driven by poorly-aligned concept dimensions.

    This metric is only meaningful for PCBM representations. For all other
    methods, pass concept_quality=None and the function returns np.nan.

    Args:
        pred_adj: (d, d) binary int predicted adjacency matrix.
        concept_quality: (d,) array of |Pearson r| values from
            PCBMRepresentation.concept_latent_correlations(), one per
            concept dimension. None → return np.nan.
        quality_threshold: Concepts with |r| < threshold are "irrelevant".
            Default 0.1 (near-zero correlation).

    Returns:
        Float in [0.0, 1.0]: fraction of discovered edges involving at least
        one weak concept. np.nan if concept_quality is None.
        0.0 if no edges discovered.
    """
    if concept_quality is None:
        return float("nan")

    n_discovered = int(pred_adj.sum())
    if n_discovered == 0:
        return 0.0

    irrelevant = concept_quality < quality_threshold  # (d,) bool
    # Edge (i,j) flagged if either endpoint i or j is irrelevant
    edge_flagged = irrelevant[:, None] | irrelevant[None, :]  # (d, d) bool
    icc_val = float((pred_adj * edge_flagged).sum()) / float(n_discovered)
    return float(np.clip(icc_val, 0.0, 1.0))
