"""Bootstrap evaluation framework for causal discovery.

Provides bootstrap resampling to estimate confidence intervals on SHD and
edge metrics, and edge stability (fraction of resamples where each edge appears).

The bootstrap resamples rows of X with replacement (standard bootstrap).
Use subsample_size < N for large datasets to control runtime.

Usage::

    from src.evaluation.bootstrap import bootstrap_metrics
    result = bootstrap_metrics(X, pc_wrapper.run, gt_adj, n_resamples=500)
    print(f"SHD: {result['shd_mean']:.1f} ± {result['shd_std']:.1f} "
          f"[{result['shd_ci_low']:.1f}, {result['shd_ci_high']:.1f}]")
    print("Edge stability:\\n", result['edge_stability'])
"""

import numpy as np

from src.evaluation.metrics import (
    shd, edge_metrics, shd_cpdag_aware, skeleton_f1, orientation_f1
)


def bootstrap_metrics(
    X: np.ndarray,
    wrapper_fn,
    gt_adj: np.ndarray,
    n_resamples: int = 500,
    subsample_size: int | None = None,
    random_state: int = 42,
) -> dict:
    """Bootstrap causal discovery metrics over resampled data.

    Runs ``wrapper_fn`` on ``n_resamples`` bootstrap resamples of X, computes
    SHD and edge metrics for each resample, and returns aggregated statistics
    plus a 95% percentile confidence interval on SHD.

    Args:
        X: (N, d) float64 data matrix.
        wrapper_fn: Callable (N, d) array → (d, d) binary int adj.
            Pass wrapper.run directly, e.g. ``PCWrapper(alpha=0.05).run``.
        gt_adj: (d, d) binary int ground-truth adjacency matrix.
        n_resamples: Number of bootstrap resamples (default 500).
        subsample_size: Number of rows to resample. Defaults to N (standard
            bootstrap). Set smaller for large datasets to control runtime.
        random_state: Seed for reproducibility.

    Returns:
        Dict with keys:
            shd_mean (float), shd_std (float),
            shd_ci_low (float), shd_ci_high (float)  — 95% percentile CI,
            precision_mean (float), recall_mean (float), f1_mean (float),
            edge_stability (d,d) float ndarray in [0.0, 1.0],
            n_resamples (int).
    """
    n = X.shape[0]
    size = subsample_size if subsample_size is not None else n
    rng = np.random.default_rng(random_state)

    shd_vals: list[float] = []
    prec_vals: list[float] = []
    rec_vals: list[float] = []
    f1_vals: list[float] = []
    shd_cpdag_vals: list[float] = []
    skel_f1_vals: list[float] = []
    orient_f1_vals: list[float] = []
    adj_sum = np.zeros_like(gt_adj, dtype=float)

    for _ in range(n_resamples):
        idx = rng.choice(n, size=size, replace=True)
        X_boot = X[idx]
        pred = wrapper_fn(X_boot)
        shd_vals.append(shd(pred, gt_adj))
        m = edge_metrics(pred, gt_adj)
        prec_vals.append(m["precision"])
        rec_vals.append(m["recall"])
        f1_vals.append(m["f1"])
        shd_cpdag_vals.append(shd_cpdag_aware(pred, gt_adj))
        skel_f1_vals.append(skeleton_f1(pred, gt_adj))
        orient_f1_vals.append(orientation_f1(pred, gt_adj))
        adj_sum += pred

    shd_arr = np.array(shd_vals, dtype=float)

    return {
        "shd_mean": float(np.mean(shd_arr)),
        "shd_std": float(np.std(shd_arr)),
        "shd_ci_low": float(np.percentile(shd_arr, 2.5)),
        "shd_ci_high": float(np.percentile(shd_arr, 97.5)),
        "precision_mean": float(np.mean(prec_vals)),
        "recall_mean": float(np.mean(rec_vals)),
        "f1_mean": float(np.mean(f1_vals)),
        "shd_cpdag_mean": float(np.mean(shd_cpdag_vals)),
        "shd_cpdag_std": float(np.std(shd_cpdag_vals)),
        "skeleton_f1_mean": float(np.mean(skel_f1_vals)),
        "orientation_f1_mean": float(np.mean(orient_f1_vals)),
        "edge_stability": adj_sum / n_resamples,
        "n_resamples": n_resamples,
    }


def edge_stability(
    X: np.ndarray,
    wrapper_fn,
    gt_adj: np.ndarray,
    n_resamples: int = 500,
    subsample_size: int | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Return edge stability matrix from bootstrap resampling.

    For each potential edge (i, j), the stability is the fraction of bootstrap
    resamples in which the edge appears in the discovered graph. High stability
    means the edge is robustly discovered; low stability means it is fragile.

    Args:
        X: (N, d) float64 data matrix.
        wrapper_fn: Callable (N, d) → (d, d) binary int adj.
        gt_adj: (d, d) binary int ground-truth adjacency matrix.
        n_resamples: Number of bootstrap resamples (default 500).
        subsample_size: Rows to resample (default N).
        random_state: Seed for reproducibility.

    Returns:
        (d, d) float ndarray with values in [0.0, 1.0].
    """
    result = bootstrap_metrics(
        X, wrapper_fn, gt_adj,
        n_resamples=n_resamples,
        subsample_size=subsample_size,
        random_state=random_state,
    )
    return result["edge_stability"]
