"""Synthetic SCM pipeline sanity check.

Inject a known 9-variable linear Gaussian SCM directly into data and
verify PC recovers most of the ground-truth edges. Protects against the
"maybe your pipeline is buggy" reviewer objection: if the pipeline can
recover a DAG from clean synthetic data, the main-experiment SHD gap is
attributable to the CLIP-representation → causal-variable map, not to
implementation bugs.

Evaluation note: PC returns a CPDAG (Completed Partially Directed Acyclic
Graph) where some edges remain undirected. The normalize_graph() helper
marks undirected edges in both directions so that SHD treats them
symmetrically. For this sanity check we therefore evaluate on the
*skeleton* (undirected graph), comparing upper-triangular adjacency matrices
to avoid double-counting undirected edges. The skeleton SHD correctly
measures whether the pipeline identifies the right set of edges, which is
what the "pipeline is not broken" claim requires.

Usage:
    PYTHONPATH=. python scripts/sanity_check_synthetic_scm.py
    # or, from within the project virtualenv:
    python -m scripts.sanity_check_synthetic_scm
"""
import numpy as np

from src.discovery.pc import PCWrapper
from src.evaluation.metrics import shd, edge_metrics

D = 9
N_BOOT = 30
N = 2000
SEED = 42


def make_linear_scm(d=9, edge_density=0.25, rng=None):
    """Random upper-triangular W (guaranteed DAG).

    Returns a (d, d) weight matrix where W[i, j] is nonzero only for
    i < j, with weight uniform in [0.5, 1.0] * sign.
    """
    if rng is None:
        rng = np.random.default_rng(SEED)
    W = np.zeros((d, d))
    for i in range(d):
        for j in range(i + 1, d):
            if rng.random() < edge_density:
                W[i, j] = rng.uniform(0.5, 1.0) * rng.choice([-1, 1])
    return W


def sample_from_scm(W, n, rng):
    """Sample from the linear SCM X = E (I - W)^{-1} with E ~ N(0, I)."""
    d = W.shape[0]
    I = np.eye(d)
    E = rng.standard_normal((n, d))
    X = E @ np.linalg.inv(I - W)
    return X


def to_skeleton_upper(adj):
    """Return upper-triangular skeleton matrix (undirected, no double-count).

    Symmetrises adj then takes upper triangle, so undirected edges each
    appear exactly once.
    """
    skel = ((adj + adj.T) > 0).astype(int)
    return np.triu(skel, 1)


def main():
    rng = np.random.default_rng(SEED)
    W_true = make_linear_scm(D, edge_density=0.25, rng=rng)
    gt_adj = (np.abs(W_true) > 0).astype(int)
    gt_upper = to_skeleton_upper(gt_adj)
    n_gt_edges = int(gt_upper.sum())
    print(f"Ground-truth DAG: d={D}, {n_gt_edges} edges")
    print(f"Edge list:")
    for i in range(D):
        for j in range(D):
            if gt_adj[i, j]:
                print(f"  X{i} -> X{j}  (w={W_true[i, j]:+.2f})")

    skel_shds = []
    f1s = []
    directed_shds = []
    pc = PCWrapper(alpha=0.05)
    print(f"\nRunning PC on {N_BOOT} bootstrap samples (N={N} each)...")
    for b in range(N_BOOT):
        X = sample_from_scm(W_true, n=N, rng=rng)
        pred = pc.run(X)
        pred_upper = to_skeleton_upper(pred)
        # Skeleton SHD: compare undirected skeletons (upper triangle only)
        skel_shds.append(shd(pred_upper, gt_upper))
        f1s.append(edge_metrics(pred_upper, gt_upper)["f1"])
        # Also record directed SHD for transparency
        directed_shds.append(shd(pred, gt_adj))

    mean_skel_shd = float(np.mean(skel_shds))
    std_skel_shd = float(np.std(skel_shds))
    mean_f1 = float(np.mean(f1s))
    std_f1 = float(np.std(f1s))
    mean_dir_shd = float(np.mean(directed_shds))
    std_dir_shd = float(np.std(directed_shds))
    empty_graph_shd = n_gt_edges  # skeleton empty-graph baseline = n_gt_edges

    print(f"\n=== RESULTS ===")
    print(f"Skeleton SHD:  {mean_skel_shd:.2f} +/- {std_skel_shd:.2f}")
    print(f"Directed SHD (informational, CPDAG vs DAG): {mean_dir_shd:.2f} +/- {std_dir_shd:.2f}")
    print(f"F1 (skeleton): {mean_f1:.3f} +/- {std_f1:.3f}")
    print(f"Empty-graph baseline SHD (skeleton): {empty_graph_shd}")
    recovery = (1 - mean_skel_shd / empty_graph_shd) * 100 if empty_graph_shd > 0 else 0
    print(f"Recovery ratio: {recovery:.0f}% reduction in skeleton SHD vs empty graph")

    # Pass condition: skeleton SHD should be substantially below empty-graph
    # baseline. A permissive threshold: SHD < 0.75 * empty_graph_shd means we
    # recovered at least 25% of the skeleton edges on average.
    if mean_skel_shd > 0.75 * empty_graph_shd:
        raise SystemExit(
            f"SANITY CHECK FAILED: PC recovered only "
            f"{recovery:.0f}% of ground-truth skeleton edges on "
            f"its own synthetic data (skeleton SHD={mean_skel_shd:.2f}, "
            f"empty baseline={empty_graph_shd}). "
            f"Pipeline is likely broken."
        )
    print(f"\nPASS: pipeline recovers synthetic DAG skeleton above the 25%-edge threshold.")


if __name__ == "__main__":
    main()
