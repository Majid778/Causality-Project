"""Test that the --seed CLI arg changes bootstrap results end-to-end."""
import numpy as np

from src.experiments.grid import run_cell


def test_different_seeds_give_different_results():
    """Changing random_state on run_cell must actually change the
    bootstrap's resampling sequence or the representation fitting.
    If both seeds produce identical output, seed threading is broken."""
    rng = np.random.default_rng(0)
    N = 128
    X = rng.standard_normal((N, 1024)).astype(np.float32)
    gt_adj = np.zeros((9, 9), dtype=int)
    gt_adj[0, 1] = 1

    cell_a = run_cell(
        repr_name="ica",
        algo_name="pc",
        X=X,
        gt_adj=gt_adj,
        n_resamples=5,
        subsample_size=64,
        random_state=1,
    )
    cell_b = run_cell(
        repr_name="ica",
        algo_name="pc",
        X=X,
        gt_adj=gt_adj,
        n_resamples=5,
        subsample_size=64,
        random_state=2,
    )

    # At least one of the bootstrap stats should differ between seeds.
    differs = (
        cell_a["shd_mean"] != cell_b["shd_mean"]
        or cell_a["shd_std"] != cell_b["shd_std"]
        or np.any(np.array(cell_a["edge_stability"]) != np.array(cell_b["edge_stability"]))
    )
    assert differs, (
        f"Changing random_state from 1 to 2 produced identical bootstrap stats "
        f"(seed 1 shd_mean={cell_a['shd_mean']}, seed 2 shd_mean={cell_b['shd_mean']}). "
        f"Seed is not being threaded through the bootstrap or the representation."
    )


def test_same_seed_gives_identical_results():
    """Control: rerunning with the same seed must produce identical output
    (reproducibility invariant)."""
    rng = np.random.default_rng(0)
    N = 128
    X = rng.standard_normal((N, 1024)).astype(np.float32)
    gt_adj = np.zeros((9, 9), dtype=int)
    gt_adj[0, 1] = 1

    cell_a = run_cell(
        repr_name="ica",
        algo_name="pc",
        X=X,
        gt_adj=gt_adj,
        n_resamples=5,
        subsample_size=64,
        random_state=42,
    )
    cell_b = run_cell(
        repr_name="ica",
        algo_name="pc",
        X=X,
        gt_adj=gt_adj,
        n_resamples=5,
        subsample_size=64,
        random_state=42,
    )

    assert cell_a["shd_mean"] == cell_b["shd_mean"], (
        "Same seed produced different shd_mean — pipeline is non-deterministic"
    )
    assert cell_a["shd_std"] == cell_b["shd_std"], (
        "Same seed produced different shd_std — pipeline is non-deterministic"
    )
