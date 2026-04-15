"""Experiment grid runner: 6 repr x 5 algo x 2 datasets = 60 cells.

Each cell runs bootstrap_metrics() and checkpoints the result to disk as
{dataset}_{repr}_{algo}.json so interrupted runs can be resumed.
"""

import json
import numpy as np
from pathlib import Path

REPR_NAMES = ["pcbm", "pcbm_cav", "supervised", "ica", "pca", "rp"]
ALGO_NAMES = ["pc", "pc_kci", "ges", "notears", "lingam"]

# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

def _build_repr(repr_name, n_components=9, random_state=42):
    from src.representations import (
        PCBMRepresentation,
        CAVBasedPCBM,
        SupervisedProbeRepresentation,
        ICARepresentation,
        PCARepresentation,
        RandomProjectionRepresentation,
    )
    _REPR_MAP = {
        "pcbm":       lambda n: PCBMRepresentation(n_components=n),
        "pcbm_cav":   lambda n: CAVBasedPCBM(n_components=n, split="median", random_state=random_state),
        "supervised": lambda n: SupervisedProbeRepresentation(n_components=n),
        "ica":        lambda n: ICARepresentation(n_components=n, random_state=random_state),
        "pca":        lambda n: PCARepresentation(n_components=n, random_state=random_state),
        "rp":         lambda n: RandomProjectionRepresentation(n_components=n, random_state=random_state),
    }
    if repr_name not in _REPR_MAP:
        raise ValueError(f"Unknown repr: {repr_name!r}. Choose from {list(_REPR_MAP)}")
    return _REPR_MAP[repr_name](n_components)


def _build_wrapper(algo_name):
    from src.discovery import PCWrapper, GESWrapper, NOTEARSWrapper, LiNGAMWrapper
    _ALGO_MAP = {
        "pc":      lambda: PCWrapper(alpha=0.05),
        "pc_kci":  lambda: PCWrapper(alpha=0.05, indep_test="kci"),
        "ges":     lambda: GESWrapper(),
        "notears": lambda: NOTEARSWrapper(lambda1=0.1, threshold=0.05),
        "lingam":  lambda: LiNGAMWrapper(),
    }
    if algo_name not in _ALGO_MAP:
        raise ValueError(f"Unknown algo: {algo_name!r}. Choose from {list(_ALGO_MAP)}")
    return _ALGO_MAP[algo_name]()


# ---------------------------------------------------------------------------
# run_cell
# ---------------------------------------------------------------------------

def run_cell(
    repr_name,
    algo_name,
    X,
    gt_adj,
    labels=None,
    raw_latents=None,
    dataset="unknown",
    n_resamples=500,
    subsample_size=None,
    subsample_size_map=None,
    random_state=42,
):
    """Run one grid cell: fit repr → bootstrap discovery → return result dict.

    Args:
        repr_name: One of REPR_NAMES.
        algo_name: One of ALGO_NAMES.
        X: (N, D) float64 input array (raw embeddings or latents).
        gt_adj: (d, d) int binary ground-truth adjacency matrix.
        labels: (N, d) float array required for supervised representation.
        raw_latents: (N, 10) raw Causal3DIdent latents for ICC computation
            (PCBM only). concept_latent_correlations excludes col 5 internally.
        dataset: Dataset name for bookkeeping.
        n_resamples: Number of bootstrap resamples.
        subsample_size: Default subsample size per resample (default: N).
        subsample_size_map: Optional dict mapping algo names to subsample sizes,
            e.g. {"ges": 10000}. Overrides subsample_size for matching algos.
        random_state: RNG seed.

    Returns:
        dict with keys: dataset, repr, algo, shd_mean, shd_std,
        shd_ci_low, shd_ci_high, precision_mean, recall_mean, f1_mean,
        icc, edge_stability, n_resamples, subsample_size.
    """
    from src.evaluation import bootstrap_metrics, icc as icc_fn

    # Resolve effective subsample size for this algo
    effective_subsample = (
        subsample_size_map.get(algo_name, subsample_size)
        if subsample_size_map is not None
        else subsample_size
    )

    # 1. Build and fit representation
    repr_obj = _build_repr(repr_name, n_components=gt_adj.shape[0], random_state=random_state)
    if repr_name == "supervised":
        if labels is None:
            raise ValueError("labels required for supervised representation")
        repr_obj.fit(X, labels)
    elif repr_name == "pcbm_cav":
        if labels is None:
            raise ValueError("labels required for CAV-based PCBM representation")
        repr_obj.fit(X, labels)
    else:
        repr_obj.fit(X)

    # 2. Get (N, d) representation matrix
    Z = repr_obj.transform(X).astype(np.float64)

    # 3. Build wrapper
    wrapper = _build_wrapper(algo_name)

    # 4. Bootstrap
    result = bootstrap_metrics(
        Z,
        wrapper.run,
        gt_adj,
        n_resamples=n_resamples,
        subsample_size=effective_subsample,
        random_state=random_state,
    )

    # 5. ICC (PCBM only — requires raw CLIP embeddings X and raw 10-col latents)
    icc_val = float("nan")
    if repr_name == "pcbm":
        # concept_latent_correlations expects:
        #   embeddings: (N, 1024) raw CLIP embeddings     → pass X
        #   latents_npy: (N, 10) raw Causal3DIdent latents → pass raw_latents
        # Fall back to `labels` only if raw_latents is absent AND labels has 10 cols.
        latents_for_icc = raw_latents
        if latents_for_icc is None and labels is not None and labels.shape[1] == 10:
            latents_for_icc = labels
        if latents_for_icc is not None:
            cq_dict = repr_obj.concept_latent_correlations(X, latents_for_icc)
            # Convert dict → array of |Spearman r| in concept_names_ order
            cq_arr = np.array(
                [abs(cq_dict[name]) for name in repr_obj.concept_names_],
                dtype=float,
            )
            stable_adj = (result["edge_stability"] >= 0.5).astype(int)
            icc_val = icc_fn(stable_adj, cq_arr)

    return {
        "dataset":        dataset,
        "repr":           repr_name,
        "algo":           algo_name,
        "shd_mean":       result["shd_mean"],
        "shd_std":        result["shd_std"],
        "shd_ci_low":     result["shd_ci_low"],
        "shd_ci_high":    result["shd_ci_high"],
        "precision_mean": result["precision_mean"],
        "recall_mean":    result["recall_mean"],
        "f1_mean":        result["f1_mean"],
        "icc":                  icc_val,
        "shd_cpdag_mean":       result["shd_cpdag_mean"],
        "shd_cpdag_std":        result["shd_cpdag_std"],
        "skeleton_f1_mean":     result["skeleton_f1_mean"],
        "orientation_f1_mean":  result["orientation_f1_mean"],
        "edge_stability":       result["edge_stability"].tolist(),
        "n_resamples":          n_resamples,
        "subsample_size":       effective_subsample,
    }


# ---------------------------------------------------------------------------
# run_all_cells
# ---------------------------------------------------------------------------

def run_all_cells(
    X,
    gt_adj,
    results_dir,
    labels=None,
    raw_latents=None,
    dataset="unknown",
    n_resamples=500,
    subsample_size=None,
    subsample_size_map=None,
    random_state=42,
    repr_names=None,
    algo_names=None,
):
    """Run (or resume) the full repr × algo grid for one dataset.

    Checkpoints each cell as {dataset}_{repr}_{algo}.json in results_dir.
    Already-completed cells are loaded from disk without re-running.

    Args:
        X: (N, D) input array.
        gt_adj: (d, d) ground-truth adjacency matrix.
        results_dir: Directory for checkpoint JSON files.
        labels: Optional (N, d) labels for supervised repr.
        raw_latents: Optional (N, 10) raw Causal3DIdent latents passed to ICC
            computation for PCBM cells. Pass None for CUB-200.
        dataset: Dataset name used in checkpoint filenames.
        n_resamples: Bootstrap resamples per cell.
        subsample_size: Default resample size (default: N).
        subsample_size_map: Optional dict mapping algo names to subsample sizes,
            e.g. {"ges": 10000} to give GES larger subsamples than PC/NOTEARS.
        random_state: RNG seed.
        repr_names: Subset of REPR_NAMES to run (default: all).
        algo_names: Subset of ALGO_NAMES to run (default: all).

    Returns:
        List of result dicts, one per completed cell.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    reprs = repr_names if repr_names is not None else REPR_NAMES
    algos = algo_names if algo_names is not None else ALGO_NAMES
    results = []

    for repr_name in reprs:
        # Skip label-dependent representations if no labels provided
        if repr_name in ("supervised", "pcbm_cav") and labels is None:
            continue
        for algo_name in algos:
            ckpt = results_dir / f"{dataset}_{repr_name}_{algo_name}.json"

            if ckpt.exists():
                with open(ckpt) as f:
                    cell = json.load(f)
                print(f"  [cached]  {dataset}/{repr_name}/{algo_name}")
            else:
                print(f"  [running] {dataset}/{repr_name}/{algo_name} ...")
                cell = run_cell(
                    repr_name,
                    algo_name,
                    X,
                    gt_adj,
                    labels=labels,
                    raw_latents=raw_latents,
                    dataset=dataset,
                    n_resamples=n_resamples,
                    subsample_size=subsample_size,
                    subsample_size_map=subsample_size_map,
                    random_state=random_state,
                )
                with open(ckpt, "w") as f:
                    json.dump(cell, f, indent=2)

            results.append(cell)

    return results


# ---------------------------------------------------------------------------
# build_results_table
# ---------------------------------------------------------------------------

def build_results_table(results_dir):
    """Load all checkpoint JSONs from results_dir into a pandas DataFrame.

    Args:
        results_dir: Directory containing {dataset}_{repr}_{algo}.json files.

    Returns:
        pandas DataFrame with one row per cell and columns:
        dataset, repr, algo, shd_mean, shd_std, shd_ci_low, shd_ci_high,
        precision_mean, recall_mean, f1_mean, icc, n_resamples.
    """
    import pandas as pd

    records = []
    for ckpt in sorted(Path(results_dir).glob("*.json")):
        with open(ckpt) as f:
            cell = json.load(f)
        record = {k: cell[k] for k in [
            "dataset", "repr", "algo",
            "shd_mean", "shd_std", "shd_ci_low", "shd_ci_high",
            "precision_mean", "recall_mean", "f1_mean",
            "icc", "n_resamples",
        ]}
        # New A15 metrics — fallback to NaN for pre-A15 checkpoints
        for k in ["shd_cpdag_mean", "shd_cpdag_std", "skeleton_f1_mean", "orientation_f1_mean"]:
            record[k] = cell.get(k, float("nan"))
        records.append(record)
    return pd.DataFrame(records)
