"""Publication-quality figure generation for the causal structure recovery benchmark.

All functions produce static PNG files. matplotlib/seaborn/networkx are imported
lazily inside each function to avoid slow imports at module load time.
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend; must be set before pyplot import

import numpy as np
from pathlib import Path


# ---------------------------------------------------------------------------
# SHD heatmap
# ---------------------------------------------------------------------------

def plot_shd_heatmap(df, output_dir, dataset="causal3dident"):
    """Seaborn heatmap: repr (rows) × algo (cols), colored by shd_mean.

    Each cell is annotated with "{shd_mean:.1f}\\n±{shd_std:.1f}".
    Repr order: pcbm, supervised, ica, pca, rp (semantic → statistical → null).

    Args:
        df: pandas DataFrame from build_results_table(); must have columns
            dataset, repr, algo, shd_mean, shd_std.
        output_dir: Directory in which to write the PNG file.
        dataset: Filter rows to this dataset name.

    Returns:
        Path to the created PNG file.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    import pandas as pd

    sub = df[df["dataset"] == dataset].copy()

    pivot_mean = sub.pivot(index="repr", columns="algo", values="shd_mean")
    pivot_std  = sub.pivot(index="repr", columns="algo", values="shd_std")

    repr_order = [r for r in ["pcbm", "supervised", "ica", "pca", "rp"]
                  if r in pivot_mean.index]
    algo_order = [a for a in ["pc", "ges", "notears"] if a in pivot_mean.columns]
    pivot_mean = pivot_mean.reindex(index=repr_order, columns=algo_order)
    pivot_std  = pivot_std.reindex(index=repr_order,  columns=algo_order)

    # Build annotation strings
    annot = pivot_mean.copy().astype(object)
    for r in pivot_mean.index:
        for c in pivot_mean.columns:
            m = pivot_mean.loc[r, c]
            s = pivot_std.loc[r, c]
            if pd.notna(m) and pd.notna(s):
                annot.loc[r, c] = f"{m:.1f}\n\u00b1{s:.1f}"
            else:
                annot.loc[r, c] = "\u2014"

    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(
        pivot_mean.astype(float),
        annot=annot,
        fmt="s",
        cmap="YlOrRd_r",
        linewidths=0.5,
        ax=ax,
        cbar_kws={"label": "SHD (lower = better)"},
    )
    ax.set_title(f"SHD \u2014 {dataset}", fontsize=13, fontweight="bold")
    ax.set_xlabel("Algorithm", fontsize=11)
    ax.set_ylabel("Representation", fontsize=11)
    ax.tick_params(axis="both", labelsize=10)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    out = output_dir / f"shd_heatmap_{dataset}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# DAG comparison
# ---------------------------------------------------------------------------

def plot_dag_comparison(stability_matrix, gt_adj, var_names, title, output_path):
    """Side-by-side plot of ground-truth DAG vs consensus discovered DAG.

    Consensus adjacency = stability_matrix >= 0.5 (majority-vote edges).

    Edge colours in the discovered panel:
      - TP (gt=1, pred=1): green solid
      - FP (gt=0, pred=1): red dashed
      - FN (gt=1, pred=0): grey dotted

    Layout is fixed (spring_layout seed=42) so repeated calls produce
    identical node positions.

    Args:
        stability_matrix: (d, d) float array; fraction of bootstrap resamples
            in which each edge was present (from run_cell edge_stability).
        gt_adj: (d, d) int binary ground-truth adjacency matrix.
        var_names: List of d variable name strings.
        title: Figure suptitle string.
        output_path: Full path (including filename) for the PNG output.

    Returns:
        Path to the created PNG file.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    import networkx as nx

    stability_matrix = np.array(stability_matrix, dtype=float)
    gt_adj = np.array(gt_adj, dtype=int)
    pred_adj = (stability_matrix >= 0.5).astype(int)
    np.fill_diagonal(pred_adj, 0)
    d = len(var_names)

    G_gt   = nx.DiGraph()
    G_pred = nx.DiGraph()
    G_gt.add_nodes_from(range(d))
    G_pred.add_nodes_from(range(d))
    for i in range(d):
        for j in range(d):
            if gt_adj[i, j] == 1:
                G_gt.add_edge(i, j)
            if pred_adj[i, j] == 1:
                G_pred.add_edge(i, j)

    pos    = nx.spring_layout(G_gt, seed=42, k=1.5)
    labels = {i: var_names[i] for i in range(d)}
    cs     = "arc3,rad=0.1"

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # --- Left panel: ground truth ---
    ax = axes[0]
    nx.draw_networkx_nodes(G_gt, pos, ax=ax, node_color="#AED6F1", node_size=600)
    nx.draw_networkx_labels(G_gt, pos, labels, ax=ax, font_size=8)
    nx.draw_networkx_edges(
        G_gt, pos, ax=ax, edge_color="black",
        arrows=True, arrowsize=15, connectionstyle=cs,
    )
    ax.set_title("Ground Truth", fontsize=11, fontweight="bold")
    ax.axis("off")

    # --- Right panel: discovered ---
    ax = axes[1]
    tp_edges = [(i, j) for i in range(d) for j in range(d)
                if gt_adj[i, j] == 1 and pred_adj[i, j] == 1]
    fp_edges = [(i, j) for i in range(d) for j in range(d)
                if gt_adj[i, j] == 0 and pred_adj[i, j] == 1]
    fn_edges = [(i, j) for i in range(d) for j in range(d)
                if gt_adj[i, j] == 1 and pred_adj[i, j] == 0]

    nx.draw_networkx_nodes(G_pred, pos, ax=ax, node_color="#AED6F1", node_size=600)
    nx.draw_networkx_labels(G_pred, pos, labels, ax=ax, font_size=8)

    if tp_edges:
        nx.draw_networkx_edges(
            G_pred, pos, edgelist=tp_edges, ax=ax,
            edge_color="#27AE60", arrows=True, arrowsize=15, connectionstyle=cs,
        )
    if fp_edges:
        nx.draw_networkx_edges(
            G_pred, pos, edgelist=fp_edges, ax=ax,
            edge_color="#E74C3C", style="dashed", arrows=True,
            arrowsize=15, connectionstyle=cs,
        )
    if fn_edges:
        G_fn = nx.DiGraph()
        G_fn.add_nodes_from(range(d))
        for e in fn_edges:
            G_fn.add_edge(*e)
        nx.draw_networkx_edges(
            G_fn, pos, edgelist=fn_edges, ax=ax,
            edge_color="#AAB7B8", style="dotted", arrows=True,
            arrowsize=10, connectionstyle=cs,
        )

    legend_handles = [
        mpatches.Patch(color="#27AE60", label=f"TP ({len(tp_edges)})"),
        mpatches.Patch(color="#E74C3C", label=f"FP ({len(fp_edges)})"),
        mpatches.Patch(color="#AAB7B8", label=f"FN ({len(fn_edges)})"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=9)
    ax.set_title(f"Discovered \u2014 {title}", fontsize=11, fontweight="bold")
    ax.axis("off")

    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# Edge stability heatmap
# ---------------------------------------------------------------------------

def plot_edge_stability_heatmap(stability_matrix, var_names, title, output_path):
    """Seaborn heatmap of bootstrap edge stability values.

    Cell (i, j) shows the fraction of bootstrap resamples in which the
    directed edge i -> j was present. Diagonal is masked.

    Args:
        stability_matrix: (d, d) float array of edge stability values in [0, 1].
        var_names: List of d variable name strings (rows = causes, cols = effects).
        title: Axes title string.
        output_path: Full path (including filename) for the PNG output.

    Returns:
        Path to the created PNG file.
    """
    import matplotlib.pyplot as plt
    import seaborn as sns

    S = np.array(stability_matrix, dtype=float)
    np.fill_diagonal(S, np.nan)  # mask diagonal

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        S,
        xticklabels=var_names,
        yticklabels=var_names,
        vmin=0,
        vmax=1,
        cmap="Blues",
        ax=ax,
        cbar_kws={"label": "Edge stability (fraction of resamples)"},
        linewidths=0.3,
        mask=np.isnan(S),
        annot=True,
        fmt=".2f",
    )
    ax.set_title(f"Edge Stability \u2014 {title}", fontsize=12, fontweight="bold")
    ax.set_xlabel("Effect", fontsize=10)
    ax.set_ylabel("Cause", fontsize=10)
    ax.tick_params(axis="both", labelsize=8)
    plt.xticks(rotation=45, ha="right")
    plt.yticks(rotation=0)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ---------------------------------------------------------------------------
# generate_all_figures
# ---------------------------------------------------------------------------

def generate_all_figures(
    results_dir,
    output_dir,
    gt_adj,
    var_names,
    dataset="causal3dident",
):
    """Generate all publication figures for a given dataset.

    Produces:
    - One SHD heatmap (repr × algo)
    - One DAG comparison PNG per (repr, algo) cell
    - One edge stability heatmap PNG per (repr, algo) cell

    Args:
        results_dir: Directory containing checkpoint JSON files from run_all_cells().
        output_dir: Directory to write figure PNGs.
        gt_adj: (d, d) int binary ground-truth adjacency matrix.
        var_names: List of d variable name strings.
        dataset: Dataset name used to filter checkpoint files.

    Returns:
        List of Path objects for all created PNG files.
    """
    import json
    from src.experiments.grid import build_results_table

    results_dir = Path(results_dir)
    output_dir  = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    created = []

    # 1. SHD heatmap — needs at least one row for this dataset
    df = build_results_table(results_dir)
    if not df.empty and dataset in df["dataset"].values:
        p = plot_shd_heatmap(df, output_dir, dataset=dataset)
        created.append(p)

    # 2. Per-cell: DAG comparison + edge stability
    for ckpt in sorted(results_dir.glob(f"{dataset}_*.json")):
        with open(ckpt) as f:
            cell = json.load(f)

        repr_name = cell["repr"]
        algo_name = cell["algo"]
        stability = np.array(cell["edge_stability"], dtype=float)
        tag       = f"{repr_name}_{algo_name}"

        p_dag = plot_dag_comparison(
            stability,
            gt_adj,
            var_names,
            title=f"{repr_name} / {algo_name}",
            output_path=output_dir / f"dag_{dataset}_{tag}.png",
        )
        created.append(p_dag)

        p_stab = plot_edge_stability_heatmap(
            stability,
            var_names,
            title=f"{repr_name} / {algo_name}",
            output_path=output_dir / f"stability_{dataset}_{tag}.png",
        )
        created.append(p_stab)

    return created
