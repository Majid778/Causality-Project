"""Plot SHD vs log(N) for the sample-size sweep. Uses CPDAG-aware SHD
as the primary metric (see A15 rationale)."""
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

SWEEP_CSV = Path("data/results/sweep/sweep.csv")
OUT_PNG = Path("reports/figures/sweep_shd_vs_n.png")


def main():
    df = pd.read_csv(SWEEP_CSV)
    # Prefer CPDAG-aware SHD if available, else naive SHD
    use_cpdag = "shd_cpdag_mean" in df.columns and df["shd_cpdag_mean"].notna().all()
    y_col = "shd_cpdag_mean" if use_cpdag else "shd_mean"
    y_label = "CPDAG-aware SHD" if use_cpdag else "Directed SHD"

    fig, ax = plt.subplots(figsize=(6, 4))
    colors = {"ica": "tab:blue", "pcbm": "tab:orange", "rp": "tab:gray"}
    labels_map = {"ica": "FastICA", "pcbm": "zero-shot probe", "rp": "random projection"}
    for repr_name, g in df.groupby("repr"):
        g = g.sort_values("N")
        ax.errorbar(
            g["N"], g[y_col],
            yerr=g["shd_std"] if "shd_std" in g else None,
            marker="o", capsize=3,
            color=colors.get(repr_name, None),
            label=labels_map.get(repr_name, repr_name),
        )
    ax.set_xscale("log")
    ax.set_xlabel("Subsample size N")
    ax.set_ylabel(f"{y_label} (mean ± bootstrap std)")
    ax.set_title("Sample-size sensitivity — PC algorithm")
    ax.axhline(10, color="gray", linestyle=":", alpha=0.5, label="empty graph baseline (SHD=10)")
    ax.legend()
    fig.tight_layout()
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PNG, dpi=150)
    print(f"Saved: {OUT_PNG}")


if __name__ == "__main__":
    main()
