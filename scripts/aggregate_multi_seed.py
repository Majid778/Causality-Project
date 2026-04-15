"""Aggregate multi-seed grid results into a single table with across-seed std."""
import json
from pathlib import Path
import pandas as pd

SEEDS = [42, 123, 7]
RESULTS_ROOT = Path("data/results")


def main():
    frames = []
    for seed in SEEDS:
        seed_dir = RESULTS_ROOT / f"seed_{seed}"
        # Seed 42 is the current data/results/ root (pre-multi-seed naming)
        if seed == 42 and not seed_dir.exists():
            seed_dir = RESULTS_ROOT
        if not seed_dir.exists():
            print(f"MISSING: {seed_dir}")
            continue
        rows = []
        for ckpt in sorted(seed_dir.glob("causal3dident_*.json")):
            with open(ckpt) as f:
                cell = json.load(f)
            rows.append({
                "dataset": cell["dataset"],
                "repr": cell["repr"],
                "algo": cell["algo"],
                "seed": seed,
                "shd_mean": cell["shd_mean"],
                "shd_std_bootstrap": cell["shd_std"],
                "shd_cpdag_mean": cell.get("shd_cpdag_mean", float("nan")),
                "skeleton_f1_mean": cell.get("skeleton_f1_mean", float("nan")),
                "orientation_f1_mean": cell.get("orientation_f1_mean", float("nan")),
                "precision": cell["precision_mean"],
                "recall": cell["recall_mean"],
                "f1": cell["f1_mean"],
            })
        if rows:
            frames.append(pd.DataFrame(rows))

    if not frames:
        print("No checkpoint data found.")
        return

    df = pd.concat(frames, ignore_index=True)
    agg = (
        df.groupby(["dataset", "repr", "algo"])
          .agg(
              shd_mean_across_seeds=("shd_mean", "mean"),
              shd_std_across_seeds=("shd_mean", "std"),
              shd_std_bootstrap_mean=("shd_std_bootstrap", "mean"),
              shd_cpdag_mean_across_seeds=("shd_cpdag_mean", "mean"),
              skeleton_f1_mean_across_seeds=("skeleton_f1_mean", "mean"),
              orientation_f1_mean_across_seeds=("orientation_f1_mean", "mean"),
              precision=("precision", "mean"),
              recall=("recall", "mean"),
              f1=("f1", "mean"),
          )
          .reset_index()
    )
    out_path = RESULTS_ROOT / "multi_seed_aggregate.csv"
    agg.to_csv(out_path, index=False)
    print(f"Saved: {out_path}")
    print(agg.to_string(index=False))


if __name__ == "__main__":
    main()
