"""Sample-size sweep for §5.6: PC SHD vs N across 3 representations."""
import json
from pathlib import Path

import numpy as np

from src.experiments.grid import run_cell
from src.experiments.run_grid import load_causal3dident_data


SWEEP_N = [500, 2000, 10000, 50000]
REPRS = ["ica", "pcbm", "rp"]
ALGO = "pc"
N_RESAMPLES = 30
SEED = 42
OUT_DIR = Path("data/results/sweep")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    X, labels, gt_adj, raw_latents = load_causal3dident_data(split="train")
    print(f"Loaded X={X.shape}, raw_latents={raw_latents.shape}")

    for N in SWEEP_N:
        for repr_name in REPRS:
            out = OUT_DIR / f"sweep_{repr_name}_{ALGO}_N{N}.json"
            if out.exists():
                print(f"  [cached] {out.name}")
                continue
            print(f"  [running] repr={repr_name} N={N}")
            cell = run_cell(
                repr_name=repr_name,
                algo_name=ALGO,
                X=X,
                gt_adj=gt_adj,
                labels=labels,
                raw_latents=raw_latents,
                dataset="causal3dident",
                n_resamples=N_RESAMPLES,
                subsample_size=N,
                random_state=SEED,
            )
            with open(out, "w") as f:
                json.dump(cell, f, indent=2)

    # Aggregate to CSV
    import pandas as pd
    rows = []
    for f in sorted(OUT_DIR.glob("sweep_*.json")):
        c = json.load(open(f))
        rows.append({
            "repr": c["repr"],
            "algo": c["algo"],
            "N": c["subsample_size"],
            "shd_mean": c["shd_mean"],
            "shd_std": c["shd_std"],
            "shd_cpdag_mean": c.get("shd_cpdag_mean", float("nan")),
            "skeleton_f1_mean": c.get("skeleton_f1_mean", float("nan")),
        })
    df = pd.DataFrame(rows).sort_values(["repr", "N"])
    df.to_csv(OUT_DIR / "sweep.csv", index=False)
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
