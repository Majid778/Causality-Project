"""CLI entry point: generate all publication figures from experiment results.

Usage:
    python -m src.visualization.plot [options]

Options:
    --results_dir   path to checkpoint JSONs  (default: data/results)
    --output_dir    where to write figures    (default: reports/figures)
    --dataset       which dataset to plot     (default: causal3dident)
"""

import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description="Generate publication figures from experiment grid results"
    )
    parser.add_argument(
        "--results_dir", default="data/results",
        help="Directory containing checkpoint JSONs (default: data/results)",
    )
    parser.add_argument(
        "--output_dir", default="reports/figures",
        help="Directory to write figure PNGs (default: reports/figures)",
    )
    parser.add_argument(
        "--dataset", default="causal3dident",
        choices=["causal3dident", "cub200"],
        help="Dataset to plot (default: causal3dident)",
    )
    args = parser.parse_args()

    from src.visualization.figures import generate_all_figures
    from src.data.ground_truth import (
        get_causal3dident_ground_truth,
        get_cub200_ground_truth,
    )

    if args.dataset == "causal3dident":
        gt_adj, var_names = get_causal3dident_ground_truth()
    else:
        gt_adj, var_names = get_cub200_ground_truth()

    print(f"Generating figures for dataset='{args.dataset}'")
    print(f"  results_dir : {args.results_dir}")
    print(f"  output_dir  : {args.output_dir}")

    created = generate_all_figures(
        args.results_dir,
        args.output_dir,
        gt_adj,
        var_names,
        dataset=args.dataset,
    )

    if created:
        print(f"\nCreated {len(created)} figures:")
        for p in created:
            print(f"  {p}")
    else:
        print("\nNo results found in results_dir. Run the grid first:")
        print("  python -m src.experiments.run_grid --datasets causal3dident")


if __name__ == "__main__":
    main()
