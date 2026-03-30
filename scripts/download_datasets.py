"""CLI script to download Causal3DIdent and CUB-200-2011 datasets.

Usage:
    python scripts/download_datasets.py --dataset all
    python scripts/download_datasets.py --dataset causal3dident
    python scripts/download_datasets.py --dataset cub200
"""

import argparse
from pathlib import Path

import yaml

from src.data.causal3dident import download_causal3dident
from src.data.cub200 import download_cub200


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download datasets for the causal benchmark project."
    )
    parser.add_argument(
        "--dataset",
        choices=["causal3dident", "cub200", "all"],
        default="all",
        help="Which dataset to download (default: all).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="Path to the configuration YAML file.",
    )
    args = parser.parse_args()

    # Load config for paths
    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    raw_dir = Path(cfg["data"]["causal3dident"]["raw_dir"]).parent

    if args.dataset in ("causal3dident", "all"):
        print("=" * 60)
        print("Causal3DIdent")
        print("=" * 60)
        path = download_causal3dident(raw_dir)
        print(f"  Location: {path}")

    if args.dataset in ("cub200", "all"):
        print("=" * 60)
        print("CUB-200-2011")
        print("=" * 60)
        path = download_cub200(raw_dir)
        print(f"  Location: {path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
