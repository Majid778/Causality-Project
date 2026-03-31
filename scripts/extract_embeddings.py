"""CLI for batch CLIP RN50 embedding extraction.

Usage:
    python scripts/extract_embeddings.py --dataset all
    python scripts/extract_embeddings.py --dataset causal3dident --device cuda
    python scripts/extract_embeddings.py --dataset cub200 --batch-size 128
"""

import argparse
import sys
import time
from pathlib import Path

import yaml


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract CLIP RN50 embeddings from datasets."
    )
    parser.add_argument(
        "--dataset",
        choices=["causal3dident", "cub200", "all"],
        default="all",
        help="Which dataset to extract embeddings for (default: all).",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/default.yaml",
        help="Path to config YAML (default: configs/default.yaml).",
    )
    parser.add_argument(
        "--device",
        choices=["cuda", "cpu"],
        default=None,
        help="Device for inference (default: auto-detect).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Batch size for embedding extraction (default: from config).",
    )
    args = parser.parse_args()

    # Load config
    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}", file=sys.stderr)
        sys.exit(1)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    emb_config = config["embeddings"]
    data_config = config["data"]
    batch_size = args.batch_size or emb_config["batch_size"]
    output_dir = Path(emb_config["output_dir"])

    # Import here to avoid slow torch import when just checking --help
    from src.data.causal3dident import load_causal3dident_images
    from src.data.cub200 import load_cub200_images
    from src.data.embeddings import extract_clip_embeddings

    datasets = []
    if args.dataset in ("causal3dident", "all"):
        datasets.append("causal3dident")
    if args.dataset in ("cub200", "all"):
        datasets.append("cub200")

    for ds_name in datasets:
        print(f"\n{'='*60}")
        print(f"Extracting embeddings for: {ds_name}")
        print(f"{'='*60}")

        t_start = time.time()

        if ds_name == "causal3dident":
            raw_dir = Path(data_config["causal3dident"]["raw_dir"]).parent
            image_paths = load_causal3dident_images(raw_dir)
            output_path = output_dir / emb_config["causal3dident_file"]
        else:
            raw_dir = Path(data_config["cub200"]["raw_dir"]).parent
            image_paths = load_cub200_images(raw_dir)
            output_path = output_dir / emb_config["cub200_file"]

        print(f"Found {len(image_paths)} images")
        print(f"Output: {output_path}")
        print(f"Batch size: {batch_size}")

        embeddings = extract_clip_embeddings(
            image_paths, output_path,
            batch_size=batch_size,
            device=args.device,
        )

        elapsed = time.time() - t_start
        print(f"\nShape: {embeddings.shape}")
        print(f"Dtype: {embeddings.dtype}")
        print(f"Saved to: {output_path}")
        print(f"Time: {elapsed:.1f}s")

    print("\nDone.")


if __name__ == "__main__":
    main()
