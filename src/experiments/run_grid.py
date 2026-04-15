"""CLI entry point for the experiment grid runner.

Usage:
    python -m src.experiments.run_grid [options]

Options:
    --datasets      causal3dident cub200 (default: causal3dident)
    --split         train or test for Causal3DIdent (default: train)
    --n_resamples   number of bootstrap resamples (default: 500)
    --subsample_size  resample size; default uses all N samples
    --results_dir   output directory for checkpoint JSONs (default: data/results)
    --repr          subset of repr names to run (default: all 5)
    --algo          subset of algo names to run (default: all 3)
    --seed          base random seed for bootstrap and representations (default: 42)
"""

import argparse
import numpy as np
from pathlib import Path

# Causal3DIdent: col 5 (rot_gamma) is excluded per iCITRIS spec.
LATENT_COLS = [0, 1, 2, 3, 4, 6, 7, 8, 9]


def load_causal3dident_data(data_dir="data", split="train", backbone="rn50"):
    """Load Causal3DIdent embeddings, latent labels, and ground-truth DAG.

    Extracts CLIP embeddings lazily: if the .npy cache exists it is loaded
    directly; otherwise embedding extraction is run first (RN50 only).

    Embedding cache resolution by backbone:
      rn50:
        1. ``embeddings/causal3dident_clip_rn50.npy``  — current layout
        2. ``embeddings/causal3dident_{split}.npy``     — legacy layout
        3. Extract on-the-fly from raw images (last resort)
      vitb16:
        1. ``embeddings/causal3dident_clip_vitb16.npy`` — only option
           (if missing, raises FileNotFoundError with instructions)

    For raw latents it tries two layouts (in order):
      1. Per-object files ``raw/causal3dident/trainset/raw_latents_{0..6}.npy``
         (current layout, 7 × 36 k rows, concatenated to (N, 10))
      2. A single ``raw/causal3dident/trainset/latents.npy`` file — legacy
      3. The old monolithic path under ``3DINDENT_DATA/``

    Args:
        data_dir: Project data directory root.
        split: "train" or "test".
        backbone: CLIP backbone slug for embedding cache selection. One of
            "rn50" (default) or "vitb16".

    Returns:
        Tuple of (embeddings, labels, gt_adj, latents_all) where
        - embeddings: (N, D) float32 CLIP embeddings (D depends on backbone)
        - labels: (N, 9) float32 latent values (LATENT_COLS selected)
        - gt_adj: (9, 9) int binary adjacency matrix
        - latents_all: (N, 10) float32 raw latents (all 10 cols, for ICC)
    """
    data_dir = Path(data_dir)

    # ------------------------------------------------------------------
    # 1. Embeddings — resolve path based on backbone
    # ------------------------------------------------------------------
    if backbone == "rn50":
        emb_candidates = [
            data_dir / "embeddings" / "causal3dident_clip_rn50.npy",
            data_dir / "embeddings" / f"causal3dident_{split}.npy",
        ]
        embeddings = None
        for p in emb_candidates:
            if p.exists():
                embeddings = np.load(p).astype(np.float32)
                break
        if embeddings is None:
            from src.data.causal3dident import load_causal3dident_images
            from src.data.embeddings import extract_clip_embeddings
            img_dir = data_dir / "3DINDENT_DATA" / f"3dident_{split}" / "3dident" / split / "images"
            img_paths = load_causal3dident_images(img_dir)
            emb_path_out = emb_candidates[0]
            emb_path_out.parent.mkdir(parents=True, exist_ok=True)
            embeddings = extract_clip_embeddings(img_paths, emb_path_out)
    elif backbone == "vitb16":
        emb_path_vitb16 = data_dir / "embeddings" / "causal3dident_clip_vitb16.npy"
        if not emb_path_vitb16.exists():
            raise FileNotFoundError(
                f"ViT-B/16 embedding cache not found: {emb_path_vitb16}\n"
                "Run: python scripts/extract_embeddings.py "
                "--dataset causal3dident --model ViT-B-16 --pretrained openai"
            )
        embeddings = np.load(emb_path_vitb16).astype(np.float32)
    else:
        raise ValueError(
            f"Unknown backbone: {backbone!r}. Choose 'rn50' or 'vitb16'."
        )

    # ------------------------------------------------------------------
    # 2. Raw latents — try per-object files, then legacy single file
    # ------------------------------------------------------------------
    per_obj_dir = data_dir / "raw" / "causal3dident" / "trainset"
    per_obj_files = sorted(per_obj_dir.glob("raw_latents_*.npy")) if per_obj_dir.exists() else []

    if per_obj_files:
        # Current layout: concatenate 7 per-object files → (N, 10)
        latents_all = np.concatenate(
            [np.load(p).astype(np.float32) for p in per_obj_files], axis=0
        )
    else:
        # Fallback 1: single file in per-object dir
        single_legacy = per_obj_dir / "latents.npy"
        if single_legacy.exists():
            latents_all = np.load(single_legacy).astype(np.float32)
        else:
            # Fallback 2: old monolithic path under 3DINDENT_DATA/
            latents_path = (
                data_dir / "3DINDENT_DATA"
                / f"3dident_{split}" / "3dident" / split / "latents.npy"
            )
            latents_all = np.load(latents_path).astype(np.float32)

    labels = latents_all[:, LATENT_COLS]  # (N, 9)

    from src.data.ground_truth import get_causal3dident_ground_truth
    gt_adj, _ = get_causal3dident_ground_truth()

    return embeddings, labels, gt_adj, latents_all


def load_cub200_data(data_dir="data"):
    """Load CUB-200 embeddings, projected attribute labels, and ground-truth DAG.

    Extracts CLIP embeddings lazily if the cache does not exist. Handles
    multiple on-disk layouts for the embeddings cache and the raw dataset.

    Args:
        data_dir: Project data directory.

    Returns:
        Tuple of (embeddings, labels, gt_adj, None) where
        - embeddings: (N, 1024) float32 CLIP embeddings
        - labels: (N, 10) float32 expert attribute group scores
        - gt_adj: (10, 10) int binary adjacency matrix
        - None: raw_latents placeholder (CUB-200 has no Causal3DIdent latents)
    """
    data_dir = Path(data_dir)

    # Embeddings cache: try current layout (cub200_clip_rn50.npy) then legacy
    # (cub200.npy) then extract on the fly.
    candidate_emb_paths = [
        data_dir / "embeddings" / "cub200_clip_rn50.npy",
        data_dir / "embeddings" / "cub200.npy",
    ]
    embeddings = None
    for p in candidate_emb_paths:
        if p.exists():
            embeddings = np.load(p).astype(np.float32)
            break

    if embeddings is None:
        from src.data.cub200 import load_cub200_images
        from src.data.embeddings import extract_clip_embeddings
        # Try multiple root directories for the raw dataset
        for cub_root in [data_dir / "raw", data_dir / "CUB_2011_DATA", data_dir]:
            try:
                img_paths = load_cub200_images(cub_root)
                break
            except FileNotFoundError:
                continue
        else:
            raise FileNotFoundError(
                "CUB-200 images not found under data/raw/cub200, "
                "data/CUB_2011_DATA, or data/. Run scripts/download_datasets.py "
                "or extract the archive manually."
            )
        emb_path = candidate_emb_paths[0]
        emb_path.parent.mkdir(parents=True, exist_ok=True)
        embeddings = extract_clip_embeddings(img_paths, emb_path)

    # Load attribute matrix via the same multi-layout resolution
    from src.data.cub200 import load_cub200_attributes, EXPERT_ATTRIBUTE_GROUPS
    from src.data.ground_truth import CUB200_VARIABLES
    attr_matrix = None
    attr_names = None
    for attr_root in [data_dir / "raw", data_dir / "CUB_2011_DATA", data_dir]:
        try:
            attr_matrix, attr_names = load_cub200_attributes(attr_root)
            break
        except FileNotFoundError:
            continue
    if attr_matrix is None:
        raise FileNotFoundError(
            "CUB-200 attributes not found under data/raw/cub200, "
            "data/CUB_2011_DATA, or data/."
        )
    N = attr_matrix.shape[0]
    labels = np.zeros((N, 10), dtype=np.float32)
    for i, var in enumerate(CUB200_VARIABLES):
        prefix = EXPERT_ATTRIBUTE_GROUPS[var]
        cols = [j for j, name in enumerate(attr_names) if prefix in name]
        if cols:
            labels[:, i] = attr_matrix[:, cols].mean(axis=1)

    from src.data.ground_truth import get_cub200_ground_truth
    gt_adj, _ = get_cub200_ground_truth()

    return embeddings, labels, gt_adj, None


def main():
    parser = argparse.ArgumentParser(
        description="Run causal discovery experiment grid (5 repr × 3 algo × datasets)"
    )
    parser.add_argument(
        "--datasets", nargs="+", default=["causal3dident"],
        choices=["causal3dident", "cub200"],
        help="Datasets to run (default: causal3dident)",
    )
    parser.add_argument(
        "--split", default="train", choices=["train", "test"],
        help="Causal3DIdent split to use (default: train)",
    )
    parser.add_argument(
        "--n_resamples", type=int, default=500,
        help="Bootstrap resamples per cell (default: 500)",
    )
    parser.add_argument(
        "--subsample_size", type=int, default=None,
        help="Default resample size per bootstrap draw (default: full N)",
    )
    parser.add_argument(
        "--ges_subsample_size", type=int, default=None,
        help="Override subsample size for GES only (default: same as --subsample_size)",
    )
    parser.add_argument(
        "--results_dir", default="data/results",
        help="Output directory for checkpoint JSONs (default: data/results)",
    )
    parser.add_argument(
        "--repr", nargs="+", default=None,
        help="Repr names to run (default: all 5)",
    )
    parser.add_argument(
        "--algo", nargs="+", default=None,
        help="Algo names to run (default: all 3)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Base random seed, threaded through bootstrap and representations (default: 42)",
    )
    parser.add_argument(
        "--backbone", type=str, default="rn50", choices=["rn50", "vitb16"],
        help="CLIP backbone for embedding cache selection (default: rn50).",
    )
    args = parser.parse_args()

    from src.experiments.grid import run_all_cells, build_results_table

    for dataset_name in args.datasets:
        print(f"\n=== {dataset_name} ===")
        if dataset_name == "causal3dident":
            X, labels, gt_adj, raw_latents = load_causal3dident_data(
                split=args.split, backbone=args.backbone
            )
        else:
            X, labels, gt_adj, raw_latents = load_cub200_data()

        print(f"  X: {X.shape}  gt_adj edges: {int(gt_adj.sum())}")

        subsample_size_map = (
            {"ges": args.ges_subsample_size}
            if args.ges_subsample_size is not None
            else None
        )

        run_all_cells(
            X,
            gt_adj,
            results_dir=args.results_dir,
            labels=labels,
            raw_latents=raw_latents,
            dataset=dataset_name,
            n_resamples=args.n_resamples,
            subsample_size=args.subsample_size,
            subsample_size_map=subsample_size_map,
            random_state=args.seed,
            repr_names=args.repr,
            algo_names=args.algo,
        )

    df = build_results_table(args.results_dir)
    print("\n=== Results ===")
    print(
        df[["dataset", "repr", "algo", "shd_mean", "precision_mean", "f1_mean", "icc"]]
        .to_string(index=False)
    )
    csv_path = Path(args.results_dir) / "results.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved: {csv_path}")


if __name__ == "__main__":
    main()
