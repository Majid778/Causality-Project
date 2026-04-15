"""Compute Spearman correlation between each zero-shot concept score
and its matching ground-truth latent over the full Causal3DIdent train split.
Print a Markdown table plus summary statistics.

Usage:
    python scripts/report_concept_alignment.py

This is the measured-evidence table for §6.1 of the paper (A7).

Data layout notes:
- Embeddings: data/embeddings/causal3dident_clip_rn50.npy  (252000, 1024)
- Raw latents: data/raw/causal3dident/trainset/raw_latents_{0..6}.npy
               each (36000, 10), concatenated → (252000, 10)
- The script uses the actual data paths rather than run_grid.load_causal3dident_data
  because the cached embedding file uses a different naming convention from
  what run_grid expects (causal3dident_clip_rn50.npy vs causal3dident_train.npy).
"""
import argparse
import sys
from pathlib import Path

# Ensure project root is on sys.path so `src` is importable when the script
# is run from any working directory (e.g. python scripts/report_concept_alignment.py)
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np


def load_embeddings(data_dir: Path) -> np.ndarray:
    """Load pre-computed CLIP RN50 embeddings cache."""
    emb_path = data_dir / "embeddings" / "causal3dident_clip_rn50.npy"
    if not emb_path.exists():
        raise FileNotFoundError(f"Embeddings not found: {emb_path}")
    print(f"  Loading embeddings from {emb_path}")
    return np.load(emb_path).astype(np.float32)


def load_raw_latents(data_dir: Path) -> np.ndarray:
    """Load and concatenate per-object raw_latents_{0..6}.npy files."""
    trainset_dir = data_dir / "raw" / "causal3dident" / "trainset"
    parts = []
    for i in range(7):
        fpath = trainset_dir / f"raw_latents_{i}.npy"
        if not fpath.exists():
            raise FileNotFoundError(f"Raw latents not found: {fpath}")
        parts.append(np.load(fpath).astype(np.float32))
    latents = np.concatenate(parts, axis=0)
    print(f"  Loaded raw_latents: {latents.shape}")
    return latents


def main():
    parser = argparse.ArgumentParser(
        description="Compute concept-latent Spearman correlation table for §6.1"
    )
    parser.add_argument("--data_dir", default="data",
                        help="Project data root (default: data)")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)

    print("Loading Causal3DIdent embeddings and raw latents...")
    embeddings = load_embeddings(data_dir)
    raw_latents = load_raw_latents(data_dir)
    print(f"  embeddings: {embeddings.shape}  raw_latents: {raw_latents.shape}")

    if embeddings.shape[0] != raw_latents.shape[0]:
        raise ValueError(
            f"Shape mismatch: {embeddings.shape[0]} embeddings vs "
            f"{raw_latents.shape[0]} latent rows. Check data ordering."
        )

    print("Fitting PCBM zero-shot concept bank (encodes text prompts via CLIP)...")
    from src.representations.pcbm import PCBMRepresentation, CAUSAL3D_CONCEPT_PROMPTS
    repr_obj = PCBMRepresentation()
    repr_obj.fit(embeddings)

    print("Computing concept-latent Spearman correlations (N=252,000)...")
    r = repr_obj.concept_latent_correlations(embeddings, raw_latents)

    print()
    print("## Concept-Latent Alignment (Spearman r)")
    print()
    print("| Variable | Concept prompt (truncated) | Spearman r | |r| |")
    print("|---|---|---:|---:|")
    for name, val in r.items():
        prompt = CAUSAL3D_CONCEPT_PROMPTS[name]
        short = prompt[:55] + ("..." if len(prompt) > 55 else "")
        print(f"| `{name}` | {short} | {val:+.3f} | {abs(val):.3f} |")

    abs_vals = np.array([abs(v) for v in r.values()])
    print()
    print(f"**Summary:** N={embeddings.shape[0]}, "
          f"mean |r| = {abs_vals.mean():.3f}, "
          f"median |r| = {np.median(abs_vals):.3f}, "
          f"max |r| = {abs_vals.max():.3f}, "
          f"min |r| = {abs_vals.min():.3f}, "
          f"count |r| >= 0.10: {(abs_vals >= 0.10).sum()}/9, "
          f"count |r| >= 0.30: {(abs_vals >= 0.30).sum()}/9")


if __name__ == "__main__":
    main()
