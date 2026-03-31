"""CLIP RN50 embedding extraction and caching.

Extracts image embeddings using a frozen CLIP RN50 backbone via open_clip,
saves them as .npy files for downstream causal discovery pipelines.
"""

from pathlib import Path

import numpy as np
import open_clip
import torch
from PIL import Image
from tqdm import tqdm


def extract_clip_embeddings(
    image_paths: list[Path],
    output_path: Path,
    batch_size: int = 256,
    device: str | None = None,
) -> np.ndarray:
    """Extract CLIP RN50 embeddings from a list of images.

    If output_path already exists, loads and returns the cached embeddings
    without re-running the model.

    Args:
        image_paths: List of paths to image files.
        output_path: Path to save/load the .npy embedding file.
        batch_size: Number of images to process per forward pass.
        device: Device string ("cuda" or "cpu"). Auto-detects if None.

    Returns:
        Numpy array of shape (N, 1024) with float32 embeddings.
    """
    # Return cached if available
    if output_path.exists():
        return np.load(output_path).astype(np.float32)

    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    # Load CLIP RN50 model
    model, _, preprocess = open_clip.create_model_and_transforms(
        "RN50", pretrained="openai"
    )
    model = model.to(device)
    model.eval()

    # Verify embedding dimension with a dummy input
    with torch.no_grad():
        dummy = torch.randn(1, 3, 224, 224, device=device)
        dummy_out = model.encode_image(dummy)
        assert dummy_out.shape[-1] == 1024, (
            f"Expected embedding dim 1024, got {dummy_out.shape[-1]}"
        )

    # Process images in batches
    all_embeddings: list[np.ndarray] = []
    n_batches = (len(image_paths) + batch_size - 1) // batch_size

    for batch_start in tqdm(
        range(0, len(image_paths), batch_size),
        total=n_batches,
        desc="Extracting CLIP embeddings",
    ):
        batch_paths = image_paths[batch_start : batch_start + batch_size]
        images = []
        for p in batch_paths:
            img = Image.open(p).convert("RGB")
            images.append(preprocess(img))

        batch_tensor = torch.stack(images).to(device)

        with torch.no_grad():
            features = model.encode_image(batch_tensor)

        all_embeddings.append(features.cpu().numpy().astype(np.float32))

    embeddings = np.concatenate(all_embeddings, axis=0)

    # Save to disk
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(output_path, embeddings)

    return embeddings


def load_embeddings(path: Path) -> np.ndarray:
    """Load cached embeddings from a .npy file.

    Args:
        path: Path to the .npy embedding file.

    Returns:
        Numpy array of embeddings.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    if not path.exists():
        raise FileNotFoundError(f"Embeddings not found: {path}")
    return np.load(path)
