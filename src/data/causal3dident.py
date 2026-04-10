"""Causal3DIdent dataset download and loading utilities.

Source: Zenodo record 4784282 (von Kugelgen et al. 2021)
Training set: 252,000 images across 7 object classes (36,000 per class).
"""

import tarfile
import urllib.request
from collections.abc import Iterator
from pathlib import Path

from tqdm import tqdm


ZENODO_URL = "https://zenodo.org/record/4784282/files/trainset.tar.gz"
ARCHIVE_NAME = "trainset.tar.gz"
EXPECTED_IMAGES = 252_000
EXPECTED_CLASSES = 7


class _DownloadProgress:
    """Progress hook for urllib.request.urlretrieve."""

    def __init__(self) -> None:
        self.pbar: tqdm | None = None

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if self.pbar is None:
            self.pbar = tqdm(
                total=total_size, unit="B", unit_scale=True,
                desc="Downloading Causal3DIdent",
            )
        downloaded = block_num * block_size
        self.pbar.update(min(block_size, total_size - self.pbar.n))
        if downloaded >= total_size and self.pbar is not None:
            self.pbar.close()


def download_causal3dident(data_dir: Path) -> Path:
    """Download the Causal3DIdent training set from Zenodo.

    Checks whether the dataset already exists by verifying file count.
    If the extraction directory contains more than 200k PNG files,
    the download is skipped.

    Args:
        data_dir: Parent directory for raw data (e.g., Path("data/raw")).

    Returns:
        Path to the extracted dataset directory.
    """
    extract_dir = data_dir / "causal3dident"

    # Check if already downloaded
    if extract_dir.exists():
        png_count = sum(1 for _ in extract_dir.rglob("*.png"))
        if png_count >= EXPECTED_IMAGES:
            print(
                f"Causal3DIdent already downloaded: {png_count} images in {extract_dir}"
            )
            return extract_dir

    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / ARCHIVE_NAME

    # Download
    print(f"Downloading Causal3DIdent (~8.3 GB) from {ZENODO_URL}")
    urllib.request.urlretrieve(ZENODO_URL, archive_path, _DownloadProgress())

    # Extract with path traversal protection
    print(f"Extracting to {extract_dir}...")
    extract_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (extract_dir / member.name).resolve()
            if not str(member_path).startswith(str(extract_dir.resolve())):
                raise RuntimeError(f"Path traversal detected: {member.name}")
        tar.extractall(extract_dir)

    # Validate extraction
    png_count = sum(1 for _ in extract_dir.rglob("*.png"))
    if png_count < EXPECTED_IMAGES:
        raise RuntimeError(
            f"Extraction incomplete: found {png_count} images, "
            f"expected {EXPECTED_IMAGES}"
        )

    print(f"Causal3DIdent download complete: {png_count} images.")
    return extract_dir


def load_causal3dident_images(
    data_dir: Path, limit: int | None = None
) -> list[Path]:
    """Return sorted list of all image paths in the Causal3DIdent dataset.

    Searches recursively for all PNG files under data_dir. Accepts either
    the legacy layout (data_dir/causal3dident/...) or the direct dataset
    root (e.g. data/3DINDENT_DATA/...).

    Args:
        data_dir: Dataset root directory (searched recursively for PNGs).
        limit: If set, return only the first N paths.

    Returns:
        Sorted list of Path objects pointing to PNG images.

    Raises:
        FileNotFoundError: If data_dir does not exist.
    """
    # Support legacy layout where data_dir is the parent of a causal3dident/ subdir
    legacy_dir = data_dir / "causal3dident"
    dataset_dir = legacy_dir if legacy_dir.exists() else data_dir

    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"Causal3DIdent directory not found: {dataset_dir}. "
            "Run download_causal3dident() first."
        )

    paths = sorted(dataset_dir.rglob("*.png"))
    if limit is not None:
        paths = paths[:limit]
    return paths


def iter_causal3dident_batches(
    image_paths: list[Path], batch_size: int = 256
) -> Iterator[list[Path]]:
    """Yield batches of image paths for embedding extraction.

    Args:
        image_paths: Full list of image paths.
        batch_size: Number of images per batch.

    Yields:
        Lists of Path objects, each of length batch_size (except possibly
        the last batch which may be shorter).
    """
    for i in range(0, len(image_paths), batch_size):
        yield image_paths[i : i + batch_size]
