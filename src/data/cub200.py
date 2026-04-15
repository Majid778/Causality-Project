"""CUB-200-2011 dataset download and loading utilities.

Source: Caltech Vision Lab (data.caltech.edu/records/65de6-vp158)
Contains 11,788 images across 200 bird species with 312 binary attributes.
"""

import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from tqdm import tqdm


DOWNLOAD_URL = (
    "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz"
)
ARCHIVE_NAME = "CUB_200_2011.tgz"
EXPECTED_IMAGES = 11_788
EXPECTED_SPECIES = 200

# Mapping from the 10 expert-subgraph attributes to CUB-200 attribute
# group prefixes. Each group aggregates multiple binary attributes by
# averaging their presence scores into a single continuous value.
EXPERT_ATTRIBUTE_GROUPS = {
    "size": "has_size",
    "bill_shape": "has_bill_shape",
    "bill_length": "has_bill_length",
    "wing_shape": "has_wing_shape",
    "tail_shape": "has_tail_shape",
    "breast_color": "has_breast_color",
    "back_color": "has_back_color",
    "belly_color": "has_belly_color",
    "head_pattern": "has_head_pattern",
    "body_shape": "has_shape",
}


class _DownloadProgress:
    """Progress hook for urllib.request.urlretrieve."""

    def __init__(self) -> None:
        self.pbar: tqdm | None = None

    def __call__(self, block_num: int, block_size: int, total_size: int) -> None:
        if self.pbar is None:
            self.pbar = tqdm(
                total=total_size, unit="B", unit_scale=True,
                desc="Downloading CUB-200-2011",
            )
        self.pbar.update(min(block_size, total_size - self.pbar.n))
        if block_num * block_size >= total_size and self.pbar is not None:
            self.pbar.close()


def download_cub200(data_dir: Path) -> Path:
    """Download the CUB-200-2011 dataset.

    Checks whether the dataset already exists by verifying the expected
    directory structure. If found, the download is skipped.

    Args:
        data_dir: Parent directory for raw data (e.g., Path("data/raw")).

    Returns:
        Path to the extracted CUB_200_2011 directory.
    """
    cub_root = data_dir / "cub200"
    cub_inner = cub_root / "CUB_200_2011"

    if cub_inner.exists() and (cub_inner / "images").exists():
        img_count = sum(1 for _ in (cub_inner / "images").rglob("*.jpg"))
        if img_count >= EXPECTED_IMAGES:
            print(f"CUB-200-2011 already downloaded: {img_count} images in {cub_inner}")
            return cub_inner

    data_dir.mkdir(parents=True, exist_ok=True)
    archive_path = data_dir / ARCHIVE_NAME

    # Download
    print(f"Downloading CUB-200-2011 (~1.1 GB) from {DOWNLOAD_URL}")
    urllib.request.urlretrieve(DOWNLOAD_URL, archive_path, _DownloadProgress())

    # Extract with path traversal protection
    print(f"Extracting to {cub_root}...")
    cub_root.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        for member in tar.getmembers():
            member_path = (cub_root / member.name).resolve()
            if not str(member_path).startswith(str(cub_root.resolve())):
                raise RuntimeError(f"Path traversal detected: {member.name}")
        tar.extractall(cub_root)

    # Validate extraction
    img_count = sum(1 for _ in (cub_inner / "images").rglob("*.jpg"))
    if img_count < EXPECTED_IMAGES:
        raise RuntimeError(
            f"Extraction incomplete: found {img_count} images, "
            f"expected {EXPECTED_IMAGES}"
        )

    print(f"CUB-200-2011 download complete: {img_count} images.")
    return cub_inner


def load_cub200_images(data_dir: Path) -> list[Path]:
    """Return sorted list of all image paths in CUB-200-2011.

    Accepts either the legacy layout (data_dir/cub200/CUB_200_2011/images) or
    a direct dataset root containing CUB_200_2011/images (e.g. data/CUB_2011_DATA).

    Args:
        data_dir: Dataset root directory.

    Returns:
        Sorted list of Path objects pointing to JPG images.

    Raises:
        FileNotFoundError: If the images directory cannot be located.
    """
    # Legacy layout
    legacy = data_dir / "cub200" / "CUB_200_2011" / "images"
    # Direct layout: data_dir already IS the CUB_2011_DATA folder
    direct = data_dir / "CUB_200_2011" / "images"

    images_dir = legacy if legacy.exists() else direct
    if not images_dir.exists():
        raise FileNotFoundError(
            f"CUB-200-2011 images directory not found: {images_dir}. "
            "Run download_cub200() first."
        )

    return sorted(images_dir.rglob("*.jpg"))


def load_cub200_attributes(
    data_dir: Path,
) -> tuple[np.ndarray, list[str]]:
    """Load per-image binary attribute annotations from CUB-200-2011.

    Reads image_attribute_labels.txt for per-image annotations and
    attributes.txt for attribute names.

    Args:
        data_dir: Parent directory containing the cub200 folder.

    Returns:
        Tuple of (attribute_matrix, attribute_names) where attribute_matrix
        has shape (N_images, 312) with binary values and attribute_names
        is a list of 312 attribute name strings.

    Raises:
        FileNotFoundError: If attribute files are not found.
    """
    legacy_root = data_dir / "cub200" / "CUB_200_2011"
    direct_root = data_dir / "CUB_200_2011"
    cub_root = legacy_root if legacy_root.exists() else direct_root

    # Load attribute names. Some dataset layouts place attributes.txt inside
    # the CUB-200 distribution (cub_root/attributes/attributes.txt), while
    # other layouts place it one level up alongside the CUB_200_2011 folder
    # (cub_root.parent / attributes.txt). Try both.
    candidate_attr_name_files = [
        cub_root / "attributes" / "attributes.txt",
        cub_root.parent / "attributes.txt",
    ]
    attr_names_file = None
    for p in candidate_attr_name_files:
        if p.exists():
            attr_names_file = p
            break
    if attr_names_file is None:
        raise FileNotFoundError(
            "attributes.txt not found under any of: "
            + ", ".join(str(p) for p in candidate_attr_name_files)
        )

    attr_names: list[str] = []
    with open(attr_names_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 2:
                # Format: attribute_id attribute_name
                attr_names.append(parts[1])

    # Load per-image attribute labels
    labels_file = cub_root / "attributes" / "image_attribute_labels.txt"
    if not labels_file.exists():
        raise FileNotFoundError(f"Image attribute labels not found: {labels_file}")

    # Count unique images to determine matrix size
    n_attrs = len(attr_names)
    image_ids: set[int] = set()
    rows: list[tuple[int, int, int]] = []

    with open(labels_file, "r") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) >= 3:
                img_id = int(parts[0])
                attr_id = int(parts[1])
                is_present = int(parts[2])
                image_ids.add(img_id)
                rows.append((img_id, attr_id, is_present))

    n_images = len(image_ids)
    attr_matrix = np.zeros((n_images, n_attrs), dtype=int)

    # image IDs are 1-indexed in CUB-200
    for img_id, attr_id, is_present in rows:
        attr_matrix[img_id - 1, attr_id - 1] = is_present

    return attr_matrix, attr_names


def get_expert_subgraph_attributes(
    attr_matrix: np.ndarray, attr_names: list[str]
) -> np.ndarray:
    """Extract the 10 expert-subgraph attribute groups from the full 312 attributes.

    For each of the 10 groups in the expert subgraph, this function
    averages the binary attributes whose names start with the group's
    prefix, producing a continuous value in [0, 1] per group per image.

    Args:
        attr_matrix: Binary attribute matrix of shape (N_images, 312).
        attr_names: List of 312 attribute name strings.

    Returns:
        Array of shape (N_images, 10) with continuous values suitable
        for causal discovery. Columns are ordered to match CUB200_VARIABLES
        from ground_truth.py.
    """
    from src.data.ground_truth import CUB200_VARIABLES

    n_images = attr_matrix.shape[0]
    result = np.zeros((n_images, len(CUB200_VARIABLES)), dtype=np.float64)

    for col_idx, var_name in enumerate(CUB200_VARIABLES):
        prefix = EXPERT_ATTRIBUTE_GROUPS[var_name]
        # Find all attribute indices matching this group's prefix
        matching_indices = [
            i for i, name in enumerate(attr_names)
            if name.startswith(prefix)
        ]
        if matching_indices:
            result[:, col_idx] = attr_matrix[:, matching_indices].mean(axis=1)

    return result
