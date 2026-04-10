"""Unit tests for dataset download and loading modules.

These tests work WITHOUT downloaded data, using mocks and skips
for integration tests that require actual files on disk.
"""

from pathlib import Path

import pytest

from src.data.causal3dident import (
    load_causal3dident_images,
    iter_causal3dident_batches,
)
from src.data.cub200 import load_cub200_images


class TestCausal3DIdentData:
    """Tests for Causal3DIdent data loading."""

    def test_load_causal3dident_images_missing_dir(self, tmp_path: Path):
        """Calling load on a nonexistent path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_causal3dident_images(tmp_path / "nonexistent")

    def test_iter_batches_correct_size(self, tmp_path: Path):
        """Given 10 fake paths with batch_size=3, yields batches of [3, 3, 3, 1]."""
        fake_paths = [tmp_path / f"img_{i}.png" for i in range(10)]
        batches = list(iter_causal3dident_batches(fake_paths, batch_size=3))
        assert len(batches) == 4
        assert len(batches[0]) == 3
        assert len(batches[1]) == 3
        assert len(batches[2]) == 3
        assert len(batches[3]) == 1

    def test_iter_batches_empty_list(self):
        """Empty path list yields no batches."""
        batches = list(iter_causal3dident_batches([], batch_size=256))
        assert len(batches) == 0

    @pytest.mark.skipif(
        not Path("data/3DINDENT_DATA").exists(),
        reason="Dataset not downloaded",
    )
    def test_load_causal3dident_images_integration(self):
        """Integration test: verify actual dataset loading."""
        paths = load_causal3dident_images(Path("data/3DINDENT_DATA"), limit=10)
        assert len(paths) <= 10
        assert all(p.suffix == ".png" for p in paths)


class TestCUB200Data:
    """Tests for CUB-200-2011 data loading."""

    def test_load_cub200_images_missing_dir(self, tmp_path: Path):
        """Calling load on a nonexistent path raises FileNotFoundError."""
        with pytest.raises(FileNotFoundError):
            load_cub200_images(tmp_path / "nonexistent")

    @pytest.mark.skipif(
        not Path("data/CUB_2011_DATA/CUB_200_2011").exists(),
        reason="Dataset not downloaded",
    )
    def test_load_cub200_images_integration(self):
        """Integration test: verify actual dataset loading."""
        paths = load_cub200_images(Path("data/CUB_2011_DATA"))
        assert len(paths) > 0
        assert all(p.suffix == ".jpg" for p in paths)


class TestDownloadScript:
    """Tests for the download CLI script."""

    def test_download_script_importable(self):
        """The download script main function is importable."""
        from scripts.download_datasets import main
        assert callable(main)
