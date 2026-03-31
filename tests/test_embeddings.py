"""Tests for CLIP RN50 embedding extraction and caching."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image


def _make_dummy_images(tmp_path: Path, n: int = 4) -> list[Path]:
    """Create n dummy 224x224 RGB images and return their paths."""
    paths = []
    for i in range(n):
        img = Image.fromarray(
            np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        )
        p = tmp_path / f"img_{i}.png"
        img.save(p)
        paths.append(p)
    return paths


class TestExtractClipEmbeddings:
    """Tests for the extract_clip_embeddings function."""

    @pytest.mark.skipif(
        not torch.cuda.is_available(), reason="No GPU available"
    )
    def test_embedding_dimension_gpu(self, tmp_path: Path) -> None:
        from src.data.embeddings import extract_clip_embeddings

        paths = _make_dummy_images(tmp_path, n=4)
        out = tmp_path / "emb.npy"
        result = extract_clip_embeddings(paths, out, batch_size=2, device="cuda")
        assert result.shape == (4, 1024)

    def test_embedding_dimension(self, tmp_path: Path) -> None:
        from src.data.embeddings import extract_clip_embeddings

        paths = _make_dummy_images(tmp_path, n=4)
        out = tmp_path / "emb.npy"
        result = extract_clip_embeddings(paths, out, batch_size=2, device="cpu")
        assert result.shape == (4, 1024)

    def test_embeddings_dtype(self, tmp_path: Path) -> None:
        from src.data.embeddings import extract_clip_embeddings

        paths = _make_dummy_images(tmp_path, n=2)
        out = tmp_path / "emb.npy"
        result = extract_clip_embeddings(paths, out, batch_size=2, device="cpu")
        assert result.dtype == np.float32

    def test_embeddings_not_all_zero(self, tmp_path: Path) -> None:
        from src.data.embeddings import extract_clip_embeddings

        paths = _make_dummy_images(tmp_path, n=2)
        out = tmp_path / "emb.npy"
        result = extract_clip_embeddings(paths, out, batch_size=2, device="cpu")
        assert np.any(result != 0), "Embeddings are all zeros; model may not have run"

    def test_extract_skips_if_cached(self, tmp_path: Path) -> None:
        from src.data.embeddings import extract_clip_embeddings

        out = tmp_path / "emb.npy"
        dummy = np.ones((3, 1024), dtype=np.float32)
        np.save(out, dummy)

        # Should return the cached file without running the model,
        # even though no real images are provided.
        result = extract_clip_embeddings([], out, batch_size=2, device="cpu")
        np.testing.assert_array_equal(result, dummy)


class TestLoadEmbeddings:
    """Tests for the load_embeddings function."""

    def test_load_embeddings_missing_file(self) -> None:
        from src.data.embeddings import load_embeddings

        with pytest.raises(FileNotFoundError):
            load_embeddings(Path("/nonexistent/path/emb.npy"))

    def test_load_embeddings_roundtrip(self, tmp_path: Path) -> None:
        from src.data.embeddings import load_embeddings

        arr = np.random.randn(10, 1024).astype(np.float32)
        p = tmp_path / "test_emb.npy"
        np.save(p, arr)
        loaded = load_embeddings(p)
        np.testing.assert_array_equal(loaded, arr)
