"""Shared test fixtures for the causal benchmark project."""

from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def project_root() -> Path:
    """Return the project root directory."""
    return Path(__file__).parent.parent


@pytest.fixture
def data_dir(project_root: Path) -> Path:
    """Return the data directory path."""
    return project_root / "data"


@pytest.fixture
def small_adj_matrix() -> np.ndarray:
    """Return a known-valid 4x4 DAG adjacency matrix for quick tests.

    Graph: 0 -> 1, 0 -> 2, 1 -> 3, 2 -> 3
    """
    adj = np.zeros((4, 4), dtype=int)
    adj[0, 1] = 1
    adj[0, 2] = 1
    adj[1, 3] = 1
    adj[2, 3] = 1
    return adj


@pytest.fixture
def dummy_embeddings() -> np.ndarray:
    """Return dummy CLIP-like embeddings for testing."""
    rng = np.random.default_rng(42)
    return rng.standard_normal((100, 1024)).astype(np.float32)
