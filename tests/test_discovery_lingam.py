"""Test the LiNGAM discovery wrapper."""
import numpy as np
import pytest

from src.discovery.lingam import LiNGAMWrapper


def test_lingam_on_nongaussian_chain():
    """LiNGAM should recover a linear chain with non-Gaussian (Laplace) noise.

    This is the use case LiNGAM is designed for — it requires non-Gaussian
    sources for identifiability.
    """
    rng = np.random.default_rng(0)
    N = 500

    def laplace(size):
        u = rng.uniform(-0.5, 0.5, size=size)
        return np.sign(u) * np.log(1 - 2 * np.abs(u))

    X = np.zeros((N, 3))
    X[:, 0] = laplace(N)
    X[:, 1] = 0.8 * X[:, 0] + 0.5 * laplace(N)
    X[:, 2] = 0.7 * X[:, 1] + 0.5 * laplace(N)

    wrapper = LiNGAMWrapper()
    adj = wrapper.run(X)
    assert adj.shape == (3, 3)
    assert adj.dtype.kind in "biu"
    # Expect at least one edge in the chain direction (0→1 or 1→2)
    chain_edge_found = adj[0, 1] == 1 or adj[1, 2] == 1
    assert chain_edge_found, (
        f"LiNGAM failed on a clean non-Gaussian chain; got empty graph or wrong direction:\n"
        f"{adj}"
    )


def test_lingam_adjacency_is_square_binary():
    """Output adjacency must be d×d binary int."""
    rng = np.random.default_rng(1)
    X = rng.standard_normal((100, 4))  # Gaussian — LiNGAM won't find much, but shouldn't crash
    wrapper = LiNGAMWrapper()
    adj = wrapper.run(X)
    assert adj.shape == (4, 4)
    assert adj.dtype.kind in "biu"
    assert np.all((adj == 0) | (adj == 1)), "adjacency must be strictly 0/1"
