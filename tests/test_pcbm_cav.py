"""Tests for CAV-based PCBM (B1)."""
import numpy as np
import pytest

from src.representations.pcbm_cav import CAVBasedPCBM


def test_cav_fit_and_transform_shapes():
    rng = np.random.default_rng(0)
    N = 200
    X = rng.standard_normal((N, 1024)).astype(np.float32)
    latents = rng.standard_normal((N, 9)).astype(np.float32)

    m = CAVBasedPCBM(n_components=9, split="median", random_state=42)
    m.fit(X, latents)
    assert m.is_fitted_
    assert m.concept_directions_.shape == (9, 1024)
    norms = np.linalg.norm(m.concept_directions_, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1e-5)
    Z = m.transform(X)
    assert Z.shape == (N, 9)
    assert Z.dtype == np.float32


def test_cav_recovers_linearly_embedded_latents():
    """Sanity check: if latents are linearly embedded with small noise,
    the CAV scores should correlate with the true latents above chance."""
    from scipy import stats
    rng = np.random.default_rng(1)
    N = 500
    W_true = rng.standard_normal((9, 1024)).astype(np.float32)
    W_true /= np.linalg.norm(W_true, axis=1, keepdims=True)
    latents = rng.standard_normal((N, 9)).astype(np.float32)
    X = latents @ W_true + 0.1 * rng.standard_normal((N, 1024)).astype(np.float32)

    m = CAVBasedPCBM(n_components=9, split="median", random_state=0)
    m.fit(X, latents)
    Z = m.transform(X)

    # Column i of Z should correlate with latent i
    weak_count = 0
    for i in range(9):
        r, _ = stats.spearmanr(Z[:, i], latents[:, i])
        if abs(r) <= 0.2:
            weak_count += 1
    assert weak_count <= 2, (
        f"CAV failed to recover {9 - weak_count}/9 latent directions above |r|>0.2 "
        f"on a linearly-embedded dataset"
    )


def test_cav_fit_requires_labels():
    """CAVBasedPCBM.fit must raise if labels is None."""
    rng = np.random.default_rng(0)
    X = rng.standard_normal((100, 1024)).astype(np.float32)
    m = CAVBasedPCBM(n_components=9)
    with pytest.raises(ValueError, match="labels"):
        m.fit(X, labels=None)
