"""Test PCWrapper with KCI nonparametric independence test."""
import numpy as np
import pytest

from src.discovery.pc import PCWrapper


def test_pc_kci_accepts_indep_test_kwarg():
    """PCWrapper should accept indep_test='kci' without raising."""
    wrapper = PCWrapper(alpha=0.05, indep_test="kci")
    assert wrapper.alpha == 0.05
    assert wrapper.indep_test == "kci"


def test_pc_kci_default_is_fisherz():
    """Backward compat: existing PCWrapper() calls should still use fisherz."""
    wrapper = PCWrapper(alpha=0.05)
    assert wrapper.indep_test == "fisherz"


def test_pc_kci_returns_binary_adjacency_on_tiny_chain():
    """KCI PC should produce a valid binary adjacency on 3 variables.

    KCI is slow; we use a tiny dataset (N=60) and only 3 variables so this
    test completes in under a minute.
    """
    rng = np.random.default_rng(0)
    N = 60
    d = 3
    # X0 → X1 → X2 linear Gaussian chain
    X = np.zeros((N, d))
    X[:, 0] = rng.standard_normal(N)
    X[:, 1] = 0.8 * X[:, 0] + 0.5 * rng.standard_normal(N)
    X[:, 2] = 0.8 * X[:, 1] + 0.5 * rng.standard_normal(N)

    wrapper = PCWrapper(alpha=0.05, indep_test="kci")
    adj = wrapper.run(X)
    assert adj.shape == (d, d)
    assert adj.dtype.kind in "biu"
    assert np.all((adj == 0) | (adj == 1)), "adjacency must be strictly 0/1"
