"""Unit tests for ICA, PCA, and RandomProjection representation pipelines.

Uses only synthetic numpy data — no real embeddings, no GPU, no open_clip dependency.
"""

import numpy as np
import pytest

from src.representations.ica import ICARepresentation
from src.representations.pca import PCARepresentation
from src.representations.random_projection import RandomProjectionRepresentation

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

N, D = 300, 1024
rng = np.random.default_rng(42)
X_train = rng.standard_normal((N, D)).astype(np.float32)
X_test = rng.standard_normal((50, D)).astype(np.float32)


# ===========================================================================
# ICARepresentation — 6 tests
# ===========================================================================


def test_ica_output_shape():
    rep = ICARepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert out.shape == (50, 9)


def test_ica_output_dtype():
    rep = ICARepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert out.dtype == np.float32


def test_ica_no_nan_inf():
    rep = ICARepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert not np.any(np.isnan(out))
    assert not np.any(np.isinf(out))


def test_ica_not_fitted_error():
    rep = ICARepresentation(n_components=9)
    with pytest.raises(RuntimeError):
        rep.transform(X_test)


def test_ica_reproducible():
    """Same random_state → identical transform output (AC-2)."""
    rep1 = ICARepresentation(n_components=9, random_state=42)
    rep1.fit(X_train)
    out1 = rep1.transform(X_test)

    rep2 = ICARepresentation(n_components=9, random_state=42)
    rep2.fit(X_train)
    out2 = rep2.transform(X_test)

    np.testing.assert_array_equal(out1, out2)


def test_ica_different_seeds_differ():
    """Different random_state → different output (confirms seed matters)."""
    rep1 = ICARepresentation(n_components=9, random_state=0)
    rep1.fit(X_train)
    out1 = rep1.transform(X_test)

    rep2 = ICARepresentation(n_components=9, random_state=99)
    rep2.fit(X_train)
    out2 = rep2.transform(X_test)

    assert not np.allclose(out1, out2)


# ===========================================================================
# PCARepresentation — 5 tests
# ===========================================================================


def test_pca_output_shape():
    rep = PCARepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert out.shape == (50, 9)


def test_pca_output_dtype():
    rep = PCARepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert out.dtype == np.float32


def test_pca_explained_variance_ratio():
    """explained_variance_ratio_: length 9, all positive, sum <= 1.0 (AC-3)."""
    rep = PCARepresentation(n_components=9)
    rep.fit(X_train)
    evr = rep.explained_variance_ratio_
    assert len(evr) == 9
    assert np.all(evr > 0)
    assert evr.sum() <= 1.0


def test_pca_not_fitted_error():
    rep = PCARepresentation(n_components=9)
    with pytest.raises(RuntimeError):
        rep.transform(X_test)


def test_pca_components_decrease_variance():
    """explained_variance_ratio_ is non-increasing (PCA property)."""
    rep = PCARepresentation(n_components=9)
    rep.fit(X_train)
    evr = rep.explained_variance_ratio_
    assert np.all(np.diff(evr) <= 0), "Variance ratios should be non-increasing"


# ===========================================================================
# RandomProjectionRepresentation — 5 tests
# ===========================================================================


def test_rp_output_shape():
    rep = RandomProjectionRepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert out.shape == (50, 9)


def test_rp_output_dtype():
    rep = RandomProjectionRepresentation(n_components=9)
    rep.fit(X_train)
    out = rep.transform(X_test)
    assert out.dtype == np.float32


def test_rp_orthonormal_columns():
    """projection_.T @ projection_ ≈ I_9 (AC-4)."""
    rep = RandomProjectionRepresentation(n_components=9)
    rep.fit(X_train)
    gram = rep.projection_.T @ rep.projection_
    np.testing.assert_allclose(gram, np.eye(9), atol=1e-5)


def test_rp_not_fitted_error():
    rep = RandomProjectionRepresentation(n_components=9)
    with pytest.raises(RuntimeError):
        rep.transform(X_test)


def test_rp_reproducible():
    """Same random_state → identical projection matrix."""
    rep1 = RandomProjectionRepresentation(n_components=9, random_state=42)
    rep1.fit(X_train)

    rep2 = RandomProjectionRepresentation(n_components=9, random_state=42)
    rep2.fit(X_train)

    np.testing.assert_array_equal(rep1.projection_, rep2.projection_)


# ===========================================================================
# All five pipelines together — 1 test
# ===========================================================================


def test_all_five_importable_from_package():
    """All 5 representation classes importable from src.representations."""
    from src.representations import (
        BaseRepresentation,
        ICARepresentation,
        PCARepresentation,
        PCBMRepresentation,
        RandomProjectionRepresentation,
        SupervisedProbeRepresentation,
    )

    assert BaseRepresentation is not None
    assert PCBMRepresentation is not None
    assert SupervisedProbeRepresentation is not None
    assert ICARepresentation is not None
    assert PCARepresentation is not None
    assert RandomProjectionRepresentation is not None
