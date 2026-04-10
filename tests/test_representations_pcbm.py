"""Unit tests for BaseRepresentation, PCBMRepresentation, SupervisedProbeRepresentation.

Supervised tests use only synthetic numpy data (no real embeddings, no GPU).
PCBM tests are guarded by pytest.importorskip("open_clip") and skipped when
open_clip_torch is not installed.
"""

import numpy as np
import pytest

from src.representations.base import BaseRepresentation
from src.representations.supervised import SupervisedProbeRepresentation

# ---------------------------------------------------------------------------
# Shared synthetic data constants
# ---------------------------------------------------------------------------
N_TRAIN = 200
N_TEST = 50
D_EMB = 1024
K = 9

rng = np.random.default_rng(42)

# Synthetic train/test embeddings
_X_train = rng.standard_normal((N_TRAIN, D_EMB)).astype(np.float32)
_X_test = rng.standard_normal((N_TEST, D_EMB)).astype(np.float32)

# Synthetic labels: linear function of embeddings + small noise
_W = rng.standard_normal((D_EMB, K)).astype(np.float32) * 0.01
_labels_train = (_X_train @ _W + rng.standard_normal((N_TRAIN, K)).astype(np.float32) * 0.01)
_labels_test = (_X_test @ _W + rng.standard_normal((N_TEST, K)).astype(np.float32) * 0.01)


# ---------------------------------------------------------------------------
# BaseRepresentation tests
# ---------------------------------------------------------------------------

class TestBaseRepresentation:
    def test_base_not_instantiable(self):
        """BaseRepresentation cannot be instantiated directly (it's abstract)."""
        with pytest.raises(TypeError):
            BaseRepresentation()  # type: ignore[abstract]

    def test_fit_transform_calls_fit_then_transform(self):
        """fit_transform() result equals calling fit() then transform() separately."""
        class _Trivial(BaseRepresentation):
            def fit(self, embeddings, labels=None):
                self.is_fitted_ = True
            def transform(self, embeddings):
                return embeddings[:, :self.n_components].astype(np.float32)

        X = np.random.randn(5, D_EMB).astype(np.float32)
        rep1 = _Trivial(n_components=K)
        out1 = rep1.fit_transform(X)

        rep2 = _Trivial(n_components=K)
        rep2.fit(X)
        out2 = rep2.transform(X)

        np.testing.assert_array_equal(out1, out2)


# ---------------------------------------------------------------------------
# SupervisedProbeRepresentation tests (no open_clip dependency)
# ---------------------------------------------------------------------------

class TestSupervisedProbeRepresentation:
    def test_output_shape(self):
        """transform() returns (N_TEST, K) array."""
        rep = SupervisedProbeRepresentation(n_components=K)
        rep.fit(_X_train, _labels_train)
        out = rep.transform(_X_test)
        assert out.shape == (N_TEST, K), f"Expected ({N_TEST}, {K}), got {out.shape}"

    def test_output_dtype(self):
        """transform() output is float32."""
        rep = SupervisedProbeRepresentation(n_components=K)
        rep.fit(_X_train, _labels_train)
        out = rep.transform(_X_test)
        assert out.dtype == np.float32, f"Expected float32, got {out.dtype}"

    def test_requires_labels(self):
        """fit(embeddings, labels=None) raises ValueError."""
        rep = SupervisedProbeRepresentation(n_components=K)
        with pytest.raises(ValueError, match="labels are required"):
            rep.fit(_X_train, labels=None)

    def test_not_fitted_error(self):
        """transform() before fit() raises RuntimeError."""
        rep = SupervisedProbeRepresentation(n_components=K)
        with pytest.raises(RuntimeError):
            rep.transform(_X_test)

    def test_is_fitted_flag(self):
        """is_fitted is False before fit(), True after."""
        rep = SupervisedProbeRepresentation(n_components=K)
        assert not rep.is_fitted
        rep.fit(_X_train, _labels_train)
        assert rep.is_fitted

    def test_oracle_synthetic(self):
        """On clean linear synthetic data, per-latent Pearson r >= 0.9 (AC-4).

        Uses a small embedding dimension (50) so N >> D — Ridge generalizes well
        on an exact linear relationship. This verifies the oracle property without
        the underdetermined-system problem (D_EMB=1024 >> N_TRAIN=200).
        """
        from scipy.stats import pearsonr

        rng_oracle = np.random.default_rng(0)
        d_test = 50   # small enough that N=300 >> D=50 → well-determined
        n_tr, n_te = 300, 100

        X_tr = rng_oracle.standard_normal((n_tr, d_test)).astype(np.float32)
        X_te = rng_oracle.standard_normal((n_te, d_test)).astype(np.float32)
        W = rng_oracle.standard_normal((d_test, K)).astype(np.float32)
        labels_tr = (X_tr @ W).astype(np.float32)
        labels_te = (X_te @ W).astype(np.float32)

        rep = SupervisedProbeRepresentation(alpha=1e-4, n_components=K)
        rep.fit(X_tr, labels_tr)
        preds = rep.transform(X_te)

        for dim in range(K):
            r, _ = pearsonr(preds[:, dim], labels_te[:, dim])
            assert r >= 0.9, (
                f"Pearson r for dim {dim} = {r:.3f} < 0.9. "
                "SupervisedProbe must near-perfectly recover an exact linear "
                "mapping when N ({n_tr}) >> D ({d_test})."
            )

    def test_fit_transform_equals_fit_then_transform(self):
        """fit_transform(X, labels) equals fit() then transform()."""
        rep1 = SupervisedProbeRepresentation(n_components=K)
        out1 = rep1.fit_transform(_X_train, _labels_train)

        rep2 = SupervisedProbeRepresentation(n_components=K)
        rep2.fit(_X_train, _labels_train)
        out2 = rep2.transform(_X_train)

        np.testing.assert_array_almost_equal(out1, out2, decimal=5)

    def test_no_nan_inf_in_output(self):
        """transform() output contains no NaN or Inf values."""
        rep = SupervisedProbeRepresentation(n_components=K)
        rep.fit(_X_train, _labels_train)
        out = rep.transform(_X_test)
        assert not np.any(np.isnan(out)), "NaN values in supervised output"
        assert not np.any(np.isinf(out)), "Inf values in supervised output"


# ---------------------------------------------------------------------------
# PCBMRepresentation tests (skipped if open_clip not installed)
# ---------------------------------------------------------------------------

class TestPCBMRepresentation:
    @pytest.fixture
    def fitted_pcbm(self):
        open_clip = pytest.importorskip("open_clip")  # skip if not installed
        from src.representations.pcbm import PCBMRepresentation
        rep = PCBMRepresentation(n_components=K)
        rep.fit(np.zeros((1, D_EMB), dtype=np.float32))  # embeddings unused
        return rep

    def test_output_shape(self, fitted_pcbm):
        """transform() returns (N, 9) array."""
        X = np.random.randn(5, D_EMB).astype(np.float32)
        out = fitted_pcbm.transform(X)
        assert out.shape == (5, K), f"Expected (5, {K}), got {out.shape}"

    def test_output_dtype(self, fitted_pcbm):
        """transform() output is float32."""
        X = np.random.randn(5, D_EMB).astype(np.float32)
        out = fitted_pcbm.transform(X)
        assert out.dtype == np.float32

    def test_no_nan_inf(self, fitted_pcbm):
        """transform() output has no NaN or Inf."""
        X = np.random.randn(10, D_EMB).astype(np.float32)
        out = fitted_pcbm.transform(X)
        assert not np.any(np.isnan(out)), "NaN in PCBM output"
        assert not np.any(np.isinf(out)), "Inf in PCBM output"

    def test_concept_directions_shape(self, fitted_pcbm):
        """concept_directions_ is (9, 1024) float32 after fit (AC-2)."""
        assert fitted_pcbm.concept_directions_ is not None
        assert fitted_pcbm.concept_directions_.shape == (K, D_EMB), (
            f"Expected ({K}, {D_EMB}), got {fitted_pcbm.concept_directions_.shape}"
        )
        assert fitted_pcbm.concept_directions_.dtype == np.float32

    def test_concept_names_match_variables(self, fitted_pcbm):
        """concept_names_ matches CAUSAL3D_VARIABLES exactly."""
        from src.data.ground_truth import CAUSAL3D_VARIABLES
        assert fitted_pcbm.concept_names_ == list(CAUSAL3D_VARIABLES)

    def test_concept_directions_l2_normalized(self, fitted_pcbm):
        """Each concept direction row is L2-normalized (unit norm)."""
        norms = np.linalg.norm(fitted_pcbm.concept_directions_, axis=1)
        np.testing.assert_allclose(norms, np.ones(K), atol=1e-5)
