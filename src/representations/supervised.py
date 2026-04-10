"""Supervised linear probe representation pipeline.

Maps CLIP embeddings to ground-truth latent values using Ridge regression.
Serves as the oracle ceiling in the benchmark: it has direct access to
labeled latent values during training, giving it the maximum possible
information for causal discovery.
"""

from __future__ import annotations

import numpy as np

from src.representations.base import BaseRepresentation


class SupervisedProbeRepresentation(BaseRepresentation):
    """Multi-output Ridge regression from CLIP embeddings to latent values.

    Requires ground-truth latent labels during fit(). Serves as the oracle
    ceiling — its causal discovery performance represents the best achievable
    with a linear map from CLIP to the latent space.

    Args:
        alpha: Ridge regularization strength. Default 1.0.
        n_components: Number of latent dimensions. Default 9.
    """

    def __init__(self, alpha: float = 1.0, n_components: int = 9) -> None:
        super().__init__(n_components)
        self.alpha = alpha
        self.regressor_ = None

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:
        """Fit Ridge regression from embeddings to latent labels.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.
            labels: (N, n_components) float32 ground-truth latent values.
                    Required — raises ValueError if None.

        Raises:
            ValueError: If labels is None.
        """
        if labels is None:
            raise ValueError(
                "labels are required for SupervisedProbeRepresentation. "
                "Pass the (N, n_components) ground-truth latent array."
            )

        from sklearn.linear_model import Ridge

        self.regressor_ = Ridge(alpha=self.alpha)
        self.regressor_.fit(embeddings, labels)
        self.is_fitted_ = True

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Predict latent values from embeddings.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.

        Returns:
            (N, n_components) float32 predicted latent values.

        Raises:
            RuntimeError: If called before fit().
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "SupervisedProbeRepresentation must be fit() before transform(). "
                "Call fit(embeddings, labels) first."
            )

        return self.regressor_.predict(embeddings).astype(np.float32)
