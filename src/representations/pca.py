"""PCA-based representation pipeline using sklearn PCA.

Serves as the standard compression baseline in the experiment grid.
"""

import numpy as np
from sklearn.decomposition import PCA

from src.representations.base import BaseRepresentation


class PCARepresentation(BaseRepresentation):
    """PCA wrapper returning (N, n_components) float32 representations.

    Unsupervised — labels are ignored during fit().

    Args:
        n_components: Number of principal components (default 9).
        random_state: Random seed for reproducibility (default 42).
    """

    def __init__(self, n_components: int = 9, random_state: int = 42) -> None:
        super().__init__(n_components)
        self.random_state = random_state

    def fit(self, embeddings: np.ndarray, labels: np.ndarray | None = None) -> None:
        """Fit PCA on embeddings. Labels are ignored.

        Args:
            embeddings: (N, D) float32 CLIP embeddings.
            labels: Ignored (unsupervised method).
        """
        self.pca_ = PCA(n_components=self.n_components, random_state=self.random_state)
        self.pca_.fit(embeddings)
        self.is_fitted_ = True

    @property
    def explained_variance_ratio_(self) -> np.ndarray:
        """Fraction of variance explained by each component. Shape: (n_components,)."""
        return self.pca_.explained_variance_ratio_

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project embeddings onto principal components.

        Args:
            embeddings: (N, D) float32 CLIP embeddings.

        Returns:
            (N, n_components) float32 PCA projections.

        Raises:
            RuntimeError: If called before fit().
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "PCARepresentation is not fitted. Call fit() before transform()."
            )
        return self.pca_.transform(embeddings).astype(np.float32)
