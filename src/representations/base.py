"""Abstract base class for all representation pipelines.

All representation methods (PCBM, ICA, PCA, supervised probe, random projection)
must subclass BaseRepresentation and implement fit() and transform().
This ensures Phase 3 causal discovery wrappers can substitute any pipeline
without code changes.
"""

from abc import ABC, abstractmethod

import numpy as np


class BaseRepresentation(ABC):
    """Abstract base for embedding → latent representation pipelines.

    Subclasses transform (N, 1024) CLIP embeddings into (N, n_components)
    representation matrices suitable for causal discovery.

    Usage::

        rep = ConcreteRepresentation(n_components=9)
        rep.fit(train_embeddings, train_labels)   # labels optional for unsupervised
        Z = rep.transform(test_embeddings)        # (N, 9) float32
    """

    def __init__(self, n_components: int = 9) -> None:
        self.n_components = n_components
        self.is_fitted_: bool = False

    @abstractmethod
    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:
        """Fit the representation pipeline.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.
            labels: (N, n_components) float32 ground-truth latents.
                    Required for supervised methods; ignored by unsupervised.
        """

    @abstractmethod
    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Map embeddings to representation space.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.

        Returns:
            (N, n_components) float32 representation matrix.
        """

    def fit_transform(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit then transform in one call.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.
            labels: Optional (N, n_components) float32 ground-truth latents.

        Returns:
            (N, n_components) float32 representation matrix.
        """
        self.fit(embeddings, labels)
        return self.transform(embeddings)

    @property
    def is_fitted(self) -> bool:
        """True after fit() has been called successfully."""
        return self.is_fitted_
