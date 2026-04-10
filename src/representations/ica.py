"""ICA-based representation pipeline using sklearn FastICA.

Sign/ordering note: ICA components have sign and ordering ambiguity — two fits on
the same data may produce sign-flipped or reordered components. ``random_state=42``
ensures the SAME fit is reproducible, but ICA output cannot be compared across
datasets or random seeds without alignment. This is a known limitation documented
in the Phase 6 report.
"""

import numpy as np
from sklearn.decomposition import FastICA

from src.representations.base import BaseRepresentation


class ICARepresentation(BaseRepresentation):
    """FastICA wrapper returning (N, n_components) float32 representations.

    Unsupervised — labels are ignored during fit().

    Args:
        n_components: Number of ICA components (default 9).
        max_iter: Maximum iterations for FastICA convergence (default 1000).
        random_state: Random seed for reproducibility (default 42).
        whiten: Whitening strategy passed to FastICA (default "unit-variance").
    """

    def __init__(
        self,
        n_components: int = 9,
        max_iter: int = 1000,
        random_state: int = 42,
        whiten: str = "unit-variance",
    ) -> None:
        super().__init__(n_components)
        self.max_iter = max_iter
        self.random_state = random_state
        self.whiten = whiten

    def fit(self, embeddings: np.ndarray, labels: np.ndarray | None = None) -> None:
        """Fit FastICA on embeddings. Labels are ignored.

        Args:
            embeddings: (N, D) float32 CLIP embeddings.
            labels: Ignored (unsupervised method).
        """
        self.ica_ = FastICA(
            n_components=self.n_components,
            max_iter=self.max_iter,
            random_state=self.random_state,
            whiten=self.whiten,
        )
        self.ica_.fit(embeddings)
        self.is_fitted_ = True

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project embeddings into ICA component space.

        Args:
            embeddings: (N, D) float32 CLIP embeddings.

        Returns:
            (N, n_components) float32 ICA activations.

        Raises:
            RuntimeError: If called before fit().
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "ICARepresentation is not fitted. Call fit() before transform()."
            )
        return self.ica_.transform(embeddings).astype(np.float32)
