"""Random orthonormal projection as a null control baseline.

Uses QR decomposition to produce an exactly orthonormal projection matrix,
making this a proper random orthonormal basis rather than an approximate
Johnson-Lindenstrauss projection. The random_state fully determines the
projection — same state = same null control.
"""

import numpy as np

from src.representations.base import BaseRepresentation


class RandomProjectionRepresentation(BaseRepresentation):
    """Random orthonormal projection returning (N, n_components) float32 representations.

    Serves as the null control in the experiment grid. The projection matrix is
    fixed by ``random_state`` and determined entirely at fit() time from the
    embedding dimensionality. Labels are ignored.

    Args:
        n_components: Number of projection dimensions (default 9).
        random_state: Random seed for reproducibility (default 42).
    """

    def __init__(self, n_components: int = 9, random_state: int = 42) -> None:
        super().__init__(n_components)
        self.random_state = random_state

    def fit(self, embeddings: np.ndarray, labels: np.ndarray | None = None) -> None:
        """Generate random orthonormal projection matrix. Labels are ignored.

        Uses QR decomposition: projection_.T @ projection_ == I_{n_components}
        (columns are exactly orthonormal, not just approximately so).

        Args:
            embeddings: (N, D) float32 CLIP embeddings. Only D is used.
            labels: Ignored (unsupervised method).
        """
        D = embeddings.shape[1]
        rng = np.random.default_rng(self.random_state)
        A = rng.standard_normal((D, self.n_components)).astype(np.float64)
        Q, _ = np.linalg.qr(A)  # Q shape: (D, n_components), orthonormal columns
        self.projection_ = Q.astype(np.float32)  # (D, 9)
        self.is_fitted_ = True

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project embeddings onto the random orthonormal basis.

        Args:
            embeddings: (N, D) float32 CLIP embeddings.

        Returns:
            (N, n_components) float32 random projections.

        Raises:
            RuntimeError: If called before fit().
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "RandomProjectionRepresentation is not fitted. Call fit() before transform()."
            )
        return (embeddings.astype(np.float32) @ self.projection_).astype(np.float32)
