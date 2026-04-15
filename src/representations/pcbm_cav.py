"""CAV-based Post-hoc Concept Bottleneck Model.

Implements the CAV-from-SVM variant of PCBM (Yuksekgonul et al. 2022):
for each concept (= latent variable), we train a linear SVM on
concept-positive vs concept-negative images in CLIP embedding space,
then extract the SVM's normalised weight vector as the Concept
Activation Vector (CAV). Projection of an image's embedding onto the
CAV gives the concept score.

For Causal3DIdent's continuous latents, concept-positive/negative is
defined via a median split on each latent's training-set distribution.
This is a standard adapter when mapping continuous factors to
categorical concept labels for CAV extraction.

Reference: Yuksekgonul, M., Wang, M., & Zou, J. (2022). Post-hoc Concept
    Bottleneck Models. https://arxiv.org/abs/2205.15480

Contrast with src.representations.pcbm.PCBMRepresentation, which uses a
zero-shot variant: CLIP text embeddings as concept directions without
SVM training.
"""
from __future__ import annotations

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler

from src.representations.base import BaseRepresentation
from src.data.ground_truth import CAUSAL3D_VARIABLES


class CAVBasedPCBM(BaseRepresentation):
    """CAV-based PCBM: per-concept linear SVMs → concept directions.

    Args:
        n_components: Number of concept directions (= number of latents).
            For Causal3DIdent, should equal 9.
        split: Method for mapping continuous latents to binary labels.
            "median" (default) labels above-median as positive.
            "quartile" uses top-25%/bottom-25% and discards the middle.
        C: SVM regularisation (default 1.0).
        random_state: Seed for SVM initialisation and any stochastic steps.
    """

    def __init__(
        self,
        n_components: int = 9,
        split: str = "median",
        C: float = 1.0,
        random_state: int = 42,
        max_fit_samples: int = 10000,
    ) -> None:
        super().__init__(n_components)
        if split not in ("median", "quartile"):
            raise ValueError(f"split must be 'median' or 'quartile', got {split!r}")
        self.max_fit_samples = max_fit_samples
        self.split = split
        self.C = C
        self.random_state = random_state
        self.concept_directions_: np.ndarray | None = None
        self.concept_names_: list[str] | None = None
        self.scaler_: StandardScaler | None = None

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:
        """Train per-concept linear SVMs and store the weight vectors as CAVs.

        Args:
            embeddings: (N, D) float32 image embeddings (D=1024 for CLIP RN50).
            labels: (N, n_components) float32 continuous latent values. REQUIRED.

        Raises:
            ValueError: if labels is None or has wrong shape.
        """
        if labels is None:
            raise ValueError(
                "CAVBasedPCBM.fit requires `labels` (continuous latent values). "
                "Pass the 9-column raw latents from Causal3DIdent."
            )
        if labels.shape[1] != self.n_components:
            raise ValueError(
                f"labels must have {self.n_components} columns, got {labels.shape[1]}"
            )

        X = embeddings.astype(np.float32)

        # Subsample for SVM training if dataset is large (CAV directions
        # converge well before 252k samples; 10k is sufficient and ~25x faster)
        rng = np.random.default_rng(self.random_state)
        if X.shape[0] > self.max_fit_samples:
            idx = rng.choice(X.shape[0], size=self.max_fit_samples, replace=False)
            X_train = X[idx]
            labels_train = labels[idx]
        else:
            X_train = X
            labels_train = labels

        # Scale features so SVM weights have comparable magnitudes across concepts
        self.scaler_ = StandardScaler().fit(X_train)
        X_scaled = self.scaler_.transform(X_train)

        directions = np.zeros((self.n_components, X_train.shape[1]), dtype=np.float32)
        for i in range(self.n_components):
            y_cont = labels_train[:, i]
            if self.split == "median":
                thresh = np.median(y_cont)
                y_bin = (y_cont > thresh).astype(int)
                X_fit, y_fit = X_scaled, y_bin
            else:  # quartile
                q25, q75 = np.percentile(y_cont, [25, 75])
                mask = (y_cont <= q25) | (y_cont >= q75)
                X_fit = X_scaled[mask]
                y_fit = (y_cont[mask] >= q75).astype(int)

            # Need both classes present for SVM
            if len(np.unique(y_fit)) < 2:
                directions[i] = 0.0
                continue

            svm = LinearSVC(
                C=self.C,
                random_state=self.random_state,
                max_iter=5000,
                dual="auto",
            )
            svm.fit(X_fit, y_fit)
            w = svm.coef_.ravel().astype(np.float32)
            n = float(np.linalg.norm(w))
            if n > 1e-12:
                w = w / n
            directions[i] = w

        self.concept_directions_ = directions
        self.concept_names_ = list(CAUSAL3D_VARIABLES)
        self.is_fitted_ = True

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project scaled embeddings onto the learned CAVs."""
        if not self.is_fitted_:
            raise RuntimeError("CAVBasedPCBM must be fit() before transform().")
        X = self.scaler_.transform(embeddings.astype(np.float32))
        Z = (X @ self.concept_directions_.T).astype(np.float32)
        return Z
