"""Post-Hoc Concept Bottleneck Model (PCBM) representation pipeline.

Zero-shot variant: concept directions derived from CLIP text embeddings,
no image examples required. Each concept direction is an L2-normalized
CLIP text embedding for a human-written prompt aligned to a Causal3DIdent
latent variable.

Reference: Yuksekgonul et al. "Post-hoc Concept Bottleneck Models"
           ICLR 2023. https://arxiv.org/abs/2205.15480
"""

from __future__ import annotations

import numpy as np

from src.representations.base import BaseRepresentation
from src.data.ground_truth import CAUSAL3D_VARIABLES


# ---------------------------------------------------------------------------
# Concept bank: one text prompt per CAUSAL3D_VARIABLES entry.
# Prompts are written to be discriminative for each latent factor as
# rendered in the Causal3DIdent 3D scene. These are starting prompts —
# correlation quality should be verified before running causal discovery
# (use concept_latent_correlations() helper).
# ---------------------------------------------------------------------------
CAUSAL3D_CONCEPT_PROMPTS: dict[str, str] = {
    "x_pos":      "a three-dimensional object positioned to the left or right of center",
    "y_pos":      "a three-dimensional object positioned high or low vertically",
    "z_pos":      "a three-dimensional object near or far from the viewer in depth",
    "rot_alpha":  "an object rotated around the vertical axis, viewed from a specific angle",
    "rot_beta":   "an object tilted forward or backward relative to the camera",
    "spot_theta": "a bright spotlight shining from a specific horizontal direction",
    "obj_hue":    "a three-dimensional object with a vivid specific color hue",
    "spot_hue":   "colored light illuminating a scene with a specific hue",
    "bg_hue":     "a background surface with a distinct color hue",
}

# Mapping from CAUSAL3D_VARIABLES position → latents.npy column index.
# latents.npy has 10 columns; col 5 (rot_gamma, fixed in iCITRIS) is excluded.
# Raw column order: [x, y, z, alpha, beta, gamma, spot_theta, obj_hue, spot_hue, bg_hue]
LATENT_COLS: list[int] = [0, 1, 2, 3, 4, 6, 7, 8, 9]


class PCBMRepresentation(BaseRepresentation):
    """Zero-shot PCBM using CLIP text embeddings as concept directions.

    Encodes a concept bank of text prompts (one per Causal3DIdent latent)
    with a frozen CLIP text encoder. Each image embedding is projected onto
    all concept directions via cosine similarity, yielding a (N, 9) matrix
    where each column is the image's score for one latent concept.

    Args:
        model_name: CLIP architecture, e.g. "RN50".
        pretrained: Pretrained weights source, e.g. "openai".
        device: "cuda" or "cpu". Auto-detected if None.
        n_components: Number of output dimensions (must equal len(CAUSAL3D_VARIABLES)).
        latent_col_indices: Which columns of latents.npy correspond to
            CAUSAL3D_VARIABLES order. Default skips col 5 (rot_gamma).
    """

    def __init__(
        self,
        model_name: str = "RN50",
        pretrained: str = "openai",
        device: str | None = None,
        n_components: int = 9,
        latent_col_indices: list[int] | None = None,
    ) -> None:
        super().__init__(n_components)
        self.model_name = model_name
        self.pretrained = pretrained
        self._device = device
        self.latent_col_indices = latent_col_indices if latent_col_indices is not None else LATENT_COLS

        # Set at fit time
        self.concept_directions_: np.ndarray | None = None
        self.concept_names_: list[str] | None = None

    @property
    def device(self) -> str:
        if self._device is not None:
            return self._device
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"

    def fit(
        self,
        embeddings: np.ndarray,
        labels: np.ndarray | None = None,
    ) -> None:
        """Build concept directions from CLIP text encoder.

        Args:
            embeddings: (N, 1024) float32 — used only to confirm dimensionality;
                        concept directions come from text, not from these embeddings.
            labels: Ignored (unsupervised).
        """
        import torch
        import open_clip

        device = self.device

        model, _, _ = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained
        )
        model = model.to(device)
        model.eval()

        # Encode concept prompts in order of CAUSAL3D_VARIABLES
        prompts = [CAUSAL3D_CONCEPT_PROMPTS[var] for var in CAUSAL3D_VARIABLES]
        tokens = open_clip.tokenize(prompts).to(device)

        with torch.no_grad():
            text_features = model.encode_text(tokens)  # (9, 1024)

        directions = text_features.cpu().float().numpy()  # (9, 1024)

        # L2-normalize each concept direction
        norms = np.linalg.norm(directions, axis=1, keepdims=True)
        directions = directions / np.where(norms > 0, norms, 1.0)

        self.concept_directions_ = directions.astype(np.float32)
        self.concept_names_ = list(CAUSAL3D_VARIABLES)
        self.is_fitted_ = True

    def transform(self, embeddings: np.ndarray) -> np.ndarray:
        """Project embeddings onto concept directions.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.

        Returns:
            (N, 9) float32 concept score matrix. Each column is the cosine
            similarity of the image embedding with the corresponding concept.
        """
        if not self.is_fitted_:
            raise RuntimeError(
                "PCBMRepresentation must be fit() before transform(). "
                "Call fit(embeddings) to build the concept bank."
            )

        emb = embeddings.astype(np.float32)
        # L2-normalize each embedding row
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        emb = emb / np.where(norms > 0, norms, 1.0)

        # Project onto concept directions: (N, 1024) @ (1024, 9) → (N, 9)
        scores = emb @ self.concept_directions_.T
        return scores.astype(np.float32)

    def concept_latent_correlations(
        self,
        embeddings: np.ndarray,
        latents_npy: np.ndarray,
    ) -> dict[str, float]:
        """Compute Spearman correlation between each concept score and its latent.

        Use this to verify concept bank quality before running causal discovery.
        A |r| >= 0.10 for all 9 concepts is a minimum sanity check.

        Args:
            embeddings: (N, 1024) float32 CLIP embeddings.
            latents_npy: (N, 10) float32 raw latents from latents.npy.
                         Column 5 (rot_gamma) is automatically excluded.

        Returns:
            Dict mapping variable name → Spearman r with its latent column.
        """
        from scipy import stats

        scores = self.transform(embeddings)  # (N, 9)
        latents = latents_npy[:, self.latent_col_indices]  # (N, 9)

        correlations: dict[str, float] = {}
        for i, name in enumerate(self.concept_names_):
            r, _ = stats.spearmanr(scores[:, i], latents[:, i])
            correlations[name] = float(r)

        return correlations
