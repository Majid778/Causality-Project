"""LiNGAM causal discovery wrapper.

LiNGAM (Linear Non-Gaussian Acyclic Model) assumes a linear SEM with
non-Gaussian noise. Under those assumptions, the full DAG is identifiable
(unlike linear-Gaussian models which are identifiable only up to Markov
equivalence).

This wrapper uses causal-learn's DirectLiNGAM, which is robust to
ordering and does not require iteration over permutations.

Reference: Shimizu, S., Hoyer, P. O., Hyvärinen, A., & Kerminen, A. (2006).
    A linear non-Gaussian acyclic model for causal discovery. JMLR 7.
Direct-LiNGAM: Shimizu et al. (2011), JMLR 12.
"""
import numpy as np


class LiNGAMWrapper:
    """Thin wrapper around causal-learn's DirectLiNGAM.

    Produces a directed adjacency matrix by thresholding the learned
    weighted adjacency matrix W at a small epsilon. LiNGAM identifies a
    single DAG (not a CPDAG), so normalize_graph is a no-op for directed
    edges in practice.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        """Args:
            eps: Threshold for converting the weighted adjacency to binary.
                Entries with |W[i,j]| > eps become 1. Default 1e-6.
        """
        self.eps = eps

    def run(self, X: np.ndarray) -> np.ndarray:
        """Run DirectLiNGAM on X.

        Args:
            X: (N, d) float data matrix.

        Returns:
            (d, d) binary int adjacency matrix where adj[i, j] = 1 means
            variable i causes variable j.
        """
        from causallearn.search.FCMBased.lingam import DirectLiNGAM
        model = DirectLiNGAM()
        model.fit(X)
        # DirectLiNGAM stores a weighted adjacency matrix using the SEM row
        # convention: W[i, j] != 0 means j → i (j is a parent of i).
        # Project convention: adj[i, j] = 1 means i → j.
        # Transpose W so that adj[i, j] = 1 iff W[j, i] != 0 (i.e., i → j).
        # LiNGAM produces a proper DAG (no undirected edges), so no CPDAG
        # normalisation is needed — just zero the diagonal and return.
        W = model.adjacency_matrix_
        adj = (np.abs(W.T) > self.eps).astype(int)
        np.fill_diagonal(adj, 0)
        return adj
