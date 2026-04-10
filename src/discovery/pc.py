"""PC algorithm wrapper for causal discovery.

Wraps causal-learn's ``pc()`` with configurable alpha and independence test,
returning a binary (d, d) adjacency matrix via normalize_graph().
"""

import numpy as np

from src.discovery.normalize import normalize_graph


class PCWrapper:
    """PC algorithm (constraint-based) causal discovery wrapper.

    Runs Peter-Clark (PC) algorithm with Fisher-z conditional independence
    test. Returns a binary adjacency matrix where undirected edges (CPDAG
    output) are marked in both directions.

    Note: PC Fisher-z assumes Gaussianity. CLIP embeddings and ICA components
    violate this assumption. Results should be interpreted with appropriate
    caveats in the Phase 6 report.

    Args:
        alpha: Significance threshold for conditional independence tests.
            Lower alpha → sparser graph. Typical values: 0.01, 0.05, 0.1.
        indep_test: Independence test name. 'fisherz' for linear/Gaussian data.
    """

    def __init__(self, alpha: float = 0.05, indep_test: str = "fisherz") -> None:
        self.alpha = alpha
        self.indep_test = indep_test

    def run(self, X: np.ndarray) -> np.ndarray:
        """Run PC algorithm and return binary adjacency matrix.

        Args:
            X: (N, d) float array of observations. Cast to float64 internally.

        Returns:
            (d, d) binary int ndarray. adj[i, j] = 1 means i → j (or i — j
            in the CPDAG, marked in both directions).
        """
        from causallearn.search.ConstraintBased.PC import pc

        cg = pc(
            X.astype(np.float64),
            alpha=self.alpha,
            indep_test=self.indep_test,
            show_progress=False,
        )
        return normalize_graph(cg.G)
