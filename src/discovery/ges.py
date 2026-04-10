"""GES algorithm wrapper for causal discovery.

Wraps causal-learn's ``ges()`` with configurable BIC score function,
returning a binary (d, d) adjacency matrix via normalize_graph().
"""

import numpy as np

from src.discovery.normalize import normalize_graph


class GESWrapper:
    """GES algorithm (score-based) causal discovery wrapper.

    Runs Greedy Equivalence Search (GES) with BIC score. Returns a binary
    adjacency matrix where undirected edges (CPDAG output) are marked in
    both directions.

    Args:
        score_func: Score function name. 'local_score_BIC' for standard BIC.
    """

    def __init__(self, score_func: str = "local_score_BIC") -> None:
        self.score_func = score_func

    def run(self, X: np.ndarray) -> np.ndarray:
        """Run GES algorithm and return binary adjacency matrix.

        Args:
            X: (N, d) float array of observations. Cast to float64 internally.

        Returns:
            (d, d) binary int ndarray. adj[i, j] = 1 means i → j (or i — j
            in the CPDAG, marked in both directions).
        """
        from causallearn.search.ScoreBased.GES import ges

        result = ges(X.astype(np.float64), score_func=self.score_func)
        return normalize_graph(result["G"])
