"""Graph normalization utility for causal discovery output.

All three wrappers (PC, GES, NOTEARS) call normalize_graph() to convert their
raw outputs into a binary (d, d) adjacency matrix matching the ground-truth
convention: adj[i, j] = 1 means variable i directly causes variable j.

No per-wrapper conversion logic — this is the single normalization point.
"""

from __future__ import annotations

import numpy as np


def normalize_graph(
    graph_or_weights: object,
    threshold: float | None = None,
) -> np.ndarray:
    """Convert a causal-learn GeneralGraph or NOTEARS weight matrix to binary adjacency.

    Args:
        graph_or_weights: Either a causal-learn ``GeneralGraph`` (from PC or GES)
            or a numpy ndarray of edge weights (from NOTEARS).
        threshold: Required when ``graph_or_weights`` is a numpy array.
            Edges with ``|W[i,j]| >= threshold`` are set to 1.
            Ignored for GeneralGraph inputs.

    Returns:
        Binary (d, d) int ndarray where ``adj[i, j] = 1`` means i → j.
        Diagonal is always zero (no self-loops).

    Raises:
        ValueError: If ``graph_or_weights`` is a numpy array and ``threshold``
            is None.

    Notes:
        **causal-learn GeneralGraph encoding (version 0.1.4.x):**

        ``graph.graph[i, j]`` encodes the endpoint at node j for the edge
        between i and j:
          - ``graph[i,j] == 1  and graph[j,i] == -1`` → directed edge i → j
          - ``graph[i,j] == -1 and graph[j,i] == -1`` → undirected edge i — j
          - ``graph[i,j] == 0`` → no edge between i and j

        Undirected edges (CPDAG output of PC / GES) are marked in both
        directions so that SHD treats them symmetrically with the directed
        ground-truth edges.
    """
    if isinstance(graph_or_weights, np.ndarray):
        # Branch: NOTEARS weight matrix → threshold → binary
        if threshold is None:
            raise ValueError(
                "threshold is required when graph_or_weights is a numpy array "
                "(NOTEARS weight matrix). Pass e.g. threshold=0.3."
            )
        adj = (np.abs(graph_or_weights) >= threshold).astype(int)
        np.fill_diagonal(adj, 0)
        return adj

    # Branch: causal-learn GeneralGraph (PC, GES)
    g = graph_or_weights.graph  # (d, d) int array
    # Directed: graph[i,j]=1, graph[j,i]=-1 → i→j
    directed = (g == 1) & (g.T == -1)
    # Undirected: graph[i,j]=-1, graph[j,i]=-1 → i—j (mark both directions)
    undirected = (g == -1) & (g.T == -1)
    adj = (directed | undirected).astype(int)
    np.fill_diagonal(adj, 0)
    return adj
