"""Unit tests for causal discovery wrappers and normalize_graph utility.

Uses only synthetic numpy data — no real embeddings, no GPU, no open_clip dependency.
"""

import numpy as np
import pytest

from src.discovery.normalize import normalize_graph
from src.discovery.pc import PCWrapper
from src.discovery.ges import GESWrapper
from src.discovery.notears import NOTEARSWrapper, notears_linear

# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------

N, D = 200, 5
rng = np.random.default_rng(42)
X_rand = rng.standard_normal((N, D)).astype(np.float64)

# Simple 3-node chain: X1 -> X2 -> X3 (strong signal for NOTEARS skeleton)
_N3 = 600
_X1 = rng.standard_normal(_N3)
_X2 = 0.9 * _X1 + 0.1 * rng.standard_normal(_N3)
_X3 = 0.9 * _X2 + 0.1 * rng.standard_normal(_N3)
X_chain = np.column_stack([_X1, _X2, _X3]).astype(np.float64)


# ===========================================================================
# normalize_graph — 5 tests
# ===========================================================================


def test_normalize_weight_matrix_threshold():
    """Known weight matrix → correct binary output at threshold=0.3."""
    W = np.array([[0.0, 0.5, 0.0],
                  [0.0, 0.0, 0.2],
                  [0.0, 0.0, 0.0]])
    adj = normalize_graph(W, threshold=0.3)
    assert adj.shape == (3, 3)
    assert np.issubdtype(adj.dtype, np.integer)
    assert adj[0, 1] == 1   # 0.5 >= 0.3
    assert adj[1, 2] == 0   # 0.2 < 0.3
    assert adj[0, 2] == 0


def test_normalize_weight_matrix_diagonal_zero():
    """Large diagonal values in weight matrix must be zeroed in output."""
    W = np.eye(4) * 10.0   # all diagonal = 10
    adj = normalize_graph(W, threshold=0.3)
    assert np.all(np.diag(adj) == 0)


def test_normalize_weight_matrix_no_threshold_raises():
    """ValueError raised when threshold=None and input is numpy array."""
    W = np.zeros((3, 3))
    with pytest.raises(ValueError, match="threshold is required"):
        normalize_graph(W, threshold=None)


def test_normalize_generalgraph_directed():
    """Directed edge in GeneralGraph: adj[i,j]=1, adj[j,i]=0."""
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    nodes = [GraphNode(f"X{i}") for i in range(3)]
    g = GeneralGraph(nodes)
    # Set directed edge 0 → 1: graph[0,1]=1 (arrowhead at 1), graph[1,0]=-1 (tail at 0)
    g.graph[0, 1] = 1
    g.graph[1, 0] = -1

    adj = normalize_graph(g)
    assert adj.shape == (3, 3)
    assert adj[0, 1] == 1, "Directed 0->1 edge should be adj[0,1]=1"
    assert adj[1, 0] == 0, "No reverse edge for directed 0->1"
    assert np.all(np.diag(adj) == 0)


def test_normalize_generalgraph_undirected():
    """Undirected edge in GeneralGraph: both adj[i,j] and adj[j,i] = 1."""
    from causallearn.graph.GeneralGraph import GeneralGraph
    from causallearn.graph.GraphNode import GraphNode

    nodes = [GraphNode(f"X{i}") for i in range(3)]
    g = GeneralGraph(nodes)
    # Undirected edge 1 — 2: both entries = -1
    g.graph[1, 2] = -1
    g.graph[2, 1] = -1

    adj = normalize_graph(g)
    assert adj[1, 2] == 1, "Undirected edge should give adj[1,2]=1"
    assert adj[2, 1] == 1, "Undirected edge should give adj[2,1]=1"
    assert np.all(np.diag(adj) == 0)


# ===========================================================================
# PCWrapper — 4 tests
# ===========================================================================


def test_pc_output_shape():
    pc = PCWrapper(alpha=0.05)
    adj = pc.run(X_rand)
    assert adj.shape == (D, D)


def test_pc_output_binary():
    pc = PCWrapper(alpha=0.05)
    adj = pc.run(X_rand)
    assert np.all((adj == 0) | (adj == 1))


def test_pc_diagonal_zero():
    pc = PCWrapper(alpha=0.05)
    adj = pc.run(X_rand)
    assert np.all(np.diag(adj) == 0)


def test_pc_no_progress_output(capsys):
    """show_progress=False: no tqdm output on stdout."""
    pc = PCWrapper(alpha=0.05)
    pc.run(X_rand)
    captured = capsys.readouterr()
    assert "Depth=" not in captured.out
    assert "it/s" not in captured.out


# ===========================================================================
# GESWrapper — 3 tests
# ===========================================================================


def test_ges_output_shape():
    ges = GESWrapper()
    adj = ges.run(X_rand)
    assert adj.shape == (D, D)


def test_ges_output_binary():
    ges = GESWrapper()
    adj = ges.run(X_rand)
    assert np.all((adj == 0) | (adj == 1))


def test_ges_diagonal_zero():
    ges = GESWrapper()
    adj = ges.run(X_rand)
    assert np.all(np.diag(adj) == 0)


# ===========================================================================
# NOTEARSWrapper — 5 tests
# ===========================================================================


def test_notears_output_shape():
    nt = NOTEARSWrapper()
    adj = nt.run(X_rand)
    assert adj.shape == (D, D)


def test_notears_output_binary():
    nt = NOTEARSWrapper()
    adj = nt.run(X_rand)
    assert np.all((adj == 0) | (adj == 1))


def test_notears_diagonal_zero():
    """No self-loops in NOTEARS output (AC-3)."""
    nt = NOTEARSWrapper()
    adj = nt.run(X_rand)
    assert np.all(np.diag(adj) == 0)


def test_notears_chain_recovery():
    """NOTEARS recovers the skeleton of a 3-node chain (AC-3).

    With Gaussian noise + high SNR, NOTEARS identifies the correct skeleton
    (X1-X2 and X2-X3 edges) but may reverse direction — this is expected
    for linear-Gaussian data and is a documented NOTEARS limitation.
    """
    nt = NOTEARSWrapper(lambda1=0.01, threshold=0.3)
    adj = nt.run(X_chain)
    skeleton = adj + adj.T  # undirected skeleton
    assert skeleton[0, 1] >= 1, "Expected skeleton edge between X1 and X2"
    assert skeleton[1, 2] >= 1, "Expected skeleton edge between X2 and X3"
    assert np.all(np.diag(adj) == 0)


def test_notears_threshold_sensitivity():
    """Lower threshold produces >= edges than higher threshold."""
    nt_loose = NOTEARSWrapper(lambda1=0.01, threshold=0.1)
    nt_tight = NOTEARSWrapper(lambda1=0.01, threshold=0.5)
    adj_loose = nt_loose.run(X_chain)
    adj_tight = nt_tight.run(X_chain)
    assert adj_loose.sum() >= adj_tight.sum(), (
        f"Expected loose ({adj_loose.sum()}) >= tight ({adj_tight.sum()}) edges"
    )


# ===========================================================================
# All four importable — 1 test
# ===========================================================================


def test_all_four_importable_from_package():
    """All 4 discovery symbols importable from src.discovery."""
    from src.discovery import normalize_graph, PCWrapper, GESWrapper, NOTEARSWrapper

    assert normalize_graph is not None
    assert PCWrapper is not None
    assert GESWrapper is not None
    assert NOTEARSWrapper is not None
