"""Unit tests for ground-truth DAG adjacency matrices."""

import numpy as np
import networkx as nx
import pytest

from src.data.ground_truth import (
    get_causal3dident_ground_truth,
    get_cub200_ground_truth,
    get_cub200_edge_citations,
)


class TestCausal3DIdentDAG:
    """Tests for the Causal3DIdent ground-truth DAG."""

    def test_causal3dident_dag_shape(self):
        adj, names = get_causal3dident_ground_truth()
        assert isinstance(adj, np.ndarray)
        assert adj.shape == (10, 10)
        assert isinstance(names, list)
        assert len(names) == 10

    def test_causal3dident_dag_is_acyclic(self):
        adj, _ = get_causal3dident_ground_truth()
        G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        assert nx.is_directed_acyclic_graph(G)

    def test_causal3dident_dag_has_edges(self):
        adj, _ = get_causal3dident_ground_truth()
        assert adj.sum() >= 5, "DAG should have at least 5 edges"

    def test_causal3dident_variable_names(self):
        _, names = get_causal3dident_ground_truth()
        expected = [
            "obj_x", "obj_y", "obj_z",
            "rot_alpha", "rot_beta",
            "obj_hue",
            "spot_x", "spot_y",
            "spot_hue",
            "bg_hue",
        ]
        assert names == expected


class TestCUB200DAG:
    """Tests for the CUB-200-2011 expert subgraph DAG."""

    def test_cub200_dag_shape(self):
        adj, names = get_cub200_ground_truth()
        assert isinstance(adj, np.ndarray)
        assert adj.shape == (10, 10)
        assert isinstance(names, list)
        assert len(names) == 10

    def test_cub200_dag_is_acyclic(self):
        adj, _ = get_cub200_ground_truth()
        G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        assert nx.is_directed_acyclic_graph(G)

    def test_cub200_dag_has_edges(self):
        adj, _ = get_cub200_ground_truth()
        assert adj.sum() >= 8, "DAG should have at least 8 edges (11 documented)"

    def test_cub200_variable_names(self):
        _, names = get_cub200_ground_truth()
        assert len(names) == 10
        assert all(isinstance(n, str) for n in names)

    def test_cub200_edges_documented(self):
        citations = get_cub200_edge_citations()
        assert isinstance(citations, dict)
        assert len(citations) >= 8
        for key, value in citations.items():
            assert isinstance(key, tuple) and len(key) == 2
            assert isinstance(value, str) and len(value) > 0
