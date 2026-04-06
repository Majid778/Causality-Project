"""Unit tests for ground-truth DAG adjacency matrices."""

import numpy as np
import networkx as nx
import pytest

from src.data.ground_truth import (
    get_causal3dident_ground_truth,
    get_causal3dident_original_ground_truth,
    get_cub200_ground_truth,
    get_cub200_edge_citations,
)


class TestCausal3DIdentDAG:
    """Tests for the iCITRIS Causal3DIdent ground-truth DAG."""

    def test_causal3dident_dag_shape(self):
        adj, names = get_causal3dident_ground_truth()
        assert isinstance(adj, np.ndarray)
        assert adj.shape == (9, 9)
        assert isinstance(names, list)
        assert len(names) == 9

    def test_causal3dident_dag_is_acyclic(self):
        adj, _ = get_causal3dident_ground_truth()
        G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
        assert nx.is_directed_acyclic_graph(G)

    def test_causal3dident_dag_edge_count(self):
        adj, _ = get_causal3dident_ground_truth()
        assert adj.sum() == 10, "iCITRIS DAG should have exactly 10 edges"

    def test_causal3dident_variable_names(self):
        _, names = get_causal3dident_ground_truth()
        expected = [
            "x_pos", "y_pos", "z_pos",
            "rot_alpha", "rot_beta",
            "spot_theta",
            "obj_hue", "spot_hue", "bg_hue",
        ]
        assert names == expected

    def test_causal3dident_specific_edges(self):
        """Verify all 10 edges match the iCITRIS instantaneous SCM."""
        adj, names = get_causal3dident_ground_truth()
        idx = {name: i for i, name in enumerate(names)}

        expected_edges = [
            ("bg_hue", "spot_hue"),
            ("bg_hue", "rot_alpha"),
            ("bg_hue", "obj_hue"),
            ("spot_hue", "obj_hue"),
            ("obj_hue", "rot_beta"),
            ("rot_alpha", "y_pos"),
            ("rot_alpha", "z_pos"),
            ("rot_beta", "x_pos"),
            ("x_pos", "spot_theta"),
            ("y_pos", "spot_theta"),
        ]
        for parent, child in expected_edges:
            assert adj[idx[parent], idx[child]] == 1, (
                f"Missing expected edge: {parent} -> {child}"
            )

    def test_causal3dident_bg_hue_is_root(self):
        """bg_hue should have no parents (column sum = 0)."""
        adj, names = get_causal3dident_ground_truth()
        bg_idx = names.index("bg_hue")
        assert adj[:, bg_idx].sum() == 0, "bg_hue should be a root node"

    def test_causal3dident_spot_theta_is_sink(self):
        """spot_theta should have no children (row sum = 0)."""
        adj, names = get_causal3dident_ground_truth()
        spot_idx = names.index("spot_theta")
        assert adj[spot_idx, :].sum() == 0, "spot_theta should be a sink node"

    def test_causal3dident_no_self_loops(self):
        adj, _ = get_causal3dident_ground_truth()
        assert np.diag(adj).sum() == 0, "DAG should have no self-loops"

    def test_causal3dident_binary_values(self):
        adj, _ = get_causal3dident_ground_truth()
        assert set(np.unique(adj)).issubset({0, 1}), "Adjacency matrix should be binary"


class TestCausal3DIdentOriginalDAG:
    """Tests for the original Causal3DIdent (von Kugelgen, near-empty graph)."""

    def test_original_dag_shape(self):
        adj, names = get_causal3dident_original_ground_truth()
        assert adj.shape == (9, 9)
        assert len(names) == 9

    def test_original_dag_edge_count(self):
        adj, _ = get_causal3dident_original_ground_truth()
        assert adj.sum() == 2, "Original DAG should have only 2 rendering edges"

    def test_original_dag_hue_edges(self):
        adj, names = get_causal3dident_original_ground_truth()
        idx = {name: i for i, name in enumerate(names)}
        assert adj[idx["spot_hue"], idx["obj_hue"]] == 1
        assert adj[idx["bg_hue"], idx["obj_hue"]] == 1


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

    def test_cub200_specific_edges(self):
        """Verify specific edges match the expert-assumed subgraph."""
        adj, names = get_cub200_ground_truth()
        idx = {name: i for i, name in enumerate(names)}

        expected_edges = [
            ("size", "bill_shape"),
            ("size", "bill_length"),
            ("size", "wing_shape"),
            ("size", "body_shape"),
            ("body_shape", "wing_shape"),
            ("body_shape", "tail_shape"),
            ("wing_shape", "tail_shape"),
            ("bill_shape", "bill_length"),
            ("breast_color", "belly_color"),
            ("back_color", "breast_color"),
            ("head_pattern", "breast_color"),
        ]
        for parent, child in expected_edges:
            assert adj[idx[parent], idx[child]] == 1, (
                f"Missing expected edge: {parent} -> {child}"
            )

    def test_cub200_edge_count(self):
        adj, _ = get_cub200_ground_truth()
        assert adj.sum() == 11, "CUB-200 expert subgraph should have exactly 11 edges"

    def test_cub200_citations_match_edges(self):
        """Every edge in the adjacency matrix should have a citation."""
        adj, names = get_cub200_ground_truth()
        citations = get_cub200_edge_citations()
        for i in range(len(names)):
            for j in range(len(names)):
                if adj[i, j] == 1:
                    assert (names[i], names[j]) in citations, (
                        f"Edge ({names[i]}, {names[j]}) lacks a citation"
                    )
