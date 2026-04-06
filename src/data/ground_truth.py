"""Ground-truth DAG adjacency matrices for Causal3DIdent and CUB-200-2011.

Each function returns a (adjacency_matrix, variable_names) tuple where
adj[i, j] = 1 means variable i causes variable j.
"""

import numpy as np
import networkx as nx


# ---------------------------------------------------------------------------
# Causal3DIdent (iCITRIS variant): 9 continuous latent dimensions
# Source: Lippe et al. 2022 (iCITRIS, arXiv:2206.06169)
#         data_generation_causal3dident.py perform_time_step()
#
# The iCITRIS Instantaneous Temporal Causal3DIdent uses 7 causal factors
# expanded into 11 scalar dimensions. Two are excluded (gamma rotation
# is fixed at 0, material is constant), leaving 9 active variables.
# Object shape (categorical, 7 values) is a discrete confounder that
# conditions the obj_hue dependency; we exclude it from the continuous
# adjacency matrix and document this as a limitation.
#
# The instantaneous causal graph (from perform_time_step with
# instantaneous=True) defines these edges among the 9 continuous vars:
#
#   bg_hue -> spot_hue      (spot_hue = 2*pi - bg_hue)
#   bg_hue -> rot_alpha     (alpha tracks bg_hue)
#   bg_hue -> obj_hue       (for Bunny/Dragon: obj_hue = avg of spot+bg hue)
#   spot_hue -> obj_hue     (for Bunny/Dragon: obj_hue = avg of spot+bg hue)
#   obj_hue -> rot_beta     (beta tracks obj_hue)
#   rot_alpha -> y_pos      (y = 1.5*sin(alpha))
#   rot_alpha -> z_pos      (z = 1.5*cos(alpha))
#   rot_beta -> x_pos       (x = 1.5*sin(beta))
#   x_pos -> spot_theta     (spot_theta = arctan2(x, y))
#   y_pos -> spot_theta     (spot_theta = arctan2(x, y))
#
# Total: 10 edges among 9 continuous variables.
# Graph properties: DAG with chains of length 4 (bg_hue -> rot_alpha ->
# y_pos -> spot_theta), multi-parent nodes (obj_hue has 2 observed parents
# + latent shape; spot_theta has 2 parents), mix of roots and sinks.
# ---------------------------------------------------------------------------

CAUSAL3D_VARIABLES = [
    "x_pos",       # 0: Object position x
    "y_pos",       # 1: Object position y
    "z_pos",       # 2: Object position z
    "rot_alpha",   # 3: Object rotation alpha
    "rot_beta",    # 4: Object rotation beta
    "spot_theta",  # 5: Spotlight angular position
    "obj_hue",     # 6: Object hue
    "spot_hue",    # 7: Spotlight hue
    "bg_hue",      # 8: Background hue
]


def _build_causal3dident_adj() -> np.ndarray:
    """Construct the 9x9 iCITRIS Causal3DIdent adjacency matrix.

    The causal structure follows the instantaneous SCM from Lippe et al.
    2022 (iCITRIS), verified against data_generation_causal3dident.py.
    Gamma rotation (index 5 in the raw data) is excluded (fixed at 0).
    Object shape is a latent discrete confounder of obj_hue.

    Independent root:
        - bg_hue (all other variables descend from it directly or
          indirectly)

    Edges (10 total):
        bg_hue -> spot_hue, bg_hue -> rot_alpha, bg_hue -> obj_hue,
        spot_hue -> obj_hue, obj_hue -> rot_beta,
        rot_alpha -> y_pos, rot_alpha -> z_pos, rot_beta -> x_pos,
        x_pos -> spot_theta, y_pos -> spot_theta
    """
    n = len(CAUSAL3D_VARIABLES)
    adj = np.zeros((n, n), dtype=int)

    # Index mapping
    x_pos, y_pos, z_pos = 0, 1, 2
    rot_alpha, rot_beta = 3, 4
    spot_theta = 5
    obj_hue = 6
    spot_hue = 7
    bg_hue = 8

    # bg_hue is the root cause of most variables
    adj[bg_hue, spot_hue] = 1     # spot_hue = 2*pi - bg_hue
    adj[bg_hue, rot_alpha] = 1    # alpha tracks bg_hue
    adj[bg_hue, obj_hue] = 1      # obj_hue depends on bg_hue (shape-conditional)

    # Spotlight hue influences object hue
    adj[spot_hue, obj_hue] = 1    # obj_hue depends on spot_hue (shape-conditional)

    # Object hue determines beta rotation
    adj[obj_hue, rot_beta] = 1    # beta tracks obj_hue

    # Rotations determine positions
    adj[rot_alpha, y_pos] = 1     # y = 1.5*sin(alpha)
    adj[rot_alpha, z_pos] = 1     # z = 1.5*cos(alpha)
    adj[rot_beta, x_pos] = 1     # x = 1.5*sin(beta)

    # Positions determine spotlight angle
    adj[x_pos, spot_theta] = 1   # spot_theta = arctan2(x, y)
    adj[y_pos, spot_theta] = 1   # spot_theta = arctan2(x, y)

    return adj


def get_causal3dident_ground_truth() -> tuple[np.ndarray, list[str]]:
    """Return the ground-truth DAG for iCITRIS Causal3DIdent.

    This is the instantaneous causal graph over 9 continuous latent
    variables from the iCITRIS variant of Causal3DIdent (Lippe et al.
    2022). Gamma rotation is excluded (fixed at 0). Object shape is a
    latent discrete confounder of obj_hue; discovery algorithms may
    infer additional edges involving obj_hue due to this confounder.

    Returns:
        Tuple of (adjacency_matrix, variable_names) where adj[i, j] = 1
        means variable i directly causes variable j in the generative
        SCM. The matrix is 9x9 for the 9 active continuous dimensions.
    """
    adj = _build_causal3dident_adj()

    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    assert nx.is_directed_acyclic_graph(G), (
        "Causal3DIdent ground-truth graph contains cycles"
    )

    return adj, list(CAUSAL3D_VARIABLES)


def get_causal3dident_original_ground_truth() -> tuple[np.ndarray, list[str]]:
    """Return the ground-truth DAG for the original Causal3DIdent (Zenodo).

    The original Causal3DIdent (von Kugelgen et al. 2021) samples all
    10 latent factors INDEPENDENTLY. The ground truth is a nearly empty
    graph with only 2 rendering-induced edges (spot_hue -> obj_hue,
    bg_hue -> obj_hue). Useful as a supplementary false-positive-rate
    analysis under approximate independence.

    Returns:
        Tuple of (adjacency_matrix, variable_names) where the matrix
        is 9x9 with 2 edges (hue dependencies from the rendering).
    """
    n = len(CAUSAL3D_VARIABLES)
    adj = np.zeros((n, n), dtype=int)

    obj_hue, spot_hue, bg_hue = 6, 7, 8
    adj[spot_hue, obj_hue] = 1
    adj[bg_hue, obj_hue] = 1

    return adj, list(CAUSAL3D_VARIABLES)


# ---------------------------------------------------------------------------
# CUB-200-2011: 10-attribute expert-assumed subgraph with literature-cited edges
# Source: Ecologically grounded selection per D-01, D-02, D-03
#
# NOTE: This is NOT a verified ground-truth DAG. It is an expert-constructed
# assumed graph based on ornithological literature. Edge directions are
# debatable. Use for qualitative/exploratory analysis only, not as a
# quantitative benchmark target. SHD scores against this graph should be
# interpreted with appropriate caveats.
# ---------------------------------------------------------------------------

CUB200_VARIABLES = [
    "size",           # 0: Body size (has_size)
    "bill_shape",     # 1: Bill morphology (has_bill_shape)
    "bill_length",    # 2: Bill length (has_bill_length)
    "wing_shape",     # 3: Wing shape (has_wing_shape)
    "tail_shape",     # 4: Tail shape (has_tail_shape)
    "breast_color",   # 5: Breast coloration (has_breast_color)
    "back_color",     # 6: Back coloration (has_back_color)
    "belly_color",    # 7: Belly coloration (has_belly_color)
    "head_pattern",   # 8: Head pattern (has_head_pattern)
    "body_shape",     # 9: Body shape / ecological niche (has_shape)
]


def _build_cub200_adj() -> np.ndarray:
    """Construct the 10x10 CUB-200 expert subgraph adjacency matrix.

    Each edge is grounded in ornithological or ecological literature.
    See get_cub200_edge_citations() for the full citation for each edge.
    """
    n = len(CUB200_VARIABLES)
    adj = np.zeros((n, n), dtype=int)

    # Index mapping
    size, bill_shape, bill_length = 0, 1, 2
    wing_shape, tail_shape = 3, 4
    breast_color, back_color, belly_color = 5, 6, 7
    head_pattern, body_shape = 8, 9

    # Allometric scaling: body size constrains morphological traits
    adj[size, bill_shape] = 1     # Allometric scaling (Grant & Grant 2014)
    adj[size, bill_length] = 1    # Bill length scales with body size (Olsen & Marssen 2009)
    adj[size, wing_shape] = 1     # Wing loading requirements (Pennycuick 2008)
    adj[size, body_shape] = 1     # Body plan allometry

    # Ecological niche (body shape) constrains flight and tail morphology
    adj[body_shape, wing_shape] = 1  # Niche determines wing morphology (Miles & Ricklefs 1984)
    adj[body_shape, tail_shape] = 1  # Body plan constrains tail function (Thomas 1993)

    # Aerodynamic co-determination
    adj[wing_shape, tail_shape] = 1  # Flight style co-determines tail shape (Thomas 1993)

    # Functional morphology: bill shape constrains bill length
    adj[bill_shape, bill_length] = 1  # Shape type constrains length range

    # Coloration: countershading and camouflage gradients
    adj[breast_color, belly_color] = 1   # Countershading gradient (Kiltie 1988)
    adj[back_color, breast_color] = 1    # Habitat camouflage pressure (Dunn et al. 2015)

    # Sexual selection: display signal co-evolution
    adj[head_pattern, breast_color] = 1  # Display co-evolution (Dale et al. 2015)

    return adj


def get_cub200_ground_truth() -> tuple[np.ndarray, list[str]]:
    """Return the expert-assumed subgraph for CUB-200-2011.

    The 10 attributes are selected for their plausible causal relationships
    in ornithological literature. Each edge is backed by a citation
    (see get_cub200_edge_citations). This is an assumed graph for
    qualitative exploration, not a verified ground truth.

    Returns:
        Tuple of (adjacency_matrix, variable_names) where adj[i, j] = 1
        means variable i is assumed to cause variable j. The matrix is
        10x10 for the 10 ecologically grounded attributes.
    """
    adj = _build_cub200_adj()

    G = nx.from_numpy_array(adj, create_using=nx.DiGraph)
    assert nx.is_directed_acyclic_graph(G), (
        "CUB-200 expert subgraph contains cycles"
    )

    return adj, list(CUB200_VARIABLES)


def get_cub200_edge_citations() -> dict[tuple[str, str], str]:
    """Return literature citations for each edge in the CUB-200 expert subgraph.

    Each key is a (parent_name, child_name) tuple and the value is a
    citation string suitable for inclusion in an academic report.

    Returns:
        Dictionary mapping edge tuples to citation strings.
    """
    return {
        ("size", "bill_shape"): (
            "Allometric scaling constrains bill morphology "
            "(Grant & Grant 2014)"
        ),
        ("size", "bill_length"): (
            "Bill length scales with body size "
            "(Olsen & Marssen 2009)"
        ),
        ("size", "wing_shape"): (
            "Larger birds require different wing loading "
            "(Pennycuick 2008)"
        ),
        ("size", "body_shape"): (
            "Body size constrains overall body plan (allometry)"
        ),
        ("body_shape", "wing_shape"): (
            "Ecological niche determines wing morphology "
            "(Miles & Ricklefs 1984)"
        ),
        ("body_shape", "tail_shape"): (
            "Body plan constrains tail function "
            "(Thomas 1993)"
        ),
        ("wing_shape", "tail_shape"): (
            "Flight style co-determines tail shape "
            "(Thomas 1993)"
        ),
        ("bill_shape", "bill_length"): (
            "Bill shape type constrains length range "
            "(functional morphology)"
        ),
        ("breast_color", "belly_color"): (
            "Countershading gradient links ventral coloration "
            "(Kiltie 1988)"
        ),
        ("back_color", "breast_color"): (
            "Habitat-driven camouflage pressure "
            "(Dunn et al. 2015)"
        ),
        ("head_pattern", "breast_color"): (
            "Display signals co-evolve under sexual selection "
            "(Dale et al. 2015)"
        ),
    }
