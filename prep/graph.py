import os
import math
import json
import numpy as np
import networkx as nx
from pathlib import Path

import networkx as nx
from collections import deque
from itertools import combinations
from copy import deepcopy


def enforce_space_isolated_cliques(G: nx.Graph) -> nx.Graph:
    """
    Enforce strict space-isolated fully-connected subgraphs.

    Rules:
    - Each non-space node must belong to exactly one space
    - Window nodes may connect indirectly to spaces
    - Nodes belonging to different spaces are strictly disconnected
    - Final graph contains no space nodes
    - Nodes inside the same space form a clique

    Parameters
    ----------
    G : nx.Graph
        Original heterogeneous graph

    Returns
    -------
    nx.Graph
        Processed graph with strict space isolation
    """

    def is_window_node(node_attrs):
        return (
            node_attrs.get("node_type") == "face"
            and node_attrs.get("face_params", {}).get("t") == "window"
        )

    def trace_space_owner(G, start_node):
        visited = set()
        queue = deque([(start_node, None)])

        while queue:
            current, source = queue.popleft()
            if current in visited:
                continue
            visited.add(current)

            if G.nodes[current].get("node_type") == "space":
                return current

            direct_spaces = [
                n for n in G.neighbors(current)
                if G.nodes[n].get("node_type") == "space"
            ]
            if direct_spaces:
                return direct_spaces[0]

            for neighbor in G.neighbors(current):
                if neighbor != source:
                    queue.append((neighbor, current))

        return None

    # ---- Stage 1: build space groups ----
    space_nodes = [
        n for n, attrs in G.nodes(data=True)
        if attrs.get("node_type") == "space"
    ]

    space_groups = {s: set() for s in space_nodes}
    node_space_map = {}

    # Direct neighbors of spaces
    for space in space_nodes:
        for nbr in G.neighbors(space):
            if nbr in node_space_map:
                continue
            if is_window_node(G.nodes[nbr]):
                space_groups[space].add(nbr)
                node_space_map[nbr] = space
            else:
                space_groups[space].add(nbr)
                node_space_map[nbr] = space

    # Indirect window nodes
    for node, attrs in G.nodes(data=True):
        if not is_window_node(attrs):
            continue
        if node in node_space_map:
            continue

        owner = trace_space_owner(G, node)
        if owner is not None:
            space_groups[owner].add(node)
            node_space_map[node] = owner

    # Remaining non-window nodes must connect directly to space
    for node, attrs in G.nodes(data=True):
        if node in node_space_map:
            continue
        if attrs.get("node_type") == "space":
            continue
        if is_window_node(attrs):
            continue

        direct_spaces = [
            n for n in G.neighbors(node)
            if G.nodes[n].get("node_type") == "space"
        ]
        if direct_spaces:
            node_space_map[node] = direct_spaces[0]
            space_groups[direct_spaces[0]].add(node)

    # ---- Stage 2: build new graph ----
    new_G = nx.Graph()

    # Copy valid nodes (excluding space nodes)
    for node, space in node_space_map.items():
        new_G.add_node(node, **deepcopy(G.nodes[node]))

    # Fully connect nodes inside each space
    for space, members in space_groups.items():
        valid_members = [n for n in members if n in new_G]
        for u, v in combinations(valid_members, 2):
            new_G.add_edge(u, v)

    return new_G


def xi_calculation(G: nx.Graph, print_detail: bool = False) -> nx.Graph:
    """
    Compute xi on nx.Graph and write it into the properties of each edge.
    """

    for u, v, edge_attrs in G.edges(data=True):
        node_u = G.nodes[u]
        node_v = G.nodes[v]

        if 'face_params' not in node_u or 'face_params' not in node_v:
            continue

        fp_u = node_u['face_params']
        fp_v = node_v['face_params']

        required_keys = ['s', 'c', 'r']
        if not all(k in fp_u for k in required_keys):
            continue
        if not all(k in fp_v for k in required_keys):
            continue

        # Area of face
        sA = fp_u['s'][0] * fp_u['s'][1]
        sB = fp_v['s'][0] * fp_v['s'][1]

        # Center of face
        cA = fp_u['c']
        cB = fp_v['c']

        dx, dy, dz = (cB[i] - cA[i] for i in range(3))
        R = math.sqrt(dx**2 + dy**2 + dz**2)

        if R == 0:
            xi = 0.0
            edge_attrs['xi'] = xi
            continue

        # Normal vector
        nA = fp_u['r'][2]
        nB = fp_v['r'][2]

        norm_nA = math.sqrt(sum(x**2 for x in nA))
        norm_nB = math.sqrt(sum(x**2 for x in nB))
        if norm_nA == 0 or norm_nB == 0:
            continue

        nA = [x / norm_nA for x in nA]
        nB = [x / norm_nB for x in nB]

        dot_A = dx * nA[0] + dy * nA[1] + dz * nA[2]
        dot_B = (cA[0] - cB[0]) * nB[0] + \
                (cA[1] - cB[1]) * nB[1] + \
                (cA[2] - cB[2]) * nB[2]

        cos_theta_A = abs(dot_A / R)
        cos_theta_B = abs(dot_B / R)

        xi = (sA * sB * cos_theta_A * cos_theta_B) / (math.pi * R**2)

        edge_attrs['xi'] = xi

        if print_detail:
            print(f"edge ({u}, {v})")
            print(f"  sA: {sA}, sB: {sB}")
            print(f"  cA: {cA}, cB: {cB}")
            print(f"  nA: {nA}, nB: {nB}")
            print(f"  R: {R}")
            print(f"  cos_theta_A: {cos_theta_A}")
            print(f"  cos_theta_B: {cos_theta_B}")
            print(f"  xi: {xi}")
            print("-" * 20)

    return G

def add_material_properties(G: nx.Graph) -> nx.Graph:
    """
    Add material properties to each node in the graph based on face_params['t'].
    """

    material_properties = {
        "floor":   {"reflectance": 0.3,  "transmittance": 0.0},
        "wall":    {"reflectance": 0.55, "transmittance": 0.0},
        "airwall": {"reflectance": 0.0,  "transmittance": 1.0},
        "window":  {"reflectance": 0.1,  "transmittance": 0.7},
    }

    for node_id, node_attrs in G.nodes(data=True):
        face_params = node_attrs.get("face_params", {})
        node_type = face_params.get("t", "")

        if not isinstance(node_type, str):
            node_type = ""

        node_type = node_type.lower()
        props = material_properties.get(node_type, {
            "reflectance": 0.0,
            "transmittance": 0.0
        })

        if "material" not in node_attrs:
            node_attrs["material"] = {}

        node_attrs["material"]["reflectance"] = props["reflectance"]
        node_attrs["material"]["transmittance"] = props["transmittance"]

    return G

def json_to_graph(input_dir):
    """从JSON重建图结构"""
    input_path = Path(input_dir)
    
    with open(input_path / "nodes.json", "r", encoding="utf-8") as f:
        nodes = json.load(f)
    with open(input_path / "edges.json", "r", encoding="utf-8") as f:
        edges = json.load(f)
    
    G = nx.Graph()
    
    # 添加节点
    for nid, attrs in nodes.items():
        processed = {}
        for k, v in attrs.items():
            if isinstance(v, dict):
                processed[k] = {sk: np.array(sv) if isinstance(sv, list) else sv for sk, sv in v.items()}
            else:
                processed[k] = np.array(v) if isinstance(v, list) else v
        G.add_node(nid, **processed)
    
    # 添加边
    for eid, einfo in edges.items():
        G.add_edge(einfo["source"], einfo["target"], **einfo.get("attributes", {}))
    
    return G


def graph_to_datacsv(
    G: nx.Graph,
    output_dir: str,
    strict: bool = False
) -> bool:
    """
    Process a building represented as a NetworkX graph and export
    node features, edge index, and edge attributes.

    Parameters
    ----------
    G : nx.Graph
        Input building graph.
    output_dir : str
        Directory to save processed CSV files.
    strict : bool
        If True, raise errors on invalid nodes/edges.

    Returns
    -------
    bool
        True if processing succeeds, False otherwise.
    """
    def is_valid_node(node_attr: dict) -> bool:
        """
        Validate whether a graph node contains required attributes.
        """
        try:
            _ = node_attr["material"]["reflectance"]
            _ = node_attr["material"]["transmittance"]
            _ = node_attr["face_params"]["c"]
            _ = node_attr["face_params"]["r"]
            _ = node_attr["face_params"]["s"]
            return True
        except (KeyError, TypeError):
            return False

    valid_nodes = {
        n: attr for n, attr in G.nodes(data=True)
        if is_valid_node(attr)
    }

    if not valid_nodes:
        if strict:
            raise ValueError("No valid nodes found in graph.")
        return False

    os.makedirs(output_dir, exist_ok=True)

    sorted_nodes = sorted(valid_nodes.keys())
    node_index_map = {n: i for i, n in enumerate(sorted_nodes)}

    node_features = []

    for node_id in sorted_nodes:
        node = valid_nodes[node_id]

        try:
            features = [
                node["material"]["reflectance"],
                node["material"]["transmittance"],
                *node["face_params"]["c"],
                *[row[2] for row in node["face_params"]["r"]],
                *node["face_params"]["s"][:2],
            ]
        except Exception as e:
            if strict:
                raise ValueError(f"Malformed node: {node_id}") from e
            continue

        node_features.append(features)

    node_columns = [
        "reflectance", "transmittance",
        "center_x", "center_y", "center_z",
        "normal_x", "normal_y", "normal_z",
        "length", "width"
    ]

    np.savetxt(
        os.path.join(output_dir, "node_features.csv"),
        np.asarray(node_features, dtype=np.float32),
        delimiter=",",
        header=",".join(node_columns),
        comments="",
        fmt="%.6f"
    )

    edge_index = [[], []]
    edge_attrs = []

    for u, v, attr in G.edges(data=True):
        if u not in node_index_map or v not in node_index_map:
            continue

        if "xi" not in attr:
            if strict:
                raise KeyError(f"Edge ({u}, {v}) missing 'xi'")
            continue

        edge_index[0].append(node_index_map[u])
        edge_index[1].append(node_index_map[v])
        edge_attrs.append(attr["xi"])

    if not edge_index[0]:
        if strict:
            raise ValueError("No valid edges found.")
        return False

    np.savetxt(
        os.path.join(output_dir, "edge_index.csv"),
        np.asarray(edge_index, dtype=np.int64),
        delimiter=",",
        fmt="%d"
    )

    np.savetxt(
        os.path.join(output_dir, "edge_attrs.csv"),
        np.asarray(edge_attrs, dtype=np.float32).reshape(-1, 1),
        delimiter=",",
        header="xi",
        comments="",
        fmt="%.6f"
    )

    return True