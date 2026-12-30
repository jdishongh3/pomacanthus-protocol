"""Conservative Biological Graph Mitosis (Topological Cell Division for Heavy Atomic Nodes).

Just as *Pomacanthus imperator* grows via both cell expansion (metric g_i) and cell mitosis
(topological subdivision), whenever an atomic task node's grown cognitive volume m_i * g_i(t)
exceeds theta_mit * lambda0, mitosis divides vertex i into daughter cells (i_a, i_b) satisfying:

    m_{i_a} + m_{i_b} = m_i,     g_{i_a} = g_{i_b} = g_i,
    u_{i_a} = u_{i_b} = u_i,     v_{i_a} = v_{i_b} = v_i,

preserving total extensive morphogen mass M_i u_i === M_{i_a} u_{i_a} + M_{i_b} u_{i_b}
identically while resolving coarse atomic-slice floors (e.g., 2-slice hotspots on small repos).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import sparse

from pomacanthus.graph import TaskGraph


@dataclass
class MitosisResult:
    graph: TaskGraph
    g_target: np.ndarray
    hotspot_nodes: set[int]
    parent_map: list[int]  # new_idx -> original_idx
    divisions_performed: int


def apply_conservative_mitosis(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    hotspot_nodes: set[int],
    mitosis_threshold: float = 0.85,
    max_rounds: int = 3,
) -> MitosisResult:
    """Subdivide atomic nodes whose grown mass m_i * g_i exceeds mitosis_threshold * lambda0.

    Each divided vertex splits into two coupled daughter vertices connected by a strong
    intra-cell edge (weight 2.0) and partitions external edges symmetrically across the two
    daughters while conserving exact total mass sum(m_i * g_i) identically.
    """
    cur_graph = graph
    cur_g = np.asarray(g_target, dtype=np.float64).copy()
    cur_hot = set(hotspot_nodes)
    cur_parent = list(range(graph.n))
    total_divisions = 0

    for _ in range(max_rounds):
        grown = cur_graph.masses * cur_g
        to_split = [i for i in range(cur_graph.n) if grown[i] > mitosis_threshold * lambda0]
        if not to_split:
            break
        split_set = set(to_split)

        new_ids: list[str] = []
        new_masses: list[float] = []
        new_mods: list[str] = []
        new_g: list[float] = []
        new_hot: set[int] = set()
        new_parent: list[int] = []
        old_to_new: dict[int, list[int]] = {}

        for i in range(cur_graph.n):
            if i in split_set:
                total_divisions += 1
                idx_a = len(new_ids)
                idx_b = idx_a + 1
                half_m = 0.5 * float(cur_graph.masses[i])
                new_ids.extend([f"{cur_graph.node_ids[i]}:m0", f"{cur_graph.node_ids[i]}:m1"])
                new_masses.extend([half_m, half_m])
                new_mods.extend([cur_graph.module_labels[i], cur_graph.module_labels[i]])
                new_g.extend([float(cur_g[i]), float(cur_g[i])])
                new_parent.extend([cur_parent[i], cur_parent[i]])
                old_to_new[i] = [idx_a, idx_b]
                if i in cur_hot:
                    new_hot.add(idx_a)
                    new_hot.add(idx_b)
            else:
                idx_n = len(new_ids)
                new_ids.append(cur_graph.node_ids[i])
                new_masses.append(float(cur_graph.masses[i]))
                new_mods.append(cur_graph.module_labels[i])
                new_g.append(float(cur_g[i]))
                new_parent.append(cur_parent[i])
                old_to_new[i] = [idx_n]
                if i in cur_hot:
                    new_hot.add(idx_n)

        edge_map: dict[tuple[int, int], float] = {}

        def add_e(u: int, v: int, w: float) -> None:
            if u == v:
                return
            a, b = (u, v) if u < v else (v, u)
            edge_map[(a, b)] = max(edge_map.get((a, b), 0.0), w)

        # Intra-cell mitosis bond between daughter cells
        for i in to_split:
            ia, ib = old_to_new[i]
            add_e(ia, ib, 2.0)

        # Distribute incident edges cleanly across daughter cells
        coo = cur_graph.weights.tocoo()
        for u, v, w in zip(coo.row, coo.col, coo.data):
            u_i, v_i = int(u), int(v)
            if u_i >= v_i:
                continue
            us = old_to_new[u_i]
            vs = old_to_new[v_i]
            if len(us) == 1 and len(vs) == 1:
                add_e(us[0], vs[0], float(w))
            elif len(us) == 2 and len(vs) == 1:
                # Attach edge to alternating daughter (preserves chain continuity when possible)
                pick = us[0] if v_i < u_i else us[1]
                add_e(pick, vs[0], float(w))
            elif len(us) == 1 and len(vs) == 2:
                pick = vs[0] if u_i < v_i else vs[1]
                add_e(us[0], pick, float(w))
            else:
                # Both split: connect facing ends (u_b -- v_a) to preserve 1D/modular chain geometry
                add_e(us[1], vs[0], float(w))

        n_new = len(new_ids)
        rows, cols, data = [], [], []
        for (a, b), w in edge_map.items():
            rows.extend([a, b])
            cols.extend([b, a])
            data.extend([w, w])
        W_new = sparse.csr_matrix((data, (rows, cols)), shape=(n_new, n_new))
        cur_graph = TaskGraph(
            name=f"{graph.name}+mitosis",
            node_ids=new_ids,
            masses=np.asarray(new_masses, dtype=np.float64),
            weights=W_new,
            module_labels=new_mods,
            metadata=dict(graph.metadata),
        )
        cur_g = np.asarray(new_g, dtype=np.float64)
        cur_hot = new_hot
        cur_parent = new_parent

    return MitosisResult(
        graph=cur_graph,
        g_target=cur_g,
        hotspot_nodes=cur_hot,
        parent_map=cur_parent,
        divisions_performed=total_divisions,
    )
