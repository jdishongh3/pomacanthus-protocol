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
    u_inherited: np.ndarray | None = None
    v_inherited: np.ndarray | None = None
    g_current: np.ndarray | None = None
    owner_inherited: np.ndarray | None = None


def apply_conservative_mitosis(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    hotspot_nodes: set[int],
    mitosis_threshold: float = 0.85,
    max_rounds: int = 3,
    u_field: np.ndarray | None = None,
    v_field: np.ndarray | None = None,
    g_current: np.ndarray | None = None,
    owner_field: np.ndarray | None = None,
) -> MitosisResult:
    """Subdivide atomic nodes whose current volume m_i * g_check_i exceeds mitosis_threshold * lambda0.

    Supports both static subdivision and TRUE ONLINE DYNAMIC MITOSIS: when `(u_field, v_field,
    g_current)` are provided (after equilibration, mid-growth), division triggers strictly on
    `m_i * g_current[i]` (zero clairvoyance of future `g_target`) and daughters inherit
    `(u_i, v_i, g_i)` directly, conserving extensive morphogen mass
    `(m_a g_i) u_i + (m_b g_i) u_i === (m_i g_i) u_i` identically (Theorem 6.3).
    """
    cur_graph = graph
    cur_g_t = np.asarray(g_target, dtype=np.float64).copy()
    cur_g_now = (
        cur_g_t.copy() if g_current is None else np.asarray(g_current, dtype=np.float64).copy()
    )
    cur_u = None if u_field is None else np.asarray(u_field, dtype=np.float64).copy()
    cur_v = None if v_field is None else np.asarray(v_field, dtype=np.float64).copy()
    cur_own = None if owner_field is None else np.asarray(owner_field, dtype=np.int32).copy()
    cur_hot = set(hotspot_nodes)
    cur_parent = list(range(graph.n))
    total_divisions = 0

    for _ in range(max_rounds):
        grown = cur_graph.masses * cur_g_now
        to_split = [i for i in range(cur_graph.n) if grown[i] > mitosis_threshold * lambda0]
        if not to_split:
            break
        split_set = set(to_split)

        new_ids: list[str] = []
        new_masses: list[float] = []
        new_mods: list[str] = []
        new_g_t: list[float] = []
        new_g_now: list[float] = []
        new_u: list[float] = []
        new_v: list[float] = []
        new_own: list[int] = []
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
                new_g_t.extend([float(cur_g_t[i]), float(cur_g_t[i])])
                new_g_now.extend([float(cur_g_now[i]), float(cur_g_now[i])])
                if cur_u is not None:
                    new_u.extend([float(cur_u[i]), float(cur_u[i])])
                if cur_v is not None:
                    new_v.extend([float(cur_v[i]), float(cur_v[i])])
                if cur_own is not None:
                    new_own.extend([int(cur_own[i]), int(cur_own[i])])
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
                new_g_t.append(float(cur_g_t[i]))
                new_g_now.append(float(cur_g_now[i]))
                if cur_u is not None:
                    new_u.append(float(cur_u[i]))
                if cur_v is not None:
                    new_v.append(float(cur_v[i]))
                if cur_own is not None:
                    new_own.append(int(cur_own[i]))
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

        for i in to_split:
            ia, ib = old_to_new[i]
            add_e(ia, ib, 2.0)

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
                pick = us[0] if v_i < u_i else us[1]
                add_e(pick, vs[0], float(w))
            elif len(us) == 1 and len(vs) == 2:
                pick = vs[0] if u_i < v_i else vs[1]
                add_e(us[0], pick, float(w))
            else:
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
        cur_g_t = np.asarray(new_g_t, dtype=np.float64)
        cur_g_now = np.asarray(new_g_now, dtype=np.float64)
        if cur_u is not None:
            cur_u = np.asarray(new_u, dtype=np.float64)
        if cur_v is not None:
            cur_v = np.asarray(new_v, dtype=np.float64)
        if cur_own is not None:
            cur_own = np.asarray(new_own, dtype=np.int32)
        cur_hot = new_hot
        cur_parent = new_parent

    return MitosisResult(
        graph=cur_graph,
        g_target=cur_g_t,
        hotspot_nodes=cur_hot,
        parent_map=cur_parent,
        divisions_performed=total_divisions,
        u_inherited=cur_u,
        v_inherited=cur_v,
        g_current=cur_g_now,
        owner_inherited=cur_own,
    )
