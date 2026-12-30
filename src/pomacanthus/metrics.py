"""Evaluation metrics for multi-agent graph orchestration protocols."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from scipy import sparse

from pomacanthus.graph import TaskGraph


@dataclass
class OrchestrationMetrics:
    """Comprehensive systems & structural metrics for comparing orchestration protocols."""

    protocol: str
    num_agents_before: int
    num_agents_after: int
    peak_overload_ratio: float  # max_k (grown_mass(B_k) / lambda0)
    mean_load_ratio: float  # mean_k (grown_mass(B_k) / lambda0)
    peak_to_mean_imbalance: float  # K1-controlled load imbalance: max_k L_k / mean_k L_k
    load_cv: float  # std / mean of territory grown masses
    edge_cut_ratio: float  # fraction of total edge weight crossing agent boundaries
    connected_territory_pct: float  # % of non-empty agent territories that are connected subgraphs
    clean_region_churn: float  # fraction of nodes in clean regions whose territory assignment shifted
    total_reassignment_rate: float  # fraction of all nodes changing territory
    hotspot_agent_focus: int  # number of distinct agents serving hotspot nodes
    coord_messages_per_node: float  # max messages/node per coordination round (decentralization metric)
    is_decentralized: bool
    has_spof: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compute_edge_cut_ratio(graph: TaskGraph, owner: np.ndarray) -> float:
    """Weighted fraction of edges whose endpoints belong to different agent territories."""
    coo = graph.weights.tocoo()
    if coo.nnz == 0:
        return 0.0
    total_w = float(np.sum(coo.data))
    if total_w <= 0.0:
        return 0.0
    cut_mask = owner[coo.row] != owner[coo.col]
    cut_w = float(np.sum(coo.data[cut_mask]))
    return cut_w / total_w


def compute_connected_territory_pct(graph: TaskGraph, owner: np.ndarray) -> float:
    """Percentage of active territories that induce a single connected subgraph."""
    buckets: dict[int, list[int]] = {}
    for i, o in enumerate(owner):
        oid = int(o)
        if oid >= 0:
            buckets.setdefault(oid, []).append(i)
    if not buckets:
        return 100.0
    connected_count = 0
    for members in buckets.values():
        if len(members) <= 1:
            connected_count += 1
            continue
        sub = graph.weights[members, :][:, members]
        n_comp, _ = sparse.csgraph.connected_components(sub, directed=False)
        if n_comp == 1:
            connected_count += 1
    return 100.0 * connected_count / len(buckets)


def compute_label_aligned_churn(
    owner_before: np.ndarray,
    owner_after: np.ndarray,
    mask: np.ndarray,
) -> float:
    """Partition-invariant churn on a subset of nodes (masked by `mask`).

    Because re-sharding or splitting may rename cluster IDs, we measure churn
    via **pair-preservation / best-match overlap** on `mask`: each post-adaptation
    territory is matched to its majority pre-adaptation territory on `mask`
    (injectively on unchanged territories, or by co-membership pair disagreement).
    Specifically, we compute the clean **best-bijective cluster alignment disagreement**:
    fraction of nodes in `mask` NOT preserved in their matched pre-adaptation cluster.
    """
    idx = np.where(mask)[0]
    if idx.size == 0:
        return 0.0

    # Build contingency table between old labels and new labels on masked nodes
    old_labels = owner_before[idx]
    new_labels = owner_after[idx]
    old_uniq = sorted(set(int(x) for x in old_labels if x >= 0))
    new_uniq = sorted(set(int(x) for x in new_labels if x >= 0))
    if not old_uniq or not new_uniq:
        return 1.0

    # Greedy maximum-weight 1-to-1 matching (exact for small/medium cluster counts via Hungarian)
    from scipy.optimize import linear_sum_assignment

    old_map = {lbl: r for r, lbl in enumerate(old_uniq)}
    new_map = {lbl: c for c, lbl in enumerate(new_uniq)}
    mat = np.zeros((len(old_uniq), len(new_uniq)), dtype=np.int64)
    for o, nw in zip(old_labels, new_labels):
        if o >= 0 and nw >= 0:
            mat[old_map[int(o)], new_map[int(nw)]] += 1

    r_ind, c_ind = linear_sum_assignment(-mat)
    preserved = int(np.sum(mat[r_ind, c_ind]))
    return 1.0 - (preserved / float(idx.size))


def evaluate_orchestration(
    protocol: str,
    graph: TaskGraph,
    g_grown: np.ndarray,
    lambda0: float,
    owner_before: np.ndarray,
    owner_after: np.ndarray,
    hotspot_nodes: set[int],
    coord_messages_per_node: float,
    is_decentralized: bool,
    has_spof: bool,
) -> OrchestrationMetrics:
    """Compute the full suite of metrics for a before/after orchestration transition."""
    n = graph.n
    hot_mask = np.array([i in hotspot_nodes for i in range(n)], dtype=bool)
    clean_mask = ~hot_mask

    before_ids = sorted(set(int(x) for x in owner_before if x >= 0))
    after_ids = sorted(set(int(x) for x in owner_after if x >= 0))

    grown_masses = graph.masses * g_grown
    loads = [
        float(np.sum(grown_masses[owner_after == aid]))
        for aid in after_ids
    ]
    if loads:
        peak_ov = max(loads) / max(lambda0, 1.0)
        mean_r = float(np.mean(loads)) / max(lambda0, 1.0)
        peak_to_mean = max(loads) / max(float(np.mean(loads)), 1e-12)
        load_cv = float(np.std(loads) / max(float(np.mean(loads)), 1e-12))
    else:
        peak_ov, mean_r, peak_to_mean, load_cv = 0.0, 0.0, 0.0, 0.0

    cut_ratio = compute_edge_cut_ratio(graph, owner_after)
    conn_pct = compute_connected_territory_pct(graph, owner_after)
    clean_churn = compute_label_aligned_churn(owner_before, owner_after, clean_mask)
    total_churn = compute_label_aligned_churn(owner_before, owner_after, np.ones(n, dtype=bool))
    hot_agents = len(set(int(owner_after[i]) for i in hotspot_nodes if owner_after[i] >= 0))

    return OrchestrationMetrics(
        protocol=protocol,
        num_agents_before=len(before_ids),
        num_agents_after=len(after_ids),
        peak_overload_ratio=round(peak_ov, 4),
        mean_load_ratio=round(mean_r, 4),
        peak_to_mean_imbalance=round(peak_to_mean, 4),
        load_cv=round(load_cv, 4),
        edge_cut_ratio=round(cut_ratio, 4),
        connected_territory_pct=round(conn_pct, 2),
        clean_region_churn=round(clean_churn, 4),
        total_reassignment_rate=round(total_churn, 4),
        hotspot_agent_focus=hot_agents,
        coord_messages_per_node=round(coord_messages_per_node, 2),
        is_decentralized=is_decentralized,
        has_spof=has_spof,
    )
