"""Five rigorous comparison baselines for benchmarking POMACANTHUS GDMO.

1. StaticSpectralBaseline       — Recursive weighted Fiedler bisection at t=0, frozen under hotspots.
2. CentralizedGlobalResharder   — Omniscient central coordinator re-running global spectral K-way cut.
3. WorkStealingBaseline         — Cilk/Ray-style structure-blind dynamic load balancer.
4. StaticDomainRDBaseline       — Nakao-Mikhailov (2010) static-domain graph Turing RD (g_i === 1).
5. HeuristicV01AngelfishBaseline— Faithful v0.1 angelfish-swarm heuristic (L_norm + Dijkstra penalty + 1.55x split).
"""

from __future__ import annotations

import hashlib
import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

from pomacanthus.engine import GDMOConfig, PomacanthusGDMO
from pomacanthus.graph import TaskGraph


@dataclass
class BaselineRun:
    protocol: str
    owner_before: np.ndarray
    owner_after: np.ndarray
    coord_messages_per_node: float
    is_decentralized: bool
    has_spof: bool


def _spectral_recursive_bisection(
    graph: TaskGraph, node_masses: np.ndarray, k_target: int
) -> np.ndarray:
    """Strong balanced spectral K-way graph partitioner (recursive Fiedler bisection)."""
    n = graph.n
    if n == 0:
        return np.empty(0, dtype=np.int32)
    k = max(1, min(n, k_target))

    # Start from connected components so every part stays coherent
    parts: list[list[int]] = [sorted(c) for c in graph.connected_components()]

    def part_mass(nodes: list[int]) -> float:
        return float(np.sum(node_masses[nodes]))

    while len(parts) < k:
        # Pick heaviest splittable part
        splittable = [idx for idx, p in enumerate(parts) if len(p) >= 2]
        if not splittable:
            break
        pick = max(splittable, key=lambda idx: (part_mass(parts[idx]), len(parts[idx])))
        nodes = parts.pop(pick)
        m = len(nodes)
        sub_w = graph.weights[nodes, :][:, nodes].toarray()
        deg = sub_w.sum(axis=1)
        L = np.diag(deg) - sub_w
        if np.max(deg) > 1e-12:
            d_inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
            L_norm = (L * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
            _, evecs = eigh(L_norm)
            fiedler = evecs[:, 1] if m > 1 else np.arange(m, dtype=np.float64)
            order = np.argsort(fiedler, kind="mergesort")
        else:
            order = np.arange(m)

        # Split along Fiedler ordering at balanced cumulative mass
        ordered_nodes = [nodes[int(i)] for i in order]
        cum = np.cumsum(node_masses[ordered_nodes])
        half = 0.5 * cum[-1]
        cut = int(np.searchsorted(cum, half))
        cut = max(1, min(m - 1, cut))
        parts.append(sorted(ordered_nodes[:cut]))
        parts.append(sorted(ordered_nodes[cut:]))

    owner = np.full(n, -1, dtype=np.int32)
    for cid, members in enumerate(parts):
        for i in members:
            owner[i] = cid
    return owner


def run_static_spectral(
    graph: TaskGraph, g_target: np.ndarray, lambda0: float
) -> BaselineRun:
    """Baseline 1: Static balanced spectral sharding (0 runtime adaptation messages; N at init)."""
    k0 = max(2, int(round(graph.total_mass / max(lambda0, 1.0))))
    owner0 = _spectral_recursive_bisection(graph, graph.masses, k0)
    return BaselineRun(
        protocol="Static Spectral",
        owner_before=owner0,
        owner_after=owner0.copy(),
        coord_messages_per_node=0.0,  # Zero runtime messages after offline t=0 sharding
        is_decentralized=False,
        has_spof=True,
    )


def run_incremental_local_resplitter(
    graph: TaskGraph, g_target: np.ndarray, lambda0: float, overload_threshold: float = 1.35
) -> BaselineRun:
    """Baseline 6 (Strong Low-Churn Systems Baseline): Incremental Local Re-Splitter.

    Starts from balanced static spectral sharding, then splits ONLY overloaded territories
    (L_k > overload_threshold * lambda0) locally via subgraph Fiedler bisection while keeping
    every clean/untouched territory frozen (0% clean-region churn, still centralized SPOF).
    """
    k0 = max(2, int(round(graph.total_mass / max(lambda0, 1.0))))
    owner0 = _spectral_recursive_bisection(graph, graph.masses, k0)
    grown_masses = graph.masses * g_target

    buckets: dict[int, list[int]] = {}
    for i, o in enumerate(owner0):
        buckets.setdefault(int(o), []).append(i)

    final_parts: list[list[int]] = []
    for cid in sorted(buckets.keys()):
        queue = [sorted(buckets[cid])]
        while queue:
            nodes = queue.pop(0)
            load = float(np.sum(grown_masses[nodes]))
            if load <= overload_threshold * lambda0 or len(nodes) < 2:
                final_parts.append(nodes)
                continue
            m = len(nodes)
            sub_w = graph.weights[nodes, :][:, nodes].toarray()
            deg = sub_w.sum(axis=1)
            L = np.diag(deg) - sub_w
            if np.max(deg) > 1e-12:
                d_inv_sqrt = np.where(deg > 1e-12, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
                L_norm = (L * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
                _, evecs = eigh(L_norm)
                fiedler = evecs[:, 1] if m > 1 else np.arange(m, dtype=np.float64)
                order = np.argsort(fiedler, kind="mergesort")
            else:
                order = np.arange(m)
            ordered = [nodes[int(i)] for i in order]
            cum = np.cumsum(grown_masses[ordered])
            cut = max(1, min(m - 1, int(np.searchsorted(cum, 0.5 * cum[-1]))))
            queue.append(sorted(ordered[:cut]))
            queue.append(sorted(ordered[cut:]))

    owner1 = np.full(graph.n, -1, dtype=np.int32)
    for new_cid, mems in enumerate(final_parts):
        for i in mems:
            owner1[i] = new_cid

    return BaselineRun(
        protocol="Incremental Local Split",
        owner_before=owner0,
        owner_after=owner1,
        coord_messages_per_node=float(graph.n),
        is_decentralized=False,
        has_spof=True,
    )


def run_centralized_resharder(
    graph: TaskGraph, g_target: np.ndarray, lambda0: float
) -> BaselineRun:
    """Baseline 2: Omniscient centralized coordinator re-partitioning globally on growth."""
    k0 = max(2, int(round(graph.total_mass / max(lambda0, 1.0))))
    owner0 = _spectral_recursive_bisection(graph, graph.masses, k0)

    grown_masses = graph.masses * g_target
    k1 = max(k0, int(round(float(np.sum(grown_masses)) / max(lambda0, 1.0))))
    owner1 = _spectral_recursive_bisection(graph, grown_masses, k1)
    # Central coordinator receives O(N) state reports and broadcasts O(N) new assignments
    return BaselineRun(
        protocol="Centralized Re-Sharder",
        owner_before=owner0,
        owner_after=owner1,
        coord_messages_per_node=float(graph.n),
        is_decentralized=False,
        has_spof=True,
    )


def run_work_stealing(
    graph: TaskGraph, g_target: np.ndarray, lambda0: float, seed: int = 42
) -> BaselineRun:
    """Baseline 3: Structure-blind dynamic work-stealing (Cilk/Ray style)."""
    rng = np.random.default_rng(seed)
    k0 = max(2, int(round(graph.total_mass / max(lambda0, 1.0))))
    owner0 = _spectral_recursive_bisection(graph, graph.masses, k0)

    owner1 = owner0.copy()
    grown_masses = graph.masses * g_target
    k1 = max(k0, int(round(float(np.sum(grown_masses)) / max(lambda0, 1.0))))
    active_agents = list(range(k1))

    # Work-stealing loop: lightest agent steals a random task from heaviest overloaded agent
    def agent_loads() -> dict[int, float]:
        loads = {a: 0.0 for a in active_agents}
        for i, o in enumerate(owner1):
            loads[int(o)] = loads.get(int(o), 0.0) + float(grown_masses[i])
        return loads

    for _ in range(graph.n * 4):
        loads = agent_loads()
        heaviest = max(active_agents, key=lambda a: loads[a])
        lightest = min(active_agents, key=lambda a: loads[a])
        if loads[heaviest] <= 1.10 * lambda0 or loads[heaviest] - loads[lightest] < 0.25 * lambda0:
            break
        candidates = np.where(owner1 == heaviest)[0]
        if candidates.size <= 1:
            break
        # Structure-blind random task steal from victim deque
        stolen = int(rng.choice(candidates))
        owner1[stolen] = lightest

    return BaselineRun(
        protocol="Work-Stealing",
        owner_before=owner0,
        owner_after=owner1,
        coord_messages_per_node=math.log2(max(2, graph.n)) * 2.0,
        is_decentralized=True,
        has_spof=False,
    )


def run_static_domain_rd(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    config: GDMOConfig | None = None,
) -> BaselineRun:
    """Baseline 4: Nakao-Mikhailov (2010) Static-Domain Graph RD ablation (g_i === 1, source only)."""
    cfg = config or GDMOConfig(lambda0=lambda0)
    eng = PomacanthusGDMO(graph, config=cfg)
    st0 = eng.equilibrate()
    # Keep domain metric FROZEN at g === 1.0; only pass external hotspot source S_ext
    s_ext = np.where(g_target > 1.05, 0.12 * np.minimum(1.0, (g_target - 1.0) / 1.5), 0.0)
    st1 = eng.grow_and_adapt(np.ones(graph.n, dtype=np.float64), prior_state=st0, s_ext=s_ext)
    max_deg = float(np.max(np.diff(graph.weights.indptr))) if graph.n > 0 else 0.0
    return BaselineRun(
        protocol="Static-Domain RD (NM10)",
        owner_before=st0.owner,
        owner_after=st1.owner,
        coord_messages_per_node=max_deg,
        is_decentralized=True,
        has_spof=False,
    )


def run_heuristic_v01_angelfish(
    graph: TaskGraph, g_target: np.ndarray, lambda0: float
) -> BaselineRun:
    """Baseline 5: Faithful v0.1 angelfish-swarm (L_norm + Dijkstra 0.65 penalty + 1.55x split)."""
    n = graph.n
    if n == 0:
        empty = np.empty(0, dtype=np.int32)
        return BaselineRun("Angelfish v0.1 (Heuristic)", empty, empty, 0.0, False, True)

    W = graph.weights.toarray()
    deg = W.sum(axis=1)
    d_inv_sqrt = np.where(deg > 0, 1.0 / np.sqrt(np.maximum(deg, 1e-12)), 0.0)
    L_norm = np.where(deg > 0, 1.0, 0.0)[:, None] * np.eye(n) - (W * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    adj = graph.adjacency_list()

    # v0.1 parameters
    du, dv, a, b, c, s, dt = 0.08, 0.80, 0.24, 0.36, 0.26, 0.25, 0.05
    m = graph.masses
    mean_m = float(np.mean(m))
    std_m = float(np.std(m)) or 1.0
    u = np.zeros(n)
    for i, nid in enumerate(graph.node_ids):
        digest = hashlib.sha256(nid.encode("utf-8")).digest()
        jitter = (int.from_bytes(digest[:4], "big") / 0xFFFFFFFF - 0.5) * 0.10
        norm_m = max(-1.5, min(1.5, (m[i] - mean_m) / std_m)) * 0.25
        u[i] = max(-1.0, min(1.0, norm_m + jitter))
    v = 0.4 * u

    def step_v01(u_arr: np.ndarray, v_arr: np.ndarray, g_arr: np.ndarray, g_dot: np.ndarray, s_ext: np.ndarray):
        lu = L_norm @ u_arr
        lv = L_norm @ v_arr
        inv_g2 = 1.0 / (g_arr**2)
        dil = g_dot / g_arr
        u_n = np.clip(u_arr + dt * (-du * inv_g2 * lu + a * u_arr - s * (u_arr**3) - b * v_arr - dil * u_arr + s_ext), -2.0, 2.0)
        v_n = np.clip(v_arr + dt * (-dv * inv_g2 * lv + c * (u_arr - v_arr) - dil * v_arr), -2.0, 2.0)
        return u_n, v_n

    zeros = np.zeros(n)
    ones = np.ones(n)
    for _ in range(200):
        u, v = step_v01(u, v, ones, zeros, zeros)

    def shortest_dists(start: int, allowed: set[int] | None = None) -> dict[int, float]:
        dist = {start: 0.0}
        heap = [(0.0, start)]
        while heap:
            d, cur = heapq.heappop(heap)
            if d > dist.get(cur, math.inf):
                continue
            for nb, w in adj[cur]:
                if allowed is not None and nb not in allowed:
                    continue
                nd = d + 1.0 / max(w, 0.05)
                if nd < dist.get(nb, math.inf):
                    dist[nb] = nd
                    heapq.heappush(heap, (nd, nb))
        return dist

    def voronoi(centers: list[int], allowed: set[int] | None = None, penalties: dict[int, float] | None = None):
        allowed_set = allowed if allowed is not None else set(range(n))
        pen = penalties or {}
        own: dict[int, int] = {}
        bdist: dict[int, float] = {}
        heap: list[tuple[float, int, int]] = []
        for ci in centers:
            if ci in allowed_set:
                bdist[ci] = 0.0
                own[ci] = ci
                heapq.heappush(heap, (0.0, ci, ci))
        while heap:
            d, cur, src = heapq.heappop(heap)
            if d > bdist.get(cur, math.inf):
                continue
            sc = pen.get(src, 1.0)
            for nb, w in adj[cur]:
                if nb not in allowed_set:
                    continue
                nd = d + sc / max(w, 0.05)
                if nd < bdist.get(nb, math.inf):
                    bdist[nb] = nd
                    own[nb] = src
                    heapq.heappush(heap, (nd, nb, src))
        buckets = {ci: [] for ci in centers}
        for idx in sorted(allowed_set):
            if idx in own:
                buckets[own[idx]].append(idx)
            else:
                lightest = min(centers, key=lambda ci: sum(m[x] for x in buckets[ci]))
                buckets[lightest].append(idx)
        return buckets

    k0 = max(2, min(n, int(round(graph.total_mass / max(lambda0, 1.0)))))
    scores = (u - 0.5 * v) + 0.15 * np.log1p(m)
    first = int(np.argmax(scores))
    centers = [first]
    min_d = shortest_dists(first)
    while len(centers) < k0:
        best = max(
            (i for i in range(n) if i not in centers),
            key=lambda i: (min_d.get(i, 1e6), float(scores[i]), -i),
        )
        centers.append(best)
        nd = shortest_dists(best)
        for idx, val in nd.items():
            if val < min_d.get(idx, math.inf):
                min_d[idx] = val

    b0 = voronoi(centers)
    owner0 = np.full(n, -1, dtype=np.int32)
    init_masses = {}
    for ci, mems in b0.items():
        init_masses[ci] = float(np.sum(m[mems]))
        for i in mems:
            owner0[i] = ci

    # Growth ramp
    s_ext = np.where(g_target > 1.05, 0.25, -0.05)
    g_prev = np.ones(n)
    for step_k in range(1, 161):
        g_curr = 1.0 + (step_k / 160.0) * (g_target - 1.0)
        g_dot = (g_curr - g_prev) / dt
        u, v = step_v01(u, v, g_curr, g_dot, s_ext)
        g_prev = g_curr
    for _ in range(80):
        u, v = step_v01(u, v, g_prev, zeros, s_ext)

    penalties = {
        ci: 1.0 + 0.65 * max(0.0, float(np.mean(g_prev[b0[ci]])) - 1.0)
        for ci in centers
        if b0[ci]
    }
    b1 = voronoi(centers, penalties=penalties)

    owner1 = np.full(n, -1, dtype=np.int32)
    next_id = n + 1
    for ci in centers:
        mems = b1[ci]
        if not mems:
            continue
        gm = float(np.sum(g_prev[mems] * m[mems]))
        thresh = 1.55 * max(lambda0, init_masses[ci])
        if len(mems) >= 2 and gm > thresh:
            allowed = set(mems)
            seed_a = max(mems, key=lambda i: (float(u[i]), float(g_prev[i]), -i))
            dists = shortest_dists(seed_a, allowed=allowed)
            seed_b = max((i for i in mems if i != seed_a), key=lambda i: (dists.get(i, 1e6), float(u[i]), -i))
            sub = voronoi([seed_a, seed_b], allowed=allowed)
            for sub_m in sub.values():
                for i in sub_m:
                    owner1[i] = next_id
                next_id += 1
        else:
            for i in mems:
                owner1[i] = ci

    return BaselineRun(
        protocol="Angelfish v0.1 (Heuristic)",
        owner_before=owner0,
        owner_after=owner1,
        coord_messages_per_node=float(n),  # centralized Dijkstra Voronoi + global L_norm
        is_decentralized=False,
        has_spof=True,
    )
