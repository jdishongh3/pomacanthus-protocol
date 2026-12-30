"""Theorem 6: Asynchronous, Delay-Tolerant, Packet-Loss-Safe Pairwise Flux-Ledger GDMO.

Provides:
  1. AsyncFluxLedgerSwarm — Strictly asynchronous, zero-barrier 1-hop distributed GDMO
     using monotonic cumulative pairwise edge-flux CRDT ledgers. Preserves EXACT
     global conservation:
         sum_{i in V} M_i(t) u_i(t) + sum_{e in E} Q_e^{flight}(t) === Q(0)
     at EVERY microsecond under arbitrary random latency, out-of-order delivery,
     duplicate deliveries, and up to 50%+ transient packet loss.
  2. NaiveAsyncPDESwarm — Standard asynchronous stencil baseline (no flux ledger) that
     leaks mass under asymmetric stale-neighbor views and packet drops.
  3. run_async_network_experiment — Real asyncio / event-driven WAN jitter + packet-loss
     benchmark comparing both protocols on conservation error and morphogenesis quality.
"""

from __future__ import annotations

import asyncio
import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pomacanthus.engine import GDMOConfig, PomacanthusGDMO, _deterministic_seed_field
from pomacanthus.graph import TaskGraph
from pomacanthus.metrics import compute_connected_territory_pct, compute_edge_cut_ratio
from pomacanthus.operators import (
    FitzHughNagumoKinetics,
    RiemannianLaplaceBeltrami,
    TuringPassband,
    calibrate_diffusion,
)


@dataclass(frozen=True)
class FluxLedgerPacket:
    """Idempotent cumulative edge-flux CRDT packet for canonical edge (src < dst)."""

    src: int
    dst: int
    seq: int
    cum_flux_u: float
    cum_flux_v: float
    u_src: float
    v_src: float
    g_src: float


@dataclass(frozen=True)
class PeerStateAck:
    """Lightweight reverse state update (dst -> src) carrying fresh peer (u, v, g)."""

    sender: int
    receiver: int
    seq: int
    u: float
    v: float
    g: float


@dataclass
class AsyncNodeState:
    node_idx: int
    m0: float
    deg: float
    u: float
    v: float
    g: float
    # Canonical outgoing edges where node_idx < nb: (nb, c0_ij, aff_ij)
    owned_edges: list[tuple[int, float, float]] = field(default_factory=list)
    # All incident neighbors: (nb, c0_ij, aff_ij)
    all_neighbors: list[tuple[int, float, float]] = field(default_factory=list)
    # Cached peer state (u, v, g) from most recent delivered message
    peer_cache: dict[int, tuple[float, float, float]] = field(default_factory=dict)
    # Outgoing monotonic flux ledgers for owned edges (node_idx < nb)
    sent_seq: dict[int, int] = field(default_factory=dict)
    sent_cum_u: dict[int, float] = field(default_factory=dict)
    sent_cum_v: dict[int, float] = field(default_factory=dict)
    # Incoming applied ledgers for non-owned edges (nb < node_idx)
    applied_seq: dict[int, int] = field(default_factory=dict)
    applied_cum_u: dict[int, float] = field(default_factory=dict)
    applied_cum_v: dict[int, float] = field(default_factory=dict)
    ack_seq_out: int = 0
    ack_seq_in: dict[int, int] = field(default_factory=dict)


class AsyncFluxLedgerSwarm:
    """Asynchronous delay- and packet-loss-tolerant GDMO swarm (Theorem 6)."""

    def __init__(
        self,
        graph: TaskGraph,
        kinetics: FitzHughNagumoKinetics | None = None,
        passband: TuringPassband | None = None,
        config: GDMOConfig | None = None,
        drop_prob: float = 0.0,
        dup_prob: float = 0.0,
        max_delay: int = 5,
        seed: int = 42,
    ) -> None:
        self.graph = graph
        self.config = config or GDMOConfig(seed=seed)
        self.kinetics = kinetics or FitzHughNagumoKinetics()
        self.operator = RiemannianLaplaceBeltrami(graph)
        self.passband = passband or calibrate_diffusion(
            self.operator, self.kinetics, lambda0=self.config.lambda0, seed=seed
        )
        self.drop_prob = drop_prob
        self.dup_prob = dup_prob
        self.max_delay = max(1, max_delay)
        self.rng = np.random.default_rng(seed)

        # Exact discrete positive-invariance & linear-stability step bound (Theorem 4),
        # tightened conservatively for bounded asynchronous staleness
        dt_inv = self.kinetics.discrete_invariance_dt(
            du=self.passband.du, dv=self.passband.dv, s_max=0.35, g_min=1.0
        )
        dt_zero = self.kinetics.linear_zero_mode_dt()
        self.dt = min(self.config.max_dt, 0.35 * dt_inv, 0.35 * dt_zero)

        u0 = _deterministic_seed_field(graph.node_ids, seed=seed, scale=0.06)
        deg = self.operator.deg
        adj = graph.adjacency_list()

        self.nodes: list[AsyncNodeState] = []
        for i in range(graph.n):
            ns = AsyncNodeState(
                node_idx=i,
                m0=float(graph.masses[i]),
                deg=float(deg[i]),
                u=float(u0[i]),
                v=0.0,
                g=1.0,
            )
            for nb, w in adj[i]:
                d_max = max(float(deg[i]), float(deg[nb]), 1e-12)
                aff = w / d_max
                m_harm = (2.0 * float(graph.masses[i]) * float(graph.masses[nb])) / max(
                    float(graph.masses[i]) + float(graph.masses[nb]), 1e-12
                )
                c0 = aff * m_harm
                ns.all_neighbors.append((nb, c0, aff))
                ns.peer_cache[nb] = (float(u0[nb]), 0.0, 1.0)
                if i < nb:
                    ns.owned_edges.append((nb, c0, aff))
                    ns.sent_seq[nb] = 0
                    ns.sent_cum_u[nb] = 0.0
                    ns.sent_cum_v[nb] = 0.0
                else:
                    ns.applied_seq[nb] = 0
                    ns.applied_cum_u[nb] = 0.0
                    ns.applied_cum_v[nb] = 0.0
            self.nodes.append(ns)

        # Priority-queue simulated asynchronous channel: (deliver_tick, tie_id, kind, payload)
        self._channel: list[tuple[int, int, str, Any]] = []
        self._pkt_counter = 0
        self.tick = 0
        self.packets_sent = 0
        self.packets_dropped = 0
        self.packets_delivered = 0
        self.packets_duplicated = 0

    def _enqueue(self, kind: str, payload: Any, force_deliver: bool = False) -> None:
        self.packets_sent += 1
        if (not force_deliver) and self.drop_prob > 0.0 and self.rng.random() < self.drop_prob:
            self.packets_dropped += 1
            return
        delay = 1 if force_deliver else int(self.rng.integers(1, self.max_delay + 1))
        self._pkt_counter += 1
        heapq.heappush(self._channel, (self.tick + delay, self._pkt_counter, kind, payload))
        if (not force_deliver) and self.dup_prob > 0.0 and self.rng.random() < self.dup_prob:
            # Duplicate packet with independent (possibly out-of-order!) delay
            self.packets_duplicated += 1
            dup_delay = int(self.rng.integers(1, self.max_delay + 3))
            self._pkt_counter += 1
            heapq.heappush(self._channel, (self.tick + dup_delay, self._pkt_counter, kind, payload))

    def _deliver_due(self) -> None:
        while self._channel and self._channel[0][0] <= self.tick:
            _, _, kind, pkt = heapq.heappop(self._channel)
            self.packets_delivered += 1
            if kind == "ledger":
                assert isinstance(pkt, FluxLedgerPacket)
                dst_node = self.nodes[pkt.dst]
                prev_seq = dst_node.applied_seq[pkt.src]
                if pkt.seq <= prev_seq:
                    # Stale, reordered, or duplicate ledger -> idempotently ignored!
                    continue
                delta_u = pkt.cum_flux_u - dst_node.applied_cum_u[pkt.src]
                delta_v = pkt.cum_flux_v - dst_node.applied_cum_v[pkt.src]
                m_dst = dst_node.m0 * dst_node.g
                dst_node.u = (m_dst * dst_node.u + delta_u) / m_dst
                dst_node.v = (m_dst * dst_node.v + delta_v) / m_dst
                dst_node.applied_cum_u[pkt.src] = pkt.cum_flux_u
                dst_node.applied_cum_v[pkt.src] = pkt.cum_flux_v
                dst_node.applied_seq[pkt.src] = pkt.seq
                dst_node.peer_cache[pkt.src] = (pkt.u_src, pkt.v_src, pkt.g_src)
            elif kind == "ack":
                assert isinstance(pkt, PeerStateAck)
                rx = self.nodes[pkt.receiver]
                if pkt.seq > rx.ack_seq_in.get(pkt.sender, 0):
                    rx.ack_seq_in[pkt.sender] = pkt.seq
                    rx.peer_cache[pkt.sender] = (pkt.u, pkt.v, pkt.g)

    def extensive_vertex_mass_u(self) -> float:
        return sum(nd.m0 * nd.g * nd.u for nd in self.nodes)

    def inflight_edge_mass_u(self) -> float:
        """Exact sum_{e=(i<j)} (Phi^u_{i->j} - Phi^{u,applied}_{j<-i}) (Theorem 6)."""
        total = 0.0
        for nd in self.nodes:
            for nb, _, _ in nd.owned_edges:
                total += nd.sent_cum_u[nb] - self.nodes[nb].applied_cum_u[nd.node_idx]
        return total

    def total_conserved_mass_u(self) -> float:
        return self.extensive_vertex_mass_u() + self.inflight_edge_mass_u()

    def step_node_async(
        self,
        node_idx: int,
        g_new: float,
        s_ext: float = 0.0,
        pure_diffusion: bool = False,
        force_deliver: bool = False,
    ) -> None:
        """Execute one asynchronous local actor update for a single vertex node_idx."""
        nd = self.nodes[node_idx]
        m_old = nd.m0 * nd.g
        m_new = nd.m0 * g_new
        u_ext = m_old * nd.u
        v_ext = m_old * nd.v

        # 1. Pairwise conservative flux transfers on owned canonical edges (i < j)
        pending_ledgers: list[tuple[int, int, float, float]] = []
        for nb, c0_ij, _ in nd.owned_edges:
            u_nb, v_nb, g_nb = nd.peer_cache[nb]
            cij = c0_ij / math.sqrt(nd.g * g_nb)
            du_flux = self.dt * self.passband.du * cij * (nd.u - u_nb)
            dv_flux = self.dt * self.passband.dv * cij * (nd.v - v_nb)
            u_ext -= du_flux
            v_ext -= dv_flux
            nd.sent_cum_u[nb] += du_flux
            nd.sent_cum_v[nb] += dv_flux
            nd.sent_seq[nb] += 1
            pending_ledgers.append((nb, nd.sent_seq[nb], nd.sent_cum_u[nb], nd.sent_cum_v[nb]))

        # 2. Local reaction kinetics (zero-flux if pure_diffusion=True)
        if not pure_diffusion:
            kin = self.kinetics
            ru = kin.a * nd.u + kin.kappa * (nd.u**2) - kin.s * (nd.u**3) - kin.b * nd.v + s_ext
            rv = kin.c * (nd.u - nd.v)
            u_ext += self.dt * m_old * ru
            v_ext += self.dt * m_old * rv

        # 3. Exact extensive-mass metric dilution update
        nd.u = u_ext / m_new
        nd.v = v_ext / m_new
        nd.g = g_new

        # Emit state-consistent cumulative ledger packets carrying post-update (u, v, g)
        for nb, seq_nb, cum_u_nb, cum_v_nb in pending_ledgers:
            pkt = FluxLedgerPacket(
                src=node_idx,
                dst=nb,
                seq=seq_nb,
                cum_flux_u=cum_u_nb,
                cum_flux_v=cum_v_nb,
                u_src=nd.u,
                v_src=nd.v,
                g_src=nd.g,
            )
            self._enqueue("ledger", pkt, force_deliver=force_deliver)

        # 4. Send fresh peer state ack to upstream edge owners (nb < node_idx)
        nd.ack_seq_out += 1
        for nb, _, _ in nd.all_neighbors:
            if nb < node_idx:
                ack = PeerStateAck(
                    sender=node_idx,
                    receiver=nb,
                    seq=nd.ack_seq_out,
                    u=nd.u,
                    v=nd.v,
                    g=nd.g,
                )
                self._enqueue("ack", ack, force_deliver=force_deliver)

    def run_async_ticks(
        self,
        num_ticks: int,
        g_target: np.ndarray,
        pure_diffusion: bool = False,
        quiesce_flush: bool = True,
    ) -> dict[str, Any]:
        """Run asynchronous shuffled node activations over unreliable delayed channels."""
        n = self.graph.n
        g_start = np.array([nd.g for nd in self.nodes], dtype=np.float64)
        q0 = self.total_conserved_mass_u()
        max_cons_err = 0.0

        for k in range(1, num_ticks + 1):
            self.tick += 1
            self._deliver_due()
            frac = k / max(1, num_ticks)
            # Random asynchronous activation order each tick (no synchronous global stencil!)
            order = self.rng.permutation(n)
            for idx in order:
                i = int(idx)
                g_i_new = float(g_start[i] + frac * (g_target[i] - g_start[i]))
                self.step_node_async(i, g_new=g_i_new, pure_diffusion=pure_diffusion)
            if pure_diffusion:
                err = abs(self.total_conserved_mass_u() - q0) / max(1.0, abs(q0))
                if err > max_cons_err:
                    max_cons_err = err

        if quiesce_flush:
            # Final reliable synchronization pulse per edge (models eventual delivery on quiescence)
            self.tick += self.max_delay + 5
            self._deliver_due()
            for nd in self.nodes:
                for nb, _, _ in nd.owned_edges:
                    pkt = FluxLedgerPacket(
                        src=nd.node_idx,
                        dst=nb,
                        seq=nd.sent_seq[nb] + 1,
                        cum_flux_u=nd.sent_cum_u[nb],
                        cum_flux_v=nd.sent_cum_v[nb],
                        u_src=nd.u,
                        v_src=nd.v,
                        g_src=nd.g,
                    )
                    nd.sent_seq[nb] += 1
                    self._enqueue("ledger", pkt, force_deliver=True)
            self.tick += self.max_delay + 5
            self._deliver_due()

        q_final_vertex = self.extensive_vertex_mass_u()
        q_final_inflight = self.inflight_edge_mass_u()
        final_total_err = abs((q_final_vertex + q_final_inflight) - q0) / max(1.0, abs(q0))
        final_vertex_err = abs(q_final_vertex - q0) / max(1.0, abs(q0))
        return {
            "q0": q0,
            "q_final_vertex": q_final_vertex,
            "q_final_inflight": q_final_inflight,
            "max_instantaneous_rel_error": max_cons_err,
            "final_total_rel_error": final_total_err,
            "final_vertex_rel_error": final_vertex_err,
            "packets_sent": self.packets_sent,
            "packets_dropped": self.packets_dropped,
            "packets_duplicated": self.packets_duplicated,
            "packets_delivered": self.packets_delivered,
        }

    def get_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        u = np.array([nd.u for nd in self.nodes], dtype=np.float64)
        v = np.array([nd.v for nd in self.nodes], dtype=np.float64)
        g = np.array([nd.g for nd in self.nodes], dtype=np.float64)
        return u, v, g


class NaiveAsyncPDESwarm:
    """Baseline: Naive asynchronous PDE stencil without flux ledgers (leaks mass under jitter/drops)."""

    def __init__(
        self,
        graph: TaskGraph,
        passband: TuringPassband,
        dt: float,
        drop_prob: float = 0.0,
        max_delay: int = 5,
        seed: int = 42,
    ) -> None:
        self.graph = graph
        self.operator = RiemannianLaplaceBeltrami(graph)
        self.passband = passband
        self.dt = dt
        self.drop_prob = drop_prob
        self.max_delay = max(1, max_delay)
        self.rng = np.random.default_rng(seed)
        u0 = _deterministic_seed_field(graph.node_ids, seed=seed, scale=0.06)
        self.u = u0.copy()
        self.g = np.ones(graph.n, dtype=np.float64)
        self.m0 = graph.masses.copy()
        deg = self.operator.deg
        adj = graph.adjacency_list()
        self._c0_adj: list[list[tuple[int, float]]] = []
        self._cache: list[dict[int, tuple[float, float]]] = []
        for i in range(graph.n):
            row = []
            cdict = {}
            for nb, w in adj[i]:
                c0 = (w / max(float(deg[i]), float(deg[nb]), 1e-12)) * (
                    2.0 * self.m0[i] * self.m0[nb] / (self.m0[i] + self.m0[nb])
                )
                row.append((nb, c0))
                cdict[nb] = (float(u0[nb]), 1.0)
            self._c0_adj.append(row)
            self._cache.append(cdict)
        self._channel: list[tuple[int, int, int, int, float, float]] = []
        self._seq = 0
        self.tick = 0

    def run_reactive_morphogenesis(
        self,
        n_eq: int,
        n_grow: int,
        n_rel: int,
        g_target: np.ndarray,
        kinetics: FitzHughNagumoKinetics,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run full reactive FitzHugh-Nagumo morphogenesis on naive async stencil (no flux ledgers)."""
        n = self.graph.n
        v = np.zeros(n, dtype=np.float64)
        v_cache: list[dict[int, float]] = [{nb: 0.0 for nb in c} for c in self._cache]
        chan: list[tuple[int, int, int, int, float, float, float]] = []
        seq = 0
        tick = 0

        def run_phase(steps: int, g_end: np.ndarray) -> None:
            nonlocal tick, seq
            g_start = self.g.copy()
            for k in range(1, steps + 1):
                tick += 1
                while chan and chan[0][0] <= tick:
                    _, _, src, dst, u_s, v_s, g_s = heapq.heappop(chan)
                    self._cache[dst][src] = (u_s, g_s)
                    v_cache[dst][src] = v_s
                frac = k / max(1, steps)
                for idx in self.rng.permutation(n):
                    i = int(idx)
                    fu, fv = 0.0, 0.0
                    for nb, c0 in self._c0_adj[i]:
                        u_nb, g_nb = self._cache[i][nb]
                        v_nb = v_cache[i][nb]
                        cij = c0 / math.sqrt(self.g[i] * g_nb)
                        fu += cij * (self.u[i] - u_nb)
                        fv += cij * (v[i] - v_nb)
                    g_new = float(g_start[i] + frac * (g_end[i] - g_start[i]))
                    m_old = self.m0[i] * self.g[i]
                    m_new = self.m0[i] * g_new
                    ru = (
                        kinetics.a * self.u[i]
                        + kinetics.kappa * (self.u[i] ** 2)
                        - kinetics.s * (self.u[i] ** 3)
                        - kinetics.b * v[i]
                    )
                    rv = kinetics.c * (self.u[i] - v[i])
                    self.u[i] = (m_old * self.u[i] + self.dt * (-self.passband.du * fu + m_old * ru)) / m_new
                    v[i] = (m_old * v[i] + self.dt * (-self.passband.dv * fv + m_old * rv)) / m_new
                    self.g[i] = g_new
                    for nb, _ in self._c0_adj[i]:
                        if self.rng.random() >= self.drop_prob:
                            seq += 1
                            delay = int(self.rng.integers(1, self.max_delay + 1))
                            heapq.heappush(
                                chan, (tick + delay, seq, i, nb, float(self.u[i]), float(v[i]), g_new)
                            )

        run_phase(n_eq, np.ones(n, dtype=np.float64))
        run_phase(n_grow, g_target)
        run_phase(n_rel, g_target)
        return self.u.copy(), v, self.g.copy()

    def run_pure_diffusion_drift(self, num_ticks: int, g_target: np.ndarray) -> float:
        n = self.graph.n
        g_start = self.g.copy()
        q0 = float(np.sum(self.m0 * self.g * self.u))
        for k in range(1, num_ticks + 1):
            self.tick += 1
            while self._channel and self._channel[0][0] <= self.tick:
                _, _, src, dst, u_s, g_s = heapq.heappop(self._channel)
                self._cache[dst][src] = (u_s, g_s)
            frac = k / max(1, num_ticks)
            for idx in self.rng.permutation(n):
                i = int(idx)
                flux_u = 0.0
                for nb, c0 in self._c0_adj[i]:
                    u_nb, g_nb = self._cache[i][nb]
                    cij = c0 / math.sqrt(self.g[i] * g_nb)
                    flux_u += cij * (self.u[i] - u_nb)
                g_new = float(g_start[i] + frac * (g_target[i] - g_start[i]))
                self.u[i] = (self.m0[i] * self.g[i] * self.u[i] - self.dt * self.passband.du * flux_u) / (
                    self.m0[i] * g_new
                )
                self.g[i] = g_new
                for nb, _ in self._c0_adj[i]:
                    if self.rng.random() >= self.drop_prob:
                        self._seq += 1
                        delay = int(self.rng.integers(1, self.max_delay + 1))
                        heapq.heappush(self._channel, (self.tick + delay, self._seq, i, nb, float(self.u[i]), g_new))
        q1 = float(np.sum(self.m0 * self.g * self.u))
        return abs(q1 - q0) / max(1.0, abs(q0))


async def run_live_asyncio_actor_demo(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    drop_prob: float = 0.25,
    seed: int = 42,
) -> dict[str, Any]:
    """Execute genuine concurrent Python asyncio tasks per node with random network jitter."""
    swarm = AsyncFluxLedgerSwarm(
        graph,
        config=GDMOConfig(lambda0=lambda0, seed=seed),
        drop_prob=drop_prob,
        dup_prob=0.10,
        max_delay=4,
        seed=seed,
    )
    # Initialize positive extensive mass for clean pure-diffusion conservation check
    rng = np.random.default_rng(seed)
    init_u = rng.uniform(0.2, 1.5, size=graph.n)
    for i, nd in enumerate(swarm.nodes):
        nd.u = float(init_u[i])
        for nb in nd.peer_cache:
            nd.peer_cache[nb] = (float(init_u[nb]), 0.0, 1.0)
    q0 = swarm.total_conserved_mass_u()

    async def actor_coro(i: int) -> None:
        for step in range(1, 31):
            await asyncio.sleep(float(rng.uniform(0.0, 0.0008)))
            swarm.tick += 1
            swarm._deliver_due()
            g_new = 1.0 + (step / 30.0) * (float(g_target[i]) - 1.0)
            swarm.step_node_async(i, g_new=g_new, pure_diffusion=True)

    await asyncio.gather(*(actor_coro(i) for i in range(graph.n)))
    err_mid = abs(swarm.total_conserved_mass_u() - q0) / max(1.0, abs(q0))
    # Quiesce flush
    res = swarm.run_async_ticks(0, g_target, pure_diffusion=True, quiesce_flush=True)
    return {
        "n_concurrent_asyncio_actors": graph.n,
        "drop_prob": drop_prob,
        "mid_flight_conservation_rel_error": err_mid,
        "post_quiesce_vertex_rel_error": abs(swarm.extensive_vertex_mass_u() - q0) / max(1.0, abs(q0)),
        "packets_sent": res["packets_sent"],
        "packets_dropped": res["packets_dropped"],
        "packets_duplicated": res["packets_duplicated"],
    }


def evaluate_async_morphogenesis(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    hotspot: set[int],
    drop_prob: float = 0.25,
    max_delay: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Full reactive morphogenesis benchmark under asynchronous jitter + packet loss + duplicates."""
    cfg = GDMOConfig(lambda0=lambda0, seed=seed)
    swarm = AsyncFluxLedgerSwarm(
        graph, config=cfg, drop_prob=drop_prob, dup_prob=0.10, max_delay=max_delay, seed=seed
    )
    # Equilibrate asynchronously at g=1, then grow asynchronously to g_target (NO forced quiesce flush!)
    n_eq = max(60, int(round(55.0 / swarm.dt)))
    n_grow = max(80, int(round(75.0 / swarm.dt)))
    n_rel = max(40, int(round(45.0 / swarm.dt)))
    swarm.run_async_ticks(n_eq, np.ones(graph.n), pure_diffusion=False, quiesce_flush=False)
    swarm.run_async_ticks(n_grow, g_target, pure_diffusion=False, quiesce_flush=False)
    net_stats = swarm.run_async_ticks(n_rel, g_target, pure_diffusion=False, quiesce_flush=False)

    u_async, v_async, g_async = swarm.get_arrays()
    # Evaluate territory allocation on live non-flushed async fields via decentralized 1-hop actors
    from pomacanthus.engine import DecentralizedActorSwarm

    dec = DecentralizedActorSwarm(
        graph, passband=swarm.passband, kinetics=swarm.kinetics, dt=swarm.dt, config=cfg
    )
    for i, act in enumerate(dec.actors):
        act.u = float(u_async[i])
        act.v = float(v_async[i])
        act.g = float(g_async[i])
    dec.recruit_territories_1hop()
    _, _, _, owner = dec.get_arrays()
    peaks = sorted(a.node_idx for a in dec.actors if a.is_peak)
    territories: dict[int, list[int]] = {p: [] for p in peaks}
    for i, o in enumerate(owner):
        if int(o) in territories:
            territories[int(o)].append(i)

    gm = graph.masses * g_target
    loads = [float(np.sum(gm[mems])) for mems in territories.values() if mems]
    ov = max(loads) / max(lambda0, 1.0) if loads else 0.0
    cut = compute_edge_cut_ratio(graph, owner)
    conn = compute_connected_territory_pct(graph, owner)
    hot_ag = len(set(int(owner[i]) for i in hotspot if owner[i] >= 0))

    # Full reactive baseline on NaiveAsyncPDESwarm under identical drop_prob/delay
    naive_rx = NaiveAsyncPDESwarm(
        graph, passband=swarm.passband, dt=swarm.dt, drop_prob=drop_prob, max_delay=max_delay, seed=seed
    )
    u_nv, v_nv, g_nv = naive_rx.run_reactive_morphogenesis(n_eq, n_grow, n_rel, g_target, swarm.kinetics)
    eng_nv = PomacanthusGDMO(graph, config=cfg, kinetics=swarm.kinetics, passband=swarm.passband)
    eng_nv.u, eng_nv.v, eng_nv.g = u_nv, v_nv, g_nv
    peaks_nv = eng_nv.extract_peaks()
    owner_nv, terr_nv = eng_nv.partition_territories(peaks_nv)
    loads_nv = [float(np.sum(gm[mems])) for mems in terr_nv.values() if mems]
    ov_nv = max(loads_nv) / max(lambda0, 1.0) if loads_nv else 0.0
    cut_nv = compute_edge_cut_ratio(graph, owner_nv)
    conn_nv = compute_connected_territory_pct(graph, owner_nv)

    # Pure-diffusion conservation test (FluxLedger vs NaiveAsync) under identical drop/delay regime
    swarm_cons = AsyncFluxLedgerSwarm(
        graph, config=cfg, drop_prob=drop_prob, dup_prob=0.10, max_delay=max_delay, seed=seed + 100
    )
    rng = np.random.default_rng(seed + 100)
    u_init_pos = rng.uniform(0.3, 1.8, size=graph.n)
    for i, nd in enumerate(swarm_cons.nodes):
        nd.u = float(u_init_pos[i])
        for nb in nd.peer_cache:
            nd.peer_cache[nb] = (float(u_init_pos[nb]), 0.0, 1.0)
    cons_res = swarm_cons.run_async_ticks(60, g_target, pure_diffusion=True, quiesce_flush=True)

    naive = NaiveAsyncPDESwarm(
        graph, passband=swarm_cons.passband, dt=swarm_cons.dt, drop_prob=drop_prob, max_delay=max_delay, seed=seed + 100
    )
    naive.u = u_init_pos.copy()
    for i in range(graph.n):
        for nb in naive._cache[i]:
            naive._cache[i][nb] = (float(u_init_pos[nb]), 1.0)
    naive_drift = naive.run_pure_diffusion_drift(60, g_target)

    return {
        "drop_prob": drop_prob,
        "max_delay": max_delay,
        "async_agents": len(peaks),
        "async_peak_overload": round(ov, 4),
        "async_edge_cut_ratio": round(cut, 4),
        "async_connected_pct": round(conn, 2),
        "async_hotspot_agents": hot_ag,
        "naive_reactive_agents": len(peaks_nv),
        "naive_reactive_peak_overload": round(ov_nv, 4),
        "naive_reactive_edge_cut_ratio": round(cut_nv, 4),
        "naive_reactive_connected_pct": round(conn_nv, 2),
        "flux_ledger_max_inflight_rel_err": cons_res["max_instantaneous_rel_error"],
        "flux_ledger_post_quiesce_rel_err": cons_res["final_vertex_rel_error"],
        "naive_async_mass_drift": round(naive_drift, 6),
        "packets_sent": net_stats["packets_sent"],
        "packets_dropped": net_stats["packets_dropped"],
        "packets_duplicated": net_stats["packets_duplicated"],
    }
