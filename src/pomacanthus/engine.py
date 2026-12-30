"""POMACANTHUS GDMO Engine: Conservative Growing-Domain PDE, Emergent Territories & 1-Hop Actor Swarm."""

from __future__ import annotations

import hashlib
import heapq
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from pomacanthus.graph import TaskGraph
from pomacanthus.operators import (
    FitzHughNagumoKinetics,
    RiemannianLaplaceBeltrami,
    TuringPassband,
    calibrate_diffusion,
)


@dataclass(frozen=True)
class GDMOConfig:
    """Configuration for Growing-Domain Morphogenetic Orchestration."""

    lambda0: float = 1200.0  # Target cognitive mass budget per agent
    rho_margin: float = 1.60  # Margin above rho_crit
    t_init: float = 85.0  # Dimensionless equilibrium time at g=1
    t_grow: float = 100.0  # Dimensionless metric-growth ramp time
    t_relax: float = 70.0  # Post-growth relaxation time
    max_dt: float = 0.05
    peak_threshold: float = 0.05  # Super-threshold activator u_i > theta_nuc
    retire_threshold: float = -0.08  # Mean u below this under negative forcing retires component
    gamma_phi: float = 0.45  # Composite potential phi = u - gamma * v
    beta_action: float = 1.25  # Exponential PDE modulation in Riemannian action distance
    s_ext_clean: float = -0.02  # Mild decay on clean regions when allow_retirement=True
    s_ext_heal: float = 0.09  # Unserved-demand source on orphaned nodes after crash
    use_metric_inhibition: bool = True  # Bounded-radius Riemannian lateral inhibition (prevents leaf noise)
    seed: int = 42


@dataclass
class MorphogenesisEventLog:
    """Recorded topological transitions during domain growth."""

    initial_peaks: list[int] = field(default_factory=list)
    grown_peaks: list[int] = field(default_factory=list)
    glides: list[tuple[int, int, int]] = field(default_factory=list)  # (node, old_peak, new_peak)
    splits: list[tuple[int, list[int]]] = field(default_factory=list)  # (parent_peak, child_peaks)
    retired_peaks: list[int] = field(default_factory=list)
    new_nucleations: list[int] = field(default_factory=list)


@dataclass
class GDMOState:
    """Snapshot of the morphogenetic fields and emergent agent territory ownership."""

    u: np.ndarray
    v: np.ndarray
    g: np.ndarray
    peaks: list[int]
    owner: np.ndarray  # shape (n,), owning peak index (-1 if retired/unassigned)
    territories: dict[int, list[int]]  # peak_idx -> sorted list of member node indices
    steps_taken: int
    passband: TuringPassband
    kinetics: FitzHughNagumoKinetics
    events: MorphogenesisEventLog = field(default_factory=MorphogenesisEventLog)

    @property
    def num_agents(self) -> int:
        return len(self.peaks)


def _deterministic_seed_field(node_ids: list[str], seed: int = 42, scale: float = 0.06) -> np.ndarray:
    """Deterministic zero-mean small perturbation independent of execution order."""
    vals = np.empty(len(node_ids), dtype=np.float64)
    for i, nid in enumerate(node_ids):
        h = hashlib.sha256(f"{seed}:{nid}".encode("utf-8")).digest()
        r = int.from_bytes(h[:8], "big") / float(0xFFFFFFFFFFFFFFFF)
        vals[i] = (r - 0.5) * 2.0 * scale
    vals -= np.mean(vals)
    return vals


class PomacanthusGDMO:
    """Vectorized conservative Growing-Domain Morphogenetic Orchestration engine."""

    def __init__(
        self,
        graph: TaskGraph,
        config: GDMOConfig | None = None,
        kinetics: FitzHughNagumoKinetics | None = None,
        passband: TuringPassband | None = None,
    ) -> None:
        self.graph = graph
        self.config = config or GDMOConfig()
        self.kinetics = kinetics or FitzHughNagumoKinetics()
        self.operator = RiemannianLaplaceBeltrami(graph)
        self.passband = passband or calibrate_diffusion(
            self.operator,
            self.kinetics,
            lambda0=self.config.lambda0,
            rho_margin=self.config.rho_margin,
            seed=self.config.seed,
        )
        self._adj = graph.adjacency_list()
        deg = self.operator.deg
        # Unified hub-debiased dimensionless affinity a_tilde_ij = w_ij / max(d_i, d_j)
        self._adj_aff: list[list[tuple[int, float]]] = [
            [(nb, w / max(float(deg[i]), float(deg[nb]), 1e-12)) for nb, w in self._adj[i]]
            for i in range(graph.n)
        ]
        self._components = graph.connected_components()

        # Exact graph-independent discrete positive-invariance & linear-stability step bound
        # guaranteed by Theorem 1.2 (mu_max <= 2) & Theorem 4
        dt_inv = self.kinetics.discrete_invariance_dt(
            du=self.passband.du, dv=self.passband.dv, s_max=0.35, g_min=1.0
        )
        dt_zero = self.kinetics.linear_zero_mode_dt()
        self.dt = min(self.config.max_dt, 0.50 * dt_inv, 0.50 * dt_zero)

        self.u = _deterministic_seed_field(graph.node_ids, seed=self.config.seed, scale=0.06)
        self.v = np.zeros(graph.n, dtype=np.float64)
        self.g = np.ones(graph.n, dtype=np.float64)
        self.steps_taken = 0

    def step_conservative(
        self,
        g_new: np.ndarray,
        s_ext: np.ndarray | None = None,
        alive_mask: np.ndarray | None = None,
    ) -> None:
        """One exact Reynolds-transport conservative extensive-mass PDE step.

        Updates U_i = M_i u_i and V_i = M_i v_i so that when f=h=s_ext=0,
        sum_i M_i(t) u_i(t) is conserved to IEEE-754 machine precision under
        arbitrary heterogeneous domain growth g_i(t).
        """
        m0 = self.operator.m0
        m_old = m0 * self.g
        m_new = m0 * g_new
        flux_u = self.operator.apply_flux(self.u, self.g, alive_mask=alive_mask)
        flux_v = self.operator.apply_flux(self.v, self.g, alive_mask=alive_mask)

        kin = self.kinetics
        src = np.zeros(self.graph.n, dtype=np.float64) if s_ext is None else s_ext
        ru = kin.a * self.u + kin.kappa * (self.u**2) - kin.s * (self.u**3) - kin.b * self.v + src
        rv = kin.c * (self.u - self.v)

        u_ext = m_old * self.u + self.dt * (-self.passband.du * flux_u + m_old * ru)
        v_ext = m_old * self.v + self.dt * (-self.passband.dv * flux_v + m_old * rv)

        self.u = u_ext / m_new
        self.v = v_ext / m_new
        if alive_mask is not None:
            dead = ~alive_mask
            self.u[dead] = 0.0
            self.v[dead] = 0.0
        self.g = g_new.copy()
        self.steps_taken += 1

    def extract_peaks(
        self,
        alive_mask: np.ndarray | None = None,
        s_ext: np.ndarray | None = None,
        allow_retirement: bool = False,
    ) -> list[int]:
        """Identify emergent active Turing peaks via local Riemannian lateral inhibition.

        A node i is an active agent nucleus iff u_i > theta_nuc and u_i is maximal among all
        alive nodes within Riemannian metric radius r_ref (where edge arc length = sqrt(g_i g_j)/a_tilde_ij,
        with hub-debiased affinity a_tilde_ij = w_ij / max(d_i, d_j)).
        As local metric g_i stretches inside a hotspot, Riemannian distances expand, allowing
        newly bifurcated daughter peaks to nucleate right inside the hotspot while suppressing
        spurious degree-1 leaf spikes in calm regions.
        """
        n = self.graph.n
        if n == 0:
            return []
        alive = np.ones(n, dtype=bool) if alive_mask is None else alive_mask
        phi = self.u - self.config.gamma_phi * self.v
        r_ref = self.passband.refractory_radius if self.config.use_metric_inhibition else 0.0
        peaks_set: set[int] = set()

        for i in range(n):
            if not alive[i] or self.u[i] <= self.config.peak_threshold:
                continue
            is_max = True
            # Always check 1-hop neighbors first
            for nb, _ in self._adj[i]:
                if not alive[nb]:
                    continue
                if self.u[nb] > self.u[i] or (self.u[nb] == self.u[i] and nb < i):
                    is_max = False
                    break
            if not is_max:
                continue

            # Bounded local Riemannian ball check out to r_ref (strictly O(1)-local)
            if r_ref > 0.0:
                dist: dict[int, float] = {i: 0.0}
                heap: list[tuple[float, int]] = [(0.0, i)]
                while heap:
                    d, cur = heapq.heappop(heap)
                    if d > dist.get(cur, math.inf):
                        continue
                    if cur != i and (self.u[cur] > self.u[i] or (self.u[cur] == self.u[i] and cur < i)):
                        is_max = False
                        break
                    for nb, aff in self._adj_aff[cur]:
                        if not alive[nb]:
                            continue
                        nd = d + math.sqrt(float(self.g[cur] * self.g[nb])) / max(aff, 1e-6)
                        if nd <= r_ref and nd < dist.get(nb, math.inf):
                            dist[nb] = nd
                            heapq.heappush(heap, (nd, nb))
            if is_max:
                peaks_set.add(i)

        # Sub-wavelength connected components host a single nucleus at max(phi) unless retired
        for comp in self._components:
            alive_comp = [i for i in comp if alive[i]]
            if not alive_comp:
                continue
            if any(i in peaks_set for i in alive_comp):
                continue
            if allow_retirement and s_ext is not None:
                if all(s_ext[i] < 0.0 for i in alive_comp) and float(
                    np.mean(self.u[alive_comp])
                ) < self.config.retire_threshold:
                    continue
            best = max(alive_comp, key=lambda i: (float(phi[i]), -i))
            peaks_set.add(best)

        return sorted(peaks_set)

    def partition_territories(
        self,
        peaks: list[int],
        alive_mask: np.ndarray | None = None,
    ) -> tuple[np.ndarray, dict[int, list[int]]]:
        """1-hop Riemannian action-distance territory recruitment from active Turing peaks.

        Edge action cost: l_ij = sqrt(g_i g_j) / max(a_tilde_ij, 1e-6) * exp(-beta * clip(mean(phi_i, phi_j)))
        with strict lexicographic (dist, owner) ordering, guaranteeing 100% connected subgraphs.
        """
        n = self.graph.n
        alive = np.ones(n, dtype=bool) if alive_mask is None else alive_mask
        owner = np.full(n, -1, dtype=np.int32)
        if not peaks:
            return owner, {}

        phi = self.u - self.config.gamma_phi * self.v
        beta = self.config.beta_action
        dist = np.full(n, math.inf, dtype=np.float64)
        heap: list[tuple[float, int, int]] = []

        for p in peaks:
            if alive[p]:
                dist[p] = 0.0
                owner[p] = p
                heapq.heappush(heap, (0.0, p, p))

        while heap:
            d, src_peak, cur = heapq.heappop(heap)
            if d > dist[cur]:
                continue
            for nb, aff in self._adj_aff[cur]:
                if not alive[nb]:
                    continue
                g_edge = math.sqrt(float(self.g[cur] * self.g[nb]))
                phi_bar = 0.5 * float(phi[cur] + phi[nb])
                cost = (g_edge / max(aff, 1e-6)) * math.exp(max(-4.0, min(4.0, -beta * phi_bar)))
                nd = d + cost
                if (nd < dist[nb]) or (nd == dist[nb] and src_peak < owner[nb]):
                    dist[nb] = nd
                    owner[nb] = src_peak
                    heapq.heappush(heap, (nd, src_peak, nb))

        territories: dict[int, list[int]] = {p: [] for p in peaks if alive[p]}
        for i in range(n):
            o = int(owner[i])
            if o >= 0 and o in territories:
                territories[o].append(i)
        return owner, territories

    def equilibrate(self) -> GDMOState:
        """Phase 1: Equilibrate Turing field at uniform metric g=1."""
        n_steps = max(1, int(round(self.config.t_init / self.dt)))
        ones = np.ones(self.graph.n, dtype=np.float64)
        for _ in range(n_steps):
            self.step_conservative(ones, s_ext=None)
        peaks = self.extract_peaks()
        owner, territories = self.partition_territories(peaks)
        return GDMOState(
            u=self.u.copy(),
            v=self.v.copy(),
            g=self.g.copy(),
            peaks=peaks,
            owner=owner,
            territories=territories,
            steps_taken=self.steps_taken,
            passband=self.passband,
            kinetics=self.kinetics,
            events=MorphogenesisEventLog(initial_peaks=list(peaks)),
        )

    def grow_and_adapt(
        self,
        g_target: np.ndarray,
        prior_state: GDMOState | None = None,
        s_ext: np.ndarray | None = None,
        allow_retirement: bool = False,
    ) -> GDMOState:
        """Phase 2: Pure Riemannian domain growth g_i(t) (zero positive pinning bias!)."""
        g_start = self.g.copy()
        g_end = np.maximum(np.asarray(g_target, dtype=np.float64), 1.0)
        if s_ext is None:
            if allow_retirement:
                s_arr = np.where(g_end > 1.05, 0.0, self.config.s_ext_clean)
            else:
                # Pure metric growth (zero constant source so trapped inhibitor splits wide peaks!)
                s_arr = np.zeros(self.graph.n, dtype=np.float64)
        else:
            s_arr = np.asarray(s_ext, dtype=np.float64)

        n_grow = max(1, int(round(self.config.t_grow / self.dt)))
        for k in range(1, n_grow + 1):
            frac = k / n_grow
            g_curr = g_start + frac * (g_end - g_start)
            self.step_conservative(g_curr, s_ext=s_arr)

        n_relax = max(1, int(round(self.config.t_relax / self.dt)))
        for _ in range(n_relax):
            self.step_conservative(g_end, s_ext=s_arr)

        peaks = self.extract_peaks(s_ext=s_arr, allow_retirement=allow_retirement)
        owner, territories = self.partition_territories(peaks)

        events = MorphogenesisEventLog(
            initial_peaks=list(prior_state.peaks) if prior_state else [],
            grown_peaks=list(peaks),
        )
        if prior_state is not None:
            new_peak_set = set(peaks)
            for old_p, old_members in prior_state.territories.items():
                member_set = set(old_members)
                child_peaks = sorted(p for p in peaks if p in member_set)
                if len(child_peaks) >= 2:
                    events.splits.append((old_p, child_peaks))
                elif len(child_peaks) == 0:
                    events.retired_peaks.append(old_p)
            for p in peaks:
                if p not in set(prior_state.peaks):
                    events.new_nucleations.append(p)
            surviving = set(prior_state.peaks) & new_peak_set
            for i in range(self.graph.n):
                o_old = int(prior_state.owner[i])
                o_new = int(owner[i])
                if o_old != o_new and o_old in surviving and o_new in surviving:
                    events.glides.append((i, o_old, o_new))

        return GDMOState(
            u=self.u.copy(),
            v=self.v.copy(),
            g=self.g.copy(),
            peaks=peaks,
            owner=owner,
            territories=territories,
            steps_taken=self.steps_taken,
            passband=self.passband,
            kinetics=self.kinetics,
            events=events,
        )

    def simulate_crash_and_heal(
        self,
        state: GDMOState,
        crashed_peaks: list[int],
        max_rounds: int = 80,
    ) -> dict[str, Any]:
        """Kill active agent peaks mid-flight and measure decentralized self-healing recovery."""
        n = self.graph.n
        alive = np.ones(n, dtype=bool)
        for cp in crashed_peaks:
            alive[cp] = False

        crashed_set = set(crashed_peaks)
        orphaned = np.array(
            [alive[i] and int(state.owner[i]) in crashed_set for i in range(n)],
            dtype=bool,
        )
        initial_coverage = float(np.sum(alive & (~orphaned))) / max(1, int(np.sum(alive)))

        s_heal = np.where(orphaned, self.config.s_ext_heal, 0.0)
        self.u[~alive] = 0.0
        self.v[~alive] = 0.0

        coverage_curve: list[float] = [initial_coverage]
        agent_count_curve: list[int] = [len([p for p in state.peaks if alive[p]])]
        overload_curve: list[float] = []
        healed_round = -1
        all_new_peaks: set[int] = set()

        for r in range(1, max_rounds + 1):
            for _ in range(5):
                self.step_conservative(self.g, s_ext=s_heal, alive_mask=alive)
            peaks = self.extract_peaks(alive_mask=alive)
            owner, territories = self.partition_territories(peaks, alive_mask=alive)
            covered = int(np.sum((owner >= 0) & alive))
            cov_frac = covered / max(1, int(np.sum(alive)))
            terr_loads = {
                p: float(np.sum(self.graph.masses[mems] * self.g[mems]))
                for p, mems in territories.items()
                if mems
            }
            max_ov = (max(terr_loads.values()) / self.config.lambda0) if terr_loads else 0.0
            coverage_curve.append(cov_frac)
            agent_count_curve.append(len(peaks))
            overload_curve.append(max_ov)
            # Clear healing source on any orphan node that now belongs to a newly nucleated
            # peak OR a non-overloaded territory (prevents runaway over-nucleation!)
            for p in peaks:
                if p not in set(state.peaks):
                    all_new_peaks.add(p)
            for i in range(n):
                if not orphaned[i]:
                    continue
                oi = int(owner[i])
                if oi >= 0 and (oi in all_new_peaks or terr_loads.get(oi, math.inf) <= 1.25 * self.config.lambda0):
                    orphaned[i] = False
                    s_heal[i] = 0.0
            if healed_round < 0 and cov_frac >= 0.999:
                healed_round = r

        final_peaks = self.extract_peaks(alive_mask=alive)
        final_owner, final_territories = self.partition_territories(final_peaks, alive_mask=alive)
        final_state = GDMOState(
            u=self.u.copy(),
            v=self.v.copy(),
            g=self.g.copy(),
            peaks=final_peaks,
            owner=final_owner,
            territories=final_territories,
            steps_taken=self.steps_taken,
            passband=self.passband,
            kinetics=self.kinetics,
        )
        return {
            "crashed_peaks": list(crashed_peaks),
            "initial_coverage_after_crash": initial_coverage,
            "final_coverage": coverage_curve[-1],
            "healed_round": healed_round,
            "coverage_curve": coverage_curve,
            "agent_count_curve": agent_count_curve,
            "overload_curve": overload_curve,
            "final_state": final_state,
            "newly_nucleated_peaks": [p for p in final_peaks if p not in set(state.peaks)],
        }


# ---------------------------------------------------------------------------
# Strictly Decentralized 1-Hop Message-Passing Actor Simulator (Theorem 5)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NeighborMessage:
    """Constant-size O(1) payload sent strictly along a single graph edge."""

    sender: int
    u: float
    v: float
    g: float
    owner: int
    dist: float


@dataclass
class NodeActor:
    """Autonomous node actor storing ONLY local state and 1-hop neighbor links."""

    node_idx: int
    m0: float
    deg: float
    u: float
    v: float
    g: float
    neighbors: list[tuple[int, float, float, float]]  # (nb_idx, w_ij, nb_m0, nb_deg)
    owner: int = -1
    dist: float = math.inf
    is_peak: bool = False
    messages_sent: int = 0

    def emit_messages(self) -> list[tuple[int, NeighborMessage]]:
        msg = NeighborMessage(
            sender=self.node_idx,
            u=self.u,
            v=self.v,
            g=self.g,
            owner=self.owner,
            dist=self.dist,
        )
        self.messages_sent += len(self.neighbors)
        return [(nb_idx, msg) for nb_idx, _, _, _ in self.neighbors]

    def step_pde_from_inbox(
        self,
        inbox: dict[int, NeighborMessage],
        g_new: float,
        s_ext: float,
        dt: float,
        du: float,
        dv: float,
        kin: FitzHughNagumoKinetics,
    ) -> None:
        """Compute exact conservative PDE update using ONLY 1-hop NeighborMessages."""
        flux_u = 0.0
        flux_v = 0.0
        for nb_idx, w_ij, nb_m0, nb_deg in self.neighbors:
            msg = inbox[nb_idx]
            d_max = max(self.deg, nb_deg)
            m_harm = (2.0 * self.m0 * nb_m0) / max(self.m0 + nb_m0, 1e-12)
            c_ij = (w_ij / max(d_max, 1e-12)) * m_harm / math.sqrt(self.g * msg.g)
            flux_u += c_ij * (self.u - msg.u)
            flux_v += c_ij * (self.v - msg.v)

        m_old = self.m0 * self.g
        m_new = self.m0 * g_new
        ru = kin.a * self.u + kin.kappa * (self.u**2) - kin.s * (self.u**3) - kin.b * self.v + s_ext
        rv = kin.c * (self.u - self.v)
        self.u = (m_old * self.u + dt * (-du * flux_u + m_old * ru)) / m_new
        self.v = (m_old * self.v + dt * (-dv * flux_v + m_old * rv)) / m_new
        self.g = g_new

    def step_bellman_ford_from_inbox(
        self,
        inbox: dict[int, NeighborMessage],
        gamma_phi: float,
        beta_action: float,
    ) -> bool:
        """One 1-hop synchronous Bellman-Ford relaxation step for territory ownership."""
        changed = False
        if self.is_peak:
            if self.owner != self.node_idx or self.dist != 0.0:
                self.owner = self.node_idx
                self.dist = 0.0
                changed = True
            return changed

        phi_i = self.u - gamma_phi * self.v
        best_d = self.dist
        best_owner = self.owner

        for nb_idx, w_ij, _, nb_deg in self.neighbors:
            msg = inbox[nb_idx]
            if msg.owner < 0 or not math.isfinite(msg.dist):
                continue
            phi_j = msg.u - gamma_phi * msg.v
            phi_bar = 0.5 * (phi_i + phi_j)
            aff_ij = w_ij / max(self.deg, nb_deg, 1e-12)
            cost = (math.sqrt(self.g * msg.g) / max(aff_ij, 1e-6)) * math.exp(
                max(-4.0, min(4.0, -beta_action * phi_bar))
            )
            cand_d = msg.dist + cost
            if (cand_d < best_d) or (cand_d == best_d and msg.owner < best_owner):
                best_d = cand_d
                best_owner = msg.owner

        if best_owner != self.owner or best_d != self.dist:
            self.owner = best_owner
            self.dist = best_d
            changed = True
        return changed


class DecentralizedActorSwarm:
    """Strictly decentralized 1-hop message-passing realization of POMACANTHUS GDMO.

    Zero central coordinator, zero global matrices: every round consists exclusively
    of 1-hop NeighborMessage exchanges across edges of G.
    """

    def __init__(
        self,
        graph: TaskGraph,
        passband: TuringPassband,
        kinetics: FitzHughNagumoKinetics,
        dt: float,
        config: GDMOConfig | None = None,
    ) -> None:
        self.graph = graph
        self.passband = passband
        self.kinetics = kinetics
        self.dt = dt
        self.config = config or GDMOConfig()

        u0 = _deterministic_seed_field(graph.node_ids, seed=self.config.seed, scale=0.06)
        deg = graph.degrees()
        adj = graph.adjacency_list()

        self.actors: list[NodeActor] = []
        for i in range(graph.n):
            nb_info = [
                (j, w, float(graph.masses[j]), float(deg[j]))
                for j, w in adj[i]
            ]
            self.actors.append(
                NodeActor(
                    node_idx=i,
                    m0=float(graph.masses[i]),
                    deg=float(deg[i]),
                    u=float(u0[i]),
                    v=0.0,
                    g=1.0,
                    neighbors=nb_info,
                )
            )
        self.pde_rounds = 0
        self.recruitment_rounds = 0

    def _exchange_1hop(self) -> list[dict[int, NeighborMessage]]:
        inboxes: list[dict[int, NeighborMessage]] = [{} for _ in range(self.graph.n)]
        for actor in self.actors:
            for dst, msg in actor.emit_messages():
                inboxes[dst][msg.sender] = msg
        return inboxes

    def step_pde_round(
        self, g_new: np.ndarray, s_ext: np.ndarray | None = None
    ) -> None:
        inboxes = self._exchange_1hop()
        for i, actor in enumerate(self.actors):
            src = 0.0 if s_ext is None else float(s_ext[i])
            actor.step_pde_from_inbox(
                inbox=inboxes[i],
                g_new=float(g_new[i]),
                s_ext=src,
                dt=self.dt,
                du=self.passband.du,
                dv=self.passband.dv,
                kin=self.kinetics,
            )
        self.pde_rounds += 1

    def _detect_peaks_1hop_bounded(self) -> None:
        """Pure message-passing bounded-radius lateral inhibition (matches metric r_ref check).

        First performs a 1-hop NeighborMessage exchange so every actor computes incident
        edge lengths and 1-hop maxima strictly from its own inbox (no cross-actor memory reads),
        then propagates bounded-radius (dist <= r_ref) candidate maps strictly via 1-hop edges.
        """
        r_ref = self.passband.refractory_radius if self.config.use_metric_inhibition else 0.0
        n = self.graph.n
        # Step 1: 1-hop exchange of (u, v, g) so every actor knows neighbor (u, g) purely via messages
        inboxes = self._exchange_1hop()
        self.recruitment_rounds += 1

        seen: list[dict[int, tuple[float, float]]] = [
            {a.node_idx: (0.0, a.u)} for a in self.actors
        ]

        if r_ref > 0.0:
            for _ in range(n):
                changed = False
                # Message-passing buffers: each actor prepares outbound payloads for its 1-hop neighbors
                ball_inboxes: list[list[tuple[int, float, float]]] = [[] for _ in range(n)]
                self.recruitment_rounds += 1
                for actor in self.actors:
                    i = actor.node_idx
                    actor.messages_sent += len(actor.neighbors)
                    for nb_idx, w_ij, _, nb_deg in actor.neighbors:
                        nb_msg = inboxes[i][nb_idx]
                        aff_ij = w_ij / max(actor.deg, nb_deg, 1e-12)
                        edge_len = math.sqrt(actor.g * nb_msg.g) / max(aff_ij, 1e-6)
                        for orig, (d_orig, u_orig) in seen[i].items():
                            nd = d_orig + edge_len
                            if nd <= r_ref + 1e-12:
                                ball_inboxes[nb_idx].append((orig, nd, u_orig))
                for i in range(n):
                    for orig, nd, u_orig in ball_inboxes[i]:
                        prev = seen[i].get(orig)
                        if prev is None or nd < prev[0] - 1e-12:
                            seen[i][orig] = (nd, u_orig)
                            changed = True
                if not changed:
                    break

        for actor in self.actors:
            i = actor.node_idx
            if actor.u <= self.config.peak_threshold:
                actor.is_peak = False
                continue
            is_max = True
            for nb_idx, _, _, _ in actor.neighbors:
                nb_u = inboxes[i][nb_idx].u
                if nb_u > actor.u or (nb_u == actor.u and nb_idx < i):
                    is_max = False
                    break
            if is_max and r_ref > 0.0:
                for orig, (d_orig, u_orig) in seen[i].items():
                    if orig != i and d_orig <= r_ref and (
                        u_orig > actor.u or (u_orig == actor.u and orig < i)
                    ):
                        is_max = False
                        break
            actor.is_peak = is_max

    def recruit_territories_1hop(self, max_rounds: int | None = None) -> int:
        """Purely 1-hop synchronous peak detection + Bellman-Ford recruitment."""
        for actor in self.actors:
            actor.owner = -1
            actor.dist = math.inf
        self._detect_peaks_1hop_bounded()
        for actor in self.actors:
            if actor.is_peak:
                actor.owner = actor.node_idx
                actor.dist = 0.0

        cap = max_rounds or (self.graph.n + 2)
        rounds = 0
        for _ in range(cap):
            rounds += 1
            inboxes = self._exchange_1hop()
            any_changed = False
            for i, actor in enumerate(self.actors):
                if actor.step_bellman_ford_from_inbox(
                    inboxes[i], self.config.gamma_phi, self.config.beta_action
                ):
                    any_changed = True
            self.recruitment_rounds += 1
            if not any_changed:
                break
        return rounds

    def total_messages_sent(self) -> int:
        return sum(a.messages_sent for a in self.actors)

    def max_messages_per_node_per_round(self) -> float:
        total_rounds = max(1, self.pde_rounds + self.recruitment_rounds)
        return max((a.messages_sent / total_rounds for a in self.actors), default=0.0)

    def get_arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        u = np.array([a.u for a in self.actors], dtype=np.float64)
        v = np.array([a.v for a in self.actors], dtype=np.float64)
        g = np.array([a.g for a in self.actors], dtype=np.float64)
        owner = np.array([a.owner for a in self.actors], dtype=np.int32)
        return u, v, g, owner
