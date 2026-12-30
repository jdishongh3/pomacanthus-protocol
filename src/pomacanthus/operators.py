"""Metric-aware Riemannian Graph Laplace-Beltrami operator and exact Turing passband theory."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy.linalg import eigh

from pomacanthus.graph import TaskGraph


@dataclass(frozen=True)
class FitzHughNagumoKinetics:
    """Asymmetric cubic activator-inhibitor reaction kinetics (Turing spot/stripe selection):
        f(u, v) = a*u + kappa*u^2 - s*u^3 - b*v
        h(u, v) = c*(u - v)

    Requires 0 < a < c < b, s > 0, and kappa >= 0.
    The quadratic term kappa*u^2 vanishes to first order at (0,0) (preserving the exact
    linear dispersion relation in Theorem 2) while breaking +/-u degeneracy so positive
    activator peaks are energetically favored as localized agent nuclei.
    """

    a: float = 0.28
    b: float = 0.45
    c: float = 0.32
    s: float = 0.35
    kappa: float = 0.18

    def __post_init__(self) -> None:
        if not (0.0 < self.a < self.c < self.b):
            raise ValueError(
                f"Kinetics require 0 < a < c < b for homogeneous stability, "
                f"got a={self.a}, c={self.c}, b={self.b}."
            )
        if self.s <= 0.0:
            raise ValueError("Cubic saturation parameter s must be strictly positive.")
        if self.kappa < 0.0:
            raise ValueError("Quadratic symmetry-breaking parameter kappa must be >= 0.")

    @property
    def trace_j(self) -> float:
        return self.a - self.c

    @property
    def det_j(self) -> float:
        return self.c * (self.b - self.a)

    @property
    def rho_crit(self) -> float:
        """Exact critical diffusion ratio Dv/Du required for Turing instability (Theorem 2)."""
        return (self.c / (self.a * self.a)) * ((math.sqrt(self.b) + math.sqrt(self.b - self.a)) ** 2)

    def mu_hat_star(self, rho: float) -> float:
        """Dimensionless peak-growth eigenvalue mu* when Du=1, Dv=rho (Theorem 2)."""
        if rho <= self.rho_crit:
            raise ValueError(f"Diffusion ratio rho={rho:.4f} <= rho_crit={self.rho_crit:.4f}")
        x_val = math.sqrt(self.b * self.c) * (rho + 1.0) / math.sqrt(rho)
        return (x_val - (self.a + self.c)) / (rho - 1.0)

    def invariant_box_radius(self, s_max: float = 0.0) -> float:
        """Unique positive root U_max of s*U^3 - kappa*U^2 - (a+b)*U - |s_max| = 0 (Theorem 4)."""
        p = (self.a + self.b) / self.s
        k_s = self.kappa / self.s
        q = abs(s_max) / self.s
        u = k_s + math.sqrt(k_s * k_s + p) + (q ** (1.0 / 3.0)) + 0.5
        for _ in range(50):
            f_val = self.s * (u**3) - self.kappa * (u**2) - (self.a + self.b) * u - abs(s_max)
            df_val = 3.0 * self.s * (u**2) - 2.0 * self.kappa * u - (self.a + self.b)
            step = f_val / df_val
            u -= step
            if abs(step) < 1e-14:
                break
        return u

    def discrete_invariance_dt(
        self, du: float, dv: float, s_max: float = 0.0, g_min: float = 1.0
    ) -> float:
        """Exact graph-independent discrete positive-invariance step bound (Theorem 4).

        Using the sharp universal bound b_ii < 2 / g_min^2 (Theorem 1.2):
            dt <= min(1 / (2*Dv/g_min^2 + c), 1 / (2*Du/g_min^2 + 3*s*U_max^2 + 2*kappa*U_max - a))
        guarantees |u^{k+1}| <= U_max and |v^{k+1}| <= U_max for every simple graph G.
        """
        u_max = self.invariant_box_radius(s_max=s_max)
        g2 = max(g_min, 1.0) ** 2
        rate_v = 2.0 * dv / g2 + self.c
        rate_u = 2.0 * du / g2 + 3.0 * self.s * (u_max**2) + 2.0 * self.kappa * u_max - self.a
        return 1.0 / max(rate_v, rate_u, 1e-12)

    def linear_zero_mode_dt(self) -> float:
        """Exact explicit-Euler stability bound for the homogeneous (mu_0 = 0) mode at (0,0):
            dt < (c - a) / (c * (b - a)).
        """
        return (self.c - self.a) / (self.c * (self.b - self.a))

    def dispersion_growth_rate(self, mu: float | np.ndarray, du: float, dv: float) -> np.ndarray:
        """Principal eigenvalue Re(sigma(mu)) of J - mu * diag(Du, Dv)."""
        mu_arr = np.asarray(mu, dtype=np.float64)
        tr = (self.a - self.c) - (du + dv) * mu_arr
        diff_sq = ((self.a + self.c) + (dv - du) * mu_arr) ** 2 - 4.0 * self.b * self.c
        real_sqrt = np.where(diff_sq >= 0.0, np.sqrt(np.maximum(diff_sq, 0.0)), 0.0)
        return 0.5 * (tr + real_sqrt)


@dataclass(frozen=True)
class TuringPassband:
    """Exact spectral Turing instability passband [mu_minus, mu_plus], peak mu_star, and local radius."""

    du: float
    dv: float
    rho: float
    rho_crit: float
    mu_minus: float
    mu_star: float
    mu_plus: float
    max_growth_rate: float
    refractory_radius: float = 0.0  # Scale-matched Riemannian lateral-inhibition radius r_ref


def compute_passband(
    kinetics: FitzHughNagumoKinetics,
    du: float,
    dv: float,
    refractory_radius: float = 0.0,
) -> TuringPassband:
    """Compute exact Turing instability band [mu_minus, mu_plus] and peak mu_star (Theorem 2)."""
    rho = dv / du
    if rho <= kinetics.rho_crit:
        raise ValueError(f"rho={rho:.4f} does not exceed rho_crit={kinetics.rho_crit:.4f}")
    b_coef = dv * kinetics.a - du * kinetics.c
    disc = b_coef * b_coef - 4.0 * du * dv * kinetics.det_j
    if disc <= 0.0:
        raise ValueError("Non-positive Turing discriminant.")
    sqrt_disc = math.sqrt(disc)
    denom = 2.0 * du * dv
    mu_minus = (b_coef - sqrt_disc) / denom
    mu_plus = (b_coef + sqrt_disc) / denom
    mu_star = kinetics.mu_hat_star(rho) / du
    sigma_star = float(kinetics.dispersion_growth_rate(mu_star, du, dv))
    return TuringPassband(
        du=du,
        dv=dv,
        rho=rho,
        rho_crit=kinetics.rho_crit,
        mu_minus=mu_minus,
        mu_star=mu_star,
        mu_plus=mu_plus,
        max_growth_rate=sigma_star,
        refractory_radius=refractory_radius,
    )


class RiemannianLaplaceBeltrami:
    """Hub-debiased, harmonic-interface, metric-aware Graph Laplace-Beltrami operator.

    For edge (i, j) with weight w_ij, node degrees d_i, base masses m_i, and
    local metric stretch g_i(t) >= 1:

        c_ij(0) = (w_ij / max(d_i, d_j)) * (2 m_i m_j / (m_i + m_j))
        c_ij(t) = c_ij(0) / sqrt(g_i(t) * g_j(t))
        M_i(t)  = m_i * g_i(t)
        (Delta_{g(t)} f)_i = -(1 / M_i(t)) * sum_{j ~ i} c_ij(t) (f_i - f_j)

    Key Theorems:
      - Strictly self-adjoint in <., .>_{M(t)} with real non-negative spectrum.
      - Sharp universal graph-independent spectral ceiling: mu_max(t) <= 2 / g_min(t)^2 <= 2
        (attained with equality on K_2 for arbitrary vertex mass ratio m_1 / m_2).
      - Unit-invariant under global rescaling of masses m or edge weights w.
      - Exact uniform scaling mu_k(t) = mu_k(0) / g^2 and Courant-Fischer monotone
        compression mu_k(t2) <= mu_k(t1) for arbitrary heterogeneous g(t2) >= g(t1) (given g(0)=1).
      - Exact discrete Reynolds transport conservation under pure diffusion + growth.
    """

    UNIVERSAL_SPECTRAL_CEILING: float = 2.0

    def __init__(self, graph: TaskGraph) -> None:
        self.graph = graph
        self.n = graph.n
        self.m0 = graph.masses.copy()
        self.deg = graph.degrees()

        coo = graph.weights.tocoo()
        if coo.nnz > 0:
            rows = coo.row
            cols = coo.col
            w_vals = coo.data
            d_max = np.maximum(self.deg[rows], self.deg[cols])
            d_max = np.where(d_max > 0.0, d_max, 1.0)
            m_i = self.m0[rows]
            m_j = self.m0[cols]
            m_harm = (2.0 * m_i * m_j) / np.maximum(m_i + m_j, 1e-12)
            c0_vals = (w_vals / d_max) * m_harm
            self._rows = rows.astype(np.int32)
            self._cols = cols.astype(np.int32)
            self._c0_vals = c0_vals.astype(np.float64)
        else:
            self._rows = np.empty(0, dtype=np.int32)
            self._cols = np.empty(0, dtype=np.int32)
            self._c0_vals = np.empty(0, dtype=np.float64)

        self.c0_matrix = sparse.csr_matrix(
            (self._c0_vals, (self._rows, self._cols)), shape=(self.n, self.n)
        )

    def conductance_laplacian(self, g: np.ndarray) -> sparse.csr_matrix:
        """Build sparse symmetric positive semi-definite L_{c(t)} = D_{c(t)} - C(t)."""
        if self._c0_vals.size == 0:
            return sparse.csr_matrix((self.n, self.n), dtype=np.float64)
        g_arr = np.asarray(g, dtype=np.float64)
        g_geom = np.sqrt(g_arr[self._rows] * g_arr[self._cols])
        c_vals = self._c0_vals / g_geom
        C = sparse.csr_matrix((c_vals, (self._rows, self._cols)), shape=(self.n, self.n))
        diag = np.asarray(C.sum(axis=1)).ravel()
        return sparse.diags(diag, format="csr") - C

    def apply_flux(
        self, f: np.ndarray, g: np.ndarray, alive_mask: np.ndarray | None = None
    ) -> np.ndarray:
        """Compute extensive diffusion flux (L_{c(t)} f)_i = sum_{j~i} c_ij(t)(f_i - f_j) in O(|E|).

        When alive_mask is provided, edges incident to crashed nodes have zero conductance
        (homogeneous Neumann boundary), preventing morphogen mass leakage into dead nodes.
        """
        if self._c0_vals.size == 0:
            return np.zeros(self.n, dtype=np.float64)
        g_arr = np.asarray(g, dtype=np.float64)
        c_vals = self._c0_vals / np.sqrt(g_arr[self._rows] * g_arr[self._cols])
        if alive_mask is not None:
            active_e = alive_mask[self._rows] & alive_mask[self._cols]
            c_vals = np.where(active_e, c_vals, 0.0)
        edge_flux = c_vals * (f[self._rows] - f[self._cols])
        out = np.zeros(self.n, dtype=np.float64)
        np.add.at(out, self._rows, edge_flux)
        return out

    def spectrum(self, g: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Compute full generalized spectrum (evals, evecs) of L_{c(t)} x = mu M(t) x."""
        g_arr = np.ones(self.n, dtype=np.float64) if g is None else np.asarray(g, dtype=np.float64)
        L_c = self.conductance_laplacian(g_arr).toarray()
        M = self.m0 * g_arr
        evals, evecs = eigh(L_c, np.diag(M))
        evals = np.maximum(evals, 0.0)
        return evals, evecs

    def local_dirichlet_eigenvalues(
        self, basin_nodes: list[int], g: np.ndarray | None = None
    ) -> np.ndarray:
        """Dirichlet eigenvalues nu_1 <= nu_2 <= ... of a subgraph basin B (Theorem 3)."""
        if not basin_nodes:
            return np.empty(0, dtype=np.float64)
        g_arr = np.ones(self.n, dtype=np.float64) if g is None else np.asarray(g, dtype=np.float64)
        L_c = self.conductance_laplacian(g_arr)
        idx = np.asarray(basin_nodes, dtype=np.int32)
        L_sub = L_c[idx, :][:, idx].toarray()
        M_sub = self.m0[idx] * g_arr[idx]
        evals = eigh(L_sub, np.diag(M_sub), eigvals_only=True)
        return np.maximum(evals, 0.0)

    def predict_split_threshold(
        self,
        basin_nodes: list[int],
        passband: TuringPassband,
        mode: str = "closed_neighborhood",
    ) -> float:
        """Predict quasi-static Dirichlet second-harmonic mode-entry threshold (Proposition 1).

        - mode='closed_neighborhood': g_i >= g_B on B U partial_ext(B) => sqrt(nu_2(B,0) / mu_plus).
        - mode='localized': g_i >= g_B on B only (unstretched exterior g_j >= 1, boundary scales as
          g_B^{-3/2}) => (nu_2(B,0) / mu_plus)^(2/3).
        """
        evals = self.local_dirichlet_eigenvalues(basin_nodes, g=None)
        if evals.size < 2:
            return math.inf
        ratio = max(evals[1], 1e-12) / passband.mu_plus
        if mode == "localized":
            return float(ratio ** (2.0 / 3.0))
        return float(math.sqrt(ratio))


def calibrate_diffusion(
    operator: RiemannianLaplaceBeltrami,
    kinetics: FitzHughNagumoKinetics,
    lambda0: float,
    rho_margin: float = 1.60,
    num_local_probes: int = 16,
    seed: int = 42,
) -> TuringPassband:
    """Scale-invariant O(s0)-local Dirichlet spectral calibration (independent of global N!).

    Samples local balls B_r of cumulative mass ~ lambda0 using the unified hub-debiased
    Riemannian metric length l_ij = 1 / a_tilde_ij where a_tilde_ij = w_ij / max(d_i, d_j).
    Evaluates the Theorem 3 Dirichlet restriction L_global[B_r, B_r] (which preserves true
    boundary/hub conductances on small-world code graphs) and applies finite-size Weyl
    mode selection q_ball = clip(2.4 / |pos|, 0.12, 0.78) so both tiny hub-dominated repos
    (N ~ 20) and large modular graphs (N = 1,600+) tune accurately to lambda0.
    """
    rho = rho_margin * kinetics.rho_crit
    mu_hat = kinetics.mu_hat_star(rho)
    graph = operator.graph
    n = operator.n

    if n < 3:
        du = mu_hat / 0.35
        return compute_passband(kinetics, du=du, dv=rho * du, refractory_radius=0.0)

    l_global = operator.conductance_laplacian(np.ones(n, dtype=np.float64))
    deg = operator.deg
    adj = graph.adjacency_list()
    adj_aff = [
        [(nb, w / max(float(deg[i]), float(deg[nb]), 1e-12)) for nb, w in adj[i]]
        for i in range(n)
    ]

    rng = np.random.default_rng(seed)
    probe_nodes = rng.choice(n, size=min(num_local_probes, n), replace=False)

    mu_samples: list[float] = []
    rad_samples: list[float] = []
    size_samples: list[int] = []

    for p_seed in probe_nodes:
        s_node = int(p_seed)
        dist: dict[int, float] = {s_node: 0.0}
        heap: list[tuple[float, int]] = [(0.0, s_node)]
        ball: list[int] = []
        cum_m = 0.0
        while heap and cum_m < lambda0 * 1.10 and len(ball) < 64:
            d, cur = heapq.heappop(heap)
            if d > dist.get(cur, math.inf):
                continue
            ball.append(cur)
            cum_m += float(graph.masses[cur])
            for nb, aff in adj_aff[cur]:
                nd = d + 1.0 / max(aff, 1e-6)
                if nd < dist.get(nb, math.inf):
                    dist[nb] = nd
                    heapq.heappush(heap, (nd, nb))

        if len(ball) >= 3:
            idx = np.asarray(ball, dtype=np.int32)
            # True Dirichlet restriction preserves global degree/hub boundary coupling
            l_sub = l_global[idx, :][:, idx].toarray()
            ev = eigh(l_sub, np.diag(operator.m0[idx]), eigvals_only=True)
            pos = ev[ev > 1e-7]
            if pos.size >= 2:
                q_ball = min(0.78, max(0.12, 2.4 / pos.size))
                mode_idx = max(1, min(pos.size - 1, int(round(q_ball * (pos.size - 1)))))
                mu_samples.append(float(pos[mode_idx]))
            elif pos.size == 1:
                mu_samples.append(float(pos[0]))
            rad_samples.append(max(dist[i] for i in ball))
            size_samples.append(len(ball))

    med_size = float(np.median(size_samples)) if size_samples else 10.0
    target_mu = float(np.median(mu_samples)) if mu_samples else 0.35
    target_mu = max(0.12, min(1.35, target_mu))
    # Finite-size lateral-inhibition radius: pure 1-hop for compact territories (<= 11 nodes),
    # bounded hub-debiased Riemannian radius for larger subgraphs to prevent leaf noise.
    r_frac = 0.0 if med_size <= 11.0 else 0.42
    r_ref = r_frac * (float(np.median(rad_samples)) if rad_samples else 3.0)

    du = mu_hat / target_mu
    dv = rho * du
    return compute_passband(kinetics, du=du, dv=dv, refractory_radius=r_ref)
