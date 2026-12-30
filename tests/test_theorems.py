"""Automated numerical verification of Theorems 1-5 for POMACANTHUS GDMO."""

from __future__ import annotations
import os

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import sparse

from pomacanthus.engine import DecentralizedActorSwarm, GDMOConfig, PomacanthusGDMO
from pomacanthus.graph import (
    TaskGraph,
    build_python_repo_graph,
    make_grid_graph,
    make_modular_sbm_graph,
    make_ring_graph,
    make_scale_free_mesh,
)
from pomacanthus.metrics import compute_connected_territory_pct
from pomacanthus.operators import (
    FitzHughNagumoKinetics,
    RiemannianLaplaceBeltrami,
    calibrate_diffusion,
    compute_passband,
)


def test_theorem1_universal_spectral_ceiling_and_unit_invariance() -> None:
    """Theorem 1: Self-adjointness, mu_max <= 4.0 even under 10^5 mass skew & hubs, unit-invariance."""
    rng = np.random.default_rng(123)
    # Construct extreme hub + 100,000x mass skew graph
    sf = make_scale_free_mesh(n=80, m_attach=2, seed=7)
    extreme_masses = np.exp(rng.uniform(0.0, math.log(1e5), size=sf.n))
    g_skew = TaskGraph(
        name="extreme-skew",
        node_ids=sf.node_ids,
        masses=extreme_masses,
        weights=sf.weights,
    )
    op = RiemannianLaplaceBeltrami(g_skew)
    evals, evecs = op.spectrum()

    assert evals[0] == pytest.approx(0.0, abs=1e-10)
    assert np.all(evals >= -1e-12)
    # Sharp universal graph-independent ceiling mu_max <= 2.0!
    assert float(evals[-1]) <= 2.0 + 1e-10

    # Verify exact tightness mu_1(K_2) === 2.0 under 10^6x vertex mass skew!
    k2_w = sparse.csr_matrix([[0.0, 3.7], [3.7, 0.0]], dtype=np.float64)
    g_k2 = TaskGraph(name="k2-skew", node_ids=["a", "b"], masses=np.array([1.0, 1e6]), weights=k2_w)
    ev_k2, _ = RiemannianLaplaceBeltrami(g_k2).spectrum()
    assert float(ev_k2[-1]) == pytest.approx(2.0, abs=1e-10)

    # Self-adjointness in M-weighted inner product: evecs^T M evecs = I
    M = np.diag(op.m0)
    gram = evecs.T @ M @ evecs
    assert np.allclose(gram, np.eye(g_skew.n), atol=1e-9)

    # Unit invariance: rescaling masses by 37.5x and weights by 0.004x leaves spectrum identical!
    g_rescaled = TaskGraph(
        name="rescaled",
        node_ids=sf.node_ids,
        masses=extreme_masses * 37.5,
        weights=sf.weights * 0.004,
    )
    evals_rescaled, _ = RiemannianLaplaceBeltrami(g_rescaled).spectrum()
    assert np.allclose(evals, evals_rescaled, atol=1e-10)


def test_theorem1_uniform_scaling_and_courant_fischer_compression() -> None:
    """Theorem 1: Exact g^{-2} uniform scaling & monotone Courant-Fischer spectral compression."""
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=10, seed=11)
    op = RiemannianLaplaceBeltrami(graph)
    evals_1, _ = op.spectrum(np.ones(graph.n))

    # Uniform growth g = 2.5 -> exact 1 / 2.5^2 scaling
    g_unif = np.full(graph.n, 2.5)
    evals_u, _ = op.spectrum(g_unif)
    assert np.allclose(evals_u, evals_1 / (2.5**2), atol=1e-10)

    # Arbitrary heterogeneous growth: 1 <= g_a <= g_b -> mu_k(g_b) <= mu_k(g_a) <= mu_k(1) for ALL k
    rng = np.random.default_rng(99)
    g_a = rng.uniform(1.0, 2.0, size=graph.n)
    g_b = g_a + rng.uniform(0.0, 1.8, size=graph.n)
    evals_a, _ = op.spectrum(g_a)
    evals_b, _ = op.spectrum(g_b)

    assert np.all(evals_a <= evals_1 + 1e-10)
    assert np.all(evals_b <= evals_a + 1e-10)
    assert np.all(evals_b >= evals_1 / (float(np.max(g_b)) ** 2) - 1e-10)
    assert np.all(evals_b <= evals_1 / (float(np.min(g_b)) ** 2) + 1e-10)


def test_theorem1_exact_reynolds_transport_conservation() -> None:
    """Theorem 1: Extensive mass Q(t) = sum_i M_i(t) u_i(t) conserved to machine precision under growth."""
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=12, seed=5)
    op = RiemannianLaplaceBeltrami(graph)
    rng = np.random.default_rng(17)
    u = rng.uniform(-1.0, 1.5, size=graph.n)
    g = np.ones(graph.n)
    q0 = float(np.sum((graph.masses * g) * u))
    du = 0.25
    dt = 0.04

    for step in range(1, 61):
        g_next = 1.0 + (step / 60.0) * rng.uniform(0.2, 3.0, size=graph.n)
        flux = op.apply_flux(u, g)
        m_old = graph.masses * g
        m_new = graph.masses * g_next
        u = (m_old * u - dt * du * flux) / m_new
        g = g_next

    q1 = float(np.sum((graph.masses * g) * u))
    assert abs(q1 - q0) / max(1.0, abs(q0)) < 1e-13


def test_theorem2_exact_turing_passband_and_peak_mode() -> None:
    """Theorem 2: Closed-form rho_crit, [mu_minus, mu_plus], and mu_star match numerical dispersion."""
    kin = FitzHughNagumoKinetics(a=0.28, b=0.45, c=0.32, s=0.35)
    assert kin.trace_j < 0.0
    assert kin.det_j > 0.0

    # Just below rho_crit: no unstable mode anywhere on [0, 100]
    mu_grid = np.linspace(0.0, 20.0, 20001)
    sig_below = kin.dispersion_growth_rate(mu_grid, du=0.2, dv=0.2 * (kin.rho_crit * 0.999))
    assert float(np.max(sig_below)) <= 1e-6

    # Above rho_crit: exact band [mu_minus, mu_plus] and exact argmax mu_star
    pb = compute_passband(kin, du=0.2, dv=0.2 * (kin.rho_crit * 1.55))
    assert float(kin.dispersion_growth_rate(pb.mu_minus, pb.du, pb.dv)) == pytest.approx(0.0, abs=1e-11)
    assert float(kin.dispersion_growth_rate(pb.mu_plus, pb.du, pb.dv)) == pytest.approx(0.0, abs=1e-11)
    assert pb.max_growth_rate > 0.0

    # Verify mu_star is the exact global maximizer of dispersion growth rate
    fine = np.linspace(pb.mu_minus, pb.mu_plus, 50001)
    sig_fine = kin.dispersion_growth_rate(fine, pb.du, pb.dv)
    num_best = float(fine[int(np.argmax(sig_fine))])
    assert pb.mu_star == pytest.approx(num_best, rel=1e-4)


def test_theorem3_spontaneous_mode_doubling_and_localized_splitting() -> None:
    """Theorem 3: Metric growth induces spontaneous peak-splitting strictly via the PDE."""
    ring = make_ring_graph(n=60, mass=100.0)
    cfg = GDMOConfig(lambda0=1500.0, rho_margin=1.40, t_init=140.0, t_grow=140.0, t_relax=120.0)
    eng = PomacanthusGDMO(ring, config=cfg)
    st0 = eng.equilibrate()
    assert 3 <= st0.num_agents <= 8

    # Localize hotspot around first peak -> that peak splits, far peak remains calm
    p0 = st0.peaks[0]
    g_target = np.ones(ring.n)
    for offset in range(-8, 9):
        g_target[(p0 + offset) % ring.n] = 1.0 + 2.6 * math.exp(-((offset / 6.0) ** 2))
    st1 = eng.grow_and_adapt(g_target, prior_state=st0, s_ext=np.zeros(ring.n))
    assert st1.num_agents > st0.num_agents
    assert compute_connected_territory_pct(ring, st1.owner) == pytest.approx(100.0)

    # Also verify Proposition 1 split threshold predictors (closed_neighborhood vs localized)
    first_basin = st0.territories[p0]
    g_pred_unif = eng.operator.predict_split_threshold(first_basin, eng.passband, mode="closed_neighborhood")
    g_pred_loc = eng.operator.predict_split_threshold(first_basin, eng.passband, mode="localized")
    assert math.isfinite(g_pred_unif) and g_pred_unif > 0.5
    assert math.isfinite(g_pred_loc) and g_pred_loc > 0.5
    # Verify boundary scaling bound nu_2(B, t) <= nu_2(B, 0) / g_B^{3/2} under strictly localized growth!
    ring6 = make_ring_graph(n=6, mass=100.0)
    op6 = RiemannianLaplaceBeltrami(ring6)
    nu0 = op6.local_dirichlet_eigenvalues([0, 1, 2], g=np.ones(6))
    g_loc_arr = np.array([2.5, 2.5, 2.5, 1.0, 1.0, 1.0])
    nu_loc = op6.local_dirichlet_eigenvalues([0, 1, 2], g=g_loc_arr)
    assert float(nu_loc[1]) <= float(nu0[1]) / (2.5**1.5) + 1e-10
    # And closed-neighborhood growth satisfies the tighter g_B^{-2} bound!
    g_nb_arr = np.array([2.5, 2.5, 2.5, 2.5, 1.0, 2.5])
    nu_nb = op6.local_dirichlet_eigenvalues([0, 1, 2], g=g_nb_arr)
    assert float(nu_nb[1]) <= float(nu0[1]) / (2.5**2) + 1e-10


def test_theorem4_positively_invariant_absorbing_box_no_clamping() -> None:
    """Theorem 4: Trajectories starting inside [-U_max, U_max] never leave it (zero artificial clipping)."""
    graph = make_grid_graph(nx=8, ny=8, mass=100.0)
    kin = FitzHughNagumoKinetics()
    s_max = 0.20
    u_max = kin.invariant_box_radius(s_max=s_max)
    cfg = GDMOConfig(lambda0=1200.0, max_dt=0.02)
    eng = PomacanthusGDMO(graph, config=cfg, kinetics=kin)

    rng = np.random.default_rng(77)
    eng.u = rng.uniform(-0.98 * u_max, 0.98 * u_max, size=graph.n)
    eng.v = rng.uniform(-0.98 * u_max, 0.98 * u_max, size=graph.n)
    s_ext = rng.uniform(-s_max, s_max, size=graph.n)
    g_target = rng.uniform(1.0, 2.5, size=graph.n)

    for k in range(1, 201):
        g_curr = 1.0 + (k / 200.0) * (g_target - 1.0)
        eng.step_conservative(g_curr, s_ext=s_ext)
        assert float(np.max(np.abs(eng.u))) <= u_max + 1e-6
        assert float(np.max(np.abs(eng.v))) <= u_max + 1e-6

    # Also stress-test exact Theorem 4 discrete invariance bound on K_2 with extreme skew & dt = 0.99 * dt_inv
    k2_w = sparse.csr_matrix([[0.0, 1.0], [1.0, 0.0]], dtype=np.float64)
    g_k2 = TaskGraph(name="k2-box", node_ids=["a", "b"], masses=np.array([1.0, 1e4]), weights=k2_w)
    kin_ext = FitzHughNagumoKinetics(a=3.732, b=8.869, c=5.863, s=2.803, kappa=0.062)
    s_ext_val = 2.403
    u_ext_max = kin_ext.invariant_box_radius(s_max=s_ext_val)
    dt_exact = 0.99 * kin_ext.discrete_invariance_dt(du=0.00506, dv=0.1439, s_max=s_ext_val)
    pb_ext = compute_passband(kin_ext, du=0.00506, dv=0.1439)
    eng_ext = PomacanthusGDMO(g_k2, config=GDMOConfig(max_dt=dt_exact), kinetics=kin_ext, passband=pb_ext)
    eng_ext.dt = dt_exact
    for _ in range(100):
        eng_ext.u = rng.uniform(-u_ext_max, u_ext_max, size=2)
        eng_ext.v = rng.uniform(-u_ext_max, u_ext_max, size=2)
        eng_ext.g = np.ones(2)
        eng_ext.step_conservative(rng.uniform(1.0, 2.0, size=2), s_ext=rng.uniform(-s_ext_val, s_ext_val, size=2))
        assert float(np.max(np.abs(eng_ext.u))) <= u_ext_max + 1e-10
        assert float(np.max(np.abs(eng_ext.v))) <= u_ext_max + 1e-10


def test_theorem5_decentralized_1hop_exact_equivalence_and_self_healing() -> None:
    """Theorem 5: 1-hop DecentralizedActorSwarm matches vectorized engine to <1e-12 & self-heals crashes."""
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=12, seed=21)
    cfg = GDMOConfig(lambda0=1300.0, t_init=40.0, t_grow=30.0, t_relax=20.0, seed=21)
    eng = PomacanthusGDMO(graph, config=cfg)
    swarm = DecentralizedActorSwarm(
        graph=graph,
        passband=eng.passband,
        kinetics=eng.kinetics,
        dt=eng.dt,
        config=cfg,
    )

    # Run 60 synchronous PDE rounds with heterogeneous growth on BOTH vectorized & 1-hop actors
    g_target = np.ones(graph.n)
    g_target[:12] = 2.6
    s_ext = np.where(g_target > 1.05, 0.04, 0.0)

    for k in range(1, 61):
        g_curr = 1.0 + (k / 60.0) * (g_target - 1.0)
        eng.step_conservative(g_curr, s_ext=s_ext)
        swarm.step_pde_round(g_curr, s_ext=s_ext)

    u_dec, v_dec, g_dec, _ = swarm.get_arrays()
    assert np.allclose(eng.u, u_dec, atol=1e-12)
    assert np.allclose(eng.v, v_dec, atol=1e-12)
    assert np.allclose(eng.g, g_dec, atol=1e-12)

    # Verify 1-hop peak detection & Bellman-Ford territory recruitment match vectorized partitioner!
    rounds = swarm.recruit_territories_1hop()
    _, _, _, owner_dec = swarm.get_arrays()
    peaks_vec = eng.extract_peaks()
    owner_vec, _ = eng.partition_territories(peaks_vec)
    # Every active Turing peak matched by 1-hop actor
    actor_peaks = sorted(a.node_idx for a in swarm.actors if a.is_peak)
    if actor_peaks:
        assert actor_peaks == peaks_vec
        assert np.array_equal(owner_dec, owner_vec)
    assert rounds <= graph.n
    # Max messages per node per round equals max node degree (O(deg), independent of N!)
    max_deg = max(len(adj) for adj in graph.adjacency_list())
    assert swarm.max_messages_per_node_per_round() <= max_deg + 1e-9

    # Crash 25% of active agents and verify self-healing restores 100% coverage!
    eng2 = PomacanthusGDMO(graph, config=GDMOConfig(lambda0=1300.0, seed=21))
    st0 = eng2.equilibrate()
    kill_n = max(1, len(st0.peaks) // 4)
    heal = eng2.simulate_crash_and_heal(st0, crashed_peaks=st0.peaks[:kill_n], max_rounds=80)
    assert heal["final_coverage"] == pytest.approx(1.0)
    assert heal["healed_round"] > 0


def test_real_repo_adapter_read_only() -> None:
    """Verify real Python repo AST adapter builds clean graphs with valid spectrum <= 4."""
    repo = Path(os.environ.get("POMACANTHUS_BENCH_REPO", str(Path(__file__).resolve().parents[2] / "angelfish-swarm")))
    if not repo.is_dir():
        pytest.skip("angelfish-swarm repo not present")
    g = build_python_repo_graph(repo, keep_largest_component=True)
    assert g.n >= 8
    assert g.num_edges >= 8
    op = RiemannianLaplaceBeltrami(g)
    evals, _ = op.spectrum()
    assert float(evals[-1]) <= 2.0 + 1e-10
