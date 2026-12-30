"""Reproducible 5-experiment benchmark harness for POMACANTHUS GDMO."""

from __future__ import annotations
import os

import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from pomacanthus.baselines import (
    run_centralized_resharder,
    run_heuristic_v01_angelfish,
    run_incremental_local_resplitter,
    run_static_domain_rd,
    run_static_spectral,
    run_work_stealing,
)
from pomacanthus.engine import GDMOConfig, PomacanthusGDMO
from pomacanthus.graph import (
    TaskGraph,
    build_python_repo_graph,
    make_grid_graph,
    make_hierarchical_tree,
    make_modular_sbm_graph,
    make_ring_graph,
    make_scale_free_mesh,
)
from pomacanthus.metrics import OrchestrationMetrics, evaluate_orchestration
from pomacanthus.operators import FitzHughNagumoKinetics, RiemannianLaplaceBeltrami


def _run_gdmo_pair(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    hotspot: set[int],
    seed: int = 42,
) -> tuple[OrchestrationMetrics, dict[str, Any]]:
    cfg = GDMOConfig(
        lambda0=lambda0,
        rho_margin=1.60,
        t_init=85.0,
        t_grow=100.0,
        t_relax=70.0,
        seed=seed,
    )
    eng = PomacanthusGDMO(graph, config=cfg)
    st0 = eng.equilibrate()
    st1 = eng.grow_and_adapt(g_target, prior_state=st0)
    max_deg = float(np.max(np.diff(graph.weights.indptr))) if graph.n > 0 else 0.0
    m = evaluate_orchestration(
        protocol="POMACANTHUS (GDMO)",
        graph=graph,
        g_grown=g_target,
        lambda0=lambda0,
        owner_before=st0.owner,
        owner_after=st1.owner,
        hotspot_nodes=hotspot,
        coord_messages_per_node=max_deg,
        is_decentralized=True,
        has_spof=False,
    )
    extra = {
        "glides": len(st1.events.glides),
        "splits": len(st1.events.splits),
        "new_nucleations": len(st1.events.new_nucleations),
        "du": round(eng.passband.du, 5),
        "dv": round(eng.passband.dv, 5),
        "mu_minus": round(eng.passband.mu_minus, 5),
        "mu_star": round(eng.passband.mu_star, 5),
        "mu_plus": round(eng.passband.mu_plus, 5),
    }
    return m, extra


def _run_all_protocols_once(
    graph: TaskGraph,
    g_target: np.ndarray,
    lambda0: float,
    hotspot: set[int],
    seed: int = 42,
) -> list[OrchestrationMetrics]:
    cfg = GDMOConfig(lambda0=lambda0, rho_margin=1.60, t_init=85.0, t_grow=100.0, t_relax=70.0, seed=seed)
    m_gdmo, _ = _run_gdmo_pair(graph, g_target, lambda0, hotspot, seed=seed)
    out = [m_gdmo]
    for run in (
        run_static_spectral(graph, g_target, lambda0),
        run_centralized_resharder(graph, g_target, lambda0),
        run_incremental_local_resplitter(graph, g_target, lambda0),
        run_work_stealing(graph, g_target, lambda0, seed=seed),
        run_static_domain_rd(graph, g_target, lambda0, config=cfg),
        run_heuristic_v01_angelfish(graph, g_target, lambda0),
    ):
        out.append(
            evaluate_orchestration(
                protocol=run.protocol,
                graph=graph,
                g_grown=g_target,
                lambda0=lambda0,
                owner_before=run.owner_before,
                owner_after=run.owner_after,
                hotspot_nodes=hotspot,
                coord_messages_per_node=run.coord_messages_per_node,
                is_decentralized=run.is_decentralized,
                has_spof=run.has_spof,
            )
        )
    return out


def _aggregate_metrics(runs_by_seed: list[list[OrchestrationMetrics]]) -> list[dict[str, Any]]:
    by_proto: dict[str, list[OrchestrationMetrics]] = {}
    for seed_list in runs_by_seed:
        for m in seed_list:
            by_proto.setdefault(m.protocol, []).append(m)

    summary: list[dict[str, Any]] = []
    numeric_fields = [
        "num_agents_before",
        "num_agents_after",
        "peak_overload_ratio",
        "mean_load_ratio",
        "peak_to_mean_imbalance",
        "load_cv",
        "edge_cut_ratio",
        "connected_territory_pct",
        "clean_region_churn",
        "total_reassignment_rate",
        "hotspot_agent_focus",
        "coord_messages_per_node",
    ]
    for proto, items in by_proto.items():
        row: dict[str, Any] = {
            "protocol": proto,
            "seeds": len(items),
            "is_decentralized": items[0].is_decentralized,
            "has_spof": items[0].has_spof,
        }
        for f in numeric_fields:
            vals = [float(getattr(x, f)) for x in items]
            row[f"{f}_mean"] = round(float(np.mean(vals)), 4)
            row[f"{f}_std"] = round(float(np.std(vals)), 4)
        summary.append(row)
    return summary


def experiment1_theory_and_spacetime() -> dict[str, Any]:
    """Experiment 1: Conservation, spectral ceiling, dispersion compression, and ring morphogenesis."""
    print("[Exp 1] Running Theorem Verification & Spacetime Morphogenesis...")
    rng = np.random.default_rng(42)

    # 1A: Exact conservation error across 10 random heterogeneous growth trajectories
    cons_errors: list[float] = []
    for s in range(10):
        g = make_modular_sbm_graph(num_modules=4, nodes_per_module=10, seed=100 + s)
        op = RiemannianLaplaceBeltrami(g)
        u = rng.uniform(-1.0, 1.5, size=g.n)
        gv = np.ones(g.n)
        q0 = float(np.sum((g.masses * gv) * u))
        for k in range(1, 51):
            gn = 1.0 + (k / 50.0) * rng.uniform(0.3, 3.0, size=g.n)
            flux = op.apply_flux(u, gv)
            u = ((g.masses * gv) * u - 0.03 * 0.25 * flux) / (g.masses * gn)
            gv = gn
        q1 = float(np.sum((g.masses * gv) * u))
        cons_errors.append(abs(q1 - q0) / max(1.0, abs(q0)))

    # 1B: Universal spectral ceiling across mass skew 1x .. 10^6x
    skew_results: list[dict[str, float]] = []
    sf = make_scale_free_mesh(n=80, m_attach=2, seed=7)
    for exp10 in [0, 1, 2, 3, 4, 5, 6]:
        ratio = 10.0**exp10
        masses = np.exp(rng.uniform(0.0, math.log(max(ratio, 1.0001)), size=sf.n))
        tg = TaskGraph(name=f"skew-1e{exp10}", node_ids=sf.node_ids, masses=masses, weights=sf.weights)
        evals, _ = RiemannianLaplaceBeltrami(tg).spectrum()
        skew_results.append({"mass_ratio": ratio, "mu_max": round(float(evals[-1]), 5)})

    # 1C: 1D Ring adiabatic growth spacetime diagram (g: 1.0 -> 2.4) + localized hotspot spacetime!
    ring = make_ring_graph(n=64, mass=100.0)
    cfg = GDMOConfig(lambda0=1600.0, rho_margin=1.42, t_init=120.0, t_grow=120.0, t_relax=80.0, seed=7)
    eng = PomacanthusGDMO(ring, config=cfg)

    # Record spacetime u(x, t) during adiabatic uniform growth from g=1.0 -> 2.4 + final relaxation
    snapshots_u: list[list[float]] = []
    g_history: list[float] = []
    peak_counts: list[int] = []
    wavelengths: list[float] = []

    n_eq = int(round(90.0 / eng.dt))
    ones = np.ones(ring.n)
    for step in range(n_eq):
        eng.step_conservative(ones)
        if step % max(1, n_eq // 20) == 0:
            pk = eng.extract_peaks()
            snapshots_u.append(np.round(eng.u, 4).tolist())
            g_history.append(1.0)
            peak_counts.append(len(pk))
            wavelengths.append(round((1.0 * ring.n) / max(1, len(pk)), 3))

    # Adiabatic linear growth ramp g: 1.0 -> 2.4 (slow enough that dilution r = gdot/g << sigma(mu*))
    n_grow = int(round(320.0 / eng.dt))
    for step in range(1, n_grow + 1):
        frac = step / n_grow
        g_val = 1.0 + 1.4 * frac
        eng.step_conservative(np.full(ring.n, g_val))
        if step % max(1, n_grow // 85) == 0:
            pk = eng.extract_peaks()
            snapshots_u.append(np.round(eng.u, 4).tolist())
            g_history.append(round(g_val, 4))
            peak_counts.append(len(pk))
            wavelengths.append(round((g_val * ring.n) / max(1, len(pk)), 3))

    # Post-growth relaxation at g=2.4
    n_rel_u = int(round(80.0 / eng.dt))
    for step in range(1, n_rel_u + 1):
        eng.step_conservative(np.full(ring.n, 2.4))
        if step % max(1, n_rel_u // 15) == 0:
            pk = eng.extract_peaks()
            snapshots_u.append(np.round(eng.u, 4).tolist())
            g_history.append(2.4)
            peak_counts.append(len(pk))
            wavelengths.append(round((2.4 * ring.n) / max(1, len(pk)), 3))

    # Also capture localized hotspot spacetime (peak 0 grows to g=3.2 while far ring stays at g=1.0)
    eng_loc = PomacanthusGDMO(ring, config=cfg)
    st0_loc = eng_loc.equilibrate()
    p0 = st0_loc.peaks[0]
    g_hot = np.ones(ring.n)
    for off in range(-8, 9):
        g_hot[(p0 + off) % ring.n] = 1.0 + 2.2 * math.exp(-((off / 5.5) ** 2))

    loc_snapshots: list[list[float]] = [np.round(eng_loc.u, 4).tolist()]
    n_lg = int(round(160.0 / eng_loc.dt))
    for step in range(1, n_lg + 1):
        g_curr = 1.0 + (step / n_lg) * (g_hot - 1.0)
        eng_loc.step_conservative(g_curr)
        if step % max(1, n_lg // 60) == 0:
            loc_snapshots.append(np.round(eng_loc.u, 4).tolist())
    n_lr = int(round(80.0 / eng_loc.dt))
    for step in range(1, n_lr + 1):
        eng_loc.step_conservative(g_hot)
        if step % max(1, n_lr // 20) == 0:
            loc_snapshots.append(np.round(eng_loc.u, 4).tolist())

    # 1D: Dispersion curve & spectral compression snapshot on SBM 6x16
    sbm = make_modular_sbm_graph(num_modules=6, nodes_per_module=16, seed=42)
    op_sbm = RiemannianLaplaceBeltrami(sbm)
    kin = FitzHughNagumoKinetics()
    eng_sbm = PomacanthusGDMO(sbm, config=GDMOConfig(lambda0=1600.0, seed=42))
    evals_before, _ = op_sbm.spectrum(np.ones(sbm.n))
    g_sbm_hot = np.ones(sbm.n)
    g_sbm_hot[:16] = 3.0
    evals_after, _ = op_sbm.spectrum(g_sbm_hot)
    mu_grid = np.linspace(0.0, 2.0, 300)
    sigma_grid = kin.dispersion_growth_rate(mu_grid, eng_sbm.passband.du, eng_sbm.passband.dv)

    return {
        "conservation_max_rel_error": float(max(cons_errors)),
        "conservation_mean_rel_error": float(np.mean(cons_errors)),
        "mass_skew_ceiling": skew_results,
        "ring_uniform_growth": {
            "n": ring.n,
            "g_history": g_history,
            "peak_counts": peak_counts,
            "wavelengths": wavelengths,
            "u_spacetime": snapshots_u,
            "mu_minus": round(eng.passband.mu_minus, 5),
            "mu_star": round(eng.passband.mu_star, 5),
            "mu_plus": round(eng.passband.mu_plus, 5),
        },
        "ring_localized_hotspot": {
            "n": ring.n,
            "hotspot_center": int(p0),
            "g_profile": np.round(g_hot, 3).tolist(),
            "u_spacetime": loc_snapshots,
            "peaks_before": st0_loc.peaks,
            "peaks_after": eng_loc.extract_peaks(),
        },
        "sbm_spectral_compression": {
            "mu_grid": np.round(mu_grid, 4).tolist(),
            "sigma_grid": np.round(sigma_grid, 5).tolist(),
            "evals_before": np.round(evals_before, 5).tolist(),
            "evals_after": np.round(evals_after, 5).tolist(),
            "mu_minus": round(eng_sbm.passband.mu_minus, 5),
            "mu_star": round(eng_sbm.passband.mu_star, 5),
            "mu_plus": round(eng_sbm.passband.mu_plus, 5),
            "rho_crit": round(kin.rho_crit, 4),
            "rho": round(eng_sbm.passband.rho, 4),
        },
    }


def experiment2_dynamic_hotspots() -> dict[str, Any]:
    """Experiment 2: Multi-seed dynamic hotspot stress test across 4 diverse graph families."""
    print("[Exp 2] Running Dynamic Hotspot Stress Test across 4 topologies x 5 seeds...")
    seeds = [42, 43, 44, 45, 46]
    scenarios: dict[str, Any] = {}

    # Scenario A: Modular SBM 6x16, single hotspot module (3.0x)
    runs_a = []
    for sd in seeds:
        g = make_modular_sbm_graph(num_modules=6, nodes_per_module=16, seed=sd)
        g_t = np.ones(g.n)
        g_t[:16] = 3.0
        runs_a.append(_run_all_protocols_once(g, g_t, lambda0=1650.0, hotspot=set(range(16)), seed=sd))
    scenarios["sbm_single_hotspot"] = {
        "description": "Modular SBM (6x16=96 nodes), 1 hotspot module grows 3.0x",
        "results": _aggregate_metrics(runs_a),
    }

    # Scenario B: Modular SBM 6x16, dual non-adjacent hotspots (2.8x each)
    runs_b = []
    for sd in seeds:
        g = make_modular_sbm_graph(num_modules=6, nodes_per_module=16, seed=sd)
        hot = set(range(16)) | set(range(48, 64))
        g_t = np.ones(g.n)
        for i in hot:
            g_t[i] = 2.8
        runs_b.append(_run_all_protocols_once(g, g_t, lambda0=1650.0, hotspot=hot, seed=sd))
    scenarios["sbm_dual_hotspot"] = {
        "description": "Modular SBM (6x16=96 nodes), 2 non-adjacent hotspot modules grow 2.8x",
        "results": _aggregate_metrics(runs_b),
    }

    # Scenario C: Scale-Free Service Mesh (N=120), hub neighborhood grows 3.0x
    runs_c = []
    for sd in seeds:
        g = make_scale_free_mesh(n=120, m_attach=2, seed=sd)
        # Pick top-degree hub + its 1-hop neighborhood (capped at 20 nodes) as hotspot
        hub = int(np.argmax(g.degrees()))
        nbs = [j for j, _ in g.neighbors(hub)]
        hot = set([hub, *nbs[:19]])
        g_t = np.ones(g.n)
        for i in hot:
            g_t[i] = 3.0
        runs_c.append(_run_all_protocols_once(g, g_t, lambda0=2100.0, hotspot=hot, seed=sd))
    scenarios["scalefree_hub_hotspot"] = {
        "description": "Scale-Free Mesh (120 nodes), hub neighborhood grows 3.0x",
        "results": _aggregate_metrics(runs_c),
    }

    # Scenario D: Hierarchical Proof/Build Tree (b=3, d=4, N=121), one main branch grows 3.0x
    runs_d = []
    for sd in seeds:
        g = make_hierarchical_tree(branching=3, depth=4, seed=sd)
        hot = {i for i, lbl in enumerate(g.module_labels) if lbl == "branch_0"}
        g_t = np.ones(g.n)
        for i in hot:
            g_t[i] = 3.0
        runs_d.append(_run_all_protocols_once(g, g_t, lambda0=2000.0, hotspot=hot, seed=sd))
    scenarios["hierarchical_tree_hotspot"] = {
        "description": "Hierarchical Tree (121 nodes), one subtree branch grows 3.0x",
        "results": _aggregate_metrics(runs_d),
    }

    return scenarios


def experiment3_crash_self_healing() -> dict[str, Any]:
    """Experiment 3: Mid-flight agent crash & decentralized self-healing benchmark."""
    print("[Exp 3] Running Crash Fault-Tolerance & Self-Healing Benchmark...")
    out: dict[str, Any] = {}

    for label, graph, lambda0 in [
        ("sbm_96", make_modular_sbm_graph(num_modules=6, nodes_per_module=16, seed=42), 1650.0),
        ("grid_120", make_grid_graph(nx=12, ny=10, mass=100.0), 1500.0),
    ]:
        cases: dict[str, Any] = {}
        for frac_name, kill_frac in [("kill_25pct", 0.25), ("kill_40pct", 0.40)]:
            eng = PomacanthusGDMO(graph, config=GDMOConfig(lambda0=lambda0, seed=42))
            st0 = eng.equilibrate()
            k_kill = max(1, int(round(len(st0.peaks) * kill_frac)))
            killed = st0.peaks[:k_kill]
            heal = eng.simulate_crash_and_heal(st0, crashed_peaks=killed, max_rounds=60)

            # Static spectral baseline: permanently loses killed territories!
            st_spec = run_static_spectral(graph, np.ones(graph.n), lambda0)
            spec_ids = sorted(set(int(x) for x in st_spec.owner_before if x >= 0))
            spec_kill_n = max(1, int(round(len(spec_ids) * kill_frac)))
            spec_dead = set(spec_ids[:spec_kill_n])
            spec_surviving_cov = float(
                np.mean([int(o) not in spec_dead for o in st_spec.owner_before])
            )

            # Decentralized Work-Stealing crash recovery: surviving workers steal orphaned tasks,
            # restoring 100% coverage at the cost of shattered territory connectedness
            ws_owner = st_spec.owner_before.copy()
            ws_alive_agents = [a for a in spec_ids if a not in spec_dead]
            ws_rng = np.random.default_rng(42)
            for idx_n in range(graph.n):
                if int(ws_owner[idx_n]) in spec_dead:
                    ws_owner[idx_n] = int(ws_rng.choice(ws_alive_agents))
            from pomacanthus.metrics import compute_connected_territory_pct, compute_edge_cut_ratio

            ws_conn = compute_connected_territory_pct(graph, ws_owner)
            ws_cut = compute_edge_cut_ratio(graph, ws_owner)
            gdmo_conn = compute_connected_territory_pct(graph, heal["final_state"].owner)
            gdmo_cut = compute_edge_cut_ratio(graph, heal["final_state"].owner)

            cases[frac_name] = {
                "agents_before": st0.num_agents,
                "agents_killed": k_kill,
                "agents_after_heal": heal["final_state"].num_agents,
                "newly_nucleated": len(heal["newly_nucleated_peaks"]),
                "gdmo_initial_coverage": round(heal["initial_coverage_after_crash"], 4),
                "gdmo_final_coverage": round(heal["final_coverage"], 4),
                "gdmo_final_connected_pct": round(gdmo_conn, 2),
                "gdmo_final_cut": round(gdmo_cut, 4),
                "gdmo_final_overload": round(heal["overload_curve"][-1], 3) if heal["overload_curve"] else 0.0,
                "gdmo_healed_round": int(heal["healed_round"]),
                "gdmo_coverage_curve": [round(x, 4) for x in heal["coverage_curve"][:41]],
                "gdmo_agent_count_curve": heal["agent_count_curve"][:41],
                "gdmo_overload_curve": [round(x, 3) for x in heal["overload_curve"][:40]],
                "static_spectral_stuck_coverage": round(spec_surviving_cov, 4),
                "work_stealing_final_coverage": 1.0,
                "work_stealing_final_connected_pct": round(ws_conn, 2),
                "work_stealing_final_cut": round(ws_cut, 4),
                "centralized_spof_coverage_on_coord_crash": 0.0,
            }
        out[label] = cases
    return out


def experiment4_scaling_decentralization() -> dict[str, Any]:
    """Experiment 4: Scaling & communication complexity from N=48 to N=1600 nodes."""
    print("[Exp 4] Running Scaling & Communication Overhead Benchmark (N=48..1600)...")
    sizes = [
        (4, 12),    # 48
        (8, 15),    # 120
        (15, 20),   # 300
        (24, 25),   # 600
        (40, 25),   # 1000
        (64, 25),   # 1600
    ]
    rows: list[dict[str, Any]] = []
    for n_mod, sz in sizes:
        g = make_modular_sbm_graph(num_modules=n_mod, nodes_per_module=sz, seed=42)
        g_t = np.ones(g.n)
        g_t[:sz] = 3.0
        lam0 = sz * 115.0

        # Time GDMO with scale-invariant O(s0)-local calibration (no global eigendecomposition!)
        t0 = time.perf_counter()
        cfg = GDMOConfig(
            lambda0=lam0,
            t_init=60.0,
            t_grow=70.0,
            t_relax=50.0,
            seed=42,
        )
        eng = PomacanthusGDMO(g, config=cfg)
        st0 = eng.equilibrate()
        st1 = eng.grow_and_adapt(g_t, prior_state=st0)
        gdmo_s = time.perf_counter() - t0
        gdmo_ms_per_step = (1000.0 * gdmo_s) / max(1, st1.steps_taken)
        max_deg = int(np.max(np.diff(g.weights.indptr)))
        mean_deg = float(np.mean(np.diff(g.weights.indptr)))

        # Time Centralized Spectral Re-Sharder (exact dense spectral bisection up to N=1000, skip >1000 if slow)
        t1 = time.perf_counter()
        if g.n <= 1000:
            run_centralized_resharder(g, g_t, lam0)
            cent_s: float | None = time.perf_counter() - t1
        else:
            cent_s = None

        rows.append(
            {
                "n": g.n,
                "edges": g.num_edges,
                "gdmo_max_msgs_per_node_round": max_deg,
                "gdmo_mean_msgs_per_node_round": round(mean_deg, 2),
                "gdmo_total_pde_rounds": int(st1.steps_taken),
                "gdmo_total_edge_msgs": int(2 * g.num_edges * st1.steps_taken),
                "centralized_coord_msgs_round": g.n,
                "gdmo_total_s": round(gdmo_s, 4),
                "gdmo_ms_per_round": round(gdmo_ms_per_step, 3),
                "centralized_reshard_s": round(cent_s, 4) if cent_s is not None else None,
                "gdmo_agents_before": st0.num_agents,
                "gdmo_agents_after": st1.num_agents,
            }
        )
    return {"scaling_rows": rows}


def experiment5_real_codebases() -> dict[str, Any]:
    """Experiment 5: Read-only AST/dependency graphs of real Python repositories."""
    print("[Exp 5] Running Real Python Repository AST Benchmarks (Strictly Read-Only)...")
    scratch = Path(os.environ.get("POMACANTHUS_WORKSPACE_DIR", str(Path(__file__).resolve().parents[3])))
    targets = [
        ("angelfish-swarm", "pde.py"),
        ("verievolve", "verifier.py"),
        ("patty", None),
        ("trajectorygate-compaction-guard-workspace", None),
    ]
    repo_results: dict[str, Any] = {}

    for repo_name, hot_hint in targets:
        repo_path = scratch / repo_name
        if not repo_path.is_dir():
            continue
        g = build_python_repo_graph(repo_path, split_threshold=180, keep_largest_component=True)
        if g.n < 6:
            continue

        # Choose hotspot: matching hint file or heaviest multi-slice module
        if hot_hint:
            hot = {i for i, nid in enumerate(g.node_ids) if hot_hint in nid}
        else:
            hot = set()
        if len(hot) < 2:
            # Pick heaviest module_label group (or top 20% heaviest connected cluster)
            by_mod: dict[str, list[int]] = {}
            for i, lbl in enumerate(g.module_labels):
                by_mod.setdefault(lbl, []).append(i)
            best_mod = max(by_mod.values(), key=lambda idxs: float(np.sum(g.masses[idxs])))
            hot = set(best_mod[: max(3, min(len(best_mod), g.n // 4))])
            if len(hot) < 2:
                # Expand with 1-hop neighbors of heaviest node
                seed_i = int(np.argmax(g.masses))
                hot = {seed_i, *[j for j, _ in g.neighbors(seed_i)][: max(2, g.n // 6)]}

        g_t = np.ones(g.n)
        for i in hot:
            g_t[i] = 2.8

        # Calibrate lambda0 to target ~5-9 initial agents depending on repo size
        k_init = max(4, min(10, int(round(math.sqrt(g.n) * 1.1))))
        lambda0 = g.total_mass / k_init

        metrics_list = _run_all_protocols_once(g, g_t, lambda0=lambda0, hotspot=hot, seed=42)
        repo_results[repo_name] = {
            "n_nodes": g.n,
            "n_edges": g.num_edges,
            "total_mass": round(g.total_mass, 1),
            "lambda0": round(lambda0, 1),
            "hotspot_count": len(hot),
            "hotspot_nodes": [g.node_ids[i] for i in sorted(hot)][:8],
            "results": [m.to_dict() for m in metrics_list],
        }
    return repo_results


def run_all_benchmarks(output_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    results = {
        "experiment1_theory": experiment1_theory_and_spacetime(),
        "experiment2_hotspots": experiment2_dynamic_hotspots(),
        "experiment3_healing": experiment3_crash_self_healing(),
        "experiment4_scaling": experiment4_scaling_decentralization(),
        "experiment5_real_repos": experiment5_real_codebases(),
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"[Done] Saved full benchmark results to {output_path} in {results['total_runtime_s']}s")
    return results


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_all_benchmarks(root / "results" / "benchmark_results.json")
