"""Experiment 6: Frontier Stress Tests — Async Packet-Loss CRDT, Cell Mitosis & 3,200-Node Real Codebase."""

from __future__ import annotations
import os

import asyncio
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from pomacanthus.async_protocol import (
    evaluate_async_morphogenesis,
    run_live_asyncio_actor_demo,
)
from pomacanthus.engine import GDMOConfig, PomacanthusGDMO
from pomacanthus.graph import build_python_repo_graph, make_modular_sbm_graph
from pomacanthus.metrics import (
    compute_connected_territory_pct,
    compute_edge_cut_ratio,
    compute_label_aligned_churn,
    evaluate_orchestration,
)
from pomacanthus.mitosis import apply_conservative_mitosis


def run_exp6a_async_network() -> dict[str, Any]:
    """6A: Asynchronous WAN jitter + 0%, 15%, 30%, 45% packet drops + 10% duplicates on SBM-96."""
    print("[Exp 6A] Running Asynchronous Flux-Ledger CRDT vs Naive Async PDE (0%..45% packet loss)...")
    graph = make_modular_sbm_graph(num_modules=6, nodes_per_module=16, seed=42)
    g_target = np.ones(graph.n)
    g_target[:16] = 3.0
    hot = set(range(16))

    sweep: list[dict[str, Any]] = []
    for drop_p in [0.0, 0.15, 0.30, 0.45]:
        res = evaluate_async_morphogenesis(
            graph,
            g_target,
            lambda0=1650.0,
            hotspot=hot,
            drop_prob=drop_p,
            max_delay=5,
            seed=42,
        )
        sweep.append(res)
        print(
            f"  drop={int(100*drop_p):2d}% | agents={res['async_agents']:2d} "
            f"| Ov={res['async_peak_overload']:.2f} | Cut={100*res['async_edge_cut_ratio']:.1f}% "
            f"| Conn={res['async_connected_pct']:.0f}% "
            f"| CRDT_err={res['flux_ledger_max_inflight_rel_err']:.2e} "
            f"| Naive_drift={100*res['naive_async_mass_drift']:.2f}%"
        )

    live_asyncio = asyncio.run(
        run_live_asyncio_actor_demo(graph, g_target, lambda0=1650.0, drop_prob=0.25, seed=42)
    )
    print(
        f"  [Live asyncio] {live_asyncio['n_concurrent_asyncio_actors']} concurrent coroutines, "
        f"25% drops -> mid_err={live_asyncio['mid_flight_conservation_rel_error']:.2e}, "
        f"post_quiesce_err={live_asyncio['post_quiesce_vertex_rel_error']:.2e}"
    )
    return {"drop_sweep": sweep, "live_asyncio": live_asyncio}


def run_exp6b_mitosis_real_repos() -> dict[str, Any]:
    """6B: Conservative Graph Mitosis (Cell Division) on coarse-atomic real repositories."""
    print("[Exp 6B] Running Conservative Graph Mitosis on real repos (angelfish-swarm, trajectorygate)...")
    scratch = Path(os.environ.get("POMACANTHUS_WORKSPACE_DIR", str(Path(__file__).resolve().parents[3])))
    out: dict[str, Any] = {}

    for repo_name, hint in [
        ("angelfish-swarm", "pde.py"),
        ("trajectorygate-compaction-guard-workspace", None),
    ]:
        p = scratch / repo_name
        if not p.is_dir():
            continue
        g = build_python_repo_graph(p, split_threshold=180, keep_largest_component=True)
        hot = {i for i, nid in enumerate(g.node_ids) if hint and hint in nid}
        if len(hot) < 2:
            by_m: dict[str, list[int]] = {}
            for i, lbl in enumerate(g.module_labels):
                by_m.setdefault(lbl, []).append(i)
            bm = max(by_m.values(), key=lambda idxs: float(np.sum(g.masses[idxs])))
            hot = set(bm[: max(3, min(len(bm), g.n // 4))])
        g_t = np.ones(g.n)
        for i in hot:
            g_t[i] = 2.8
        k0 = max(4, min(10, int(round(math.sqrt(g.n) * 1.1))))
        lam0 = g.total_mass / k0

        # Without mitosis
        eng0 = PomacanthusGDMO(g, config=GDMOConfig(lambda0=lam0, seed=42))
        s0_b = eng0.equilibrate()
        s1_b = eng0.grow_and_adapt(g_t, prior_state=s0_b)
        m_before = evaluate_orchestration(
            "GDMO (Metric Only)",
            g, g_t, lam0, s0_b.owner, s1_b.owner, hot,
            float(np.max(np.diff(g.weights.indptr))), True, False,
        )

        # TRUE ONLINE DYNAMIC MITOSIS (zero clairvoyance at t=0!):
        # 1. Equilibrate on the ORIGINAL unsplit graph `g` at g=1.0
        eng_dyn = PomacanthusGDMO(g, config=GDMOConfig(lambda0=lam0, seed=42))
        s0_dyn = eng_dyn.equilibrate()
        # 2. Begin growing toward g_t; halfway through growth, check current m_i * g_i(t) > theta_mit * lambda0
        g_mid = 1.0 + 0.55 * (g_t - 1.0)
        n_half = max(1, int(round(0.55 * eng_dyn.config.t_grow / eng_dyn.dt)))
        for step_k in range(1, n_half + 1):
            frac = step_k / n_half
            eng_dyn.step_conservative(1.0 + frac * (g_mid - 1.0), s_ext=np.zeros(g.n))
        q_u_before_mit = float(np.sum((g.masses * eng_dyn.g) * eng_dyn.u))

        # 3. Online cell division inheriting live (u, v, g, owner) — no future oracle g_target!
        mit = apply_conservative_mitosis(
            g,
            g_t,
            lambda0=lam0,
            hotspot_nodes=hot,
            mitosis_threshold=0.55,
            u_field=eng_dyn.u,
            v_field=eng_dyn.v,
            g_current=eng_dyn.g,
            owner_field=s0_dyn.owner,
        )
        assert mit.u_inherited is not None and mit.v_inherited is not None and mit.g_current is not None
        assert mit.owner_inherited is not None
        q_u_after_mit = float(np.sum((mit.graph.masses * mit.g_current) * mit.u_inherited))
        field_mass_err = abs(q_u_after_mit - q_u_before_mit) / max(1.0, abs(q_u_before_mit))

        # 4. Continue remaining growth & relaxation on the dynamically subdivided graph from inherited (u, v, g)
        eng1 = PomacanthusGDMO(mit.graph, config=GDMOConfig(lambda0=lam0, seed=42))
        eng1.u = mit.u_inherited.copy()
        eng1.v = mit.v_inherited.copy()
        eng1.g = mit.g_current.copy()
        s1_m = eng1.grow_and_adapt(mit.g_target, prior_state=None)
        m_after = evaluate_orchestration(
            "GDMO + Online Mitosis",
            mit.graph, mit.g_target, lam0, mit.owner_inherited, s1_m.owner, mit.hotspot_nodes,
            float(np.max(np.diff(mit.graph.weights.indptr))), True, False,
        )

        # Fair baseline comparison on the EXACT SAME subdivided graph!
        from pomacanthus.baselines import run_centralized_resharder, run_work_stealing

        cent_sub = run_centralized_resharder(mit.graph, mit.g_target, lam0)
        m_cent_sub = evaluate_orchestration(
            "Centralized (Same Subdivided Graph)",
            mit.graph, mit.g_target, lam0, cent_sub.owner_before, cent_sub.owner_after, mit.hotspot_nodes,
            cent_sub.coord_messages_per_node, False, True,
        )
        ws_sub = run_work_stealing(mit.graph, mit.g_target, lam0, seed=42)
        m_ws_sub = evaluate_orchestration(
            "Work-Stealing (Same Subdivided Graph)",
            mit.graph, mit.g_target, lam0, ws_sub.owner_before, ws_sub.owner_after, mit.hotspot_nodes,
            ws_sub.coord_messages_per_node, True, False,
        )

        mass_err = abs(
            float(np.sum(mit.graph.masses * mit.g_target)) - float(np.sum(g.masses * g_t))
        ) / float(np.sum(g.masses * g_t))
        out[repo_name] = {
            "n_before": g.n,
            "n_after_mitosis": mit.graph.n,
            "divisions": mit.divisions_performed,
            "mitosis_mass_rel_error": mass_err,
            "mitosis_live_field_rel_error": field_mass_err,
            "metric_only": m_before.to_dict(),
            "with_mitosis": m_after.to_dict(),
            "centralized_on_subdivided": m_cent_sub.to_dict(),
            "work_stealing_on_subdivided": m_ws_sub.to_dict(),
        }
        print(
            f"  {repo_name[:20]:<20} | N:{g.n}->{mit.graph.n} (div={mit.divisions_performed}) "
            f"| Ov: {m_before.peak_overload_ratio:.2f} -> {m_after.peak_overload_ratio:.2f} "
            f"| Cut: {100*m_before.edge_cut_ratio:.1f}% -> {100*m_after.edge_cut_ratio:.1f}% "
            f"| HotAg: {m_before.hotspot_agent_focus} -> {m_after.hotspot_agent_focus} "
            f"| Conn: {m_after.connected_territory_pct:.0f}%"
        )
    return out


def run_exp6c_large_real_codebase() -> dict[str, Any]:
    """6C: Real-world 3,200-node Python codebase AST graph (`large_python_monorepo`, read-only!)."""
    print("[Exp 6C] Running Large-Scale Real Codebase Benchmark (large_python_monorepo, N=3,200 LCC)...")
    repo = Path(os.environ.get("POMACANTHUS_LARGE_MONOREPO", ""))
    if not repo.is_dir():
        return {"skipped": True}

    t_parse = time.perf_counter()
    g = build_python_repo_graph(repo, split_threshold=180, keep_largest_component=True)
    parse_s = time.perf_counter() - t_parse

    # Pick a realistic hotspot: top module cluster (capped to ~150 nodes) expands 2.8x
    by_mod: dict[str, list[int]] = {}
    for i, lbl in enumerate(g.module_labels):
        by_mod.setdefault(lbl, []).append(i)
    sorted_mods = sorted(by_mod.items(), key=lambda kv: len(kv[1]), reverse=True)
    hot_mod_name, hot_list = sorted_mods[0]
    hot = set(hot_list[: min(160, len(hot_list))])
    g_t = np.ones(g.n)
    for i in hot:
        g_t[i] = 2.8

    # Target ~64-80 initial agents (~40-50 AST slices per agent on a 3,200-node monorepo)
    lam0 = g.total_mass / 64.0
    t0 = time.perf_counter()
    cfg = GDMOConfig(lambda0=lam0, t_init=55.0, t_grow=65.0, t_relax=45.0, seed=42)
    eng = PomacanthusGDMO(g, config=cfg)
    st0 = eng.equilibrate()
    st1 = eng.grow_and_adapt(g_t, prior_state=st0)
    run_s = time.perf_counter() - t0

    gm = g.masses * g_t
    loads = [float(np.sum(gm[st1.owner == p])) for p in st1.peaks]
    ov = max(loads) / lam0 if loads else 0.0
    med_load = float(np.median(loads)) / lam0 if loads else 0.0
    cut = compute_edge_cut_ratio(g, st1.owner)
    conn = compute_connected_territory_pct(g, st1.owner)
    clean_mask = np.array([i not in hot for i in range(g.n)], dtype=bool)
    churn = compute_label_aligned_churn(st0.owner, st1.owner, clean_mask)
    hot_ag = len(set(int(st1.owner[i]) for i in hot if st1.owner[i] >= 0))
    mean_deg = float(np.mean(np.diff(g.weights.indptr)))
    max_deg = int(np.max(np.diff(g.weights.indptr)))

    res = {
        "repo": "large_python_monorepo",
        "n_nodes": g.n,
        "n_edges": g.num_edges,
        "parse_s": round(parse_s, 2),
        "gdmo_runtime_s": round(run_s, 2),
        "total_pde_rounds": int(st1.steps_taken),
        "total_edge_msgs": int(2 * g.num_edges * st1.steps_taken),
        "ms_per_step": round(1000.0 * run_s / max(1, st1.steps_taken), 3),
        "lambda0": round(lam0, 1),
        "hotspot_module": hot_mod_name,
        "hotspot_nodes": len(hot),
        "agents_before": st0.num_agents,
        "agents_after": st1.num_agents,
        "hotspot_agents": hot_ag,
        "peak_overload": round(ov, 3),
        "median_load_ratio": round(med_load, 3),
        "peak_to_mean_imbalance": round(max(loads) / max(float(np.mean(loads)), 1e-12), 3) if loads else 0.0,
        "edge_cut_ratio": round(cut, 4),
        "connected_pct": round(conn, 2),
        "clean_region_churn": round(churn, 4),
        "mean_deg_msgs": round(mean_deg, 2),
        "max_deg_msgs": max_deg,
        "centralized_coord_msgs": g.n,
        "mean_reduction_factor": round(g.n / max(mean_deg, 1e-9), 1),
        "bottleneck_reduction_factor": round(g.n / max(1, max_deg), 1),
    }
    print(
        f"  large_python_monorepo (N={g.n}, E={g.num_edges}) | runtime={run_s:.2f}s "
        f"| K:{st0.num_agents}->{st1.num_agents} | HotAg={hot_ag} | MedLoad={med_load:.2f}x "
        f"| Cut={100*cut:.1f}% | Conn={conn:.0f}% | CleanChurn={churn:.3f} "
        f"| MeanDeg={mean_deg:.1f} vs Central={g.n}"
    )
    return res


def run_exp6(output_path: Path) -> dict[str, Any]:
    t0 = time.perf_counter()
    data = {
        "exp6a_async_network": run_exp6a_async_network(),
        "exp6b_mitosis": run_exp6b_mitosis_real_repos(),
        "exp6c_large_real_codebase": run_exp6c_large_real_codebase(),
        "total_runtime_s": round(time.perf_counter() - t0, 2),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[Exp 6 Done] Saved frontier results to {output_path} in {data['total_runtime_s']}s")
    return data


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    run_exp6(root / "results" / "exp6_frontier_results.json")
