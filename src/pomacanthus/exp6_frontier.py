"""Experiment 6: Frontier Stress Tests — Async Packet-Loss CRDT, Cell Mitosis & 3,200-Node Real Codebase."""

from __future__ import annotations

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
    scratch = Path("/home/jacob/.gemini/antigravity/scratch")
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

        # With conservative mitosis (0.55*lambda0 threshold ensures >=4 daughter cells per heavy hotspot)
        mit = apply_conservative_mitosis(g, g_t, lambda0=lam0, hotspot_nodes=hot, mitosis_threshold=0.55)
        eng1 = PomacanthusGDMO(mit.graph, config=GDMOConfig(lambda0=lam0, seed=42))
        s0_m = eng1.equilibrate()
        s1_m = eng1.grow_and_adapt(mit.g_target, prior_state=s0_m)
        m_after = evaluate_orchestration(
            "GDMO + Mitosis",
            mit.graph, mit.g_target, lam0, s0_m.owner, s1_m.owner, mit.hotspot_nodes,
            float(np.max(np.diff(mit.graph.weights.indptr))), True, False,
        )
        mass_err = abs(
            float(np.sum(mit.graph.masses * mit.g_target)) - float(np.sum(g.masses * g_t))
        ) / float(np.sum(g.masses * g_t))
        out[repo_name] = {
            "n_before": g.n,
            "n_after_mitosis": mit.graph.n,
            "divisions": mit.divisions_performed,
            "mitosis_mass_rel_error": mass_err,
            "metric_only": m_before.to_dict(),
            "with_mitosis": m_after.to_dict(),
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
    """6C: Real-world 3,200-node Python codebase AST graph (`openai_bounty_lab`, read-only!)."""
    print("[Exp 6C] Running Large-Scale Real Codebase Benchmark (openai_bounty_lab, N=3,200 LCC)...")
    repo = Path("/home/jacob/.gemini/antigravity/scratch/openai_bounty_lab")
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
        "repo": "openai_bounty_lab",
        "n_nodes": g.n,
        "n_edges": g.num_edges,
        "parse_s": round(parse_s, 2),
        "gdmo_runtime_s": round(run_s, 2),
        "ms_per_step": round(1000.0 * run_s / max(1, st1.steps_taken), 3),
        "lambda0": round(lam0, 1),
        "hotspot_module": hot_mod_name,
        "hotspot_nodes": len(hot),
        "agents_before": st0.num_agents,
        "agents_after": st1.num_agents,
        "hotspot_agents": hot_ag,
        "peak_overload": round(ov, 3),
        "median_load_ratio": round(med_load, 3),
        "edge_cut_ratio": round(cut, 4),
        "connected_pct": round(conn, 2),
        "clean_region_churn": round(churn, 4),
        "mean_deg_msgs": round(mean_deg, 2),
        "max_deg_msgs": max_deg,
        "centralized_coord_msgs": g.n,
        "bottleneck_reduction_factor": round(g.n / max(1, max_deg), 1),
    }
    print(
        f"  openai_bounty_lab (N={g.n}, E={g.num_edges}) | runtime={run_s:.2f}s "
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
