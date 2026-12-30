"""Automated tests for Theorem 6 (Async Flux-Ledger CRDT), Mitosis, and Lean 4 kernel proofs."""

from __future__ import annotations
import os

import asyncio
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from pomacanthus.async_protocol import (
    AsyncFluxLedgerSwarm,
    NaiveAsyncPDESwarm,
    evaluate_async_morphogenesis,
    run_live_asyncio_actor_demo,
)
from pomacanthus.engine import GDMOConfig, PomacanthusGDMO
from pomacanthus.graph import build_python_repo_graph, make_modular_sbm_graph
from pomacanthus.metrics import compute_connected_territory_pct
from pomacanthus.mitosis import apply_conservative_mitosis


def test_theorem6_async_flux_ledger_exact_conservation_under_40pct_packet_loss() -> None:
    """Theorem 6: Vertex + in-flight mass conserved to <1e-13 even at 40% drops + duplicates + reordering."""
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=10, seed=42)
    g_target = np.ones(graph.n)
    g_target[:10] = 3.0

    swarm = AsyncFluxLedgerSwarm(
        graph,
        config=GDMOConfig(lambda0=1200.0, seed=42),
        drop_prob=0.40,
        dup_prob=0.15,
        max_delay=6,
        seed=42,
    )
    rng = np.random.default_rng(7)
    u_init = rng.uniform(0.3, 1.8, size=graph.n)
    for i, nd in enumerate(swarm.nodes):
        nd.u = float(u_init[i])
        for nb in nd.peer_cache:
            nd.peer_cache[nb] = (float(u_init[nb]), 0.0, 1.0)

    res = swarm.run_async_ticks(80, g_target, pure_diffusion=True, quiesce_flush=True)
    assert res["packets_dropped"] > 100
    assert res["packets_duplicated"] > 20
    assert res["max_instantaneous_rel_error"] < 1e-13
    assert res["final_total_rel_error"] < 1e-13
    assert res["final_vertex_rel_error"] < 1e-13

    # Contrast: Naive async PDE without flux ledgers leaks significant mass under identical drops!
    naive = NaiveAsyncPDESwarm(
        graph, passband=swarm.passband, dt=swarm.dt, drop_prob=0.40, max_delay=6, seed=42
    )
    naive.u = u_init.copy()
    for i in range(graph.n):
        for nb in naive._cache[i]:
            naive._cache[i][nb] = (float(u_init[nb]), 1.0)
    drift = naive.run_pure_diffusion_drift(80, g_target)
    assert drift > 1e-3  # Orders of magnitude worse than <1e-13!


def test_theorem6_live_asyncio_concurrent_actors_conservation() -> None:
    """Real concurrent Python asyncio coroutines per node preserve exact conservation under 25% drops."""
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=8, seed=19)
    g_target = np.ones(graph.n)
    g_target[:8] = 2.8
    out = asyncio.run(run_live_asyncio_actor_demo(graph, g_target, lambda0=1000.0, drop_prob=0.25, seed=19))
    assert out["mid_flight_conservation_rel_error"] < 1e-13
    assert out["post_quiesce_vertex_rel_error"] < 1e-13
    assert out["packets_dropped"] > 0


def test_theorem6_async_reactive_morphogenesis_under_30pct_drops() -> None:
    """Full reactive hotspot morphogenesis works asynchronously under 30% packet drops."""
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=12, seed=42)
    g_target = np.ones(graph.n)
    g_target[:12] = 3.0
    res = evaluate_async_morphogenesis(
        graph, g_target, lambda0=1400.0, hotspot=set(range(12)), drop_prob=0.30, max_delay=4, seed=42
    )
    assert res["async_connected_pct"] == pytest.approx(100.0)
    assert res["async_agents"] >= 4
    assert res["flux_ledger_max_inflight_rel_err"] < 1e-13
    assert res["flux_ledger_post_quiesce_rel_err"] < 1e-13


def test_conservative_graph_mitosis_resolves_coarse_atomic_overload() -> None:
    """Graph mitosis preserves exact total mass and resolves 2-slice atomic hotspot floor."""
    repo = Path(os.environ.get("POMACANTHUS_BENCH_REPO", str(Path(__file__).resolve().parents[2] / "angelfish-swarm")))
    if not repo.is_dir():
        pytest.skip("angelfish-swarm repo not present")
    g = build_python_repo_graph(repo, keep_largest_component=True)
    hot = {i for i, nid in enumerate(g.node_ids) if "pde.py" in nid}
    g_t = np.ones(g.n)
    for i in hot:
        g_t[i] = 2.8
    lam0 = g.total_mass / 5.0
    orig_total_grown = float(np.sum(g.masses * g_t))

    # Baseline without mitosis
    eng0 = PomacanthusGDMO(g, config=GDMOConfig(lambda0=lam0, seed=42))
    s0_b = eng0.equilibrate()
    s1_b = eng0.grow_and_adapt(g_t, prior_state=s0_b)
    gm0 = g.masses * g_t
    ov_before = max(float(np.sum(gm0[s1_b.owner == p])) for p in s1_b.peaks) / lam0

    mit = apply_conservative_mitosis(g, g_t, lambda0=lam0, hotspot_nodes=hot, mitosis_threshold=0.55)
    assert mit.divisions_performed >= 4
    assert float(np.sum(mit.graph.masses * mit.g_target)) == pytest.approx(orig_total_grown, rel=1e-13)

    eng = PomacanthusGDMO(mit.graph, config=GDMOConfig(lambda0=lam0, seed=42))
    st0 = eng.equilibrate()
    st1 = eng.grow_and_adapt(mit.g_target, prior_state=st0)
    gm = mit.graph.masses * mit.g_target
    ov = max(float(np.sum(gm[st1.owner == p])) for p in st1.peaks) / lam0
    assert compute_connected_territory_pct(mit.graph, st1.owner) == pytest.approx(100.0)
    # Mitosis shatters the 2-slice atomic overload floor (>40% reduction in peak overload!)
    assert ov < 0.65 * ov_before


def test_lean4_kernel_zero_sorry_compilation() -> None:
    """Verify Lean 4 kernel compiles PomacanthusCore.lean with exit code 0 and ZERO sorryAx."""
    lean_bin = Path.home() / ".elan" / "bin" / "lean"
    if not lean_bin.is_file():
        found = shutil.which("lean")
        if not found:
            pytest.skip("Lean 4 not installed on host")
        lean_bin = Path(found)
    proof_file = Path(__file__).resolve().parents[1] / "proofs" / "lean4" / "PomacanthusCore.lean"
    proc = subprocess.run(
        [str(lean_bin), str(proof_file)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert proc.returncode == 0, f"Lean 4 verification failed:\n{proc.stdout}\n{proc.stderr}"
    assert "sorryAx" not in proc.stdout
    assert "conductance_factors_symm" in proc.stdout
    assert "cauchy_schwarz_edge_core" in proc.stdout
    assert "exact_reynolds_conservation" in proc.stdout
    assert "invariant_box_all_four_faces" in proc.stdout
    assert "async_recv_guarded_conserves" in proc.stdout
