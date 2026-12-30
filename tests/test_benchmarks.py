"""Sanity and regression tests for baselines and metrics."""

from __future__ import annotations

import numpy as np
import pytest

from pomacanthus.baselines import (
    run_centralized_resharder,
    run_heuristic_v01_angelfish,
    run_incremental_local_resplitter,
    run_static_domain_rd,
    run_static_spectral,
    run_work_stealing,
)
from pomacanthus.engine import GDMOConfig, PomacanthusGDMO
from pomacanthus.graph import make_modular_sbm_graph
from pomacanthus.metrics import evaluate_orchestration


def test_all_six_protocols_run_cleanly_on_sbm() -> None:
    graph = make_modular_sbm_graph(num_modules=4, nodes_per_module=12, seed=42)
    lambda0 = 1500.0
    hotspot = set(range(12))
    g_target = np.ones(graph.n)
    g_target[:12] = 3.0

    # GDMO
    cfg = GDMOConfig(lambda0=lambda0, t_init=70.0, t_grow=70.0, t_relax=50.0)
    eng = PomacanthusGDMO(graph, config=cfg)
    st0 = eng.equilibrate()
    st1 = eng.grow_and_adapt(g_target, prior_state=st0)
    max_deg = float(np.max(np.diff(graph.weights.indptr)))
    m_gdmo = evaluate_orchestration(
        "POMACANTHUS (GDMO)",
        graph,
        g_target,
        lambda0,
        st0.owner,
        st1.owner,
        hotspot,
        max_deg,
        is_decentralized=True,
        has_spof=False,
    )
    assert m_gdmo.connected_territory_pct == pytest.approx(100.0)
    assert m_gdmo.peak_overload_ratio < 3.5

    # All 6 baselines
    runs = [
        run_static_spectral(graph, g_target, lambda0),
        run_centralized_resharder(graph, g_target, lambda0),
        run_incremental_local_resplitter(graph, g_target, lambda0),
        run_work_stealing(graph, g_target, lambda0),
        run_static_domain_rd(graph, g_target, lambda0, config=cfg),
        run_heuristic_v01_angelfish(graph, g_target, lambda0),
    ]
    for r in runs:
        m = evaluate_orchestration(
            r.protocol,
            graph,
            g_target,
            lambda0,
            r.owner_before,
            r.owner_after,
            hotspot,
            r.coord_messages_per_node,
            r.is_decentralized,
            r.has_spof,
        )
        assert m.num_agents_after >= 2
        assert 0.0 <= m.edge_cut_ratio <= 1.0
        assert 0.0 <= m.clean_region_churn <= 1.0
