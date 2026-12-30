"""Generate publication-grade vector PDF & 300-DPI PNG figures from benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Okabe-Ito / Nature-inspired colorblind-safe palette
COLORS = {
    "POMACANTHUS (GDMO)": "#0072B2",       # Deep ocean blue (emperor angelfish)
    "Static Spectral": "#999999",          # Neutral gray
    "Centralized Re-Sharder": "#E69F00",   # Amber gold
    "Incremental Local Split": "#56B4E9",  # Sky blue
    "Work-Stealing": "#D55E00",            # Vermilion
    "Static-Domain RD (NM10)": "#CC79A7",  # Magenta/purple
    "Angelfish v0.1 (Heuristic)": "#009E73", # Teal green
}

MARKERS = {
    "POMACANTHUS (GDMO)": "o",
    "Static Spectral": "s",
    "Centralized Re-Sharder": "^",
    "Incremental Local Split": "v",
    "Work-Stealing": "D",
    "Static-Domain RD (NM10)": "P",
    "Angelfish v0.1 (Heuristic)": "X",
}


def _configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linestyle": "--",
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
        }
    )


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf")
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    plt.close(fig)


def plot_fig1_morphogenesis(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 1: Spacetime morphogenesis (uniform growth forks + localized hotspot split + wavelength conservation)."""
    exp1 = data["experiment1_theory"]
    unif = exp1["ring_uniform_growth"]
    loc = exp1["ring_localized_hotspot"]

    u_unif = np.asarray(unif["u_spacetime"])
    u_loc = np.asarray(loc["u_spacetime"])
    g_hist = np.asarray(unif["g_history"])
    pk_hist = np.asarray(unif["peak_counts"])
    lam_hist = np.asarray(unif["wavelengths"])

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel A: Uniform domain growth spacetime u(x, t)
    im0 = axes[0].imshow(
        u_unif,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        vmin=-0.65,
        vmax=0.65,
        extent=[0, unif["n"] - 1, 0, len(u_unif) - 1],
    )
    axes[0].set_title("(a) Uniform Domain Growth ($g: 1.0 \\to 2.4$)")
    axes[0].set_xlabel("Ring Node Index $i$")
    axes[0].set_ylabel("Morphogenesis Time Step")
    axes[0].grid(False)
    cbar0 = fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.04)
    cbar0.set_label("Activator $u_i(t)$", fontsize=8)

    # Panel B: Localized hotspot spacetime u(x, t)
    im1 = axes[1].imshow(
        u_loc,
        aspect="auto",
        origin="lower",
        cmap="RdBu_r",
        vmin=-0.65,
        vmax=0.65,
        extent=[0, loc["n"] - 1, 0, len(u_loc) - 1],
    )
    hc = loc["hotspot_center"]
    axes[1].axvline(hc, color="#FFD700", linestyle="--", linewidth=1.2, alpha=0.9, label=f"Hotspot ($i={hc}$)")
    axes[1].set_title("(b) Localized Hotspot Split & Far-Field Stability")
    axes[1].set_xlabel("Ring Node Index $i$")
    axes[1].set_ylabel("Adaptation Time Step")
    axes[1].grid(False)
    axes[1].legend(loc="upper right", framealpha=0.85)
    cbar1 = fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.04)
    cbar1.set_label("Activator $u_i(t)$", fontsize=8)

    # Panel C: Active peaks K(g) and effective Riemannian wavelength (post-equilibration ramp)
    ax_l = axes[2]
    ax_r = ax_l.twinx()
    ax_r.spines["top"].set_visible(False)
    # Skip initial equilibration transient before g begins growing
    start_idx = next((idx for idx, gv in enumerate(g_hist) if gv > 1.0), 0)
    if start_idx > 0:
        start_idx -= 1  # include settled g=1.0 point right before growth
    g_p = g_hist[start_idx:]
    pk_p = pk_hist[start_idx:]
    lam_p = lam_hist[start_idx:]
    l1 = ax_l.step(g_p, pk_p, where="post", color="#0072B2", linewidth=2.2, label="Active Agents $K(g)$")
    l2 = ax_r.plot(g_p, lam_p, color="#D55E00", linewidth=1.8, linestyle="--", label="Riemannian $\\bar{\\lambda}(g)$")
    ax_l.set_title("(c) Emergent Forking & Wavelength Conservation")
    ax_l.set_xlabel("Uniform Metric Scale $g(t)$")
    ax_l.set_ylabel("Emergent Agent Peaks $K(g)$", color="#0072B2")
    ax_r.set_ylabel("Effective Wavelength $gN / K(g)$", color="#D55E00")
    ax_l.set_ylim(0, max(pk_p) * 1.18)
    ax_r.set_ylim(0, max(lam_p) * 1.55)
    lines = l1 + l2
    labels = [ln.get_label() for ln in lines]
    ax_l.legend(lines, labels, loc="upper left", framealpha=0.9)

    fig.tight_layout()
    _save(fig, out_dir, "fig1_morphogenesis_spacetime")


def plot_fig2_spectral_theory(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 2: Turing dispersion passband + Courant-Fischer compression + universal spectral ceiling."""
    exp1 = data["experiment1_theory"]
    sc = exp1["sbm_spectral_compression"]
    skew = exp1["mass_skew_ceiling"]

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))

    # Panel A: Dispersion curve & eigenvalue compression
    mu_g = np.asarray(sc["mu_grid"])
    sig_g = np.asarray(sc["sigma_grid"])
    ev_b = np.asarray(sc["evals_before"])
    ev_a = np.asarray(sc["evals_after"])

    ax = axes[0]
    ax.axvspan(sc["mu_minus"], sc["mu_plus"], color="#0072B2", alpha=0.14, label=f"Turing Passband $[{sc['mu_minus']:.2f}, {sc['mu_plus']:.2f}]$")
    ax.axhline(0.0, color="#333333", linewidth=0.9)
    ax.plot(mu_g, sig_g, color="#0072B2", linewidth=2.0, label="Dispersion $\\mathrm{Re}\\,\\sigma(\\mu)$")
    ax.axvline(sc["mu_star"], color="#0072B2", linestyle=":", linewidth=1.2, label=f"Peak Mode $\\mu^*={sc['mu_star']:.2f}$")

    # Rug plots of graph eigenvalues before/after hotspot growth
    ax.scatter(ev_b, np.full_like(ev_b, -0.028), marker="|", s=55, color="#777777", alpha=0.85, label="Eigenvalues $g=1$ (initial)")
    ax.scatter(ev_a, np.full_like(ev_a, -0.052), marker="|", s=55, color="#D55E00", alpha=0.85, label="Eigenvalues $g_{\\mathrm{hot}}=3$ (compressed)")
    ax.set_xlim(0.0, 1.85)
    ax.set_ylim(-0.075, max(sig_g) * 1.35)
    ax.set_title("(a) Dispersion Relation & Courant-Fischer Compression")
    ax.set_xlabel("Laplace-Beltrami Eigenvalue $\\mu_k$")
    ax.set_ylabel("Linear Growth Rate $\\mathrm{Re}\\,\\sigma(\\mu)$")
    ax.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    # Panel B: Universal spectral ceiling across 6 orders of magnitude mass skew
    ax2 = axes[1]
    ratios = [r["mass_ratio"] for r in skew]
    mu_maxs = [r["mu_max"] for r in skew]
    ax2.semilogx(ratios, mu_maxs, marker="o", linewidth=2.0, color="#0072B2", label="Empirical $\\mu_{\\max}(\\Delta_{g})$ (BA Scale-Free)")
    ax2.axhline(2.0, color="#D55E00", linestyle="--", linewidth=1.8, label="Theorem 1 Sharp Ceiling ($\\mu_{\\max} \\leq 2.0$)")
    ax2.set_ylim(0.0, 2.35)
    ax2.set_title("(b) Graph-Independent Spectral Bound Under Mass Skew")
    ax2.set_xlabel("Vertex Mass Skew Ratio $\\max_i m_i / \\min_i m_i$")
    ax2.set_ylabel("Maximum Eigenvalue $\\mu_{\\max}$")
    ax2.legend(loc="lower right", framealpha=0.92)

    fig.tight_layout()
    _save(fig, out_dir, "fig2_spectral_theory")


def plot_fig3_hotspot_benchmarks(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 3: Dynamic hotspot multi-topology benchmark across all 6 protocols."""
    exp2 = data["experiment2_hotspots"]
    scenarios = [
        ("sbm_single_hotspot", "SBM Single\nHotspot"),
        ("sbm_dual_hotspot", "SBM Dual\nHotspots"),
        ("scalefree_hub_hotspot", "Scale-Free\nHub Mesh"),
        ("hierarchical_tree_hotspot", "Hierarchical\nTree DAG"),
    ]
    proto_order = [
        "POMACANTHUS (GDMO)",
        "Centralized Re-Sharder",
        "Incremental Local Split",
        "Work-Stealing",
        "Static Spectral",
        "Static-Domain RD (NM10)",
        "Angelfish v0.1 (Heuristic)",
    ]

    def lookup(sc_key: str, proto: str) -> dict[str, Any]:
        for row in exp2[sc_key]["results"]:
            if row["protocol"] == proto:
                return row
        raise KeyError(f"Missing {proto} in {sc_key}")

    fig, axes = plt.subplots(2, 2, figsize=(11.6, 7.6))

    # Panel A: Pareto scatter (Overload vs Edge Cut Ratio) on SBM Dual Hotspot
    ax = axes[0, 0]
    for proto in proto_order:
        r = lookup("sbm_dual_hotspot", proto)
        x = r["edge_cut_ratio_mean"]
        y = r["peak_overload_ratio_mean"]
        xe = r["edge_cut_ratio_std"]
        ye = r["peak_overload_ratio_std"]
        sz = 130 if proto == "POMACANTHUS (GDMO)" else 75
        ax.errorbar(
            x, y, xerr=xe, yerr=ye,
            fmt=MARKERS[proto], color=COLORS[proto], markersize=9 if proto == "POMACANTHUS (GDMO)" else 7,
            capsize=3, linewidth=1.4, label=proto, zorder=5 if proto == "POMACANTHUS (GDMO)" else 3,
        )
    ax.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0, label="Target Budget $\\lambda_0$")
    ax.set_title("(a) Quality-Locality Pareto Frontier (SBM Dual Hotspots)")
    ax.set_xlabel("Cross-Agent Edge Cut Ratio (Lower = Fewer Conflicts)")
    ax.set_ylabel("Peak Overload Ratio $\\max M(B_k)/\\lambda_0$ (Lower = Better)")
    ax.legend(loc="upper right", fontsize=7.3, framealpha=0.92)

    # Panel B: Clean-Region Churn across all 4 topologies
    ax = axes[0, 1]
    x_pos = np.arange(len(scenarios))
    width = 0.115
    for p_idx, proto in enumerate(proto_order):
        vals = [lookup(sk, proto)["clean_region_churn_mean"] for sk, _ in scenarios]
        errs = [lookup(sk, proto)["clean_region_churn_std"] for sk, _ in scenarios]
        offset = (p_idx - (len(proto_order) - 1) / 2.0) * width
        ax.bar(
            x_pos + offset, vals, width, yerr=errs, capsize=2,
            color=COLORS[proto], label=proto, alpha=0.92,
            edgecolor="#111111" if proto == "POMACANTHUS (GDMO)" else "none",
            linewidth=0.9,
        )
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in scenarios])
    ax.set_ylabel("Clean-Region Churn (Lower = Better)")
    ax.set_title("(b) Context Stability on Unchanged Regions")

    # Panel C: Peak Overload Ratio across all 4 topologies
    ax = axes[1, 0]
    for p_idx, proto in enumerate(proto_order):
        vals = [lookup(sk, proto)["peak_overload_ratio_mean"] for sk, _ in scenarios]
        errs = [lookup(sk, proto)["peak_overload_ratio_std"] for sk, _ in scenarios]
        offset = (p_idx - (len(proto_order) - 1) / 2.0) * width
        ax.bar(
            x_pos + offset, vals, width, yerr=errs, capsize=2,
            color=COLORS[proto], label=proto, alpha=0.92,
            edgecolor="#111111" if proto == "POMACANTHUS (GDMO)" else "none",
            linewidth=0.9,
        )
    ax.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
    ax.set_xticks(x_pos)
    ax.set_xticklabels([lbl for _, lbl in scenarios])
    ax.set_ylabel("Peak Overload Ratio (Lower = Better)")
    ax.set_title("(c) Hotspot Load Mitigation Across Topologies")

    # Panel D: Territory Connectedness (%) & Edge Cut Ratio summary (average across 4 topologies)
    ax = axes[1, 1]
    short_names = ["GDMO\n(Ours)", "Central.\nRe-Shard", "Incr.\nLocal", "Work-\nStealing", "Static\nSpectral", "Static RD\n(NM10)", "Angelfish\nv0.1"]
    conn_means = [
        float(np.mean([lookup(sk, p)["connected_territory_pct_mean"] for sk, _ in scenarios]))
        for p in proto_order
    ]
    bars = ax.bar(
        np.arange(len(proto_order)),
        conn_means,
        color=[COLORS[p] for p in proto_order],
        alpha=0.92,
        edgecolor=["#111111" if p == "POMACANTHUS (GDMO)" else "none" for p in proto_order],
        linewidth=1.1,
    )
    for bar, val in zip(bars, conn_means):
        ax.text(bar.get_x() + bar.get_width() / 2.0, val + 1.5, f"{val:.1f}%", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, 115)
    ax.set_xticks(np.arange(len(proto_order)))
    ax.set_xticklabels(short_names)
    ax.set_ylabel("Connected Territories (%)")
    ax.set_title("(d) Structural Coherence (Mean Across All Topologies)")

    fig.tight_layout()
    _save(fig, out_dir, "fig3_hotspot_benchmarks")


def plot_fig4_healing_and_scaling(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 4: Mid-flight agent crash self-healing + O(deg) vs O(N) scaling."""
    exp3 = data["experiment3_healing"]
    exp4 = data["experiment4_scaling"]["scaling_rows"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel A: Two-stage Crash Self-Healing (Coverage + Autonomous Peak Regeneration on SBM-96)
    ax = axes[0]
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    c25 = exp3["sbm_96"]["kill_25pct"]
    c40 = exp3["sbm_96"]["kill_40pct"]
    rounds40 = np.arange(len(c40["gdmo_coverage_curve"]))
    l1 = ax.plot(rounds40, [100 * x for x in c40["gdmo_coverage_curve"]], color="#0072B2", linewidth=2.2, label="GDMO Coverage (40% kill)")
    l2 = ax.axhline(100 * c40["static_spectral_stuck_coverage"], color="#777777", linestyle="--", linewidth=1.4, label="Static Spectral (40% kill)")
    l3 = ax.axhline(0.0, color="#E69F00", linestyle=":", linewidth=1.5, label="Centralized (Coord Crash)")
    l4 = ax_r.step(rounds40, c40["gdmo_agent_count_curve"], where="post", color="#009E73", linewidth=1.9, linestyle="-.", label="GDMO Active Agents $K(t)$")
    ax.set_ylim(-6, 112)
    ax_r.set_ylim(0, max(c40["gdmo_agent_count_curve"]) + 3)
    ax.set_xlim(0, len(rounds40) - 1)
    ax.set_title("(a) 2-Stage Crash Self-Healing (SBM-96, 40% Kill)")
    ax.set_xlabel("Decentralized Recovery Epoch")
    ax.set_ylabel("Alive Task Coverage (%)", color="#0072B2")
    ax_r.set_ylabel("Active Agents $K(t)$", color="#009E73")
    lines = l1 + [l2, l3] + l4
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower right", fontsize=6.9, framealpha=0.93)

    # Panel B: Coordination Messages / Node vs N (log-log)
    ax = axes[1]
    ns = [r["n"] for r in exp4]
    gdmo_max = [r["gdmo_max_msgs_per_node_round"] for r in exp4]
    gdmo_mean = [r["gdmo_mean_msgs_per_node_round"] for r in exp4]
    cent_msgs = [r["centralized_coord_msgs_round"] for r in exp4]
    ax.loglog(ns, cent_msgs, marker="^", color="#E69F00", linewidth=2.0, label="Centralized Coordinator $O(N)$")
    ax.loglog(ns, gdmo_max, marker="o", color="#0072B2", linewidth=2.2, label="GDMO Max Node Degree $O(\\Delta)$")
    ax.loglog(ns, gdmo_mean, marker="s", color="#56B4E9", linewidth=1.6, linestyle="--", label="GDMO Mean Degree")
    ax.set_title("(b) Per-Node Coordination Bottleneck")
    ax.set_xlabel("Task Graph Size $N = |V|$")
    ax.set_ylabel("Messages / Node / Round")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    # Panel C: Runtime Scaling (GDMO O(|E|) vs Centralized O(N^3) spectral)
    ax = axes[2]
    gdmo_t = [r["gdmo_total_s"] for r in exp4]
    cent_ns = [r["n"] for r in exp4 if r["centralized_reshard_s"] is not None]
    cent_t = [r["centralized_reshard_s"] for r in exp4 if r["centralized_reshard_s"] is not None]
    ax.plot(ns, gdmo_t, marker="o", color="#0072B2", linewidth=2.2, label="GDMO Full Adaptation $O(|E|)$")
    ax.plot(cent_ns, cent_t, marker="^", color="#E69F00", linewidth=2.0, linestyle="--", label="Centralized Spectral $O(N^3)$")
    ax.set_title("(c) Adaptation Wall-Clock Scaling")
    ax.set_xlabel("Task Graph Size $N = |V|$")
    ax.set_ylabel("Wall-Clock Runtime (s)")
    ax.legend(loc="upper left", fontsize=7.5, framealpha=0.92)

    fig.tight_layout()
    _save(fig, out_dir, "fig4_healing_and_scaling")


def plot_fig5_real_repos(data: dict[str, Any], out_dir: Path) -> None:
    """Fig 5: Real Python codebase AST graph benchmark (read-only)."""
    exp5 = data["experiment5_real_repos"]
    repos = list(exp5.keys())
    if not repos:
        return
    short_repos = [
        r.replace("trajectorygate-compaction-guard-workspace", "trajectorygate")
        for r in repos
    ]
    focus_protos = [
        "POMACANTHUS (GDMO)",
        "Static Spectral",
        "Centralized Re-Sharder",
        "Work-Stealing",
        "Static-Domain RD (NM10)",
    ]

    def get_metric(repo: str, proto: str, key: str) -> float:
        for row in exp5[repo]["results"]:
            if row["protocol"] == proto:
                return float(row[key])
        return 0.0

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))
    x = np.arange(len(repos))
    w = 0.16

    for ax_idx, (metric_key, title, ylabel) in enumerate(
        [
            ("peak_overload_ratio", "(a) Peak Overload Ratio", "Max Load / $\\lambda_0$ (Lower = Better)"),
            ("edge_cut_ratio", "(b) Dependency Edge Cut Ratio", "Weighted Cut Ratio (Lower = Better)"),
            ("clean_region_churn", "(c) Clean-Module Churn", "Churn Rate (Lower = Better)"),
        ]
    ):
        ax = axes[ax_idx]
        for p_idx, proto in enumerate(focus_protos):
            vals = [get_metric(r, proto, metric_key) for r in repos]
            off = (p_idx - (len(focus_protos) - 1) / 2.0) * w
            ax.bar(
                x + off, vals, w, color=COLORS[proto], label=proto, alpha=0.92,
                edgecolor="#111111" if proto == "POMACANTHUS (GDMO)" else "none",
                linewidth=0.9,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(
            [f"{sr}\n($N$={exp5[r]['n_nodes']})" for r, sr in zip(repos, short_repos)],
            fontsize=7.8,
        )
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if ax_idx == 0:
            ax.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
            ax.legend(loc="upper right", fontsize=6.8, framealpha=0.92)

    fig.tight_layout()
    _save(fig, out_dir, "fig5_real_repos")


def plot_fig6_frontier(exp6_path: Path, out_dir: Path) -> None:
    """Fig 6: Theorem 6 Async Flux-Ledger CRDT under 0-45% packet loss + Conservative Cell Mitosis."""
    if not exp6_path.is_file():
        return
    e6 = json.loads(exp6_path.read_text(encoding="utf-8"))
    sweep = e6["exp6a_async_network"]["drop_sweep"]
    mit = e6["exp6b_mitosis"]

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.6))

    # Panel A: Log-scale conservation error vs packet drop rate (CRDT vs Naive Async)
    ax = axes[0]
    drops = [100 * r["drop_prob"] for r in sweep]
    crdt_err = [max(1e-16, r["flux_ledger_max_inflight_rel_err"]) for r in sweep]
    naive_err = [max(1e-16, r["naive_async_mass_drift"]) for r in sweep]
    ax.semilogy(drops, naive_err, marker="^", color="#D55E00", linewidth=2.0, linestyle="--", label="Naive Async Stencil (Mass Leak)")
    ax.semilogy(drops, crdt_err, marker="o", color="#0072B2", linewidth=2.3, label="GDMO Flux-Ledger CRDT (Thm. 5)")
    ax.axhline(1e-15, color="#009E73", linestyle=":", linewidth=1.1, label="IEEE-754 Machine Precision")
    ax.set_ylim(1e-17, 1.0)
    ax.set_title("(a) Async Conservation vs. Packet Loss")
    ax.set_xlabel("Transient Packet Drop Rate (%)")
    ax.set_ylabel("Relative Mass Conservation Error")
    ax.legend(loc="center right", fontsize=7.2, framealpha=0.92)

    # Panel B: Async Reactive Morphogenesis Quality across 0%-45% packet drops
    ax2 = axes[1]
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ovs = [r["async_peak_overload"] for r in sweep]
    conns = [r["async_connected_pct"] for r in sweep]
    l1 = ax2.plot(drops, ovs, marker="o", color="#0072B2", linewidth=2.1, label="Async Peak Overload Ratio")
    l2 = ax2_r.plot(drops, conns, marker="s", color="#009E73", linewidth=1.9, linestyle="-.", label="Connected Territories (%)")
    ax2.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
    ax2.set_ylim(0.5, max(ovs) * 1.35)
    ax2_r.set_ylim(0, 115)
    ax2.set_title("(b) Async Morphogenesis Under 0–45% Loss")
    ax2.set_xlabel("Transient Packet Drop Rate (%)")
    ax2.set_ylabel("Peak Overload Ratio", color="#0072B2")
    ax2_r.set_ylabel("Connected Territories (%)", color="#009E73")
    lines = l1 + l2
    ax2.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=7.2, framealpha=0.92)

    # Panel C: Conservative Cell Mitosis on Coarse-Atomic Real Repositories
    ax3 = axes[2]
    repos = list(mit.keys())
    short = [r.replace("trajectorygate-compaction-guard-workspace", "trajectorygate") for r in repos]
    before_ov = [mit[r]["metric_only"]["peak_overload_ratio"] for r in repos]
    after_ov = [mit[r]["with_mitosis"]["peak_overload_ratio"] for r in repos]
    x = np.arange(len(repos))
    w = 0.34
    b1 = ax3.bar(x - w / 2, before_ov, w, color="#999999", alpha=0.9, label="GDMO (Metric Only)")
    b2 = ax3.bar(x + w / 2, after_ov, w, color="#0072B2", edgecolor="#111111", linewidth=1.0, label="GDMO + Online Mitosis")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2, h + 0.12, f"{h:.2f}x", ha="center", va="bottom", fontsize=8)
    ax3.axhline(1.0, color="#444444", linestyle=":", linewidth=1.0)
    ax3.set_ylim(0, max(before_ov) * 1.25)
    ax3.set_xticks(x)
    ax3.set_xticklabels(
        [f"{sr}\n($N$:{mit[r]['n_before']}$\\to${mit[r]['n_after_mitosis']})" for sr, r in zip(short, repos)],
        fontsize=8.2,
    )
    ax3.set_title("(c) Conservative Cell Mitosis on Real Repos")
    ax3.set_ylabel("Peak Overload Ratio (Lower = Better)")
    ax3.legend(loc="upper right", fontsize=7.5, framealpha=0.92)

    fig.tight_layout()
    _save(fig, out_dir, "fig6_async_and_mitosis")


def generate_all_figures(results_path: Path, out_dir: Path) -> list[Path]:
    _configure_style()
    data = json.loads(results_path.read_text(encoding="utf-8"))
    plot_fig1_morphogenesis(data, out_dir)
    plot_fig2_spectral_theory(data, out_dir)
    plot_fig3_hotspot_benchmarks(data, out_dir)
    plot_fig4_healing_and_scaling(data, out_dir)
    plot_fig5_real_repos(data, out_dir)
    plot_fig6_frontier(results_path.parent / "exp6_frontier_results.json", out_dir)
    generated = sorted(out_dir.glob("fig*.png"))
    print(f"[Figures] Generated {len(generated)} figure pairs (PDF + PNG) in {out_dir}")
    return generated


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    generate_all_figures(root / "results" / "benchmark_results.json", root / "paper" / "figures")
