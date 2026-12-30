"""Print full experimental summary and verified LaTeX table fragments from benchmark_results.json."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    d = json.loads((root / "results" / "benchmark_results.json").read_text(encoding="utf-8"))

    print("=== EXP 1: THEORY ===")
    e1 = d["experiment1_theory"]
    print(f"Conservation max rel err : {e1['conservation_max_rel_error']:.3e}")
    print(f"Conservation mean rel err: {e1['conservation_mean_rel_error']:.3e}")
    print("Mass skew ceiling:", e1["mass_skew_ceiling"])
    u_g = e1["ring_uniform_growth"]
    print(
        f"Ring uniform growth (g: {u_g['g_history'][0]}->{u_g['g_history'][-1]}): "
        f"peaks {u_g['peak_counts'][0]} -> {u_g['peak_counts'][-1]}, "
        f"max_peaks={max(u_g['peak_counts'])}, "
        f"lambda range=[{min(u_g['wavelengths']):.2f}, {max(u_g['wavelengths']):.2f}]"
    )
    loc = e1["ring_localized_hotspot"]
    print(f"Ring localized hotspot (center={loc['hotspot_center']}): {loc['peaks_before']} -> {loc['peaks_after']}")
    sc = e1["sbm_spectral_compression"]
    print(
        f"SBM passband: rho_crit={sc['rho_crit']}, rho={sc['rho']}, "
        f"band=[{sc['mu_minus']}, {sc['mu_plus']}], mu*={sc['mu_star']}"
    )

    print("\n=== EXP 2: DYNAMIC HOTSPOTS (5-seed mean +/- std) ===")
    for sk, sc_data in d["experiment2_hotspots"].items():
        print(f"\n-- {sk}: {sc_data['description']} --")
        print(f"{'Protocol':<28} | {'K0->K1':<10} | {'PeakOv':<12} | {'Cut%':<11} | {'Conn%':<6} | {'ClChurn':<11} | {'HotAg':<5} | {'Msg/N':<6}")
        for r in sc_data["results"]:
            print(
                f"{r['protocol']:<28} | "
                f"{r['num_agents_before_mean']:4.1f}->{r['num_agents_after_mean']:<4.1f} | "
                f"{r['peak_overload_ratio_mean']:.2f}+/-{r['peak_overload_ratio_std']:.2f}  | "
                f"{100*r['edge_cut_ratio_mean']:4.1f}+/-{100*r['edge_cut_ratio_std']:<4.1f} | "
                f"{r['connected_territory_pct_mean']:<6.1f} | "
                f"{r['clean_region_churn_mean']:.3f}+/-{r['clean_region_churn_std']:.2f} | "
                f"{r['hotspot_agent_focus_mean']:<5.1f} | "
                f"{r['coord_messages_per_node_mean']:<6.1f}"
            )

    print("\n=== EXP 3: SELF-HEALING ===")
    for k, v in d["experiment3_healing"].items():
        for fk, fv in v.items():
            print(
                f"{k} {fk}: K={fv['agents_before']} kill={fv['agents_killed']} -> K_heal={fv['agents_after_heal']} "
                f"(new={fv['newly_nucleated']}) | cov {fv['gdmo_initial_coverage']:.3f}->{fv['gdmo_final_coverage']:.3f} "
                f"(round={fv['gdmo_healed_round']}) | static_stuck={fv['static_spectral_stuck_coverage']:.3f}"
            )

    print("\n=== EXP 4: SCALING ===")
    for r in d["experiment4_scaling"]["scaling_rows"]:
        print(r)

    print("\n=== EXP 5: REAL REPOS ===")
    for repo, info in d["experiment5_real_repos"].items():
        print(f"\n-- {repo} (N={info['n_nodes']}, E={info['n_edges']}, hot={info['hotspot_count']}) --")
        for r in info["results"]:
            print(
                f"{r['protocol']:<28} | K:{r['num_agents_before']:2d}->{r['num_agents_after']:2d} | "
                f"Ov:{r['peak_overload_ratio']:5.2f} | Cut:{100*r['edge_cut_ratio']:4.1f}% | "
                f"Conn:{r['connected_territory_pct']:5.1f}% | ClChurn:{r['clean_region_churn']:.3f} | HotAg:{r['hotspot_agent_focus']}"
            )


if __name__ == "__main__":
    main()
