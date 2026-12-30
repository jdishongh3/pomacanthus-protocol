# Upgrading `angelfish-swarm` v0.1 to POMACANTHUS GDMO (v0.2 Blueprint)

**Author:** Jacob Dishongh

This document specifies the exact drop-in replacement path from the v0.1 heuristic PDE engine (`angelfish_swarm/pde.py`) to the theorem-backed **POMACANTHUS GDMO** kernel (`pomacanthus/operators.py` + `pomacanthus/engine.py`).

## Side-by-Side Comparison

| Component | `angelfish-swarm` v0.1 (`pde.py`) | POMACANTHUS GDMO v0.2 (`operators.py`, `engine.py`) |
| :--- | :--- | :--- |
| **Diffusion Operator** | `-D / g_i^2 * (L_norm u)_i` (non-conservative, asymmetric under heterogeneous `g_i`) | Self-adjoint Riemannian Laplace-Beltrami `Delta_{g(t)} = -M(t)^{-1} L_{c(t)}` with hub-debiased harmonic conductances `c_ij(t) = (w_ij / max(d_i, d_j)) * (2 m_i m_j / (m_i + m_j)) / sqrt(g_i g_j)` |
| **Spectral Ceiling** | Unbounded for mass-weighted operators; `L_norm` drops mass weighting | **Universal bound `mu_max(t) <= 4 / g_min(t)^2 <= 4`** (Theorem 1), unit-invariant under arbitrary mass/weight scaling |
| **Mass Conservation** | Discrete Euler dilution `-(g_dot / g) u` drifts under growth | Extensive-mass update `U^{n+1} = U^n + dt (...)`, exact Reynolds conservation (`< 1e-15` error) |
| **Turing Passband** | Hardcoded `du=0.08, dv=0.80` (`mu_+ = 2.48 > 2`, excites checkerboard modes) | Closed-form passband `[mu_-, mu_+]` calibrated by `O(s0)` local-ball spectral probes to target cognitive budget `lambda0` |
| **Agent Count `K(t)`** | Hardcoded `K = round(total_mass / lambda0)` | **Emergent** from PDE activator peaks under Riemannian lateral inhibition radius `r_ref` |
| **Y-Junction Glides** | Heuristic Dijkstra distance penalty `1 + 0.65 * (avg_g - 1)` | **Organic** from Riemannian edge stretching `sqrt(g_i g_j)` and PDE potential modulation `exp(-beta * phi_bar)` |
| **Stripe Splitting** | Heuristic `if grown_mass > 1.55 * max(lambda0, M_init)` | **Organic** mode-doubling bifurcation (Theorem 3) when local Dirichlet mode `nu_2(B, t)` enters `[mu_-, mu_+]` |
| **Boundedness** | Artificial `clamp(-2.0, 2.0)` | Proved positively invariant absorbing box `[-U_max, U_max]^{2n}` (Theorem 4) |
| **Architecture** | Centralized single-process Dijkstra + global `L_norm` | **100% 1-hop decentralized** (`DecentralizedActorSwarm`, `O(deg)` msgs/node/round, zero SPOF, autonomous crash self-healing) |

## Minimal Drop-In Integration into `angelfish-swarm`

Because `pomacanthus.graph.build_python_repo_graph` already accepts the exact same Python repository AST slices and dependency weights, upgrading `angelfish-swarm` requires only replacing the call to `PomacanthusEngine` in `workflow/angelfish_review.py`:

```python
from pomacanthus import GDMOConfig, PomacanthusGDMO, build_python_repo_graph

task_graph = build_python_repo_graph(review_root, split_threshold=180)
engine = PomacanthusGDMO(task_graph, config=GDMOConfig(lambda0=cfg.lambda0))
wave1_state = engine.equilibrate()

# After Wave 1 read-only research agents return structured findings:
g_target = map_findings_to_metric_stretch(task_graph, findings)  # g_i in [1.0, 3.0]
wave2_state = engine.grow_and_adapt(g_target, prior_state=wave1_state, allow_retirement=True)
# wave2_state.events provides organic glides, splits, new nucleations, and retirements!
```

Zero third-party API keys or orchestrator changes are required; pure-stdlib translation of `RiemannianLaplaceBeltrami.apply_flux` and `DecentralizedActorSwarm` takes ~120 lines of pure Python if maintaining zero runtime dependencies in the Antigravity plugin bundle.
