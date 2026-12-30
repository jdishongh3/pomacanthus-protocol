# POMACANTHUS: Growing-Domain Morphogenetic Orchestration (GDMO)

**Decentralized Reaction-Diffusion Task Allocation on Dynamically Expanding Computational Graphs**

> *Can a Turing-pattern angelfish algorithm win the Turing Award for distributed AI orchestration?*  
> This repository implements the formal mathematical theory, strictly decentralized 1-hop message-passing protocol, 5-experiment reproducible benchmark suite, interactive browser simulator, and publication-grade LaTeX manuscript for **POMACANTHUS (GDMO)**.

---

## Core Scientific Contributions

1. **Hub-Debiased, Harmonic-Interface Riemannian Graph Laplace-Beltrami Operator ($\Delta_{g(t)}$)** (`src/pomacanthus/operators.py`):
   - Conductances $c_{ij}(t) = \frac{w_{ij}}{\max(d_i, d_j)} \cdot \frac{2 m_i m_j}{m_i + m_j} \cdot \frac{1}{\sqrt{g_i(t) g_j(t)}}$ with extensive vertex capacity $M_i(t) = m_i g_i(t)$.
   - **Theorem 1:** Self-adjoint in $\langle \cdot, \cdot \rangle_{M(t)}$, unit-invariant, **universal graph-independent spectral ceiling $\mu_{\max}(t) \le 4 / g_{\min}(t)^2 \le 4$** (even under $10^6\times$ mass skew and scale-free hubs), exact $g^{-2}$ uniform scaling, Courant-Fischer monotone spectral compression under arbitrary heterogeneous growth, and **exact discrete Reynolds transport conservation** to machine precision ($< 10^{-15}$).
2. **Exact Spectral Turing Passband & Scale-Invariant $O(s_0)$-Local Calibration** (`operators.py`):
   - **Theorem 2:** Closed-form critical diffusion ratio $\rho_{\text{crit}}$, unstable eigenvalue passband $[\mu_-, \mu_+]$, and peak growth wavenumber $\mu^*$.
   - Scale-invariant local-ball calibration samples local neighborhoods of cumulative mass $\approx \lambda_0$ — strictly independent of global graph size $N$.
3. **Emergent Peak-Splitting, Organic Y-Junction Glides & Global Invariant Boundedness** (`src/pomacanthus/engine.py`):
   - **Theorem 3:** Growth-induced local Dirichlet mode compression triggers spontaneous agent forking at $g_{\text{split}}(B) = \sqrt{\nu_2(B,0)/\mu_+}$.
   - **Theorem 4:** Positively invariant absorbing box $[-U_{\max}, U_{\max}]^{2n}$ proved directly via the discrete graph maximum principle (zero artificial clipping).
4. **Strictly 1-Hop Decentralized Actor Swarm & Autonomous Crash Self-Healing** (`engine.py`):
   - **Theorem 5:** `DecentralizedActorSwarm` exchanges only $O(1)$-sized messages across immediate graph edges ($O(\deg(i))$ per node per round, zero central coordinator, zero SPOF), matching the vectorized engine to $< 10^{-12}$, guaranteeing **100% connected agent territories**, and autonomously self-healing 25%–40% mid-flight agent crashes back to 100% coverage.

---

## Project Layout

```text
pomacanthus-protocol/
├── src/pomacanthus/
│   ├── graph.py        # TaskGraph, synthetic generators, read-only Python AST repo adapter
│   ├── operators.py    # Riemannian Laplace-Beltrami, exact Turing passband, O(s0)-local calibration
│   ├── engine.py       # Conservative GDMO engine + 1-hop DecentralizedActorSwarm + self-healing
│   ├── baselines.py    # 5 baselines: Static Spectral, Centralized Re-Sharder, Work-Stealing, Static RD (NM10), Angelfish v0.1
│   ├── metrics.py      # Peak overload, edge cut, Hungarian-aligned clean churn, connectedness, comm cost
│   ├── benchmarks.py   # Reproducible 5-experiment benchmark harness -> results/benchmark_results.json
│   ├── figures.py      # Publication-grade PDF + PNG figures -> paper/figures/
│   └── demo_html.py    # Self-contained 60fps interactive browser simulator -> demo/pomacanthus_explorer.html
├── tests/
│   ├── test_theorems.py    # Automated verification of Theorems 1-5 & exact 1-hop actor equivalence
│   └── test_benchmarks.py  # Regression tests across all 6 protocols
├── results/benchmark_results.json
├── demo/pomacanthus_explorer.html
└── paper/
    ├── pomacanthus_gdmo.tex
    ├── pomacanthus_gdmo.pdf
    └── figures/
```

---

## Quick Start

```bash
# Run automated theorem proofs & regression suite
PYTHONPATH=src pytest -v

# Reproduce all 5 experiments (theory, dynamic hotspots, crash healing, scaling, real repos)
PYTHONPATH=src python3 -m pomacanthus.benchmarks

# Regenerate vector PDF + PNG figures
PYTHONPATH=src python3 -m pomacanthus.figures

# Regenerate standalone interactive HTML morphogenesis explorer
PYTHONPATH=src python3 -m pomacanthus.demo_html

# Compile the LaTeX manuscript
cd paper && pdflatex pomacanthus_gdmo.tex && pdflatex pomacanthus_gdmo.tex
```
