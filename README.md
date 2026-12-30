# POMACANTHUS: Growing-Domain Morphogenetic Orchestration (GDMO)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25783455.svg)](https://doi.org/10.5281/zenodo.25783455)
[![License: Apache-2.0](https://img.shields.io/badge/Code-Apache%202.0-blue.svg)](LICENSE)
[![License: CC BY 4.0](https://img.shields.io/badge/Paper-CC%20BY%204.0-lightgrey.svg)](paper/LICENSE-CC-BY-4.0.txt)

**Author:** Jacob Dishongh (Independent Researcher, `jdishongh@gmail.com`)  
**Permanent DOI (Zenodo v0.2.0):** [`10.5281/zenodo.25783455`](https://doi.org/10.5281/zenodo.25783455) *(Concept DOI: [`10.5281/zenodo.25783454`](https://doi.org/10.5281/zenodo.25783454))*  
**Live Interactive Simulator (GitHub Pages):** https://jdishongh3.github.io/pomacanthus-protocol/  
**Plain-English Executive Brief (2-page PDF):** [`paper/pomacanthus_executive_brief.pdf`](paper/pomacanthus_executive_brief.pdf) *(LaTeX source: [`paper/pomacanthus_executive_brief.tex`](paper/pomacanthus_executive_brief.tex))*  
**Full Technical Preprint (14-page PDF):** [`paper/pomacanthus_gdmo.pdf`](paper/pomacanthus_gdmo.pdf)  
**Licenses:** Code & formal proofs under **Apache-2.0** ([LICENSE](LICENSE)); manuscript under **CC BY 4.0** ([paper/LICENSE-CC-BY-4.0.txt](paper/LICENSE-CC-BY-4.0.txt))  
**Decentralized Reaction-Diffusion Task Allocation on Dynamically Expanding Computational Graphs**

> Five theorems and one quasi-static bifurcation proposition — with discrete algebraic cores and real-valued scalar/per-edge inequalities machine-checked via **Lean 4.37.1 (11 zero-`sorry` theorems)**, **Z3 5.5.0 (11 `nlsat` `UNSAT` proofs)**, and **SymPy 1.14** — plus sequence-guarded asynchronous flux-ledger CRDTs, online conservative cell mitosis, six reproducible experiments up to a 3,200-node Python monorepo, a pure-stdlib plugin (`angelfish-swarm` v0.2), an interactive 60fps browser explorer, and a compiled LaTeX manuscript.

---

## Core Scientific Contributions (Theorems 1–5 & Proposition 1)

1. **Theorem 1 — Hub-Debiased, Harmonic-Interface Riemannian Graph Laplace–Beltrami Operator** (`src/pomacanthus/operators.py`):
   - Conductances $c_{ij}(t) = \frac{w_{ij}}{\max(d_i, d_j)} \cdot \frac{2 m_i m_j}{m_i + m_j} \cdot \frac{1}{\sqrt{g_i(t) g_j(t)}}$ with extensive vertex capacity $M_i(t) = m_i g_i(t)$.
   - Self-adjoint, unit-invariant, **sharp universal graph-independent ceiling $\mu_{\max}(t) \le 2 / g_{\min}(t)^2 \le 2$** (attained with equality on $K_2$ for arbitrary mass ratio $m_1/m_2$; empirically $\le 1.89$ across $10^6\times$ mass skew), Courant–Fischer monotone spectral compression, and **exact discrete Reynolds conservation** (`7.99e-16` error).
2. **Theorem 2 — Exact Spectral Turing Passband & Local Dirichlet Calibration** (`operators.py`):
   - Closed-form $\rho_{\text{crit}}$, passband $[\mu_-, \mu_+]$, finite-graph instability condition $\mathrm{spec}(-\Delta_1) \cap (\mu_-, \mu_+) \neq \emptyset$, and unique strict global growth-rate peak $\mu^*$ calibrated via local Dirichlet balls.
3. **Proposition 1 — Quasi-Static Linearized Dirichlet Mode-Entry Criterion** (`operators.py`, `engine.py`):
   - Proves $\nu_2(B, t) \le \nu_2(B,0)/g_B^2$ under closed-neighborhood growth ($\overline{B} = B \cup \partial_{\text{ext}} B$) and $\nu_2(B, t) \le \nu_2(B,0)/g_B^{3/2}$ under strictly localized basin growth ($g_{\text{split}}^{\text{loc}}(B) = (\nu_2(B,0)/\mu_+)^{2/3}$).
4. **Theorem 3 — Positively Invariant Box & Graph-Independent Discrete Step Bound** (`operators.py`, `engine.py`):
   - Continuous positive invariance of $[-U_{\max}, U_{\max}]^{2n}$ via Nagumo subtangentiality (zero artificial clipping) and exact graph-independent discrete explicit-Euler positive invariance for $\Delta t \le \min\big(\frac{1}{2 D_v/g_{\min}^2 + c},\, \frac{1}{2 D_u/g_{\min}^2 + 3 s U_{\max}^2 + 2\kappa U_{\max} - a}\big)$.
5. **Theorem 4 — Decentralized Execution, Algebraic Equivalence & Connected Territories at Quiescence** (`engine.py`):
   - `DecentralizedActorSwarm` runs 1-hop $O(1)$-payload PDE rounds ($2|E|$ messages/round, exact over $\mathbb{R}$, $<10^{-12}$ IEEE-754 discrepancy over 60 steps), bounded-radius lateral inhibition, and strict lexicographic Bellman–Ford recruitment guaranteeing 100% connected territories at quiescence.
6. **Theorem 5 — Asynchronous Diffusive Flux-Ledger CRDT Conservation & Online Cell Mitosis** (`async_protocol.py`, `mitosis.py`):
   - Under pure diffusive transport and metric growth ($f = h = S^{\text{ext}} = 0$), preserves $\sum_{i \in V} M_i(t) u_i(t) + \sum_{e \in E} Q_e^{\text{flight}}(t) \equiv Q(0)$ at **`1.52e-16`** across **0%–45% packet drops**, duplicates, and random delays (`1.93e-16` across 96 concurrent `asyncio` coroutines at 25% drops).
   - Online dynamic cell mitosis triggers mid-growth inheriting live $(u_i, v_i, g_i)$ with `<4e-16` field mass error, reducing `angelfish-swarm` peak overload `5.49× → 4.21×` (and cut `22.8% → 18.6%`) and `trajectorygate` `4.25× → 2.89×` at 100% connectedness.

---

## Multi-Engine Formal Verification (Explicit Scope)

| Formal Engine | File | Machine-Checked Scope | Status |
| :--- | :--- | :--- | :--- |
| **Lean 4.37.1 Kernel** | `proofs/lean4/PomacanthusCore.lean` | 11 theorems over `Int` (algebraic cores: symmetry, 1-edge PSD, harmonic/Cauchy–Schwarz, $\forall n:\mathbb{N}$ Reynolds sum, all 4 box faces, sequence-guarded single-edge async CRDT, mitosis) + rank-tree induction (`territory_connected`) | **Zero `sorryAx`, standard core axioms only** |
| **Z3 5.5.0 (`nlsat`)** | `proofs/verify_theorems_z3.py` | 11 real-valued ($\forall \mathbb{R}_{>0}$) scalar/per-edge/2-node SMT proofs (sharp $\le 2/g_{\min}^2$ edge bound, 2-node Rayleigh, continuous Turing passband + $\mu^*$, Prop. 1 $g_B^{-2}$ & $g_B^{-3/2}$, 4 box faces + exact discrete Euler invariance, single-edge async/dilution/mitosis) | **All 11 `UNSAT` (zero counterexamples)** |
| **SymPy 1.14** | `proofs/verify_theorems_symbolic.py` | Symbolic unit-invariance, $K_2$ tightness $\mu_1(K_2) \equiv 2$, 3-node Reynolds sum, Jacobian $\kappa$-independence, $\sigma'(\mu^*)=0$ & $\sigma''(\mu^*)<0$, all 4 box faces | **All identities verified** |

---

## Quick Start

```bash
# Run all 18 tests (includes Lean 4 kernel check, Z3 nlsat, SymPy, Async CRDT, Mitosis, Theorems 1-5)
PYTHONPATH=src .venv/bin/python -m pytest -v

# Run Lean 4 kernel check directly
~/.elan/bin/lean proofs/lean4/PomacanthusCore.lean

# Reproduce Experiments 1-5 and Experiment 6 (async packet loss, online mitosis, 3,200-node real repo)
PYTHONPATH=src .venv/bin/python -m pomacanthus.benchmarks
PYTHONPATH=src .venv/bin/python -m pomacanthus.exp6_frontier

# Regenerate all 6 vector figure pairs + standalone interactive HTML simulator
PYTHONPATH=src .venv/bin/python -m pomacanthus.figures
PYTHONPATH=src .venv/bin/python -m pomacanthus.demo_html

# Compile the publication-grade LaTeX manuscript
cd paper && pdflatex pomacanthus_gdmo.tex && pdflatex pomacanthus_gdmo.tex
```
