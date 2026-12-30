# Submission Checklist: POMACANTHUS (GDMO) v0.2.0

**Author:** Jacob Dishongh (Independent Researcher, `jwdishongh@gmail.com`)  
**Licenses:** Code & Formal Proofs = **Apache-2.0** (`LICENSE`); Manuscript & Figures = **CC BY 4.0** (`paper/LICENSE-CC-BY-4.0.txt`)  
**Generated Artifacts (Local Only — Not Yet Pushed/Uploaded):**
- arXiv LaTeX source bundle: `dist/arxiv_submission_pomacanthus_gdmo.tar.gz`
- Zenodo / GitHub Release archive: `dist/pomacanthus-protocol-v0.2.0-artifact.tar.gz`
- Compiled PDF preprint (14 pages): `paper/pomacanthus_gdmo.pdf`
- Cryptographic checksums: `dist/SHA256SUMS.txt`
- Citation metadata: `CITATION.cff`, `.zenodo.json`, `paper/pomacanthus_gdmo.bib`

---

## 1. arXiv Submission (Copy-Paste Ready)

1. Go to `https://arxiv.org/submit` and start a new submission.
2. **Upload file:** `dist/arxiv_submission_pomacanthus_gdmo.tar.gz`  
   *(Contains ONLY `pomacanthus_gdmo.tex` with `\pdfoutput=1` on line 1 and vector figures `figures/fig1..fig6.pdf`; independently compile-tested in an isolated temporary directory with zero errors and zero undefined references.)*
3. **License selection on arXiv:** Select **CC BY 4.0** (`http://creativecommons.org/licenses/by/4.0/`).
4. **Primary Category:** `cs.DC` (Distributed, Parallel, and Cluster Computing)
5. **Cross-List Categories:**
   - `cs.MA` (Multiagent Systems)
   - `nlin.PS` (Pattern Formation and Solitons)
6. **Title:**
   ```text
   POMACANTHUS: Growing-Domain Morphogenetic Orchestration for Decentralized Multi-Agent Systems
   ```
7. **Authors:**
   ```text
   Jacob Dishongh
   ```
8. **Comments:**
   ```text
   14 pages, 7 figures, 5 tables. Code and formal proofs (Lean 4.37.1, Z3 5.5.0 nlsat, SymPy 1.14) under Apache-2.0; manuscript under CC BY 4.0. Reproducible artifact & interactive simulator at https://github.com/jdishongh3/pomacanthus-protocol
   ```
9. **Plain-Text Abstract (Copy-Paste into arXiv Metadata Box):**
   ```text
   Dynamic multi-agent AI workloads over coupled computational graphs (software repositories, microservice meshes, or proof DAGs) expose a sharp systems trade-off among load balance, structural locality, context stability, and decentralized fault tolerance. Static partitioning preserves locality and incurs zero clean-region churn but overloads when complexity hotspots emerge mid-run; global centralized re-sharding rebalances load but concentrates state in a single coordinator and churns untouched regions; structure-blind work-stealing balances load dynamically but shatters subgraph connectedness and multiplies cross-agent edge cuts.

   Drawing on the growing-domain stripe morphogenesis of the marine emperor angelfish (Pomacanthus imperator), we introduce POMACANTHUS, a decentralized Growing-Domain Morphogenetic Orchestration (GDMO) protocol. We formulate a hub-debiased, harmonic-interface Riemannian Graph Laplace-Beltrami operator coupled to asymmetric cubic FitzHugh-Nagumo kinetics over an expanding local task metric g_i(t) >= 1 and conservative topological cell mitosis. We establish five theorems and one quasi-static bifurcation proposition -- whose discrete algebraic cores and real-valued scalar/per-edge inequalities are machine-checked across Lean 4.37.1 (11 zero-sorry theorems over Z and rank trees), Z3 5.5.0 (11 nlsat UNSAT proofs over R_{>0}), and SymPy 1.14 -- proving: (1) self-adjointness, unit-invariance, a sharp graph-independent universal spectral ceiling mu_max(t) <= 2/g_min(t)^2 <= 2 (attained with equality on K_2 for arbitrary mass skew), Courant-Fischer monotone spectral compression, and exact discrete Reynolds transport conservation; (2) a closed-form Turing passband [mu_-, mu_+] and strict global growth-rate peak mu^* calibrated via local Dirichlet balls; (3) quasi-static Dirichlet second-harmonic mode-entry criteria (g_B^{-2} under closed-neighborhood growth and g_B^{-3/2} under strictly localized growth); (4) a positively invariant box [-U_max, U_max]^{2n} with an exact graph-independent discrete explicit-Euler invariance step bound; (5) 1-hop PDE rounds and lexicographic Bellman-Ford territory recruitment guaranteeing 100% connected territories at quiescence; and (6) exact asynchronous diffusive mass conservation under arbitrary latency, reordering, duplicates, and transient packet loss via sequence-guarded pairwise cumulative flux-ledger CRDTs. Across six reproducible experiments (including an incremental local re-splitter baseline, crash recovery vs. work-stealing, 45% packet-loss async networks, online dynamic cell mitosis, and a 3,200-node Python monorepo) plus a zero-dependency LLM integration case study, GDMO occupies a strong Pareto niche on modular and hierarchical graphs -- delivering 100% connected territories, 2.8-3.7x lower edge cuts than work-stealing, 5.5-13.5x lower clean-region churn than global re-sharding, and 1.52e-16 async diffusive conservation error -- while transparently characterizing hub-dominated and coarse-atomic operating limits.
   ```

---

## 2. GitHub Repository & Release Commands (Run Manually When Ready)

```bash
cd /home/jacob/.gemini/antigravity/scratch/pomacanthus-protocol

# 1. Create the public GitHub repository and push main
gh repo create jdishongh3/pomacanthus-protocol --public \
  --description "POMACANTHUS: Growing-Domain Morphogenetic Orchestration (GDMO) — Riemannian Graph PDE, Lean 4 / Z3 / SymPy proofs, Async Flux-Ledger CRDT & Benchmarks" \
  --source=. --remote=origin --push

# 2. Tag and publish v0.2.0 GitHub Release with PDF + tarballs + SHA256SUMS
git tag -a v0.2.0 -m "POMACANTHUS GDMO v0.2.0 — arXiv Preprint & Verified Artifact"
git push origin v0.2.0
gh release create v0.2.0 \
  paper/pomacanthus_gdmo.pdf \
  dist/arxiv_submission_pomacanthus_gdmo.tar.gz \
  dist/pomacanthus-protocol-v0.2.0-artifact.tar.gz \
  dist/SHA256SUMS.txt \
  --title "POMACANTHUS GDMO v0.2.0 (Preprint & Verified Formal Artifact)" \
  --notes "Dual-licensed release: code & formal proofs (Lean 4.37.1, Z3 5.5.0 nlsat, SymPy 1.14) under Apache-2.0; manuscript & figures under CC BY 4.0."
```

*(Optional)* Enable GitHub Pages from `main` (`/demo`) to host `demo/pomacanthus_explorer.html` live.

---

## 3. Zenodo Permanent DOI Minting

1. **Automated GitHub-Zenodo Bridge (Recommended):**
   - Sign in at `https://zenodo.org` with GitHub (`jdishongh3`), flip **ON** `jdishongh3/pomacanthus-protocol` under **GitHub** settings, and publish the `v0.2.0` release above. Zenodo automatically reads `.zenodo.json` and `CITATION.cff` and mints a permanent DOI!
2. **Or Manual Direct Upload:**
   - Upload `dist/pomacanthus-protocol-v0.2.0-artifact.tar.gz` and `paper/pomacanthus_gdmo.pdf` at `https://zenodo.org/uploads/new` using the metadata in `.zenodo.json`.
3. Once minted, add the Zenodo DOI + arXiv ID into `CITATION.cff`, `paper/pomacanthus_gdmo.bib`, and `README.md`.

---

## 4. Verification Summary Prior to Packaging

- **Lean 4.37.1 (`PomacanthusCore.lean`):** 11/11 theorems compiled, 0 `sorryAx`, standard axioms `[propext, Classical.choice, Quot.sound]`.
- **Z3 5.5.0 (`nlsat`, `verify_theorems_z3.py`):** 11/11 nonlinear real-arithmetic SMT proofs `UNSAT` ($\forall \mathbb{R}_{>0}$).
- **SymPy 1.14 (`verify_theorems_symbolic.py`):** All algebraic/derivative/concavity/4-face checks verified.
- **Automated Test Suite (`pytest`):** 18/18 passed in `pomacanthus-protocol`; 27/27 passed in `angelfish-swarm`.
- **Static Security Audits:** VeriEvolve AST policy scan clean on all core kernels; Black-Footed Hunter (`nigripes` v2.0) 0 findings across 19 files / 5,779 LOC, Tier-1 OPSEC lint passed.
- **Isolated arXiv Tarball Compile Test:** Verified clean 2-pass `pdflatex` compilation from `dist/arxiv_submission_pomacanthus_gdmo.tar.gz` in a clean temp directory (0 errors, 0 undefined references, 14 pages).
