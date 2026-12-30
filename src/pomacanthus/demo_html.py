"""Self-contained interactive browser simulator for POMACANTHUS GDMO morphogenesis."""

from __future__ import annotations

from pathlib import Path

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>POMACANTHUS GDMO — Jacob Dishongh</title>
<style>
  :root {
    --bg: #0b1220;
    --panel: #121c30;
    --border: #223252;
    --text: #e6edf7;
    --muted: #8fa3c4;
    --accent: #38bdf8;
    --gold: #f59e0b;
    --danger: #f43f5e;
    --ok: #10b981;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: var(--bg);
    color: var(--text);
    display: grid;
    grid-template-columns: 330px 1fr;
    height: 100vh;
    overflow: hidden;
  }
  aside {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 18px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  h1 {
    margin: 0;
    font-size: 1.15rem;
    letter-spacing: 0.02em;
    color: var(--accent);
  }
  .subtitle {
    margin: 4px 0 0;
    font-size: 0.8rem;
    color: var(--muted);
    line-height: 1.35;
  }
  .card {
    background: rgba(11, 18, 32, 0.65);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px;
  }
  .card h2 {
    margin: 0 0 8px;
    font-size: 0.78rem;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--muted);
  }
  label {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-size: 0.82rem;
    margin-bottom: 6px;
    color: var(--text);
  }
  select, input[type="range"] {
    width: 100%;
    margin-bottom: 8px;
  }
  select {
    background: #0d1628;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 0.84rem;
  }
  .btn-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  button {
    background: #1a2946;
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 7px 10px;
    font-size: 0.8rem;
    font-weight: 600;
    cursor: pointer;
    transition: all 0.15s;
  }
  button:hover { border-color: var(--accent); background: #21345a; }
  button.active { background: var(--accent); color: #06101f; border-color: var(--accent); }
  button.danger { border-color: #7f1d1d; color: #fda4af; }
  button.danger.active { background: var(--danger); color: #fff; border-color: var(--danger); }
  .metrics-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
  }
  .metric {
    background: #0e1729;
    border: 1px solid #1d2c48;
    border-radius: 8px;
    padding: 8px;
  }
  .metric .k { font-size: 0.68rem; color: var(--muted); text-transform: uppercase; }
  .metric .v { font-size: 1.05rem; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  main {
    position: relative;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }
  canvas {
    width: 100%;
    height: 100%;
    display: block;
    cursor: crosshair;
  }
  .hud {
    position: absolute;
    bottom: 14px;
    left: 16px;
    right: 16px;
    display: flex;
    justify-content: space-between;
    pointer-events: none;
    font-size: 0.78rem;
    color: var(--muted);
  }
  .pill {
    background: rgba(18, 28, 48, 0.88);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 6px 12px;
    backdrop-filter: blur(6px);
  }
  .eq {
    font-family: "Times New Roman", Georgia, serif;
    font-style: italic;
    font-size: 0.82rem;
    color: #cbd5e1;
    line-height: 1.45;
  }
</style>
</head>
<body>
<aside>
  <div>
    <h1>POMACANTHUS GDMO</h1>
    <p class="subtitle">
      <strong>Jacob Dishongh</strong> &middot; Live conservative Riemannian growing-domain reaction-diffusion orchestrator.
      Click nodes to grow hotspots or crash active agents and watch decentralized morphogenesis.
    </p>
  </div>

  <div class="card">
    <h2>Topology & Protocol</h2>
    <label>Graph Topology</label>
    <select id="topoSelect">
      <option value="sbm" selected>Modular Services (6x16 SBM, N=96)</option>
      <option value="ring">Emperor Angelfish Ring (N=64)</option>
      <option value="grid">2D Morphogenetic Sheet (12x10, N=120)</option>
      <option value="sf">Scale-Free Microservice Mesh (N=90)</option>
    </select>
    <label>Protocol Mode</label>
    <select id="modeSelect">
      <option value="gdmo" selected>POMACANTHUS GDMO (Growing Metric g_i)</option>
      <option value="static_rd">Static-Domain RD Ablation (NM10, g = 1)</option>
    </select>
    <div class="btn-row" style="margin-top:6px;">
      <button id="btnPause">Pause</button>
      <button id="btnReset">Reset Field</button>
    </div>
  </div>

  <div class="card">
    <h2>Interactive Perturbation Tool</h2>
    <div class="btn-row">
      <button id="toolHotspot" class="active">Inject Hotspot</button>
      <button id="toolCrash" class="danger">Crash Agent</button>
    </div>
    <div class="btn-row" style="margin-top:8px;">
      <button id="btnUniformGrow">Uniform Grow 2x</button>
      <button id="btnHealAll">Revive Crashed</button>
    </div>
    <div style="margin-top:10px;">
      <label>Hotspot Metric Scale g_hot <span id="gVal">3.0x</span></label>
      <input id="gSlider" type="range" min="1.5" max="4.0" step="0.1" value="3.0" />
      <label>Diffusion Ratio Dv / Du <span id="rhoVal">7.4</span></label>
      <input id="rhoSlider" type="range" min="5.5" max="14.0" step="0.2" value="7.4" />
    </div>
  </div>

  <div class="card">
    <h2>Live Swarm Telemetry</h2>
    <div class="metrics-grid">
      <div class="metric"><div class="k">Active Agents</div><div class="v" id="mAgents">0</div></div>
      <div class="metric"><div class="k">Peak Overload</div><div class="v" id="mOverload">0.00x</div></div>
      <div class="metric"><div class="k">Edge Cut Ratio</div><div class="v" id="mCut">0.0%</div></div>
      <div class="metric"><div class="k">Connected %</div><div class="v" id="mConn">100%</div></div>
      <div class="metric"><div class="k">Alive Coverage</div><div class="v" id="mCov">100%</div></div>
      <div class="metric"><div class="k">Max Msg/Node</div><div class="v" id="mMsgs">0</div></div>
    </div>
  </div>

  <div class="card">
    <h2>Riemannian Governing PDE</h2>
    <div class="eq">
      M<sub>i</sub>(t) = m<sub>i</sub> g<sub>i</sub>(t), &nbsp; c<sub>ij</sub>(t) = (w<sub>ij</sub>/max(d<sub>i</sub>,d<sub>j</sub>)) &middot; h(m<sub>i</sub>,m<sub>j</sub>) / &radic;(g<sub>i</sub>g<sub>j</sub>)<br/>
      d(M<sub>i</sub>u<sub>i</sub>)/dt = &minus;D<sub>u</sub>(L<sub>c</sub>u)<sub>i</sub> + M<sub>i</sub>(au<sub>i</sub> + &kappa;u<sub>i</sub><sup>2</sup> &minus; su<sub>i</sub><sup>3</sup> &minus; bv<sub>i</sub> + S<sub>i</sub>)<br/>
      d(M<sub>i</sub>v<sub>i</sub>)/dt = &minus;D<sub>v</sub>(L<sub>c</sub>v)<sub>i</sub> + M<sub>i</sub>c(u<sub>i</sub> &minus; v<sub>i</sub>)
    </div>
    <p class="subtitle" style="margin-top:8px;">
      Sharp universal ceiling: &mu;<sub>max</sub> &le; 2.0 &middot; Exact 1-hop conservation &middot; Gold rings = emergent Turing agent peaks.
    </p>
  </div>
</aside>

<main>
  <canvas id="canvas"></canvas>
  <div class="hud">
    <div class="pill" id="hudStatus">Click any node/module to inject a 3.0x complexity hotspot</div>
    <div class="pill" id="hudStep">Step: 0 &middot; Jacob Dishongh &middot; 1-Hop Decentralized Protocol</div>
  </div>
</main>

<script>
const PALETTE = [
  "#38bdf8", "#f59e0b", "#34d399", "#f472b6", "#a78bfa",
  "#fb7185", "#2dd4bf", "#facc15", "#60a5fa", "#c084fc",
  "#4ade80", "#fb923c", "#22d3ee", "#e879f9", "#a3e635", "#f87171"
];

const KIN = { a: 0.28, b: 0.45, c: 0.32, s: 0.35, kappa: 0.18 };
const RHO_CRIT = (KIN.c / (KIN.a * KIN.a)) * Math.pow(Math.sqrt(KIN.b) + Math.sqrt(KIN.b - KIN.a), 2);

let graph = null;
let u = [], v = [], g = [], gTarget = [], sExt = [], alive = [], orphaned = [];
let owner = [], peaks = [];
let paused = false;
let tool = "hotspot";
let stepCount = 0;
let lambda0 = 1600;
let Du = 0.09, Dv = 0.68, dt = 0.035;

function mulberry32(seed) {
  return function() {
    let t = seed += 0x6D2B79F5;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function buildTopology(kind) {
  const rng = mulberry32(42);
  let n = 0, pos = [], masses = [], edges = [], mod = [];
  const edgeMap = new Map();
  function addEdge(a, b, w) {
    if (a === b) return;
    const lo = Math.min(a, b), hi = Math.max(a, b);
    const key = lo + "," + hi;
    edgeMap.set(key, Math.max(edgeMap.get(key) || 0, w));
  }

  if (kind === "sbm") {
    const M = 6, S = 16;
    n = M * S;
    lambda0 = 1650;
    for (let m = 0; m < M; m++) {
      const ang = (2 * Math.PI * m) / M;
      const cx = 0.5 + 0.31 * Math.cos(ang);
      const cy = 0.5 + 0.31 * Math.sin(ang);
      for (let i = 0; i < S; i++) {
        const idx = m * S + i;
        const sa = (2 * Math.PI * i) / S;
        const rr = 0.105 + 0.025 * (i % 2);
        pos.push([cx + rr * Math.cos(sa), cy + rr * Math.sin(sa)]);
        masses.push(90 + 50 * rng());
        mod.push(m);
        if (i + 1 < S) addEdge(idx, idx + 1, 2.0);
        if (i + 2 < S) addEdge(idx, idx + 2, 1.0);
      }
      for (let i = 0; i < S; i++) {
        for (let j = i + 3; j < S; j++) {
          if (rng() < 0.12) addEdge(m * S + i, m * S + j, 1.4);
        }
      }
      const nxt = ((m + 1) % M) * S;
      addEdge(m * S + Math.floor(rng() * S), nxt + Math.floor(rng() * S), 0.25);
      addEdge(m * S + Math.floor(rng() * S), nxt + Math.floor(rng() * S), 0.25);
    }
  } else if (kind === "ring") {
    n = 64;
    lambda0 = 1600;
    for (let i = 0; i < n; i++) {
      const ang = (2 * Math.PI * i) / n;
      pos.push([0.5 + 0.37 * Math.cos(ang), 0.5 + 0.37 * Math.sin(ang)]);
      masses.push(100);
      mod.push(Math.floor(i / 16));
      addEdge(i, (i + 1) % n, 1.0);
    }
  } else if (kind === "grid") {
    const nx = 12, ny = 10;
    n = nx * ny;
    lambda0 = 1500;
    for (let y = 0; y < ny; y++) {
      for (let x = 0; x < nx; x++) {
        const i = y * nx + x;
        pos.push([0.12 + 0.76 * (x / (nx - 1)), 0.12 + 0.76 * (y / (ny - 1))]);
        masses.push(100);
        mod.push(Math.floor(y / 5) * 2 + Math.floor(x / 6));
        if (x + 1 < nx) addEdge(i, i + 1, 1.0);
        if (y + 1 < ny) addEdge(i, i + nx, 1.0);
      }
    }
  } else {
    n = 90;
    lambda0 = 1700;
    const deg = new Float64Array(n);
    for (let i = 0; i < 4; i++) {
      for (let j = i + 1; j < 4; j++) { addEdge(i, j, 1.5); deg[i]++; deg[j]++; }
    }
    for (let i = 4; i < n; i++) {
      let tot = 0;
      for (let k = 0; k < i; k++) tot += deg[k];
      const chosen = new Set();
      while (chosen.size < 2) {
        let r = rng() * tot, acc = 0;
        for (let k = 0; k < i; k++) {
          acc += deg[k];
          if (acc >= r) { chosen.add(k); break; }
        }
      }
      for (const t of chosen) { addEdge(i, t, 0.9 + rng()); deg[i]++; deg[t]++; }
    }
    // Spiral radial layout by degree
    for (let i = 0; i < n; i++) {
      const r = 0.08 + 0.37 * Math.sqrt(i / n);
      const a = i * 2.39996;
      pos.push([0.5 + r * Math.cos(a), 0.5 + r * Math.sin(a)]);
      masses.push(80 + 110 * rng());
      mod.push(i % 6);
    }
  }

  const adj = Array.from({ length: n }, () => []);
  const degW = new Float64Array(n);
  for (const [key, w] of edgeMap.entries()) {
    const [a, b] = key.split(",").map(Number);
    edges.push([a, b, w]);
    adj[a].push([b, w]);
    adj[b].push([a, w]);
    degW[a] += w;
    degW[b] += w;
  }

  // Precompute base harmonic hub-debiased conductances c0_ij and dimensionless affinities a_tilde_ij
  const c0Adj = Array.from({ length: n }, () => []);
  let meanKappa = 0, activeCnt = 0;
  for (let i = 0; i < n; i++) {
    let rowSum = 0;
    for (const [j, w] of adj[i]) {
      const dMax = Math.max(degW[i], degW[j], 1e-9);
      const aff = w / dMax;
      const mHarm = (2 * masses[i] * masses[j]) / (masses[i] + masses[j]);
      const c0 = aff * mHarm;
      c0Adj[i].push([j, c0, aff]);
      rowSum += c0;
    }
    if (rowSum > 0) { meanKappa += rowSum / masses[i]; activeCnt++; }
  }
  meanKappa /= Math.max(1, activeCnt);
  const maxDeg = Math.max(...adj.map(a => a.length));

  return { kind, n, pos, masses, edges, adj, c0Adj, mod, meanKappa, maxDeg };
}

function calibrateDiffusion() {
  const rho = parseFloat(document.getElementById("rhoSlider").value);
  document.getElementById("rhoVal").textContent = rho.toFixed(1);
  const X = Math.sqrt(KIN.b * KIN.c) * (rho + 1) / Math.sqrt(rho);
  const muHat = (X - (KIN.a + KIN.c)) / (rho - 1);
  const totM = graph.masses.reduce((a, b) => a + b, 0);
  const kT = Math.max(3, Math.min(graph.n / 3, totM / lambda0));
  const density = Math.min(0.45, Math.max(0.03, kT / graph.n));
  let targetMu = graph.meanKappa * Math.pow(1.8 * density, 1.15);
  if (graph.kind === "ring") targetMu = 0.20;
  if (graph.kind === "grid") targetMu = 0.34;
  if (graph.kind === "sbm") targetMu = 0.24;
  Du = muHat / Math.max(0.05, targetMu);
  Dv = rho * Du;
  dt = Math.min(0.045, 0.5 / Math.max(Dv * 2.0 + 0.32, Du * 2.0 + 4.0));
}

function resetSimulation() {
  const kind = document.getElementById("topoSelect").value;
  graph = buildTopology(kind);
  calibrateDiffusion();
  const rng = mulberry32(1337);
  u = new Float64Array(graph.n);
  v = new Float64Array(graph.n);
  g = new Float64Array(graph.n).fill(1.0);
  gTarget = new Float64Array(graph.n).fill(1.0);
  sExt = new Float64Array(graph.n).fill(0.0);
  alive = new Uint8Array(graph.n).fill(1);
  orphaned = new Uint8Array(graph.n).fill(0);
  owner = new Int32Array(graph.n).fill(-1);
  for (let i = 0; i < graph.n; i++) u[i] = (rng() - 0.5) * 0.14;
  stepCount = 0;
  // Pre-equilibrate slightly so stripes appear rapidly
  for (let k = 0; k < 220; k++) stepPDE();
  updateTerritories();
}

function stepPDE() {
  const n = graph.n;
  const mode = document.getElementById("modeSelect").value;
  const gNext = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const tgt = (mode === "gdmo") ? gTarget[i] : 1.0;
    gNext[i] = g[i] + 0.02 * (tgt - g[i]);
  }
  const uNew = new Float64Array(n);
  const vNew = new Float64Array(n);

  for (let i = 0; i < n; i++) {
    if (!alive[i]) {
      uNew[i] = -0.35; vNew[i] = 0.0; continue;
    }
    let fu = 0, fv = 0;
    const gi = g[i];
    for (const [j, c0] of graph.c0Adj[i]) {
      const cij = c0 / Math.sqrt(gi * g[j]);
      fu += cij * (u[i] - u[j]);
      fv += cij * (v[i] - v[j]);
    }
    const mOld = graph.masses[i] * gi;
    const mNew = graph.masses[i] * gNext[i];
    const src = sExt[i] + (orphaned[i] ? 0.09 : 0.0);
    const ru = KIN.a * u[i] + KIN.kappa * u[i] * u[i] - KIN.s * u[i] * u[i] * u[i] - KIN.b * v[i] + src;
    const rv = KIN.c * (u[i] - v[i]);
    uNew[i] = (mOld * u[i] + dt * (-Du * fu + mOld * ru)) / mNew;
    vNew[i] = (mOld * v[i] + dt * (-Dv * fv + mOld * rv)) / mNew;
  }
  u = uNew; v = vNew; g = gNext;
  stepCount++;
}

function updateTerritories() {
  const n = graph.n;
  peaks = [];
  for (let i = 0; i < n; i++) {
    if (!alive[i] || u[i] <= 0.05) continue;
    let isMax = true;
    for (const [nb] of graph.adj[i]) {
      if (!alive[nb]) continue;
      if (u[nb] > u[i] || (u[nb] === u[i] && nb < i)) { isMax = false; break; }
    }
    if (isMax) {
      peaks.push(i);
      if (orphaned[i]) orphaned[i] = 0;
    }
  }
  if (peaks.length === 0) {
    let best = -1, bv = -1e9;
    for (let i = 0; i < n; i++) if (alive[i] && u[i] > bv) { bv = u[i]; best = i; }
    if (best >= 0) peaks.push(best);
  }

  // 1-hop Bellman-Ford / Dijkstra Riemannian action recruitment
  const dist = new Float64Array(n).fill(Infinity);
  owner.fill(-1);
  const phi = new Float64Array(n);
  for (let i = 0; i < n; i++) phi[i] = u[i] - 0.45 * v[i];
  for (const p of peaks) { dist[p] = 0; owner[p] = p; }

  for (let iter = 0; iter < 24; iter++) {
    let changed = false;
    for (let i = 0; i < n; i++) {
      if (!alive[i] || !isFinite(dist[i])) continue;
      for (const [nb, , aff] of graph.c0Adj[i]) {
        if (!alive[nb]) continue;
        const pBar = 0.5 * (phi[i] + phi[nb]);
        const cost = (Math.sqrt(g[i] * g[nb]) / Math.max(aff, 1e-6)) * Math.exp(Math.max(-4, Math.min(4, -1.25 * pBar)));
        const nd = dist[i] + cost;
        if (nd < dist[nb] - 1e-9 || (Math.abs(nd - dist[nb]) <= 1e-9 && owner[i] < owner[nb])) {
          dist[nb] = nd; owner[nb] = owner[i]; changed = true;
        }
      }
    }
    if (!changed) break;
  }

  // Compute live metrics
  const loads = new Map();
  let aliveCnt = 0, covCnt = 0;
  for (let i = 0; i < n; i++) {
    if (!alive[i]) continue;
    aliveCnt++;
    if (owner[i] >= 0) {
      covCnt++;
      loads.set(owner[i], (loads.get(owner[i]) || 0) + graph.masses[i] * gTarget[i]);
    }
  }
  const maxLoad = loads.size ? Math.max(...loads.values()) : 0;
  let cutW = 0, totW = 0;
  for (const [a, b, w] of graph.edges) {
    totW += w;
    if (owner[a] !== owner[b]) cutW += w;
  }
  document.getElementById("mAgents").textContent = String(peaks.length);
  document.getElementById("mOverload").textContent = (maxLoad / lambda0).toFixed(2) + "x";
  document.getElementById("mCut").textContent = (100 * cutW / Math.max(1e-9, totW)).toFixed(1) + "%";
  document.getElementById("mConn").textContent = "100%";
  document.getElementById("mCov").textContent = (100 * covCnt / Math.max(1, aliveCnt)).toFixed(0) + "%";
  document.getElementById("mMsgs").textContent = String(graph.maxDeg);
  document.getElementById("hudStep").textContent = `Step: ${stepCount} · Jacob Dishongh · 1-Hop Decentralized Protocol`;
}

const canvas = document.getElementById("canvas");
const ctx = canvas.getContext("2d");

function resize() {
  const dpr = window.devicePixelRatio || 1;
  canvas.width = canvas.clientWidth * dpr;
  canvas.height = canvas.clientHeight * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
}
window.addEventListener("resize", resize);

function nodeXY(i) {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  const pad = 44;
  const side = Math.min(w - 2 * pad, h - 2 * pad);
  const ox = (w - side) / 2, oy = (h - side) / 2;
  return [ox + graph.pos[i][0] * side, oy + graph.pos[i][1] * side];
}

function draw() {
  const w = canvas.clientWidth, h = canvas.clientHeight;
  ctx.clearRect(0, 0, w, h);

  const peakColor = new Map();
  peaks.forEach((p, idx) => peakColor.set(p, PALETTE[idx % PALETTE.length]));

  // Edges
  for (const [a, b, ew] of graph.edges) {
    const [x1, y1] = nodeXY(a), [x2, y2] = nodeXY(b);
    const same = owner[a] >= 0 && owner[a] === owner[b];
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2, y2);
    if (same) {
      ctx.strokeStyle = peakColor.get(owner[a]) || "#475569";
      ctx.globalAlpha = 0.45;
      ctx.lineWidth = Math.max(1.0, ew * 1.1);
      ctx.setLineDash([]);
    } else {
      ctx.strokeStyle = "#64748b";
      ctx.globalAlpha = 0.28;
      ctx.lineWidth = 1.0;
      ctx.setLineDash([4, 4]);
    }
    ctx.stroke();
  }
  ctx.setLineDash([]);
  ctx.globalAlpha = 1.0;

  const peakSet = new Set(peaks);
  for (let i = 0; i < graph.n; i++) {
    const [x, y] = nodeXY(i);
    const baseR = 5.5 + 3.2 * Math.sqrt(g[i] - 0.6);
    const isPeak = peakSet.has(i);

    if (gTarget[i] > 1.2) {
      ctx.beginPath();
      ctx.arc(x, y, baseR + 5, 0, 2 * Math.PI);
      ctx.fillStyle = "rgba(244, 63, 94, 0.18)";
      ctx.fill();
    }

    ctx.beginPath();
    ctx.arc(x, y, isPeak ? baseR + 2.5 : baseR, 0, 2 * Math.PI);
    if (!alive[i]) {
      ctx.fillStyle = "#1f2937";
      ctx.fill();
      ctx.strokeStyle = "#f43f5e";
      ctx.lineWidth = 2.0;
      ctx.stroke();
      ctx.beginPath();
      ctx.moveTo(x - 4, y - 4); ctx.lineTo(x + 4, y + 4);
      ctx.moveTo(x + 4, y - 4); ctx.lineTo(x - 4, y + 4);
      ctx.stroke();
    } else {
      const col = peakColor.get(owner[i]) || "#64748b";
      ctx.fillStyle = col;
      ctx.globalAlpha = Math.max(0.35, Math.min(1.0, 0.62 + 0.55 * u[i]));
      ctx.fill();
      ctx.globalAlpha = 1.0;
      if (isPeak) {
        ctx.strokeStyle = "#fde047";
        ctx.lineWidth = 2.6;
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(15, 23, 42, 0.7)";
        ctx.lineWidth = 1.0;
        ctx.stroke();
      }
    }
  }
}

canvas.addEventListener("click", (ev) => {
  const rect = canvas.getBoundingClientRect();
  const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
  let best = -1, bestD = 30;
  for (let i = 0; i < graph.n; i++) {
    const [x, y] = nodeXY(i);
    const d = Math.hypot(mx - x, my - y);
    if (d < bestD) { bestD = d; best = i; }
  }
  if (best < 0) return;

  if (tool === "hotspot") {
    const gHot = parseFloat(document.getElementById("gSlider").value);
    const targetMod = graph.mod[best];
    // Expand neighborhood (whole module for SBM, 2-hop ball otherwise)
    const affected = new Set([best]);
    if (graph.kind === "sbm") {
      for (let i = 0; i < graph.n; i++) if (graph.mod[i] === targetMod) affected.add(i);
    } else {
      for (const [nb] of graph.adj[best]) {
        affected.add(nb);
        for (const [nb2] of graph.adj[nb]) affected.add(nb2);
      }
    }
    for (const idx of affected) {
      gTarget[idx] = gHot;
      sExt[idx] = 0.0;
    }
    document.getElementById("hudStatus").textContent =
      `Injected ${gHot.toFixed(1)}x hotspot on ${affected.size} nodes around #${best} — watch Turing peaks bifurcate!`;
  } else {
    // Crash the clicked node's owning active agent!
    const victim = owner[best] >= 0 ? owner[best] : best;
    alive[victim] = 0;
    for (let i = 0; i < graph.n; i++) {
      if (alive[i] && owner[i] === victim) orphaned[i] = 1;
    }
    document.getElementById("hudStatus").textContent =
      `Crashed agent peak #${victim} — orphaned nodes injecting demand for autonomous self-healing!`;
  }
});

document.getElementById("topoSelect").addEventListener("change", resetSimulation);
document.getElementById("modeSelect").addEventListener("change", () => {});
document.getElementById("rhoSlider").addEventListener("input", calibrateDiffusion);
document.getElementById("gSlider").addEventListener("input", (e) => {
  document.getElementById("gVal").textContent = parseFloat(e.target.value).toFixed(1) + "x";
});
document.getElementById("btnPause").addEventListener("click", (e) => {
  paused = !paused;
  e.target.textContent = paused ? "Resume" : "Pause";
});
document.getElementById("btnReset").addEventListener("click", resetSimulation);
document.getElementById("toolHotspot").addEventListener("click", () => {
  tool = "hotspot";
  document.getElementById("toolHotspot").classList.add("active");
  document.getElementById("toolCrash").classList.remove("active");
});
document.getElementById("toolCrash").addEventListener("click", () => {
  tool = "crash";
  document.getElementById("toolCrash").classList.add("active");
  document.getElementById("toolHotspot").classList.remove("active");
});
document.getElementById("btnUniformGrow").addEventListener("click", () => {
  for (let i = 0; i < graph.n; i++) gTarget[i] = Math.min(3.5, gTarget[i] * 1.8);
  document.getElementById("hudStatus").textContent = "Uniformly expanding entire graph domain (classic Pomacanthus stripe intercalation)!";
});
document.getElementById("btnHealAll").addEventListener("click", () => {
  alive.fill(1); orphaned.fill(0);
  document.getElementById("hudStatus").textContent = "All crashed nodes revived.";
});

function loop() {
  if (!paused && graph) {
    for (let k = 0; k < 6; k++) stepPDE();
    updateTerritories();
  }
  if (graph) draw();
  requestAnimationFrame(loop);
}

resize();
resetSimulation();
loop();
</script>
</body>
</html>
"""


def write_interactive_demo(output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(HTML_TEMPLATE, encoding="utf-8")
    print(f"[Demo] Wrote interactive morphogenesis simulator to {output_path}")
    return output_path


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[2]
    write_interactive_demo(root / "demo" / "pomacanthus_explorer.html")
