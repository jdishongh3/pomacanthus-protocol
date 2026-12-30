"""Weighted task/dependency graph models, synthetic generators, and Python AST repo adapter."""

from __future__ import annotations

import ast
import math
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse

EXCLUDED_DIRS = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "build",
        "dist",
        ".mypy_cache",
        ".pytest_cache",
        ".ruff_cache",
        ".superpowers",
        "_work",
        "node_modules",
    }
)

BRANCH_NODES = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.ExceptHandler,
    ast.With,
    ast.AsyncWith,
    ast.BoolOp,
    ast.IfExp,
    ast.Match,
    ast.comprehension,
)

SECURITY_NAMES = frozenset(
    {
        "subprocess",
        "eval",
        "exec",
        "ast",
        "hashlib",
        "hmac",
        "sqlite3",
        "pickle",
        "ctypes",
        "socket",
        "tempfile",
        "shutil",
        "docker",
        "podman",
    }
)


@dataclass
class TaskGraph:
    """Undirected weighted computational task/dependency graph G = (V, E, w, m)."""

    name: str
    node_ids: list[str]
    masses: np.ndarray  # shape (n,), positive cognitive masses m_i > 0
    weights: sparse.csr_matrix  # shape (n, n), symmetric nonnegative w_ij
    module_labels: list[str] = field(default_factory=list)
    positions: np.ndarray | None = None  # optional (n, 2) layout for visualization
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.masses = np.asarray(self.masses, dtype=np.float64)
        if np.any(self.masses <= 0):
            raise ValueError("All node masses m_i must be strictly positive.")
        self.weights = sparse.csr_matrix(self.weights, dtype=np.float64)
        self.weights.setdiag(0.0)
        self.weights.eliminate_zeros()
        # Ensure exact symmetry
        self.weights = 0.5 * (self.weights + self.weights.T)
        self.weights = self.weights.tocsr()
        if not self.module_labels:
            self.module_labels = ["default"] * len(self.node_ids)

    @property
    def n(self) -> int:
        return len(self.node_ids)

    @property
    def num_edges(self) -> int:
        return int(self.weights.nnz // 2)

    @property
    def total_mass(self) -> float:
        return float(np.sum(self.masses))

    def degrees(self) -> np.ndarray:
        return np.asarray(self.weights.sum(axis=1)).ravel()

    def neighbors(self, i: int) -> list[tuple[int, float]]:
        start, end = self.weights.indptr[i], self.weights.indptr[i + 1]
        cols = self.weights.indices[start:end]
        vals = self.weights.data[start:end]
        return [(int(j), float(w)) for j, w in zip(cols, vals)]

    def adjacency_list(self) -> list[list[tuple[int, float]]]:
        return [self.neighbors(i) for i in range(self.n)]

    def connected_components(self) -> list[list[int]]:
        n_comp, labels = sparse.csgraph.connected_components(
            self.weights, directed=False, return_labels=True
        )
        comps: list[list[int]] = [[] for _ in range(n_comp)]
        for idx, cid in enumerate(labels):
            comps[int(cid)].append(idx)
        return comps


def make_ring_graph(n: int = 60, mass: float = 100.0) -> TaskGraph:
    """1D periodic ring graph (exact discrete Pomacanthus stripe testbed)."""
    rows, cols, data = [], [], []
    for i in range(n):
        j = (i + 1) % n
        rows.extend([i, j])
        cols.extend([j, i])
        data.extend([1.0, 1.0])
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pos = np.column_stack([np.cos(angles), np.sin(angles)])
    return TaskGraph(
        name=f"ring-{n}",
        node_ids=[f"r{i:03d}" for i in range(n)],
        masses=np.full(n, mass, dtype=np.float64),
        weights=W,
        module_labels=[f"sec{i // max(1, n // 4)}" for i in range(n)],
        positions=pos,
    )


def make_grid_graph(nx: int = 12, ny: int = 10, mass: float = 100.0) -> TaskGraph:
    """2D lattice graph (2D morphogenetic sheet testbed)."""
    n = nx * ny
    rows, cols, data = [], [], []
    pos = np.zeros((n, 2), dtype=np.float64)
    for y in range(ny):
        for x in range(nx):
            i = y * nx + x
            pos[i] = [x / max(1, nx - 1), y / max(1, ny - 1)]
            if x + 1 < nx:
                j = y * nx + (x + 1)
                rows.extend([i, j])
                cols.extend([j, i])
                data.extend([1.0, 1.0])
            if y + 1 < ny:
                j = (y + 1) * nx + x
                rows.extend([i, j])
                cols.extend([j, i])
                data.extend([1.0, 1.0])
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    return TaskGraph(
        name=f"grid-{nx}x{ny}",
        node_ids=[f"g_{x}_{y}" for y in range(ny) for x in range(nx)],
        masses=np.full(n, mass, dtype=np.float64),
        weights=W,
        module_labels=[f"quad_{(y // (ny // 2)) * 2 + (x // (nx // 2))}" for y in range(ny) for x in range(nx)],
        positions=pos,
    )


def make_modular_sbm_graph(
    num_modules: int = 6,
    nodes_per_module: int = 16,
    intra_weight: float = 2.0,
    inter_weight: float = 0.25,
    extra_intra_prob: float = 0.12,
    inter_edges_per_pair: int = 2,
    seed: int = 42,
) -> TaskGraph:
    """Modular stochastic block graph mimicking multi-module software/service architectures.

    Each module has a strong internal backbone (like contiguous AST slices / service pipelines)
    plus random internal chords, connected to neighboring modules by sparse low-weight bridges.
    """
    rng = np.random.default_rng(seed)
    n = num_modules * nodes_per_module
    edge_map: dict[tuple[int, int], float] = {}

    def add(u: int, v: int, w: float) -> None:
        if u == v:
            return
        a, b = (u, v) if u < v else (v, u)
        edge_map[(a, b)] = max(edge_map.get((a, b), 0.0), w)

    masses = np.zeros(n, dtype=np.float64)
    node_ids: list[str] = []
    module_labels: list[str] = []
    pos = np.zeros((n, 2), dtype=np.float64)

    for m_idx in range(num_modules):
        base = m_idx * nodes_per_module
        center_angle = 2.0 * np.pi * m_idx / num_modules
        cx, cy = 3.2 * np.cos(center_angle), 3.2 * np.sin(center_angle)

        for local_i in range(nodes_per_module):
            u = base + local_i
            node_ids.append(f"M{m_idx}_n{local_i:02d}")
            module_labels.append(f"M{m_idx}")
            masses[u] = float(rng.uniform(80.0, 150.0))
            sub_angle = 2.0 * np.pi * local_i / nodes_per_module
            r_sub = 0.75 + 0.25 * (local_i % 2)
            pos[u] = [cx + r_sub * np.cos(sub_angle), cy + r_sub * np.sin(sub_angle)]
            # Strong local chain backbone + 2-hop cohesion
            if local_i + 1 < nodes_per_module:
                add(u, u + 1, intra_weight)
            if local_i + 2 < nodes_per_module:
                add(u, u + 2, 0.5 * intra_weight)

        # Random intra-module dependencies
        for i in range(nodes_per_module):
            for j in range(i + 3, nodes_per_module):
                if rng.random() < extra_intra_prob:
                    add(base + i, base + j, 0.7 * intra_weight)

        # Sparse bridges to next module (ring of modules) and occasional long-range API call
        nxt_mod = (m_idx + 1) % num_modules
        nxt_base = nxt_mod * nodes_per_module
        for _ in range(inter_edges_per_pair):
            u = base + int(rng.integers(0, nodes_per_module))
            v = nxt_base + int(rng.integers(0, nodes_per_module))
            add(u, v, inter_weight)
        if num_modules >= 4:
            across_mod = (m_idx + num_modules // 2) % num_modules
            across_base = across_mod * nodes_per_module
            add(
                base + int(rng.integers(0, nodes_per_module)),
                across_base + int(rng.integers(0, nodes_per_module)),
                0.7 * inter_weight,
            )

    rows, cols, data = [], [], []
    for (a, b), w in edge_map.items():
        rows.extend([a, b])
        cols.extend([b, a])
        data.extend([w, w])
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    return TaskGraph(
        name=f"sbm-{num_modules}x{nodes_per_module}",
        node_ids=node_ids,
        masses=masses,
        weights=W,
        module_labels=module_labels,
        positions=pos,
        metadata={"num_modules": num_modules, "nodes_per_module": nodes_per_module},
    )


def make_scale_free_mesh(n: int = 120, m_attach: int = 2, seed: int = 42) -> TaskGraph:
    """Scale-free hub-and-spoke service/microservice dependency mesh (Barabasi-Albert)."""
    rng = np.random.default_rng(seed)
    edge_map: dict[tuple[int, int], float] = {}
    deg = np.zeros(n, dtype=np.float64)

    init_k = max(3, m_attach + 1)
    for i in range(init_k):
        for j in range(i + 1, init_k):
            edge_map[(i, j)] = 1.5
            deg[i] += 1.0
            deg[j] += 1.0

    for new_node in range(init_k, n):
        probs = deg[:new_node] / max(1.0, deg[:new_node].sum())
        targets = rng.choice(new_node, size=min(m_attach, new_node), replace=False, p=probs)
        for t in targets:
            a, b = (int(t), new_node) if t < new_node else (new_node, int(t))
            w = float(rng.uniform(0.8, 2.0))
            edge_map[(a, b)] = w
            deg[a] += 1.0
            deg[b] += 1.0

    rows, cols, data = [], [], []
    for (a, b), w in edge_map.items():
        rows.extend([a, b])
        cols.extend([b, a])
        data.extend([w, w])
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    masses = rng.uniform(70.0, 220.0, size=n)
    return TaskGraph(
        name=f"scalefree-{n}",
        node_ids=[f"svc_{i:04d}" for i in range(n)],
        masses=masses,
        weights=W,
        module_labels=[f"tier_{min(3, int(math.log2(max(1, d))))}" for d in deg],
    )


def make_hierarchical_tree(branching: int = 3, depth: int = 4, seed: int = 42) -> TaskGraph:
    """Hierarchical DAG/tree with cross-sibling dependencies (theorem proving / build graph)."""
    rng = np.random.default_rng(seed)
    n = sum(branching**d for d in range(depth + 1))
    edge_map: dict[tuple[int, int], float] = {}
    module_labels = ["root"] * n

    for i in range(n):
        for b in range(branching):
            child = branching * i + b + 1
            if child < n:
                edge_map[(i, child)] = 2.0
                if i == 0:
                    module_labels[child] = f"branch_{b}"
                else:
                    module_labels[child] = module_labels[i]
        # Weak sibling cross-links within same parent
        first_c = branching * i + 1
        for b in range(branching - 1):
            u, v = first_c + b, first_c + b + 1
            if v < n:
                edge_map[(u, v)] = 0.6

    rows, cols, data = [], [], []
    for (a, b), w in edge_map.items():
        rows.extend([a, b])
        cols.extend([b, a])
        data.extend([w, w])
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    masses = rng.uniform(80.0, 160.0, size=n)
    return TaskGraph(
        name=f"tree-b{branching}-d{depth}",
        node_ids=[f"T{i:03d}" for i in range(n)],
        masses=masses,
        weights=W,
        module_labels=module_labels,
    )


def _discover_py_files(repo_root: Path) -> list[Path]:
    if (repo_root / ".git").exists():
        proc = subprocess.run(
            ["git", "-C", str(repo_root), "ls-files", "--cached", "--others", "--exclude-standard"],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0:
            found: list[Path] = []
            for line in proc.stdout.splitlines():
                rel = Path(line.strip())
                if (
                    rel.suffix == ".py"
                    and not any(p in EXCLUDED_DIRS or p.endswith(".egg-info") for p in rel.parts)
                    and (repo_root / rel).is_file()
                ):
                    found.append(rel)
            return sorted(set(found))
    out: list[Path] = []
    for path in repo_root.rglob("*.py"):
        rel = path.relative_to(repo_root)
        if not any(p in EXCLUDED_DIRS or p.endswith(".egg-info") for p in rel.parts):
            out.append(rel)
    return sorted(out)


def _module_names(rel: Path) -> list[str]:
    parts = list(rel.with_suffix("").parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []
    cands = [".".join(parts)]
    if parts[0] == "src" and len(parts) > 1:
        cands.append(".".join(parts[1:]))
    cands.append(parts[-1])
    return list(dict.fromkeys(cands))


def _slice_ranges(tree: ast.Module, total_lines: int, split_threshold: int) -> list[tuple[int, int]]:
    if total_lines <= split_threshold:
        return [(1, max(1, total_lines))]
    target = max(60, int(split_threshold * 0.85))
    bounds = sorted(
        {
            min([stmt.lineno, *[d.lineno for d in stmt.decorator_list]])
            for stmt in tree.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        }
    )
    bounds = [b for b in bounds if 1 < b <= total_lines]
    if not bounds:
        return [(1, total_lines)]
    slices: list[tuple[int, int]] = []
    cur = 1
    for b in bounds:
        if (b - cur) >= target and (total_lines - b + 1) >= max(20, target // 3):
            slices.append((cur, b - 1))
            cur = b
    slices.append((cur, total_lines))
    return slices


def build_python_repo_graph(
    repo_root: Path,
    split_threshold: int = 180,
    keep_largest_component: bool = False,
) -> TaskGraph:
    """Read-only adapter parsing a real Python git repo into a weighted TaskGraph."""
    root = repo_root.resolve()
    py_files = _discover_py_files(root)

    node_ids: list[str] = []
    masses: list[float] = []
    module_labels: list[str] = []
    file_to_indices: dict[str, list[int]] = {}
    mod_to_indices: dict[str, list[int]] = {}
    sym_to_idx: dict[tuple[str, str], int] = {}
    trees: dict[str, ast.Module] = {}
    node_spans: list[tuple[str, int, int, bool]] = []

    for rel in py_files:
        rel_posix = rel.as_posix()
        is_test = "tests" in rel.parts or rel.name.startswith("test_")
        src = (root / rel).read_text(encoding="utf-8", errors="replace")
        total_lines = len(src.splitlines())
        m_cands = _module_names(rel)
        top_mod = rel.parts[1] if len(rel.parts) > 2 and rel.parts[0] == "src" else rel.parts[0]

        try:
            tree = ast.parse(src, filename=rel_posix)
        except SyntaxError:
            idx = len(node_ids)
            node_ids.append(f"{rel_posix}#s0")
            masses.append(max(10.0, float(total_lines)))
            module_labels.append(top_mod)
            file_to_indices[rel_posix] = [idx]
            node_spans.append((rel_posix, 1, max(1, total_lines), is_test))
            for mc in m_cands:
                mod_to_indices.setdefault(mc, []).append(idx)
            continue

        trees[rel_posix] = tree
        ranges = _slice_ranges(tree, total_lines, split_threshold)
        f_indices: list[int] = []
        for s_idx, (s_line, e_line) in enumerate(ranges):
            loc = max(1, e_line - s_line + 1)
            branches = 0
            sec = 0
            syms: list[str] = []
            for stmt in tree.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    st_line = min([stmt.lineno, *[d.lineno for d in stmt.decorator_list]])
                    if s_line <= st_line <= e_line:
                        syms.append(stmt.name)
            for anode in ast.walk(tree):
                ln = getattr(anode, "lineno", None)
                if ln is None or not (s_line <= ln <= e_line):
                    continue
                if isinstance(anode, BRANCH_NODES):
                    branches += 1
                if sec == 0 and isinstance(anode, ast.Name) and anode.id in SECURITY_NAMES:
                    sec = 1
            cc = branches / max(1.0, loc / 50.0)
            mass = max(5.0, loc * (1.0 + 0.15 * cc + 0.25 * sec))
            nid = f"{rel_posix}#s{s_idx}" if len(ranges) > 1 else rel_posix
            idx = len(node_ids)
            node_ids.append(nid)
            masses.append(mass)
            module_labels.append(top_mod)
            f_indices.append(idx)
            node_spans.append((rel_posix, s_line, e_line, is_test))
            for sym in syms:
                for mc in m_cands:
                    sym_to_idx[(mc, sym)] = idx
        file_to_indices[rel_posix] = f_indices
        for mc in m_cands:
            mod_to_indices.setdefault(mc, []).extend(f_indices)

    edge_map: dict[tuple[int, int], float] = {}

    def add_edge(u: int, v: int, w: float) -> None:
        if u == v:
            return
        a, b = (u, v) if u < v else (v, u)
        edge_map[(a, b)] = max(edge_map.get((a, b), 0.0), w)

    for f_indices in file_to_indices.values():
        for k in range(len(f_indices) - 1):
            add_edge(f_indices[k], f_indices[k + 1], 2.0)

    for idx, (rel_posix, s_line, e_line, is_test) in enumerate(node_spans):
        tree = trees.get(rel_posix)
        if tree is None:
            continue
        for anode in ast.walk(tree):
            ln = getattr(anode, "lineno", None)
            if ln is None or not (s_line <= ln <= e_line):
                continue
            mod_refs: list[tuple[str, list[str]]] = []
            if isinstance(anode, ast.Import):
                for alias in anode.names:
                    mod_refs.append((alias.name, []))
            elif isinstance(anode, ast.ImportFrom) and anode.module:
                mod_refs.append((anode.module, [a.name for a in anode.names]))
            for mname, syms in mod_refs:
                targets: list[int] = []
                for sym in syms:
                    hit = sym_to_idx.get((mname, sym))
                    if hit is not None:
                        targets.append(hit)
                if not targets:
                    cands = mod_to_indices.get(mname) or mod_to_indices.get(mname.split(".")[-1])
                    if cands:
                        targets.append(cands[0])
                for tgt in targets:
                    tgt_file = node_spans[tgt][0]
                    if tgt_file == rel_posix:
                        continue
                    w = 0.6 if (is_test or node_spans[tgt][3]) else 1.0
                    add_edge(idx, tgt, w)

    n = len(node_ids)
    rows, cols, data = [], [], []
    for (a, b), w in edge_map.items():
        rows.extend([a, b])
        cols.extend([b, a])
        data.extend([w, w])
    W = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    g = TaskGraph(
        name=root.name,
        node_ids=node_ids,
        masses=np.asarray(masses, dtype=np.float64),
        weights=W,
        module_labels=module_labels,
        metadata={"repo_root": str(root)},
    )
    if keep_largest_component and g.n > 0:
        comps = g.connected_components()
        largest = max(comps, key=len)
        sub_W = g.weights[largest, :][:, largest]
        return TaskGraph(
            name=f"{root.name}-lcc",
            node_ids=[g.node_ids[i] for i in largest],
            masses=g.masses[largest],
            weights=sub_W,
            module_labels=[g.module_labels[i] for i in largest],
            metadata=dict(g.metadata),
        )
    return g
