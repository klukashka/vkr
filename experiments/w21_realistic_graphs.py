#!/usr/bin/env python3
"""w0.21 — does the shared code hold on graphs that mimic REAL communication structure?

w0.13 / w0.19 used generic topologies (complete, Erdos-Renyi, ring, small-world). Real communication
networks are not generic: they are typically SCALE-FREE (a few high-degree hubs, heavy-tailed degree, as
in social / internet / citation graphs), MODULAR (dense communities joined by sparse bridges), or SPATIAL
(links by physical proximity, as in sensor meshes and swarms). Each stresses the model differently:

  * scale_free (Barabasi-Albert, m=2)  - hubs talk a lot; do they act as de-facto coordinators that
    impose one code and speed convergence (or does a single hub's idiosyncratic code dominate)?
  * modular (stochastic block model)   - communities with sparse inter-links; the natural breeding ground
    for regional DIALECTS. We add a cross-community agreement metric.
  * geometric (random geometric graph) - 2-D proximity links (swarm / mesh realism); local like a ring
    but in 2-D, so a dialect continuum is plausible at scale.
  * small_world                        - carried over as a known-good reference (one code, w0.19).

All graphs are made CONNECTED (components bridged) and tuned to mean degree ~k so shape, not connectivity,
is what differs. Per (topology, N) at a fixed moderate noise we report emergent |C|, global min distance d,
blind word_error, per-node coverage of the global code, a dialect count, and (modular) cross-community
agreement. Reuses the w0.1 dynamics and w0.19 metrics.

Writes results/w21/realistic.csv and prints the table.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from experiments.w01_competitive import Store, random_vector, transmit
from experiments.w02_robustness import extract_k, word_error
from experiments.w19_scale import _covered, _count_dialects, _conv_tick
from self_organized_codes.codes import min_distance

OUT = Path("results/w21")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 5
DEGREE = 4
P = 0.06
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
N_GRID = [20, 100]
TOPOS = ["small_world", "scale_free", "modular", "geometric"]
INTER_PER_NODE = 1


def _ensure_connected(n: int, edges: set, rng: np.random.Generator) -> None:
    """Bridge disconnected components in-place so the graph is connected (one random edge per merge)."""
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        parent[find(a)] = find(b)
    roots = sorted({find(i) for i in range(n)})
    while len(roots) > 1:
        r0, r1 = roots[0], roots[1]
        a = int(rng.choice([i for i in range(n) if find(i) == r0]))
        b = int(rng.choice([i for i in range(n) if find(i) == r1]))
        edges.add((min(a, b), max(a, b)))
        parent[find(a)] = find(b)
        roots = sorted({find(i) for i in range(n)})


def build_graph(topo: str, n: int, k: int, rng: np.random.Generator) -> tuple:
    """Return (edges (E,2) int array, community labels or None) for a realistic topology at mean degree ~k."""
    edges: set = set()
    labels: Optional[np.ndarray] = None

    def add(a: int, b: int) -> None:
        if a != b:
            edges.add((min(a, b), max(a, b)))

    if topo == "scale_free":
        m = max(1, k // 2)                              # BA: mean degree ~ 2m
        init = list(range(m + 1))
        for a in init:                                  # seed clique
            for b in init:
                add(a, b)
        targets = [i for i in init for _ in range(m)]   # preferential-attachment urn
        for new in range(m + 1, n):
            chosen = set()
            while len(chosen) < m:
                chosen.add(int(rng.choice(targets)))
            for t in chosen:
                add(new, t)
            targets.extend(chosen)
            targets.extend([new] * m)
    elif topo == "modular":
        n_comm = max(2, n // 20)                         # ~20 nodes per community
        labels = rng.integers(0, n_comm, size=n)
        for c in range(n_comm):                          # ensure every community non-empty
            labels[c] = c
        comm = {c: np.flatnonzero(labels == c).tolist() for c in range(n_comm)}
        for c, members in comm.items():                  # dense within community (internal degree ~k-1)
            if len(members) < 2:
                continue
            p_in = min(1.0, (k - 1) / max(1, len(members) - 1))
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    if rng.random() < p_in:
                        add(members[i], members[j])
        n_bridges = max(1, n // 10)                       # a few sparse inter-community bridges
        for _ in range(n_bridges):
            a, b = int(rng.integers(n)), int(rng.integers(n))
            if labels[a] != labels[b]:
                add(a, b)
    elif topo == "geometric":
        pts = rng.random((n, 2))
        radius = float(np.sqrt(k / (np.pi * n)))          # tune radius for mean degree ~k
        for i in range(n):
            d2 = ((pts - pts[i]) ** 2).sum(axis=1)
            for j in np.flatnonzero(d2 <= radius ** 2):
                add(i, int(j))
    elif topo == "small_world":
        half = k // 2
        for a in range(n):
            for j in range(1, half + 1):
                b = (a + j) % n
                if rng.random() < 0.10:
                    add(a, int(rng.integers(n)))
                else:
                    add(a, b)
    else:
        raise ValueError(topo)

    _ensure_connected(n, edges, rng)
    return np.array(sorted(edges), dtype=np.int64), labels


def run_graph(topo: str, n_nodes: int, seed: int) -> dict:
    """Run the label-free population over a realistic graph; return global + fragmentation metrics."""
    rng = np.random.default_rng(seed)
    edges, labels = build_graph(topo, n_nodes, DEGREE, np.random.default_rng(1000 + seed))
    n_edges = len(edges)
    mean_deg = 2 * n_edges / n_nodes
    nodes = [Store() for _ in range(n_nodes)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), w01.NEW_WEIGHT)
    babble, kappa, rad = PARAMS["babble"], PARAMS["kappa"], PARAMS["inhibit_radius"]
    inter = INTER_PER_NODE * n_nodes
    ticks = 6000 + 50 * n_nodes
    cks = list(range(ticks // 8, ticks + 1, ticks // 8))
    d_trace = []
    for t in range(1, ticks + 1):
        for _ in range(inter):
            e = edges[rng.integers(n_edges)]
            s, u = (e[0], e[1]) if rng.random() < 0.5 else (e[1], e[0])
            speaker, listener = nodes[s], nodes[u]
            vec = random_vector(rng) if rng.random() < babble else speaker.choose(rng)
            if vec is None:
                vec = random_vector(rng)
            sent = transmit(vec, P, rng)
            idx, dist = listener.nearest(sent, rng)
            if idx >= 0 and dist <= w01.THETA:
                listener.reinforce(idx, sent, w01.REINFORCE)
                listener.inhibit(idx, rad, kappa)
            else:
                listener.add(sent, w01.NEW_WEIGHT)
        for nd in nodes:
            nd.forget(w01.DECAY, w01.MIN_WEIGHT)
        if t in cks:
            g = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
            d_trace.append((t, min_distance(g) if len(g) >= 2 else None))

    g_words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
    node_codes = [extract_k([nd], EXTRACT_RADIUS, MIN_SHARE) for nd in nodes]
    covs = [c for c in (_covered(g_words, nc) for nc in node_codes) if c is not None]
    return {
        "mean_degree": round(mean_deg, 1),
        "code_size": len(g_words),
        "d": min_distance(g_words) if len(g_words) >= 2 else None,
        "word_error": word_error(g_words, P, np.random.default_rng(7000 + seed)),
        "coverage": mean(covs) if covs else None,
        "n_dialects": _count_dialects(node_codes),
        "cross_comm": _cross_community(node_codes, labels),
        "conv_tick": _conv_tick(d_trace),
    }


def _cross_community(node_codes: list, labels: Optional[np.ndarray]) -> Optional[float]:
    """Mean mutual coverage over node pairs in DIFFERENT communities (None if no labels). Low = dialects."""
    if labels is None:
        return None
    idx = [i for i, c in enumerate(node_codes) if len(c) > 0]
    vals = []
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            if labels[i] != labels[j]:
                vals.append(min(_covered(node_codes[i], node_codes[j]) or 0.0,
                                _covered(node_codes[j], node_codes[i]) or 0.0))
    return mean(vals) if vals else None


def _agg(xs: list) -> tuple:
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main() -> None:
    t0 = time.time()
    rows = []
    for topo in TOPOS:
        for n in N_GRID:
            acc = {k: [] for k in ("mean_degree", "code_size", "d", "word_error", "coverage",
                                    "n_dialects", "cross_comm", "conv_tick")}
            for s in range(SEEDS):
                m = run_graph(topo, n, s)
                for k in acc:
                    acc[k].append(m[k])
            rows.append({"topology": topo, "N": n, **{k: _agg(acc[k])[0] for k in acc}})
            r = rows[-1]
            dstr = "none" if r["d"] is None else f"{r['d']:.1f}"
            xc = "  -  " if r["cross_comm"] is None else f"{r['cross_comm']:.2f}"
            print(f"[{time.time()-t0:6.1f}s] {topo:>12} N={n:>4} (k={r['mean_degree']:.1f}): "
                  f"|C|={r['code_size']:.1f} d={dstr} werr={r['word_error']:.3f} "
                  f"cov={r['coverage']:.2f} xcomm={xc} conv={r['conv_tick']:.0f}", flush=True)
    _dump(OUT / "realistic.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path: Path, rows: list) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows: list) -> None:
    print(f"\n==== w0.21 realistic communication graphs (k~{DEGREE}, p={P}) ====")
    print(f"{'topology':>12} {'N':>5} {'k':>5} | {'|C|':>5} {'d':>5} {'werr':>6} "
          f"{'coverage':>9} {'xcomm':>6} {'dialects':>9} {'conv':>7}")
    for r in rows:
        dstr = "none" if r["d"] is None else f"{r['d']:.1f}"
        xc = "  -  " if r["cross_comm"] is None else f"{r['cross_comm']:.2f}"
        print(f"{r['topology']:>12} {r['N']:>5} {r['mean_degree']:>5.1f} | {r['code_size']:>5.1f} {dstr:>5} "
              f"{r['word_error']:>6.3f} {r['coverage']:>9.2f} {xc:>6} {r['n_dialects']:>9.1f} "
              f"{r['conv_tick']:>7.0f}")
    print("\ncoverage→1 = one shared code; xcomm (modular) low = per-community dialects; "
          "dialect count unreliable on local graphs (chaining).")


if __name__ == "__main__":
    main()
