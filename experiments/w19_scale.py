#!/usr/bin/env python3
"""w0.19 — does the shared code scale to a LARGE population, or fragment into dialects?

Every result so far used N≈20 nodes. The open-network / swarm reading of the model (and w0.17's churn
result) rests on that small population. Naming-game theory warns that on LOCAL graphs a large population
coarsens slowly and can settle into regional "dialects" — clusters of nodes that agree internally but
disagree across clusters — which would break a single shared code. This study pushes N up on sparse graphs
and asks whether one global code still forms.

We reuse w0.13's graph construction (ring / small_world / random at mean degree k=4) with a variable node
count, keep the per-tick interaction budget proportional to N (so each node talks a comparable amount),
and run long enough for convergence. Per (topology, N) at a fixed moderate noise we measure:

  * |C|, d, word_error of the global code (fragmentation inflates word_error);
  * per-node coverage of the global code (low coverage = nodes hold only a local sub-code);
  * n_dialects — number of clusters when nodes are grouped by mutual codebook coverage (1 = one language);
  * conv_tick — ticks until the global min distance first reaches 90% of its final value.

Writes results/w19/scale.csv and prints the tables.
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
from experiments.w13_topology import build_edges
from self_organized_codes.codes import min_distance

OUT = Path("results/w19")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 5
DEGREE = 4
P = 0.06
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
TOL = 1
DIALECT_THRESH = 0.5           # two nodes share a dialect if mutual coverage >= this
N_GRID = [20, 60, 120]
TOPOS = ["ring", "small_world", "random"]
INTER_PER_NODE = 1             # interactions per tick = INTER_PER_NODE * N (budget scales with N)


def _ticks_for(n: int) -> int:
    return 6000 + 50 * n


def _checkpoints(ticks: int) -> list:
    return list(range(ticks // 8, ticks + 1, ticks // 8))


def _covered(reference: np.ndarray, subset: np.ndarray, tol: int = TOL) -> Optional[float]:
    if len(reference) == 0:
        return None
    if len(subset) == 0:
        return 0.0
    return sum(1 for g in reference if np.count_nonzero(subset != g, axis=1).min() <= tol) / len(reference)


def run_scale(topo: str, n_nodes: int, seed: int) -> dict:
    """Run a sparse-graph population of ``n_nodes`` and return global metrics + dialect/convergence stats."""
    rng = np.random.default_rng(seed)
    edges = build_edges(topo, n_nodes, DEGREE, np.random.default_rng(1000 + seed))
    n_edges = len(edges)
    nodes = [Store() for _ in range(n_nodes)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), w01.NEW_WEIGHT)
    babble, kappa, rad = PARAMS["babble"], PARAMS["kappa"], PARAMS["inhibit_radius"]
    inter = INTER_PER_NODE * n_nodes
    ticks = _ticks_for(n_nodes)
    cks = _checkpoints(ticks)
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
    conv = _conv_tick(d_trace)
    return {
        "code_size": len(g_words),
        "d": min_distance(g_words) if len(g_words) >= 2 else None,
        "word_error": word_error(g_words, P, np.random.default_rng(7000 + seed)),
        "coverage": mean(covs) if covs else None,
        "n_dialects": _count_dialects(node_codes),
        "conv_tick": conv,
        "ticks": ticks,
    }


def _conv_tick(trace: list) -> Optional[int]:
    """First checkpoint tick at which d reaches 90% of its final value."""
    vals = [(t, d) for t, d in trace if d is not None]
    if not vals:
        return None
    final = vals[-1][1]
    if final <= 0:
        return None
    for t, d in vals:
        if d >= 0.9 * final:
            return t
    return vals[-1][0]


def _count_dialects(node_codes: list, thresh: float = DIALECT_THRESH) -> int:
    """Union nodes whose codebooks mutually cover each other >= thresh; count components (empty codes skipped)."""
    idx = [i for i, c in enumerate(node_codes) if len(c) > 0]
    parent = {i: i for i in idx}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            i, j = idx[a], idx[b]
            ci, cj = node_codes[i], node_codes[j]
            mutual = min(_covered(ci, cj) or 0.0, _covered(cj, ci) or 0.0)
            if mutual >= thresh:
                parent[find(i)] = find(j)
    return len({find(i) for i in idx}) if idx else 0


def _agg(xs: list) -> tuple:
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main() -> None:
    t0 = time.time()
    rows = []
    for topo in TOPOS:
        for n in N_GRID:
            acc = {k: [] for k in ("code_size", "d", "word_error", "coverage", "n_dialects", "conv_tick")}
            for s in range(SEEDS):
                m = run_scale(topo, n, s)
                for k in acc:
                    acc[k].append(m[k])
            rows.append({"topology": topo, "N": n,
                         **{k: _agg(acc[k])[0] for k in acc}})
            r = rows[-1]
            dstr = "none" if r["d"] is None else f"{r['d']:.1f}"
            print(f"[{time.time()-t0:6.1f}s] {topo:>12} N={n:>4}: |C|={r['code_size']:.1f} d={dstr} "
                  f"werr={r['word_error']:.3f} cov={r['coverage']:.2f} dialects={r['n_dialects']:.1f} "
                  f"conv={r['conv_tick']:.0f}", flush=True)
    _dump(OUT / "scale.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path: Path, rows: list) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows: list) -> None:
    print(f"\n==== w0.19 scaling on sparse graphs (k={DEGREE}, p={P}) ====")
    print(f"{'topology':>12} {'N':>5} | {'|C|':>5} {'d':>5} {'werr':>6} {'coverage':>9} "
          f"{'dialects':>9} {'conv_tick':>10}")
    for r in rows:
        dstr = "none" if r["d"] is None else f"{r['d']:.1f}"
        print(f"{r['topology']:>12} {r['N']:>5} | {r['code_size']:>5.1f} {dstr:>5} "
              f"{r['word_error']:>6.3f} {r['coverage']:>9.2f} {r['n_dialects']:>9.1f} {r['conv_tick']:>10.0f}")
    print("\ncoverage→1 and dialects→1 = one shared global code; dialects>1 or low coverage = fragmentation.")


if __name__ == "__main__":
    main()
