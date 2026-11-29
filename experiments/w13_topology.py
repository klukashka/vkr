#!/usr/bin/env python3
"""w0.13 — does the label-free noise->distance effect survive on a sparse / local network?

Every result so far (w0.1-w0.12) pairs speaker and listener UNIFORMLY at random over the whole
population: that is a complete graph / well-mixed field. Real self-organizing systems interact over a
SPARSE network, often a LOCAL one (neighbours on a lattice). Two things could break under locality:
  (1) the headline effect "more noise -> fewer, more separated codewords" might vanish, and
  (2) locality could FRAGMENT the global codebook into regional dialects (as cross-referent inhibition
      fragments meaning in w0.10), inflating |C| and lowering the global min distance d.

We keep the model identical and only change WHO may talk to WHOM: interactions are drawn from the edges
of a chosen graph instead of from all pairs. Topologies at matched mean degree k=4 isolate graph SHAPE
from the amount of connectivity, with the complete graph (k=19) as the well-mixed reference:
  * complete      - every pair (baseline, well-mixed)
  * random        - Erdos-Renyi at the same edge count (sparse, non-local)
  * ring          - k nearest neighbours on a cycle (sparse, LOCAL)
  * small_world   - ring + 10% rewiring (local with a few shortcuts)

Per (topology, p) we report emergent |C|, global min distance d, and blind decode word_error. Reuses the
w0.1 Store / extract / transmit / random_vector; only the pairing is replaced.

Writes results/w13/topology.csv.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from experiments.w01_competitive import Store, extract, random_vector, transmit

OUT = Path("results/w13")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 16
TICKS = 6000
N_NODES = w01.N_NODES          # 20
DEGREE = 4                      # mean degree for the sparse topologies
TICKS_INTER = w01.INTERACTIONS  # interactions per tick (20)
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
P_TEST = [0.00, 0.02, 0.06, 0.10]
TOPOS = ["complete", "random", "ring", "small_world"]


def build_edges(topo: str, n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Return an (E, 2) array of undirected edges for the named topology.

    :param topo: topology name.
    :param n: number of nodes.
    :param k: target mean degree for sparse topologies.
    :param rng: random generator (rewiring / regular wiring).
    :return: edge list as uint array of node-index pairs.
    """
    edges: set[tuple[int, int]] = set()

    def _add(a: int, b: int) -> None:
        if a != b:
            edges.add((min(a, b), max(a, b)))

    if topo == "complete":
        for a in range(n):
            for b in range(a + 1, n):
                _add(a, b)
    elif topo == "ring":
        half = k // 2
        for a in range(n):
            for j in range(1, half + 1):
                _add(a, (a + j) % n)
    elif topo == "small_world":
        half = k // 2
        base = [(a, (a + j) % n) for a in range(n) for j in range(1, half + 1)]
        for a, b in base:
            if rng.random() < 0.10:
                _add(a, int(rng.integers(n)))   # rewire one endpoint to a random shortcut
            else:
                _add(a, b)
    elif topo == "random":
        # Erdos-Renyi: pick n*k/2 distinct edges uniformly (same edge count as the sparse graphs)
        target = n * k // 2
        while len(edges) < target:
            _add(int(rng.integers(n)), int(rng.integers(n)))
    else:
        raise ValueError(topo)
    return np.array(sorted(edges), dtype=np.int64)


def run_pop_graph(p: float, seed: int, params: dict, edges: np.ndarray, ticks: int = TICKS) -> dict:
    """Run the label-free population but draw each interaction from a graph edge.

    :param p: BSC flip probability.
    :param seed: random seed.
    :param params: babble / kappa / inhibit_radius knobs.
    :param edges: (E, 2) undirected edge list the interactions are sampled from.
    :param ticks: number of ticks.
    :return: extract() metrics of the emergent global codebook.
    """
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_NODES)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), w01.NEW_WEIGHT)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    n_edges = len(edges)
    for _ in range(ticks):
        for _ in range(TICKS_INTER):
            e = edges[rng.integers(n_edges)]
            # randomize direction so either endpoint may speak
            s, t = (e[0], e[1]) if rng.random() < 0.5 else (e[1], e[0])
            speaker, listener = nodes[s], nodes[t]
            vec = random_vector(rng) if rng.random() < babble else speaker.choose(rng)
            if vec is None:
                vec = random_vector(rng)
            sent = transmit(vec, p, rng)
            idx, dist = listener.nearest(sent, rng)
            if idx >= 0 and dist <= w01.THETA:
                listener.reinforce(idx, sent, w01.REINFORCE)
                listener.inhibit(idx, rad, kappa)
            else:
                listener.add(sent, w01.NEW_WEIGHT)
        for nd in nodes:
            nd.forget(w01.DECAY, w01.MIN_WEIGHT)
    return extract(nodes)


def word_error_local(words: np.ndarray, p: float, rng: np.random.Generator, trials: int = 4000) -> float:
    """Blind nearest-neighbour decode error of a codebook over BSC(p).

    :param words: (K, n) codebook.
    :param p: BSC flip probability.
    :param rng: random generator.
    :param trials: number of Monte-Carlo transmissions.
    :return: fraction of transmissions decoded to the wrong codeword (0.0 if <2 words).
    """
    k, n = words.shape
    if k < 2:
        return 0.0
    src = rng.integers(k, size=trials)
    sent = words[src] ^ (rng.random((trials, n)) < p).astype(np.uint8)
    dist = (sent[:, None, :] != words[None, :, :]).sum(axis=2)
    return float(np.mean(dist.argmin(axis=1) != src))


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main() -> None:
    t0 = time.time()
    rows = []
    for topo in TOPOS:
        for p in P_TEST:
            cs, ds, we = [], [], []
            for s in range(SEEDS):
                edges = build_edges(topo, N_NODES, DEGREE, np.random.default_rng(1000 + s))
                m = run_pop_graph(p, s, PARAMS, edges)
                cs.append(m["code_size"])
                if m["d"] is not None:
                    ds.append(m["d"])
                we.append(word_error_local(m["words"], p, np.random.default_rng(7000 + s)))
            deg = 2 * len(build_edges(topo, N_NODES, DEGREE, np.random.default_rng(0))) / N_NODES
            rows.append({"topology": topo, "mean_degree": round(deg, 1), "p": p,
                         "code_size": _agg(cs)[0], "d": _agg(ds)[0], "word_error": _agg(we)[0]})
            r = rows[-1]
            dstr = "none" if r["d"] is None else f"{r['d']:.2f}"
            print(f"[{time.time()-t0:6.1f}s] {topo:>14} (k={r['mean_degree']}) p={p:.2f}: "
                  f"|C|={r['code_size']:.1f} d={dstr} werr={r['word_error']:.3f}", flush=True)
    _dump(OUT / "topology.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    print("\n==== noise->distance effect across network topologies (n=12, N=20) ====")
    print("d (min distance) at each p:")
    print(f"{'topology':>14} {'k':>4} | " + " | ".join(f"p={p:.2f}" for p in P_TEST))
    for topo in TOPOS:
        cells = []
        for p in P_TEST:
            r = [x for x in rows if x["topology"] == topo and x["p"] == p][0]
            cells.append("none" if r["d"] is None else f"{r['d']:.2f}")
        k = [x for x in rows if x["topology"] == topo][0]["mean_degree"]
        print(f"{topo:>14} {k:>4} | " + " | ".join(f"{c:>6}" for c in cells))
    print("\n|C| (emergent size) at each p:")
    for topo in TOPOS:
        cells = [f"{[x for x in rows if x['topology']==topo and x['p']==p][0]['code_size']:.1f}" for p in P_TEST]
        print(f"{topo:>14}      | " + " | ".join(f"{c:>6}" for c in cells))


if __name__ == "__main__":
    main()
