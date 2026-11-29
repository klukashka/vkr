#!/usr/bin/env python3
"""w0.4 — decentralization of the label-free code (analogue of v0.11 for the no-role model).

v0.11 showed the ROLE-based code is fully replicated and fault-tolerant. That claim underpins the
"self-organization / fault tolerance" part of the practical-significance pitch, but it was only ever
tested on the role model. Here we test it on the LABEL-FREE competitive model (w0.1), where the code is
emergent and there are no roles to anchor anything.

Three measurements on a converged population (baseline regime, two noise levels):

  * Per-node coverage — extract a code from each single node alone and ask what fraction of the GLOBAL
    codewords it already contains (match = Hamming <= TOL). If coverage ~1, every node holds the whole code.
  * Redundancy — for each global codeword, how many of the N nodes hold a copy.
  * Dropout robustness — remove k of N nodes, re-extract from the survivors, and report retained |C|,
    coverage of the global code, and min distance. If the code survives large k, it is decentralised.

Also a small n_nodes sweep at EQUAL interaction budget (INTERACTIONS fixed), to check |C|/d do not hinge
on population size.

Writes results/w04/{coverage,dropout,nnodes}.csv and prints the tables.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow direct `python experiments/w04_...`

from self_organized_codes.codes import min_distance
from experiments.w01_competitive import N_BITS, N_NODES, INTERACTIONS
from experiments.w02_robustness import run_to_nodes, extract_k

OUT = Path("results/w04")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 16
TICKS = 6000
P_TEST = [0.02, 0.06]
BASELINE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
TOL = 1                      # a node "has" a global word if it holds one within this Hamming distance
DROP_K = [0, 5, 10, 15, 18]  # nodes removed out of N_NODES=20
DROP_TRIALS = 20            # random drop choices per seed
NNODES_GRID = [5, 10, 20, 40]


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _covered(global_words, subset_words, tol=TOL):
    """Fraction of global_words that have a match (Hamming <= tol) in subset_words."""
    if len(global_words) == 0:
        return None
    if len(subset_words) == 0:
        return 0.0
    hit = 0
    for g in global_words:
        d = np.count_nonzero(subset_words != g, axis=1)
        if d.min() <= tol:
            hit += 1
    return hit / len(global_words)


def main():
    t0 = time.time()
    cov_rows, drop_rows, nn_rows = [], [], []

    for p in P_TEST:
        per_node_cov, redundancy = [], []
        drop_acc = {k: {"size": [], "cov": [], "d": []} for k in DROP_K}
        for s in range(SEEDS):
            nodes = run_to_nodes(p, s, BASELINE, ticks=TICKS)
            g_words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
            if len(g_words) == 0:
                continue
            # per-node coverage + redundancy
            node_codes = [extract_k([nd], EXTRACT_RADIUS, MIN_SHARE) for nd in nodes]
            covs = [_covered(g_words, nc) for nc in node_codes]
            per_node_cov.extend([c for c in covs if c is not None])
            for g in g_words:
                cnt = sum(1 for nc in node_codes if len(nc) and
                          np.count_nonzero(nc != g, axis=1).min() <= TOL)
                redundancy.append(cnt)
            # dropout
            rng = np.random.default_rng(9000 + s)
            for k in DROP_K:
                for _ in range(DROP_TRIALS):
                    keep = rng.choice(N_NODES, size=N_NODES - k, replace=False)
                    sub = extract_k([nodes[i] for i in keep], EXTRACT_RADIUS, MIN_SHARE)
                    drop_acc[k]["size"].append(len(sub))
                    drop_acc[k]["cov"].append(_covered(g_words, sub))
                    if len(sub) >= 2:
                        drop_acc[k]["d"].append(min_distance(sub))
        cov_rows.append({"p": p, "per_node_coverage": _agg(per_node_cov)[0],
                         "per_node_coverage_sd": _agg(per_node_cov)[1],
                         "redundancy_mean": _agg(redundancy)[0], "n_nodes": N_NODES})
        for k in DROP_K:
            drop_rows.append({"p": p, "dropped": k, "kept": N_NODES - k,
                              "code_size": _agg(drop_acc[k]["size"])[0],
                              "coverage": _agg(drop_acc[k]["cov"])[0],
                              "d": _agg(drop_acc[k]["d"])[0]})
        print(f"[{time.time()-t0:6.1f}s] p={p} coverage+dropout done", flush=True)

    # n_nodes at equal budget
    for p in P_TEST:
        for nn in NNODES_GRID:
            cs, ds = [], []
            for s in range(SEEDS):
                nodes = _run_nnodes(p, s, BASELINE, nn, TICKS)
                words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
                cs.append(len(words))
                if len(words) >= 2:
                    ds.append(min_distance(words))
            nn_rows.append({"p": p, "n_nodes": nn, "code_size": _agg(cs)[0], "d": _agg(ds)[0]})
        print(f"[{time.time()-t0:6.1f}s] p={p} n_nodes sweep done", flush=True)

    _dump(OUT / "coverage.csv", cov_rows)
    _dump(OUT / "dropout.csv", drop_rows)
    _dump(OUT / "nnodes.csv", nn_rows)
    _report(cov_rows, drop_rows, nn_rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _run_nnodes(p, seed, params, n_nodes, ticks):
    """run_to_nodes with a custom node count but the SAME per-tick interaction budget."""
    from experiments.w01_competitive import Store, random_vector, transmit, \
        NEW_WEIGHT, REINFORCE, THETA, DECAY, MIN_WEIGHT
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(n_nodes)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), NEW_WEIGHT)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    for _ in range(ticks):
        for _ in range(INTERACTIONS):
            s, t = rng.choice(n_nodes, size=2, replace=False)
            speaker, listener = nodes[s], nodes[t]
            vec = random_vector(rng) if rng.random() < babble else speaker.choose(rng)
            if vec is None:
                vec = random_vector(rng)
            sent = transmit(vec, p, rng)
            idx, dist = listener.nearest(sent, rng)
            if idx >= 0 and dist <= THETA:
                listener.reinforce(idx, sent, REINFORCE)
                listener.inhibit(idx, rad, kappa)
            else:
                listener.add(sent, NEW_WEIGHT)
        for nd in nodes:
            nd.forget(DECAY, MIN_WEIGHT)
    return nodes


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(cov_rows, drop_rows, nn_rows):
    print("\n==== #10a per-node coverage & redundancy (N=20, baseline) ====")
    for r in cov_rows:
        print(f"  p={r['p']}: per-node coverage {r['per_node_coverage']:.2f}"
              f"±{r['per_node_coverage_sd']:.2f}  |  mean redundancy {r['redundancy_mean']:.1f}/{N_NODES}")

    print("\n==== #10b dropout robustness (re-extract from survivors) ====")
    print(f"{'p':>5} {'dropped':>7} {'kept':>5} | {'|C|':>6} {'coverage':>9} {'d':>6}")
    for r in drop_rows:
        d = "n/a" if r["d"] is None else f"{r['d']:.2f}"
        cov = "n/a" if r["coverage"] is None else f"{r['coverage']:.2f}"
        print(f"{r['p']:>5} {r['dropped']:>7} {r['kept']:>5} | "
              f"{r['code_size']:>6.1f} {cov:>9} {d:>6}")

    print("\n==== #10c n_nodes at equal per-tick budget ====")
    print(f"{'p':>5} {'n_nodes':>7} | {'|C|':>6} {'d':>6}")
    for r in nn_rows:
        d = "n/a" if r["d"] is None else f"{r['d']:.2f}"
        print(f"{r['p']:>5} {r['n_nodes']:>7} | {r['code_size']:>6.1f} {d:>6}")


if __name__ == "__main__":
    main()
