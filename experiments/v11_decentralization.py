#!/usr/bin/env python3
"""v0.11 — is the code really decentralized, or does it collapse onto a few nodes?

The whole framing of the work is "self-organization in a population". That only holds if the code is
genuinely distributed: carried redundantly across many nodes, not stored in one or two while the rest
are dead weight. We probe four things on the working regime, and then sweep the population size.

Part 1 (structure, per run):
  per_node_roles   : how many of the R roles a SINGLE node covers on its own (its private code).
  full_node_frac   : fraction of nodes that privately carry a usable word for ALL R roles.
  redundancy       : for each pooled codeword, how many nodes hold a record within merge_radius of it.
  weight_top1      : share of all pooled record weight sitting on the single heaviest node.
  participation    : effective fraction of nodes carrying the memory, (sum w)^2 / (N * sum w^2).

Part 2 (dropout robustness): extract the code from a random subset of k nodes and measure whether it
  still covers all roles and keeps its distance. Graceful degradation under node loss = distributed.

Part 3 (population sweep at EQUAL interaction budget): fix interactions_per_tick so total
  transmissions do not grow with N, then vary N. Tests whether the effect needs a population and how
  it scales when the same learning is spread over more (thinner) nodes.

Writes results/v11/{structure,dropout,popsweep}.csv and prints a summary.
"""

import csv
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from self_organized_codes.analysis import extract_code, top_word_indices
from self_organized_codes.codes import min_distance
from self_organized_codes.config import SimConfig
from self_organized_codes.simulation import Simulation

OUT = Path("results/v11")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 20
TICKS = 10_000
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)
RADIUS = 2
MIN_SHARE = 0.02

STRUCT_CONDS = [("R4 p0.06", 12, 4, 0.06), ("R8 p0.04", 12, 8, 0.04)]
DROPOUT_COND = (12, 4, 0.06)
DROPOUT_K = [1, 2, 3, 5, 10, 20]
DROPOUT_SUBSETS = 10
POP_COND = (12, 4, 0.06)
POP_SIZES = [4, 8, 20, 40, 80]
POP_BUDGET = 20   # transmissions per tick, held constant across N
POP_SEEDS = 15


def covers(nodes, R, radius, min_share):
    """Roles covered and top-word distance of the code extracted from ``nodes``.

    :return: ``(roles_covered, d_top_or_None)``.
    """
    code = extract_code(list(nodes), R, radius, min_share)
    top = top_word_indices(code)
    d = min_distance(code.words[top]) if len(top) >= 2 else None
    return len(top), d


def structure_row(nodes, R, label, seed):
    """Measure per-node coverage, codeword redundancy and weight concentration for one run."""
    # per-node private code
    per_node = [len(top_word_indices(extract_code([nd], R, RADIUS, MIN_SHARE))) for nd in nodes]
    full_frac = mean(1.0 if c == R else 0.0 for c in per_node)
    any_frac = mean(1.0 if c >= 1 else 0.0 for c in per_node)

    # redundancy: nodes holding a record within RADIUS of each pooled top word
    pooled = extract_code(list(nodes), R, RADIUS, MIN_SHARE)
    top = top_word_indices(pooled)
    reds = []
    for w in pooled.words[top]:
        cnt = sum(
            1 for nd in nodes
            if nd.size and int(np.count_nonzero(nd.vectors != w, axis=1).min()) <= RADIUS
        )
        reds.append(cnt)

    # weight concentration across nodes
    node_w = np.array([float(nd.weights.sum()) for nd in nodes])
    tot = node_w.sum()
    top1 = float(node_w.max() / tot) if tot > 0 else None
    part = float((tot ** 2) / (len(nodes) * np.sum(node_w ** 2))) if tot > 0 else None

    return {
        "condition": label, "seed": seed, "n_nodes": len(nodes), "R": R,
        "per_node_roles_mean": mean(per_node), "full_node_frac": full_frac, "any_node_frac": any_frac,
        "redundancy_mean": mean(reds) if reds else 0.0, "redundancy_min": min(reds) if reds else 0,
        "roles_pooled": len(top), "weight_top1_share": top1, "participation_frac": part,
    }


def main():
    t0 = time.time()

    # ---------- Part 1: structure ----------
    struct = []
    for label, n, R, p in STRUCT_CONDS:
        for s in range(SEEDS):
            sim = Simulation(SimConfig(n=n, n_roles=R, noise=p, seed=s, **BASE))
            sim.run()
            struct.append(structure_row(sim.nodes, R, label, s))
        print(f"[{time.time()-t0:6.1f}s] structure {label} done", flush=True)
    _dump(OUT / "structure.csv", struct)

    # ---------- Part 2: dropout robustness ----------
    n, R, p = DROPOUT_COND
    drop = []
    for s in range(SEEDS):
        sim = Simulation(SimConfig(n=n, n_roles=R, noise=p, seed=s, **BASE))
        sim.run()
        rng = np.random.default_rng(7000 + s)
        for k in DROPOUT_K:
            k = min(k, len(sim.nodes))
            rolls, ds, full = [], [], []
            for _ in range(DROPOUT_SUBSETS):
                idx = rng.choice(len(sim.nodes), size=k, replace=False)
                rc, d = covers([sim.nodes[i] for i in idx], R, RADIUS, MIN_SHARE)
                rolls.append(rc / R)
                full.append(1.0 if rc == R else 0.0)
                if d is not None:
                    ds.append(d)
            drop.append({"k": k, "seed": s, "roles_frac": mean(rolls),
                         "full_rate": mean(full), "d_top": mean(ds) if ds else None})
    print(f"[{time.time()-t0:6.1f}s] dropout done", flush=True)
    _dump(OUT / "dropout.csv", drop)

    # ---------- Part 3: population sweep at equal budget ----------
    n, R, p = POP_COND
    pop = []
    for N in POP_SIZES:
        for s in range(POP_SEEDS):
            cfg = SimConfig(n=n, n_roles=R, noise=p, seed=s, n_nodes=N,
                            interactions_per_tick=POP_BUDGET, **BASE)
            res = Simulation(cfg).run()
            m = res.metrics
            pop.append({"n_nodes": N, "seed": s, "d_top": m["d_top"],
                        "roles_covered": m["roles_covered"], "word_error": m["word_error"],
                        "role_error": m["role_error"]})
        print(f"[{time.time()-t0:6.1f}s] popsweep N={N} done", flush=True)
    _dump(OUT / "popsweep.csv", pop)

    _report(struct, drop, pop, R)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _f(t, nd=2):
    return "n/a" if t[0] is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}"


def _report(struct, drop, pop, R):
    print("\n==== Part 1: structure (per run) ====")
    print(f"{'condition':>10} | {'roles/node':>11} {'full-node%':>10} {'redund/word':>12} "
          f"{'redund-min':>10} | {'wt top1%':>9} {'particip%':>10}")
    for label in dict.fromkeys(r["condition"] for r in struct):
        g = [r for r in struct if r["condition"] == label]
        print(f"{label:>10} | {_f(_agg([r['per_node_roles_mean'] for r in g])):>11} "
              f"{100*mean(r['full_node_frac'] for r in g):>9.0f}% "
              f"{_f(_agg([r['redundancy_mean'] for r in g])):>12} "
              f"{_agg([r['redundancy_min'] for r in g])[0]:>10.1f} | "
              f"{100*_agg([r['weight_top1_share'] for r in g])[0]:>8.0f}% "
              f"{100*_agg([r['participation_frac'] for r in g])[0]:>9.0f}%")

    print("\n==== Part 2: dropout robustness (12,4,0.06; decode from k random nodes) ====")
    print(f"{'k nodes':>7} | {'roles kept':>11} {'all-roles rate':>15} {'d_top':>10}")
    for k in sorted({r["k"] for r in drop}):
        g = [r for r in drop if r["k"] == k]
        print(f"{k:>7} | {100*mean(r['roles_frac'] for r in g):>10.0f}% "
              f"{100*mean(r['full_rate'] for r in g):>14.0f}% {_f(_agg([r['d_top'] for r in g])):>10}")

    print("\n==== Part 3: population sweep at equal budget (interactions/tick=20) ====")
    print(f"{'N nodes':>7} | {'d_top':>11} {'roles/R':>8} {'word_err':>9} {'role_err':>9}")
    for N in sorted({r["n_nodes"] for r in pop}):
        g = [r for r in pop if r["n_nodes"] == N]
        print(f"{N:>7} | {_f(_agg([r['d_top'] for r in g])):>11} "
              f"{mean((r['roles_covered'] or 0)/R for r in g):>8.2f} "
              f"{_agg([r['word_error'] for r in g])[0]:>9.3f} "
              f"{_agg([r['role_error'] for r in g])[0]:>9.3f}")


if __name__ == "__main__":
    main()
