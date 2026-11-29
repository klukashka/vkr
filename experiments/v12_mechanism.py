#!/usr/bin/env python3
"""v0.12 — why does the minimum distance grow with channel noise?

Hypothesis (from node.receive): noise-driven selection against confusable pairs. A transmitted word of
role A arrives at a listener with ~n*p flipped bits. If that noisy copy lands within the merge radius
theta of the listener's record for a DIFFERENT role B, that record is penalised (weight *= kappa). The
closer two role centres are, and the larger p, the more often this cross-attribution happens. So close
pairs are unstable: cross-traffic erodes them, the losing role dies and is re-founded on a fresh random
word (~n/2 away). The stable configuration therefore has a minimum separation above the "confusion
radius", which grows with p -> minimum distance grows with noise.

Two tests:

Part A (confusion curve, pure sampling, no simulation): q(d, p) = probability that a BSC(p) copy of a
word is within theta of another word at Hamming distance d. This is the per-event selection pressure.
It should rise with p and fall with d; the distance where it becomes small predicts the stable floor.

Part B (causal seeding test): seed EVERY node with a 2-role code at a chosen minimum distance d0, then
run at noise p and read the final distance between the two role centres. Prediction: regardless of d0,
the distance converges to an attractor d*(p) that grows with p; seeding close (small d0) is driven
apart, and the CONFUSED-event fraction is higher at small d0 / high p. That is the mechanism in action.

Writes results/v12/{confusion,seeding}.csv and prints both tables.
"""

import csv
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

import numpy as np

from self_organized_codes.config import SimConfig
from self_organized_codes.simulation import Simulation

OUT = Path("results/v12")
OUT.mkdir(parents=True, exist_ok=True)

N = 12
THETA = 2          # merge_radius used everywhere in the study
MEM = dict(decay=0.01, new_weight=0.5, min_weight=0.2)  # consolidate regime (no ticks)
TICKS = 5000
SEED_W = 2.0       # weight each seed word starts with
SEEDS = 15
D0_GRID = [2, 4, 6, 8, 10]
P_GRID = [0.02, 0.04, 0.06, 0.08, 0.10]


# ----------------------------------------------------------------- Part A

def confusion_curve(trials=40000):
    """Sample q(d, p) = P(a BSC(p) copy of A lands within THETA of B), for d = dist(A, B).

    :return: list of rows with d, p, q (cross-attribution prob) and s (self-stay prob, d-independent).
    """
    rng = np.random.default_rng(12345)
    rows = []
    for p in P_GRID:
        # self-stay probability: copy stays within THETA of its own centre (depends only on p)
        flips_self = rng.random((trials, N)) < p
        s = float(np.mean(flips_self.sum(axis=1) <= THETA))
        for d in range(1, N + 1):
            A = np.zeros(N, np.uint8)
            B = np.zeros(N, np.uint8)
            B[:d] = 1
            flips = (rng.random((trials, N)) < p).astype(np.uint8)
            recv = A ^ flips
            within_b = np.count_nonzero(recv != B, axis=1) <= THETA
            rows.append({"d": d, "p": p, "q_cross": float(np.mean(within_b)), "s_self": s})
    return rows


# ----------------------------------------------------------------- Part B

def run_cell(args):
    """Seed a 2-role code at distance d0 in every node, run at noise p, return final metrics."""
    d0, p, s = args
    cfg = SimConfig(n=N, n_roles=2, noise=p, seed=s, init="empty", merge_radius=THETA, ticks=TICKS, **MEM)
    sim = Simulation(cfg)
    a = np.zeros(N, np.uint8)
    b = np.zeros(N, np.uint8)
    b[:d0] = 1
    for node in sim.nodes:
        node.add(a, 0, SEED_W)
        node.add(b, 1, SEED_W)
    res = sim.run()
    m = res.metrics
    tot = sum(res.outcomes.values()) or 1
    return {
        "d0": d0, "p": p, "seed": s,
        "d_top": m["d_top"], "roles": m["roles_covered"],
        "confused": res.outcomes.get("confused", 0) / tot,
        "created": res.outcomes.get("created", 0) / tot,
        "reinforced": res.outcomes.get("reinforced", 0) / tot,
    }


def main():
    t0 = time.time()

    # ---- Part A ----
    conf = confusion_curve()
    with (OUT / "confusion.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(conf[0]))
        w.writeheader()
        w.writerows(conf)
    print(f"[{time.time()-t0:6.1f}s] confusion curve done", flush=True)

    # ---- Part B ----
    jobs = [(d0, p, s) for d0 in D0_GRID for p in P_GRID for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        seed_rows = list(pool.map(run_cell, jobs))
    with (OUT / "seeding.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(seed_rows[0]))
        w.writeheader()
        w.writerows(seed_rows)
    print(f"[{time.time()-t0:6.1f}s] seeding runs done ({len(seed_rows)})", flush=True)

    _report(conf, seed_rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _report(conf, seed_rows):
    print("\n==== Part A: confusion pressure q(d,p) = P(noisy copy within theta of a word at distance d) ====")
    print(f"{'dist d':>6} | " + " ".join(f"p={p:<4}" for p in P_GRID))
    for d in range(1, N + 1):
        cells = []
        for p in P_GRID:
            q = next(r["q_cross"] for r in conf if r["d"] == d and r["p"] == p)
            cells.append(f"{q:6.3f}")
        print(f"{d:>6} | " + " ".join(cells))
    s_by_p = {p: next(r["s_self"] for r in conf if r["p"] == p) for p in P_GRID}
    print("self-stay s(p) (copy within theta of OWN centre): " +
          " ".join(f"p={p}:{s_by_p[p]:.3f}" for p in P_GRID))

    print("\n==== Part B: final distance after seeding at d0 (attractor test; R=2) ====")
    print("each cell = final d_top (mean); rows = seeded d0, cols = noise p")
    corner = "d0\\p"
    print(f"{corner:>6} | " + " ".join(f"{p:<6}" for p in P_GRID))
    for d0 in D0_GRID:
        cells = []
        for p in P_GRID:
            g = [r for r in seed_rows if r["d0"] == d0 and r["p"] == p]
            dt = _agg([r["d_top"] for r in g])
            cells.append("n/a   " if dt[0] is None else f"{dt[0]:<6.2f}")
        print(f"{d0:>6} | " + " ".join(cells))

    print("\nattractor view: final d_top averaged over ALL seeded d0, per p (should rise with p)")
    for p in P_GRID:
        g = [r for r in seed_rows if r["p"] == p]
        dt = _agg([r["d_top"] for r in g])
        cf = _agg([r["confused"] for r in g])
        print(f"  p={p}: final d_top={dt[0]:.2f}±{dt[1]:.2f}   confused-fraction={cf[0]:.3f}")

    print("\nconfused-fraction by seeded d0 (averaged over p; should fall as d0 grows)")
    for d0 in D0_GRID:
        g = [r for r in seed_rows if r["d0"] == d0]
        cf = _agg([r["confused"] for r in g])
        print(f"  d0={d0}: confused-fraction={cf[0]:.3f}")


if __name__ == "__main__":
    main()
