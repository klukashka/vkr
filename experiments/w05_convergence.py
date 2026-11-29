#!/usr/bin/env python3
"""w0.5 — convergence of the label-free code over time.

The practical-significance draft lists "slow convergence" as a limitation, but it was never quantified.
Here we snapshot the emergent code during a single run and ask: how many ticks until |C| and the minimum
distance d stabilise, and does the code stay put afterwards (or keep drifting)?

For each seed we run tick by tick, extracting (|C|, d) at a set of checkpoints. We report the mean
trajectory and, per seed, the convergence tick = first checkpoint from which d stays within 0.5 bit of its
final value for the rest of the run. Stability is the mean |d(final) - d(mid)| over the second half.

Writes results/w05/convergence.csv and prints the trajectory + convergence summary.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow direct `python experiments/w05_...`

from self_organized_codes.codes import min_distance
from experiments.w01_competitive import (
    Store, random_vector, transmit,
    N_NODES, INTERACTIONS, DECAY, MIN_WEIGHT, NEW_WEIGHT, REINFORCE, THETA,
)
from experiments.w02_robustness import extract_k

OUT = Path("results/w05")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 16
P_TEST = [0.02, 0.06]
CHECKPOINTS = [100, 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
BASELINE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
BAND = 0.5  # bits: "converged" once d stays within this of its final value


def run_with_snapshots(p, seed, params, checkpoints):
    """Run one population tick by tick and extract (|C|, d) at each checkpoint."""
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_NODES)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), NEW_WEIGHT)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    out = {}
    prev = 0
    for cp in checkpoints:
        for _ in range(cp - prev):
            for _ in range(INTERACTIONS):
                s, t = rng.choice(N_NODES, size=2, replace=False)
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
        prev = cp
        words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
        out[cp] = (len(words), min_distance(words) if len(words) >= 2 else None)
    return out


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _conv_tick(traj):
    """First checkpoint from which d stays within BAND of the final d for the rest of the run."""
    ds = [traj[cp][1] for cp in CHECKPOINTS]
    if any(d is None for d in ds):
        return None
    final = ds[-1]
    for i, cp in enumerate(CHECKPOINTS):
        if all(abs(ds[j] - final) <= BAND for j in range(i, len(ds))):
            return cp
    return CHECKPOINTS[-1]


def main():
    t0 = time.time()
    rows = []
    for p in P_TEST:
        trajs = [run_with_snapshots(p, s, BASELINE, CHECKPOINTS) for s in range(SEEDS)]
        print(f"[{time.time()-t0:6.1f}s] p={p} trajectories done", flush=True)
        for cp in CHECKPOINTS:
            cs = [tr[cp][0] for tr in trajs]
            ds = [tr[cp][1] for tr in trajs]
            rows.append({"p": p, "tick": cp, "code_size": _agg(cs)[0],
                         "d": _agg(ds)[0], "d_sd": _agg(ds)[1]})
        conv = [_conv_tick(tr) for tr in trajs]
        # drift in the second half: mean |d(cp) - d(final)| over checkpoints at/after half the run
        half = CHECKPOINTS[len(CHECKPOINTS) // 2]
        drift = []
        for tr in trajs:
            fin = tr[CHECKPOINTS[-1]][1]
            if fin is None:
                continue
            tail = [abs(tr[cp][1] - fin) for cp in CHECKPOINTS if cp >= half and tr[cp][1] is not None]
            if tail:
                drift.append(mean(tail))
        rows.append({"p": p, "tick": "conv", "code_size": None,
                     "d": _agg([c for c in conv if c is not None])[0], "d_sd": _agg(drift)[0]})
    _dump(OUT / "convergence.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    for p in P_TEST:
        g = [r for r in rows if r["p"] == p and r["tick"] != "conv"]
        print(f"\n==== convergence trajectory at p={p} (baseline) ====")
        print(f"{'tick':>6} | {'|C|':>6} | {'d':>12}")
        print("-" * 32)
        for r in g:
            d = "n/a" if r["d"] is None else f"{r['d']:.2f}±{r['d_sd']:.2f}"
            print(f"{r['tick']:>6} | {r['code_size']:>6.1f} | {d:>12}")
        c = [r for r in rows if r["p"] == p and r["tick"] == "conv"][0]
        print(f"mean convergence tick (d within {BAND} bit of final): {c['d']:.0f}  |  "
              f"mean 2nd-half drift of d: {c['d_sd']:.2f} bit")


if __name__ == "__main__":
    main()
