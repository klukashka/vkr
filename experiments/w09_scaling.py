#!/usr/bin/env python3
"""w0.9 — do the label-free rules scale? Scaling theta / inhibit_radius with n vs holding them fixed.

w0.6/w0.7/w0.8 all hit the same wall: with FIXED local rules (theta=2, inhibit_radius=4) the code
under-packs and finally collapses as the block length n grows (at n=20 the distance edge over a random
code is gone, and p=0.10 collapses). The mechanism predicts why — theta=2 is an ever smaller FRACTION of
n, so once p*n ~ theta words merge. The constructive claim is therefore: scale the local thresholds with
n and the effect should come back at any block length.

Here we compare, per (n, p), two rule sets judged the same way:

  fixed  : theta=2, inhibit_radius=4, extract_radius=2            (the w0.1 regime, n-independent)
  scaled : theta=round(n/6), inhibit_radius=round(n/3),           (thresholds as fractions of n,
           extract_radius=round(n/6)                                calibrated so n=12 == the fixed regime)

We report |C|, d and blind self-decode word-error for both, and check that the SCALED rules (a) keep the
noise trend (|C| down, d up with p), (b) avoid the large-n collapse at p=0.10, and (c) let d grow with n.

theta lives as a module global read at call time by run_to_nodes (w02); block length is w01.N_BITS. We set
both per n. Writes results/w09/scaling.csv and prints fixed-vs-scaled tables.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
import experiments.w02_robustness as w02
from self_organized_codes.codes import min_distance
from experiments.w02_robustness import run_to_nodes, extract_k
from experiments.w08_benchmark import word_error_local

OUT = Path("results/w09")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 12
TICKS = 6000
P_TEST = [0.02, 0.06, 0.10]
N_GRID = [12, 16, 20, 24]
KAPPA = 0.4
BABBLE = 0.05
MIN_SHARE = 0.02


def rules_for(n, scaled):
    """Return (theta, inhibit_radius, extract_radius) for the fixed or scaled rule set."""
    if not scaled:
        return 2, 4, 2
    return max(1, round(n / 6)), max(2, round(n / 3)), max(1, round(n / 6))


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    rows = []
    for n in N_GRID:
        w01.N_BITS = n
        for scaled in (False, True):
            theta, rad, ext = rules_for(n, scaled)
            w02.THETA = theta  # run_to_nodes reads this at call time
            params = dict(babble=BABBLE, kappa=KAPPA, inhibit_radius=rad)
            for p in P_TEST:
                cs, ds, we = [], [], []
                for s in range(SEEDS):
                    nodes = run_to_nodes(p, s, params, ticks=TICKS)
                    words = extract_k(nodes, ext, MIN_SHARE)
                    cs.append(len(words))
                    if len(words) >= 2:
                        ds.append(min_distance(words))
                    we.append(word_error_local(words, p, np.random.default_rng(6000 + s)))
                rows.append({"n": n, "scaled": int(scaled), "theta": theta,
                             "inhibit_radius": rad, "extract_radius": ext, "p": p,
                             "code_size": _agg(cs)[0], "d": _agg(ds)[0], "d_sd": _agg(ds)[1],
                             "word_error": _agg(we)[0]})
            tag = "scaled" if scaled else "fixed"
            print(f"[{time.time()-t0:6.1f}s] n={n} {tag} (theta={theta},rad={rad}) done", flush=True)
    w01.N_BITS = 12
    w02.THETA = 2

    with (OUT / "scaling.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _report(rows):
    for scaled in (False, True):
        tag = "SCALED (theta~n/6, radius~n/3)" if scaled else "FIXED (theta=2, radius=4)"
        print(f"\n==== {tag}: |C| / d / word_err at p=0.02/0.06/0.10 ====")
        print(f"{'n':>4} | {'|C| (.02/.06/.10)':>18} | {'d (.02/.06/.10)':>20} | "
              f"{'err (.02/.06/.10)':>20} | trend")
        for n in N_GRID:
            g = {r["p"]: r for r in rows if r["n"] == n and r["scaled"] == int(scaled)}
            cs = [g[p]["code_size"] for p in P_TEST]
            ds = [g[p]["d"] for p in P_TEST]
            we = [g[p]["word_error"] for p in P_TEST]
            cstr = "/".join(f"{c:.1f}" for c in cs)
            dstr = "/".join("n/a" if d is None else f"{d:.1f}" for d in ds)
            estr = "/".join("n/a" if e is None else f"{e:.3f}" for e in we)
            c_down = all(cs[i] >= cs[i + 1] - 0.3 for i in range(len(cs) - 1))
            d_up = all(x is not None for x in ds) and all(ds[i] <= ds[i + 1] + 0.3 for i in range(len(ds) - 1))
            verdict = "OK" if (c_down and d_up) else ("|C|v " if c_down else "") + ("d^" if d_up else "")
            if any(c < 1.5 for c in cs) or any(d is None for d in ds):
                verdict += " COLLAPSE"
            print(f"{n:>4} | {cstr:>18} | {dstr:>20} | {estr:>20} | {verdict}")


if __name__ == "__main__":
    main()
