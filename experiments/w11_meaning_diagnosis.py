#!/usr/bin/env python3
"""w0.11 — diagnose the meaning collapse of w0.10: tuning artifact or fundamental fragility?

w0.10 found grounded meaning is perfect at p<=0.02 but collapses at p>=0.06 (success ~ chance), far
earlier than codebook-sharing. Two suspects, same as every earlier breakdown (v0.2 / w0.6 / w0.9):
budget split across referents, and cross-referent inhibition. At the diagnostic point p=0.06 we vary each
factor independently from the w0.10 baseline (M=6, ticks=6000, kappa=0.4, radius=4) and watch whether
communicative success recovers:

  budget        : ticks in {6000, 12000, 24000}         (more total interactions, M=6)
  M_fixedticks  : M in {3, 6, 9} at ticks=6000          (more referents => less budget EACH)
  M_eqbudget    : M in {3, 6, 9} at ticks=1000*M         (same per-referent budget -> isolates M itself)
  kappa         : kappa in {0.4, 0.7, 1.0}              (1.0 = NO cross-referent inhibition)

If success climbs back toward 1.0 with budget / weaker inhibition / fewer referents, the collapse is a
tuning artifact and meaning self-organizes whenever the rules are matched to the load. chance = 1/M.

Reuses w0.10's run_pop / success_rate / _consensus. Writes results/w11/diagnosis.csv.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w10_meaning as w10
from experiments.w10_meaning import run_pop, success_rate, _consensus

OUT = Path("results/w11")
OUT.mkdir(parents=True, exist_ok=True)

P_DIAG = 0.06
SEEDS = 12
BASE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)


def run_cfg(p, seed, m, ticks, params):
    """Set M and ticks on the w0.10 module, run one game, return (consensus, success)."""
    w10.M_REF = m
    w10.TICKS = ticks
    names = run_pop(p, seed, params)
    aggr = [_consensus([names[nd][r] for nd in range(w10.N_NODES)])[1] for r in range(m)]
    succ = success_rate(names, p, np.random.default_rng(8000 + seed))
    return mean(aggr), succ


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _cell(label, m, ticks, params):
    cons, succ = [], []
    for s in range(SEEDS):
        c, u = run_cfg(P_DIAG, s, m, ticks, params)
        cons.append(c)
        succ.append(u)
    return {"factor": label, "M": m, "ticks": ticks,
            "kappa": params["kappa"], "radius": params["inhibit_radius"],
            "chance": round(1.0 / m, 3),
            "consensus": _agg(cons)[0], "success": _agg(succ)[0], "success_sd": _agg(succ)[1]}


def main():
    t0 = time.time()
    rows = []

    def add(label, m, ticks, params):
        rows.append(_cell(label, m, ticks, params))
        r = rows[-1]
        print(f"[{time.time()-t0:6.1f}s] {label:>12} M={m} ticks={ticks} k={params['kappa']} "
              f"r={params['inhibit_radius']}: success={r['success']:.3f} (chance {r['chance']})", flush=True)

    # budget (M=6)
    for ticks in (6000, 12000, 24000):
        add("budget", 6, ticks, BASE)
    # M at fixed ticks
    for m in (3, 9):  # 6 already covered by budget@6000
        add("M_fixedticks", m, 6000, BASE)
    # M at equal per-referent budget
    for m in (3, 6, 9):
        add("M_eqbudget", m, 1000 * m, BASE)
    # inhibition strength (M=6, ticks=6000)
    for k in (0.7, 1.0):  # 0.4 already covered by budget@6000
        add("kappa", 6, 6000, {**BASE, "kappa": k})

    _dump(OUT / "diagnosis.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    print("\n==== meaning-collapse diagnosis at p=0.06 (w0.10 baseline: M=6, ticks=6000, k=0.4) ====")
    print(f"{'factor':>12} | {'M':>2} {'ticks':>6} {'k':>4} {'r':>2} | "
          f"{'chance':>6} {'consensus':>9} {'success':>14}")
    print("-" * 74)
    for r in rows:
        print(f"{r['factor']:>12} | {r['M']:>2} {r['ticks']:>6} {r['kappa']:>4} {r['radius']:>2} | "
              f"{r['chance']:>6} {r['consensus']:>9.2f} {r['success']:.3f}±{r['success_sd']:.3f}")
    print("\nbaseline (M=6, ticks=6000, k=0.4) success at p=0.06 was ~0.24 in w0.10.")


if __name__ == "__main__":
    main()
