#!/usr/bin/env python3
"""w0.12 — does soft cross-referent inhibition extend the meaning-robust noise range? (follow-up to w0.11)

w0.11 showed the w0.10 meaning collapse is a tuning artifact: at p=0.06, softening cross-referent
inhibition from kappa=0.4 to 0.7 restores perfect communicative success. But that was one noise point.
Here we sweep noise p for several kappa and check that soft inhibition does not merely fix p=0.06 but
EXTENDS the whole noise range over which shared meaning survives, and locate where kappa=0.7 itself breaks.

For kappa in {0.4 (collapsed baseline), 0.7 (recovered), 1.0 (no inhibition)}, M=6 referents, we report
per p: consensus, blind communicative success (chance=1/6≈0.167) and the min distance among meaning-words.

Reuses w0.10 run_pop / success_rate / _consensus. Writes results/w12/meaning_noise.csv.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w10_meaning as w10
from self_organized_codes.codes import min_distance
from experiments.w10_meaning import run_pop, success_rate, _consensus

OUT = Path("results/w12")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 12
M_REF = 6
TICKS = 6000
KAPPAS = [0.4, 0.7, 1.0]
P_TEST = [0.02, 0.06, 0.10, 0.14, 0.18]
BASE = dict(babble=0.05, inhibit_radius=4)
TOL = 1


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    w10.M_REF = M_REF
    w10.TICKS = TICKS
    rows = []
    for kappa in KAPPAS:
        params = {**BASE, "kappa": kappa}
        for p in P_TEST:
            cons, succ, dmean = [], [], []
            for s in range(SEEDS):
                names = run_pop(p, s, params)
                aggr = [_consensus([names[nd][r] for nd in range(w10.N_NODES)])[1] for r in range(M_REF)]
                cons.append(mean(aggr))
                # distinct consensus words -> meaning-code distance
                cwords = []
                for r in range(M_REF):
                    cw, _ = _consensus([names[nd][r] for nd in range(w10.N_NODES)])
                    if cw is not None and all(np.count_nonzero(cw != u) > TOL for u in cwords):
                        cwords.append(cw)
                if len(cwords) >= 2:
                    dmean.append(min_distance(np.array(cwords, np.uint8)))
                succ.append(success_rate(names, p, np.random.default_rng(8000 + s)))
            rows.append({"kappa": kappa, "p": p, "M": M_REF, "chance": round(1 / M_REF, 3),
                         "consensus": _agg(cons)[0], "success": _agg(succ)[0], "success_sd": _agg(succ)[1],
                         "d_meaning": _agg(dmean)[0]})
            r = rows[-1]
            print(f"[{time.time()-t0:6.1f}s] kappa={kappa} p={p}: success={r['success']:.3f} "
                  f"consensus={r['consensus']:.2f}", flush=True)
    _dump(OUT / "meaning_noise.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    print(f"\n==== meaning vs noise per kappa (M={M_REF}, chance={1/M_REF:.3f}) ====")
    print("success (consensus) at each p:")
    print(f"{'kappa':>6} | " + " | ".join(f"p={p}" for p in P_TEST))
    for kappa in KAPPAS:
        cells = []
        for p in P_TEST:
            r = [x for x in rows if x["kappa"] == kappa and x["p"] == p][0]
            cells.append(f"{r['success']:.2f}({r['consensus']:.2f})")
        print(f"{kappa:>6} | " + " | ".join(f"{c:>11}" for c in cells))
    # robust range: largest p with success >= 0.8 per kappa
    print("\nmeaning-robust range (max p with success >= 0.80):")
    for kappa in KAPPAS:
        ok = [r["p"] for r in rows if r["kappa"] == kappa and r["success"] is not None and r["success"] >= 0.80]
        print(f"  kappa={kappa}: up to p={max(ok) if ok else 'none'}")


if __name__ == "__main__":
    main()
