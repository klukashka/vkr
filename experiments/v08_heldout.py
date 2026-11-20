#!/usr/bin/env python3
"""v0.8 — held-out validation of the tuned "consolidate" regime.

The consolidate parameters (decay=0.01, new_weight=0.5, min_weight=0.2) were selected by sweeping
at n=12, R=4, p=0.04 to maximize d_top, so the headline numbers risk being overfit to that point.
Here we apply the SAME parameters, with no re-tuning, to conditions that were NOT used in the
selection (other n, R, p), and compare them to the default regime. If consolidate still matches or
beats the default across these held-out points, the regime generalizes and is not merely overfit.

Writes results/v08/heldout.csv and prints a per-condition comparison plus a verdict.
"""

import csv
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

from self_organized_codes.cli import run_one
from self_organized_codes.config import SimConfig

OUT = Path("results/v08")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 20
TICKS = 10_000
DEFAULT = dict(decay=0.03, new_weight=1.0, min_weight=0.1, ticks=TICKS)
CONSOLIDATE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)

# Held-out conditions: none is the selection point (n=12, R=4, p=0.04).
HELDOUT = [
    (16, 4, 0.04),
    (16, 4, 0.08),
    (20, 4, 0.06),
    (10, 4, 0.05),
    (12, 4, 0.09),
    (12, 6, 0.05),
    (12, 8, 0.06),
]


def main():
    t0 = time.time()
    jobs = []
    for n, R, p in HELDOUT:
        for name, over in (("default", DEFAULT), ("consolidate", CONSOLIDATE)):
            for s in range(SEEDS):
                jobs.append((name, SimConfig(n=n, n_roles=R, noise=p, seed=s, **over)))
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(run_one, [c for _, c in jobs]))
    for r, (name, _) in zip(rows, jobs):
        r["regime"] = name
    with (OUT / "heldout.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["regime"] + [c for c in rows[0] if c != "regime"])
        w.writeheader()
        w.writerows(rows)
    print(f"[{time.time()-t0:6.1f}s] {len(rows)} runs\n", flush=True)

    def agg(xs):
        xs = [x for x in xs if x is not None]
        return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)

    print("held-out conditions (NOT used to pick consolidate); 20 seeds\n")
    print(f"{'n':>3} {'R':>3} {'p':>5} | {'DEF d_top':>12} {'roles':>6} {'werr':>7} | "
          f"{'CONS d_top':>12} {'roles':>6} {'werr':>7} | winner")
    print("-" * 92)
    wins = {"consolidate": 0, "default": 0, "tie": 0}
    for n, R, p in HELDOUT:
        dg = [r for r in rows if r["regime"] == "default" and r["n"] == n and r["n_roles"] == R and r["noise"] == p]
        cg = [r for r in rows if r["regime"] == "consolidate" and r["n"] == n and r["n_roles"] == R and r["noise"] == p]
        dd, cd = agg([r["d_top"] for r in dg]), agg([r["d_top"] for r in cg])
        df_, cf = mean([(r["roles_covered"] or 0) / R for r in dg]), mean([(r["roles_covered"] or 0) / R for r in cg])
        dwe, cwe = agg([r["word_error"] for r in dg]), agg([r["word_error"] for r in cg])
        # winner: higher roles kept, then lower word_error, then higher d_top
        def score(frac, we, dt):
            return (round(frac, 2), -(we if we is not None else 1), dt if dt is not None else 0)
        sc_d, sc_c = score(df_, dwe[0], dd[0]), score(cf, cwe[0], cd[0])
        win = "consolidate" if sc_c > sc_d else ("default" if sc_d > sc_c else "tie")
        wins[win] += 1
        ds = lambda t: "n/a" if t[0] is None else f"{t[0]:.2f}±{t[1]:.2f}"
        print(f"{n:>3} {R:>3} {p:>5} | {ds(dd):>12} {df_:>6.2f} {dwe[0] or 0:>7.3f} | "
              f"{ds(cd):>12} {cf:>6.2f} {cwe[0] or 0:>7.3f} | {win}")
    print(f"\nVERDICT over {len(HELDOUT)} held-out points: "
          f"consolidate wins {wins['consolidate']}, default wins {wins['default']}, ties {wins['tie']}")
    print(f"DONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
