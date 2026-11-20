#!/usr/bin/env python3
"""v0.5b — compositional vs flat with length growing with the number of features.

v0.5 split a fixed n=12 into ever shorter blocks, which starved each feature and made the
compositional code fail. The fair test of the scaling hypothesis keeps the room per feature
constant: block length is fixed at L, so the full length is n = L*m and R = 2**m. We then ask
whether the compositional code keeps all R roles (and a positive distance) as R grows, where the
flat code of the same (n, R) collapses.

Writes results/v05b/flat.csv, results/v05b/compositional.csv and prints a comparison table.
"""

import csv
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

from self_organized_codes.cli import run_one
from self_organized_codes.compositional import compositional_metrics
from self_organized_codes.config import SimConfig

OUT = Path("results/v05b")
OUT.mkdir(parents=True, exist_ok=True)

TICKS = 10_000
SEEDS = 20
NOISE = 0.04
BLOCK_LEN = 6                 # constant room per feature
M_VALUES = [1, 2, 3, 4]      # R = 2**m = 2,4,8,16 ; n = 6*m = 6,12,18,24
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)


def _comp_worker(args):
    m, seed = args
    return compositional_metrics(BLOCK_LEN * m, m, 2, NOISE, base=BASE, seed=seed)


def agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), (pstdev(xs) if len(xs) > 1 else 0.0)) if xs else (None, None)


def main():
    t0 = time.time()
    flat_cfgs = [SimConfig(n=BLOCK_LEN * m, n_roles=2**m, noise=NOISE, seed=s, **BASE)
                 for m in M_VALUES for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        flat_rows = list(pool.map(run_one, flat_cfgs))
    with (OUT / "flat.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat_rows[0]))
        w.writeheader()
        w.writerows(flat_rows)
    print(f"[{time.time()-t0:6.1f}s] flat: {len(flat_rows)} runs", flush=True)

    comp_args = [(m, s) for m in M_VALUES for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        comp_rows = list(pool.map(_comp_worker, comp_args))
    with (OUT / "compositional.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0]))
        w.writeheader()
        w.writerows(comp_rows)
    print(f"[{time.time()-t0:6.1f}s] compositional: {len(comp_rows)} runs", flush=True)

    print(f"\nblock_len={BLOCK_LEN}, p={NOISE}, consolidate regime, {SEEDS} seeds  (n = {BLOCK_LEN}*m)\n")
    print(f"{'m':>3} {'n':>4} {'R':>5} | {'FLAT d_top':>13} {'roles':>6} {'werr':>7} | "
          f"{'COMP d_top':>13} {'roles':>6} {'werr':>7}")
    print("-" * 80)
    for m in M_VALUES:
        R = 2**m
        n = BLOCK_LEN * m
        fg = [r for r in flat_rows if r["n_roles"] == R and r["n"] == n]
        cg = [r for r in comp_rows if r["R"] == R]
        fd, cd = agg([r["d_top"] for r in fg]), agg([r["d_top"] for r in cg])
        ff = mean([(r["roles_covered"] or 0) / R for r in fg])
        fc = mean([(r["roles_covered"] or 0) / R for r in cg])
        fwe, cwe = agg([r["word_error"] for r in fg]), agg([r["word_error"] for r in cg])
        fd_s = "n/a" if fd[0] is None else f"{fd[0]:.2f}±{fd[1]:.2f}"
        cd_s = "n/a" if cd[0] is None else f"{cd[0]:.2f}±{cd[1]:.2f}"
        fwe_s = "n/a" if fwe[0] is None else f"{fwe[0]:.3f}"
        cwe_s = "n/a" if cwe[0] is None else f"{cwe[0]:.3f}"
        print(f"{m:>3} {n:>4} {R:>5} | {fd_s:>13} {ff:>6.2f} {fwe_s:>7} | {cd_s:>13} {fc:>6.2f} {cwe_s:>7}")
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
