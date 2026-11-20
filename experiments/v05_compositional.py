#!/usr/bin/env python3
"""v0.5 — does compositional (factorized) structure let the code scale with R?

The flat model loses roles and distance as the number of messages R grows. Here we compare, at
fixed length n=12 and channel noise p=0.04 in the tuned "consolidate" regime, the flat model against
a compositional one where a role is m features of k=2 values (R = 2**m, vector split into m blocks).
For each R we report mean d_top, the fraction of roles kept, and the word-error rate.

Writes results/v05/flat.csv, results/v05/compositional.csv and prints a comparison table.

Run from the repo root::

    .venv/bin/python experiments/v05_compositional.py
"""

import csv
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean, pstdev

from self_organized_codes.cli import run_one
from self_organized_codes.compositional import compositional_metrics
from self_organized_codes.config import SimConfig

OUT = Path("results/v05")
OUT.mkdir(parents=True, exist_ok=True)

TICKS = 10_000
SEEDS = 20
NOISE = 0.04
N = 12
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)  # "consolidate" regime

R_VALUES = [2, 4, 8, 16, 64]          # flat: n_roles = R
M_VALUES = [1, 2, 3, 4, 6]            # compositional: R = 2**m, block_len = 12 // m  (12,6,4,3,2)


def _comp_worker(args):
    m, seed = args
    return compositional_metrics(N, m, 2, NOISE, base=BASE, seed=seed)


def agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), (pstdev(xs) if len(xs) > 1 else 0.0)) if xs else (None, None)


def main():
    t0 = time.time()

    # ---- flat ----
    flat_cfgs = [SimConfig(n=N, n_roles=R, noise=NOISE, seed=s, **BASE) for R in R_VALUES for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        flat_rows = list(pool.map(run_one, flat_cfgs))
    with (OUT / "flat.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(flat_rows[0]))
        w.writeheader()
        w.writerows(flat_rows)
    print(f"[{time.time()-t0:6.1f}s] flat: {len(flat_rows)} runs", flush=True)

    # ---- compositional ----
    comp_args = [(m, s) for m in M_VALUES for s in range(SEEDS)]
    with ProcessPoolExecutor() as pool:
        comp_rows = list(pool.map(_comp_worker, comp_args))
    with (OUT / "compositional.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0]))
        w.writeheader()
        w.writerows(comp_rows)
    print(f"[{time.time()-t0:6.1f}s] compositional: {len(comp_rows)} runs", flush=True)

    # ---- comparison table ----
    print(f"\nn={N}, p={NOISE}, consolidate regime, {SEEDS} seeds\n")
    print(f"{'R':>5} | {'FLAT d_top':>14} {'roles_kept':>11} {'werr':>8} | "
          f"{'COMP d_top':>14} {'roles_kept':>11} {'werr':>8}  (block_len)")
    print("-" * 92)
    for R, m in zip(R_VALUES, M_VALUES):
        fg = [r for r in flat_rows if r["n_roles"] == R]
        fd = agg([r["d_top"] for r in fg])
        frac_f = mean([(r["roles_covered"] or 0) / R for r in fg])
        fwe = agg([r["word_error"] for r in fg])
        cg = [r for r in comp_rows if r["R"] == R]
        cd = agg([r["d_top"] for r in cg])
        frac_c = mean([(r["roles_covered"] or 0) / R for r in cg])
        cwe = agg([r["word_error"] for r in cg])
        bl = cg[0]["block_len"]
        fd_s = "n/a" if fd[0] is None else f"{fd[0]:.2f}±{fd[1]:.2f}"
        cd_s = "n/a" if cd[0] is None else f"{cd[0]:.2f}±{cd[1]:.2f}"
        fwe_s = "n/a" if fwe[0] is None else f"{fwe[0]:.3f}"
        cwe_s = "n/a" if cwe[0] is None else f"{cwe[0]:.3f}"
        print(f"{R:>5} | {fd_s:>14} {frac_f:>11.2f} {fwe_s:>8} | {cd_s:>14} {frac_c:>11.2f} {cwe_s:>8}  ({bl})")

    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
