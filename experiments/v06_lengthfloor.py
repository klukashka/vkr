#!/usr/bin/env python3
"""v0.6 — the length floor n(R): shortest vector that still keeps all R roles.

v0.5 showed scaling is a length-budget question. Here we map it: for each message count R we sweep
the vector length n and find the smallest n at which the flat tuned model still keeps all R roles
(mean coverage ≥ 0.95) at channel noise p=0.04. The information floor is n ≥ log2(R); the question is
how much slack self-organization needs above it. merge_radius is set to min(2, n-1) so a tiny vector
is not merged into a single blob by the radius alone.

Writes results/v06/floor.csv and prints a coverage table plus the floor n_min(R).
"""

import csv
import math
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from statistics import mean

from self_organized_codes.cli import run_one
from self_organized_codes.config import SimConfig

OUT = Path("results/v06")
OUT.mkdir(parents=True, exist_ok=True)

TICKS = 10_000
SEEDS = 20
NOISE = 0.04
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)

N_GRID = {
    2: [2, 3, 4, 5, 6, 8],
    4: [3, 4, 5, 6, 8, 10],
    8: [4, 5, 6, 8, 10, 12],
    16: [5, 6, 8, 10, 12, 16],
    32: [6, 8, 10, 12, 16, 20],
}
COVER = 0.95  # mean roles-kept fraction required to count n as "enough"


def main():
    t0 = time.time()
    cfgs = [
        SimConfig(n=n, n_roles=R, noise=NOISE, merge_radius=min(2, n - 1), seed=s, **BASE)
        for R, ns in N_GRID.items()
        for n in ns
        for s in range(SEEDS)
    ]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(run_one, cfgs))
    with (OUT / "floor.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"[{time.time()-t0:6.1f}s] {len(rows)} runs\n", flush=True)

    print("roles-kept fraction (and mean d_top) by R x n   [p=0.04, consolidate, 20 seeds]\n")
    for R, ns in N_GRID.items():
        cells = []
        floor = None
        for n in ns:
            g = [r for r in rows if r["n_roles"] == R and r["n"] == n]
            frac = mean([(r["roles_covered"] or 0) / R for r in g])
            ds = [r["d_top"] for r in g if r["d_top"] is not None]
            dt = mean(ds) if ds else float("nan")
            cells.append(f"n={n}:{frac:.2f}/{dt:.1f}")
            if floor is None and frac >= COVER:
                floor = n
        log2R = math.log2(R)
        fl = floor if floor is not None else ">max"
        print(f"R={R:>2} (log2R={log2R:.1f}): " + "  ".join(cells))
        print(f"         -> floor n_min = {fl}   (slack over info floor: "
              f"{(floor - log2R):.1f} bits)" if floor else f"         -> floor n_min = {fl}")
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
