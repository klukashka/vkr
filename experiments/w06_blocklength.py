#!/usr/bin/env python3
"""w0.6 — block length (n) dependence of the label-free code.

Every label-free result so far used n=12 bits. The obvious critique is "is this an n=12 artifact?".
Here we sweep the block length n with the SAME local rules (babble, kappa, inhibit_radius, theta all
fixed) and check that the headline noise effect — more noise -> fewer, more separated codewords
(|C| down, d up) — survives at each n, and we report how the achievable distance scales with n.

Implementation note: the w0.1 core reads the block length from the module global ``w01.N_BITS`` at call
time (Store, random_vector, transmit all use it), so we set that global per n and reuse run_to_nodes /
extract_k unchanged.

Writes results/w06/blocklength.csv and prints a |C|/d table per n across p.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow direct `python experiments/w06_...`

import experiments.w01_competitive as w01
from self_organized_codes.codes import min_distance
from experiments.w02_robustness import run_to_nodes, extract_k

OUT = Path("results/w06")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 16
TICKS = 6000
P_TEST = [0.02, 0.06, 0.10]
N_GRID = [8, 10, 12, 16, 20]
BASELINE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    rows = []
    for n in N_GRID:
        w01.N_BITS = n  # Store / random_vector / transmit read this at call time
        for p in P_TEST:
            cs, ds = [], []
            for s in range(SEEDS):
                nodes = run_to_nodes(p, s, BASELINE, ticks=TICKS)
                words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
                cs.append(len(words))
                if len(words) >= 2:
                    ds.append(min_distance(words))
            rows.append({"n": n, "p": p, "code_size": _agg(cs)[0], "code_size_sd": _agg(cs)[1],
                         "d": _agg(ds)[0], "d_sd": _agg(ds)[1]})
        print(f"[{time.time()-t0:6.1f}s] n={n} done", flush=True)
    w01.N_BITS = 12  # restore
    _dump(OUT / "blocklength.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    print("\n==== block-length sweep: |C| and d per n across p (baseline rules) ====")
    print(f"{'n':>4} | " + " | ".join(f"p={p}: |C|/d" for p in P_TEST) + " | trend")
    for n in N_GRID:
        g = {r["p"]: r for r in rows if r["n"] == n}
        cells = []
        for p in P_TEST:
            r = g[p]
            d = "n/a" if r["d"] is None else f"{r['d']:.2f}"
            cells.append(f"{r['code_size']:.1f}/{d}")
        cs = [g[p]["code_size"] for p in P_TEST]
        ds = [g[p]["d"] for p in P_TEST]
        c_down = all(cs[i] >= cs[i + 1] - 0.3 for i in range(len(cs) - 1))
        d_up = all(x is not None for x in ds) and all(ds[i] <= ds[i + 1] + 0.3 for i in range(len(ds) - 1))
        verdict = "OK" if (c_down and d_up) else ("|C|v " if c_down else "") + ("d^" if d_up else "")
        print(f"{n:>4} | " + " | ".join(f"{c:>10}" for c in cells) + f" | {verdict}")


if __name__ == "__main__":
    main()
