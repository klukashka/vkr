#!/usr/bin/env python3
"""v0.7 — honesty / robustness of the measurement.

Two worries about the headline numbers: (1) d_top cherry-picks the best word per role, so it can
flatter the code; (2) code extraction depends on two un-validated knobs — the clustering radius and
the min-weight share below which a cluster is dropped. Here we run each condition once and re-extract
the code under a grid of (radius, min_share), reporting d_top next to d and code_size each time, to
see whether the conclusions are stable or an artifact of the measurement choices.

Writes results/v07/honesty.csv and prints, per condition, the metric grid and its spread.
"""

import csv
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from self_organized_codes.analysis import cross_role_distance, decoding_error, extract_code, top_word_indices
from self_organized_codes.codes import min_distance
from self_organized_codes.config import SimConfig
from self_organized_codes.simulation import Simulation

OUT = Path("results/v07")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 20
TICKS = 10_000
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)

CONDITIONS = [  # (label, n, R, p)
    ("clean  R4 p0.04", 12, 4, 0.04),
    ("break  R4 p0.06", 12, 4, 0.06),
    ("nonoise R4 p0.0", 12, 4, 0.0),
    ("more   R8 p0.04", 12, 8, 0.04),
]
RADII = [1, 2, 3]
SHARES = [0.01, 0.02, 0.05, 0.10]


def metrics_from_nodes(nodes, R, radius, min_share, noise, rng):
    code = extract_code(nodes, R, radius, min_share)
    top = top_word_indices(code)
    d = min_distance(code.words)
    dtop = min_distance(code.words[top]) if top else None
    we, _ = decoding_error(code, noise, 1000, rng)
    pur = float(np.average(code.purity, weights=code.weights)) if code.size else None
    return {
        "code_size": code.size, "d": d, "d_top": dtop, "roles_covered": len(top),
        "purity_mean": pur, "word_error": we,
    }


def main():
    t0 = time.time()
    rows = []
    for label, n, R, p in CONDITIONS:
        for s in range(SEEDS):
            sim = Simulation(SimConfig(n=n, n_roles=R, noise=p, seed=s, **BASE))
            sim.run()
            rng = np.random.default_rng(1000 + s)
            for radius in RADII:
                for share in SHARES:
                    m = metrics_from_nodes(sim.nodes, R, radius, share, p, rng)
                    rows.append({"condition": label, "n": n, "R": R, "p": p,
                                 "radius": radius, "min_share": share, "seed": s, **m})
        print(f"[{time.time()-t0:6.1f}s] {label} done", flush=True)

    with (OUT / "honesty.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def agg(xs):
        xs = [x for x in xs if x is not None]
        return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)

    for label, n, R, p in CONDITIONS:
        print(f"\n{'='*78}\n### {label}  (R={R}, info floor d_top is picked from code_size words)\n{'='*78}")
        print(f"{'radius':>6} {'share':>6} | {'code_size':>12} {'d_top':>12} {'d(all)':>12} "
              f"{'roles':>6} {'werr':>7}")
        dtops = []
        for radius in RADII:
            for share in SHARES:
                g = [r for r in rows if r["condition"] == label and r["radius"] == radius and r["min_share"] == share]
                cs = agg([r["code_size"] for r in g])
                dt = agg([r["d_top"] for r in g])
                dd = agg([r["d"] for r in g])
                rc = mean([r["roles_covered"] / R for r in g])
                we = agg([r["word_error"] for r in g])
                if dt[0] is not None:
                    dtops.append(dt[0])
                print(f"{radius:>6} {share:>6} | {cs[0]:6.1f}±{cs[1]:<4.1f} {_s(dt):>12} {_s(dd):>12} "
                      f"{rc:>6.2f} {_s(we,3):>7}")
        if dtops:
            print(f"  d_top across all knobs: {min(dtops):.2f}..{max(dtops):.2f} "
                  f"(spread {max(dtops)-min(dtops):.2f})")
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _s(t, nd=2):
    return "n/a" if t[0] is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}"


if __name__ == "__main__":
    main()
