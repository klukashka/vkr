#!/usr/bin/env python3
"""Summarize the v0.4 role-noise study: does d_top survive a noisy role label?

Prints, per config, d_top / roles_covered / purity pivoted by role_noise x channel noise, the
headline d_top vs role_noise at p=0.04, and a verdict: the largest role_noise at which d_top
still beats the random-code baseline (3.81) while keeping all roles. No third-party deps.
"""

import csv
import glob
import os
from collections import defaultdict
from statistics import mean, pstdev

OUT = "results/v04"
RANDOM_BASELINE = 3.81
R = 4.0


def fnum(x):
    if x in (None, ""):
        return None
    try:
        return float(x)
    except ValueError:
        return x


def load(p):
    with open(p, newline="") as fh:
        return list(csv.DictReader(fh))


def ag(xs):
    xs = [v for v in xs if v is not None]
    return (mean(xs), (pstdev(xs) if len(xs) > 1 else 0.0)) if xs else (None, None)


def pivot(rows, metric, rkey="role_noise", ckey="noise"):
    rs = sorted({fnum(r[rkey]) for r in rows})
    cs = sorted({fnum(r[ckey]) for r in rows})
    corner = "rn\\p"
    print(f"\n  {metric}  (rows: role_noise, cols: channel p)")
    print(f"    {corner:>6} | " + " ".join(f"{c:>6}" for c in cs))
    print("    " + "-" * (9 + 7 * len(cs)))
    for rn in rs:
        cells = []
        for c in cs:
            mu, _ = ag([fnum(r[metric]) for r in rows if fnum(r[rkey]) == rn and fnum(r[ckey]) == c])
            cells.append("   n/a" if mu is None else f"{mu:6.2f}")
        print(f"    {rn:>6} | " + " ".join(cells))


def grids():
    for p in sorted(glob.glob(os.path.join(OUT, "grid_*.csv"))):
        rows = load(p)
        name = os.path.splitext(os.path.basename(p))[0]
        print("\n" + "=" * 80 + f"\n### {name}\n" + "=" * 80)
        for m in ("d_top", "roles_covered", "purity_mean"):
            pivot(rows, m)


def headline():
    for p in sorted(glob.glob(os.path.join(OUT, "headline_*.csv"))):
        rows = load(p)
        name = os.path.splitext(os.path.basename(p))[0]
        rns = sorted({fnum(r["role_noise"]) for r in rows})
        print("\n" + "=" * 80 + f"\n### {name}  (channel p=0.04)\n" + "=" * 80)
        print(f"{'role_noise':>10} | {'d_top':>13} {'roles':>7} {'purity':>7} {'werr':>7}")
        survive = []
        for rn in rns:
            g = [r for r in rows if fnum(r["role_noise"]) == rn]
            dt, sd = ag([fnum(r["d_top"]) for r in g])
            rc, _ = ag([fnum(r["roles_covered"]) for r in g])
            pu, _ = ag([fnum(r["purity_mean"]) for r in g])
            we, _ = ag([fnum(r["word_error"]) for r in g])
            dts = "n/a" if dt is None else f"{dt:5.2f}±{sd:<4.2f}"
            print(f"{rn:>10} | {dts:>13} {rc or 0:7.2f} {pu or 0:7.2f} {we or 0:7.3f}")
            if dt is not None and dt > RANDOM_BASELINE and rc is not None and rc >= R - 1e-6:
                survive.append(rn)
        verdict = f"up to role_noise={max(survive)}" if survive else "fails even at role_noise=0"
        print(f"  VERDICT: d_top beats random ({RANDOM_BASELINE}) with all roles — {verdict}")


def main():
    headline()
    grids()


if __name__ == "__main__":
    main()
