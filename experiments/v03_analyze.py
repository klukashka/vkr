#!/usr/bin/env python3
"""Summarize the v0.3 confirmation study.

For the headline block, pivots ``d_top`` / ``roles_covered`` / ``purity_mean`` / ``code_size`` by
named config and noise, and reports each config's breakdown point (highest noise keeping all roles
with purity ≥ 0.95). For the lever grids, prints mean ± std per cell. No third-party deps.

Run from the repo root::

    .venv/bin/python experiments/v03_analyze.py
"""

import csv
import glob
import os
from statistics import mean, pstdev

OUT = "results/v03"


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


def pivot_headline(path):
    rows = load(path)
    configs = sorted({r["config_name"] for r in rows},
                     key=lambda c: ["baseline", "lowdecay", "interact40", "lowdecay+inter", "consolidate"].index(c)
                     if c in ["baseline", "lowdecay", "interact40", "lowdecay+inter", "consolidate"] else 99)
    noises = sorted({fnum(r["noise"]) for r in rows})
    R = fnum(rows[0]["n_roles"])
    for metric in ("d_top", "roles_covered", "purity_mean", "code_size"):
        print(f"\n### headline — {metric}  (rows: config, cols: noise p;  R={R:.0f})")
        print(f"{'config':>16} | " + " ".join(f"{p:>7}" for p in noises))
        print("-" * (19 + 8 * len(noises)))
        for c in configs:
            cells = []
            for p in noises:
                g = [fnum(r[metric]) for r in rows if r["config_name"] == c and fnum(r["noise"]) == p]
                mu, _ = ag(g)
                cells.append("   n/a " if mu is None else f"{mu:7.2f}")
            print(f"{c:>16} | " + " ".join(cells))

    print(f"\n### breakdown point — highest p keeping all {R:.0f} roles with purity ≥ 0.95")
    for c in configs:
        ok = []
        for p in noises:
            g = [r for r in rows if r["config_name"] == c and fnum(r["noise"]) == p]
            rc, _ = ag([fnum(r["roles_covered"]) for r in g])
            pu, _ = ag([fnum(r["purity_mean"]) for r in g])
            dt, _ = ag([fnum(r["d_top"]) for r in g])
            if rc is not None and rc >= R - 1e-6 and pu is not None and pu >= 0.95:
                ok.append((p, dt))
        if ok:
            pmax, dt = max(ok, key=lambda t: t[0])
            print(f"{c:>16}: stable up to p={pmax:<5}  (d_top there ≈ {dt:.2f})")
        else:
            print(f"{c:>16}: never stable in range")


def summarize_grid(path):
    rows = load(path)
    name = os.path.splitext(os.path.basename(path))[0]
    axes = [c for c in ("noise", "decay", "interactions_per_tick", "reinforce")
            if len({r[c] for r in rows}) > 1]
    print(f"\n{'='*90}\n### {name}  (axes: {', '.join(axes)})\n{'='*90}")
    print("  ".join(f"{a:>20}" for a in axes) + "  |  "
          + "  ".join(f"{m:>14}" for m in ("d_top", "roles_covered", "purity_mean", "code_size")))
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r[a] for a in axes), []).append(r)
    for k in sorted(groups, key=lambda t: tuple(fnum(x) for x in t)):
        g = groups[k]
        cells = []
        for m in ("d_top", "roles_covered", "purity_mean", "code_size"):
            mu, sd = ag([fnum(r[m]) for r in g])
            cells.append("n/a".rjust(14) if mu is None else f"{mu:6.2f}±{sd:<5.2f}".rjust(14))
        print("  ".join(f"{v:>20}" for v in k) + "  |  " + "  ".join(cells))


def main():
    hp = os.path.join(OUT, "headline_tuned.csv")
    if os.path.exists(hp):
        print("=" * 90 + "\n### HEADLINE: baseline vs tuned configs across noise\n" + "=" * 90)
        pivot_headline(hp)
    for p in sorted(glob.glob(os.path.join(OUT, "noise_x_*_hi.csv"))):
        summarize_grid(p)


if __name__ == "__main__":
    main()
