#!/usr/bin/env python3
"""Aggregate the v0.2 parameter study into readable summary tables.

Reads the per-block CSVs in ``results/v02/`` and, for each block, groups the runs by the
parameter(s) that vary within it and prints mean ± std of the key metrics. Also prints an
overall leaderboard of the configurations with the largest ``d_top`` among runs that keep all
roles. No third-party dependencies.

Run from the repo root::

    .venv/bin/python experiments/v02_analyze.py
"""

import csv
import glob
import os
from statistics import mean, pstdev

OUT = "results/v02"

CONFIG_COLS = [
    "n", "n_roles", "noise", "n_nodes", "turnover", "interactions_per_tick",
    "merge_radius", "decay", "min_weight", "new_weight", "reinforce", "role_penalty",
    "init", "init_records_per_role", "ticks",
]
METRICS = ["d_top", "d", "code_size", "roles_covered", "purity_mean", "word_error"]


def fnum(x):
    if x is None or x == "":
        return None
    try:
        return float(x)
    except ValueError:
        return x


def load(path):
    with open(path, newline="") as fh:
        return list(csv.DictReader(fh))


def agg(xs):
    xs = [v for v in xs if v is not None]
    if not xs:
        return None, None, 0
    return mean(xs), (pstdev(xs) if len(xs) > 1 else 0.0), len(xs)


def summarize_block(path):
    rows = load(path)
    name = os.path.splitext(os.path.basename(path))[0]
    # which config columns vary (ignore seed)?
    varying = [c for c in CONFIG_COLS if len({r[c] for r in rows}) > 1]
    print(f"\n{'='*100}\n### {name}   (varying: {', '.join(varying) or 'none'};  {len(rows)} runs)\n{'='*100}")
    # group key
    def key(r):
        return tuple(r[c] for c in varying)

    groups = {}
    for r in rows:
        groups.setdefault(key(r), []).append(r)

    header = "  ".join(f"{c:>14}" for c in varying)
    header += "  | " + "  ".join(f"{m:>16}" for m in METRICS)
    print(header)
    print("-" * len(header))
    for k in sorted(groups, key=lambda t: tuple(fnum(x) if fnum(x) is not None else 1e9 for x in t)):
        g = groups[k]
        cells = []
        for m in METRICS:
            mu, sd, nn = agg([fnum(r[m]) for r in g])
            cells.append("n/a".rjust(16) if mu is None else f"{mu:7.3f}±{sd:<6.3f}".rjust(16))
        label = "  ".join(f"{v:>14}" for v in k)
        print(f"{label}  | " + "  ".join(cells))


def leaderboard():
    rows = []
    allcsv = os.path.join(OUT, "all_runs.csv")
    files = [allcsv] if os.path.exists(allcsv) else glob.glob(os.path.join(OUT, "*.csv"))
    for p in files:
        if os.path.basename(p) == "run.log":
            continue
        rows.extend(load(p))
    # group by full config (collapse seeds); keep only all-roles-covered cells
    groups = {}
    for r in rows:
        k = tuple((c, r[c]) for c in CONFIG_COLS)
        groups.setdefault(k, []).append(r)
    scored = []
    for k, g in groups.items():
        rc = agg([fnum(r["roles_covered"]) for r in g])[0]
        R = fnum(g[0]["n_roles"])
        dt = agg([fnum(r["d_top"]) for r in g if fnum(r["d_top"]) is not None])
        pu = agg([fnum(r["purity_mean"]) for r in g])[0]
        we = agg([fnum(r["word_error"]) for r in g])[0]
        if dt[0] is None or rc is None or R is None:
            continue
        if rc < R - 1e-6:  # require (on average) all roles kept
            continue
        scored.append((dt[0], dt[1], dict(k), rc, pu, we, dt[2]))
    scored.sort(key=lambda t: -t[0])
    print(f"\n{'='*100}\n### LEADERBOARD — highest mean d_top with all roles kept (top 20)\n{'='*100}")
    print(f"{'d_top':>14}  {'purity':>7} {'werr':>7}  config")
    for dt, sd, cfg, rc, pu, we, nn in scored[:20]:
        short = (f"n={cfg['n']} R={cfg['n_roles']} p={cfg['noise']} N={cfg['n_nodes']} "
                 f"th={cfg['merge_radius']} lam={cfg['decay']} kap={cfg['role_penalty']} "
                 f"a={cfg['reinforce']} L={cfg['turnover']} m={cfg['init_records_per_role']}")
        print(f"{dt:6.3f}±{sd:<6.3f}  {pu or 0:7.3f} {we or 0:7.3f}  {short}")


def main():
    files = sorted(glob.glob(os.path.join(OUT, "*.csv")))
    files = [f for f in files if os.path.basename(f) != "all_runs.csv"]
    for p in files:
        summarize_block(p)
    leaderboard()


if __name__ == "__main__":
    main()
