#!/usr/bin/env python3
"""v0.2 comprehensive parameter study.

Sweeps every :class:`SimConfig` parameter against the noise axis (and a θ×κ grid) with
repeated seeds, so the marginal effect of each parameter and its interaction with channel
noise can be read off with statistics. Writes one tidy CSV per block to ``results/v02/`` and
a combined ``results/v02/all_runs.csv`` (one row per run: all config fields + all metrics).

Run from the repo root with the project venv::

    .venv/bin/python experiments/v02_grid.py
"""

import csv
import itertools
import time
from pathlib import Path

from concurrent.futures import ProcessPoolExecutor

from self_organized_codes.cli import run_one
from self_organized_codes.config import SimConfig

OUT = Path("results/v02")
OUT.mkdir(parents=True, exist_ok=True)

TICKS = 10_000
GRID_SEEDS = 16      # seeds per cell in a 2-D grid
HEAD_SEEDS = 30      # seeds for the headline 1-D noise sweep

# Operating point (centre); every block overrides one or two axes relative to this.
CENTER = dict(
    n=12, n_roles=4, n_nodes=20, merge_radius=2, decay=0.03, role_penalty=0.1,
    reinforce=1.0, new_weight=1.0, min_weight=0.1, init_records_per_role=3,
    turnover=0.0, interactions_per_tick=0, init="random", ticks=TICKS,
)

# noise grids
P6 = [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]
PFINE = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.15]

# Each block: (name, axes dict, seeds). Axes are crossed fully; "seed" is added on top.
BLOCKS = [
    ("noise_fine",          {"noise": PFINE},                                          HEAD_SEEDS),
    ("noise_x_merge",       {"noise": P6, "merge_radius": [1, 2, 3, 4, 5]},            GRID_SEEDS),
    ("noise_x_rolepen",     {"noise": P6, "role_penalty": [0.05, 0.1, 0.2, 0.5, 1.0]}, GRID_SEEDS),
    ("noise_x_decay",       {"noise": P6, "decay": [0.0, 0.01, 0.03, 0.06, 0.1, 0.2]}, GRID_SEEDS),
    ("noise_x_nodes",       {"noise": P6, "n_nodes": [5, 10, 20, 40, 80]},             GRID_SEEDS),
    ("noise_x_roles",       {"noise": P6, "n_roles": [1, 2, 4, 6, 8, 12]},             GRID_SEEDS),
    ("noise_x_turnover",    {"noise": P6, "turnover": [0.0, 0.01, 0.05, 0.1]},         GRID_SEEDS),
    ("noise_x_reinforce",   {"noise": P6, "reinforce": [0.5, 1.0, 2.0, 4.0]},          GRID_SEEDS),
    ("noise_x_minweight",   {"noise": P6, "min_weight": [0.05, 0.1, 0.2, 0.5]},        GRID_SEEDS),
    ("noise_x_initrec",     {"noise": P6, "init_records_per_role": [1, 3, 5, 10]},     GRID_SEEDS),
    ("noise_x_newweight",   {"noise": P6, "new_weight": [0.5, 1.0, 2.0]},              GRID_SEEDS),
    ("noise_x_interact",    {"noise": P6, "interactions_per_tick": [0, 20, 40]},       GRID_SEEDS),
    ("noise_x_length",      {"noise": P6, "n": [8, 10, 12, 14, 16]},                   GRID_SEEDS),
    ("merge_x_rolepen",     {"noise": [0.04], "merge_radius": [1, 2, 3, 4],
                             "role_penalty": [0.05, 0.1, 0.2, 0.5]},                   20),
]


def build_configs(axes, seeds):
    """Full cross product of the axes and seeds as :class:`SimConfig` objects."""
    keys = list(axes)
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        over = dict(CENTER)
        over.update(dict(zip(keys, combo)))
        for s in range(seeds):
            out.append(SimConfig(**over, seed=s))
    return out


def main():
    all_rows = []
    all_fieldnames = None
    t0 = time.time()
    for name, axes, seeds in BLOCKS:
        cfgs = build_configs(axes, seeds)
        tb = time.time()
        with ProcessPoolExecutor() as pool:
            rows = list(pool.map(run_one, cfgs))
        for r in rows:
            r["experiment"] = name
        fieldnames = ["experiment"] + [c for c in rows[0] if c != "experiment"]
        all_fieldnames = fieldnames
        with (OUT / f"{name}.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
        all_rows.extend(rows)
        print(f"[{time.time()-t0:7.1f}s] {name:18s} {len(cfgs):5d} runs "
              f"({time.time()-tb:5.1f}s), total {len(all_rows)}", flush=True)

    with (OUT / "all_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=all_fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"DONE: {len(all_rows)} runs in {time.time()-t0:.1f}s -> {OUT/'all_runs.csv'}", flush=True)


if __name__ == "__main__":
    main()
