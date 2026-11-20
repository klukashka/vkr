#!/usr/bin/env python3
"""v0.3 confirmation study around the tuned region found in v0.2.

v0.2 suggested the p≈0.06 breakdown is a memory churn/consolidation imbalance rather than a
noise limit. Here we confirm, with higher statistics (40 seeds), that tuned configurations
extend the monotone growth of ``d_top`` with noise while keeping all roles, and we re-measure
the three strongest levers (decay λ, interactions-per-tick, reinforcement a) on a finer grid.

Writes per-block CSVs and a combined ``all_runs.csv`` to ``results/v03/``.

Run from the repo root with the project venv::

    .venv/bin/python experiments/v03_confirm.py
"""

import csv
import itertools
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from self_organized_codes.cli import run_one
from self_organized_codes.config import SimConfig

OUT = Path("results/v03")
OUT.mkdir(parents=True, exist_ok=True)

TICKS = 10_000
SEEDS = 40

CENTER = dict(
    n=12, n_roles=4, n_nodes=20, merge_radius=2, decay=0.03, role_penalty=0.1,
    reinforce=1.0, new_weight=1.0, min_weight=0.1, init_records_per_role=3,
    turnover=0.0, interactions_per_tick=0, init="random", ticks=TICKS,
)

# Fine noise axis spanning the breakdown region.
PFINE = [0.0, 0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12, 0.15]

# Named tuned configurations (overrides relative to CENTER) for the headline comparison.
CONFIGS = {
    "baseline":        {},
    "lowdecay":        {"decay": 0.01},
    "interact40":      {"interactions_per_tick": 40},
    "lowdecay+inter":  {"decay": 0.01, "interactions_per_tick": 40},
    "consolidate":     {"decay": 0.01, "new_weight": 0.5, "min_weight": 0.2},
}


def build_named(config_overrides, noises, seeds):
    """Cross named configs x noise x seeds -> (tag, SimConfig) list."""
    out = []
    for cname, over in config_overrides.items():
        for p in noises:
            base = dict(CENTER)
            base.update(over)
            base["noise"] = p
            for s in range(seeds):
                out.append((cname, SimConfig(**base, seed=s)))
    return out


def build_axes(axes, seeds, tag):
    """Cross axes x seeds -> (tag, SimConfig) list; tag is constant."""
    keys = list(axes)
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        over = dict(CENTER)
        over.update(dict(zip(keys, combo)))
        for s in range(seeds):
            out.append((tag, SimConfig(**over, seed=s)))
    return out


def run_block(name, tagged):
    cfgs = [c for _, c in tagged]
    tags = [t for t, _ in tagged]
    with ProcessPoolExecutor() as pool:
        rows = list(pool.map(run_one, cfgs))
    for r, t in zip(rows, tags):
        r["config_name"] = t
        r["experiment"] = name
    fieldnames = ["experiment", "config_name"] + [c for c in rows[0] if c not in ("experiment", "config_name")]
    with (OUT / f"{name}.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    return rows, fieldnames


def main():
    t0 = time.time()
    all_rows, fieldnames = [], None

    blocks = [
        ("headline_tuned", build_named(CONFIGS, PFINE, SEEDS)),
        ("noise_x_decay_hi", build_axes(
            {"noise": [0.04, 0.06, 0.08, 0.10], "decay": [0.0, 0.005, 0.01, 0.02, 0.03]}, SEEDS, "grid")),
        ("noise_x_interact_hi", build_axes(
            {"noise": [0.04, 0.06, 0.08, 0.10], "interactions_per_tick": [0, 20, 40]}, SEEDS, "grid")),
        ("noise_x_reinforce_hi", build_axes(
            {"noise": [0.04, 0.06, 0.08, 0.10], "reinforce": [1.0, 2.0, 3.0, 4.0]}, SEEDS, "grid")),
    ]

    for name, tagged in blocks:
        tb = time.time()
        rows, fieldnames = run_block(name, tagged)
        all_rows.extend(rows)
        print(f"[{time.time()-t0:7.1f}s] {name:22s} {len(tagged):5d} runs "
              f"({time.time()-tb:5.1f}s), total {len(all_rows)}", flush=True)

    with (OUT / "all_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"DONE: {len(all_rows)} runs in {time.time()-t0:.1f}s -> {OUT/'all_runs.csv'}", flush=True)


if __name__ == "__main__":
    main()
