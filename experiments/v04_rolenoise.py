#!/usr/bin/env python3
"""v0.4 — does the distance effect survive a noisy role label?

The central validity question: the role label was so far delivered error-free, so the observed
minimum distance could be an artifact of supervised information. Here we corrupt the label with
probability ``role_noise`` and ask whether ``d_top`` still rises with channel noise and stays
above the random-code baseline (≈3.81 for n=12, R=4), for the default and the tuned
("consolidate") memory regimes.

Writes per-block CSVs and ``all_runs.csv`` to ``results/v04/``.

Run from the repo root::

    .venv/bin/python experiments/v04_rolenoise.py
"""

import csv
import itertools
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

from self_organized_codes.cli import run_one
from self_organized_codes.config import SimConfig

OUT = Path("results/v04")
OUT.mkdir(parents=True, exist_ok=True)

TICKS = 10_000

CONFIGS = {
    "baseline":    dict(decay=0.03, new_weight=1.0, min_weight=0.1),
    "consolidate": dict(decay=0.01, new_weight=0.5, min_weight=0.2),
}
CENTER = dict(
    n=12, n_roles=4, n_nodes=20, merge_radius=2, role_penalty=0.1, reinforce=1.0,
    init_records_per_role=3, turnover=0.0, interactions_per_tick=0, init="random", ticks=TICKS,
)


def build(config_name, axes, seeds):
    over_cfg = CONFIGS[config_name]
    keys = list(axes)
    out = []
    for combo in itertools.product(*(axes[k] for k in keys)):
        base = dict(CENTER)
        base.update(over_cfg)
        base.update(dict(zip(keys, combo)))
        for s in range(seeds):
            out.append((config_name, SimConfig(**base, seed=s)))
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

    blocks = []
    # Block A: role_noise x channel noise, for both configs, 20 seeds.
    for cname in CONFIGS:
        blocks.append((f"grid_{cname}", build(
            cname,
            {"role_noise": [0.0, 0.05, 0.1, 0.2, 0.3, 0.5],
             "noise": [0.0, 0.02, 0.04, 0.06, 0.08, 0.10]},
            20)))
    # Block B: fine role_noise at the growth-regime channel noise p=0.04, 40 seeds.
    for cname in CONFIGS:
        blocks.append((f"headline_{cname}", build(
            cname,
            {"role_noise": [0.0, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5], "noise": [0.04]},
            40)))

    for name, tagged in blocks:
        tb = time.time()
        rows, fieldnames = run_block(name, tagged)
        all_rows.extend(rows)
        print(f"[{time.time()-t0:7.1f}s] {name:20s} {len(tagged):5d} runs "
              f"({time.time()-tb:5.1f}s), total {len(all_rows)}", flush=True)

    with (OUT / "all_runs.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)
    print(f"DONE: {len(all_rows)} runs in {time.time()-t0:.1f}s -> {OUT/'all_runs.csv'}", flush=True)


if __name__ == "__main__":
    main()
