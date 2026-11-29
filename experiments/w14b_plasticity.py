#!/usr/bin/env python3
"""w0.14b — is the code's failure to track a changing channel fundamental or a plasticity-tuning artifact?

w0.14 found the label-free code is HYSTERETIC: after the noise p switches mid-run, the emergent distance d
stays at whatever level consolidated in the first half (step_up does not rise, step_down does not relax).
With the baseline knobs forgetting is weak (decay=0.01, babble=0.05), so a consolidated code cannot be
dislodged. Here we ask the recurring question of this project: does MORE PLASTICITY (stronger decay and/or
more babble) let the code TRACK the new noise level?

Self-contained test: for each (decay, babble) we run step_up and step_down and report d just before the
switch vs d settled after it. Tracking means step_up gives d_post > d_pre (re-separates under more noise)
and step_down gives d_post < d_pre (re-densifies under less noise). Reuses w0.14 run_track by monkey-patching
w01.DECAY / MIN_WEIGHT and passing babble in params.

Writes results/w14/plasticity.csv.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
import experiments.w14_nonstationary as w14
from experiments.w14_nonstationary import run_track, CHECKPOINTS, SWITCH

OUT = Path("results/w14")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 8
CONFIGS = [  # (decay, babble, min_weight) — base first, then more plastic
    (0.01, 0.05, 0.2),
    (0.04, 0.05, 0.2),
    (0.01, 0.20, 0.2),
    (0.04, 0.20, 0.2),
    (0.08, 0.20, 0.3),
]
PRE = [cp for cp in CHECKPOINTS if cp <= SWITCH][-4:]       # settled, just before switch
POST = [cp for cp in CHECKPOINTS if cp > SWITCH][-4:]       # settled, long after switch


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _levels(scenario: str, decay: float, babble: float, min_w: float) -> tuple[float, float]:
    """Mean settled d just before and long after the switch, over seeds.

    :param scenario: step_up or step_down.
    :param decay: per-tick weight decay to patch into w01.
    :param babble: babble probability passed in params.
    :param min_w: min_weight to patch into w01.
    :return: (d_pre, d_post) averaged over the settled windows and seeds.
    """
    w01.DECAY, w01.MIN_WEIGHT = decay, min_w
    params = dict(babble=babble, kappa=0.4, inhibit_radius=4)
    pre_vals, post_vals = [], []
    for s in range(SEEDS):
        snaps = run_track(scenario, s, params)
        pre = [snaps[cp]["d"] for cp in PRE if snaps[cp]["d"] is not None]
        post = [snaps[cp]["d"] for cp in POST if snaps[cp]["d"] is not None]
        if pre:
            pre_vals.append(mean(pre))
        if post:
            post_vals.append(mean(post))
    return _agg(pre_vals)[0], _agg(post_vals)[0]


def main() -> None:
    t0 = time.time()
    rows = []
    print(f"plasticity vs tracking (switch tick {SWITCH}, P_LO={w14.P_LO}, P_HI={w14.P_HI}, {SEEDS} seeds)")
    print("tracking = step_up d rises (delta>0) AND step_down d falls (delta<0)\n")
    print(f"{'decay':>6} {'babble':>7} {'min_w':>6} | {'up: pre->post (d)':>20} | {'down: pre->post (d)':>22} | verdict")
    for decay, babble, min_w in CONFIGS:
        up_pre, up_post = _levels("step_up", decay, babble, min_w)
        dn_pre, dn_post = _levels("step_down", decay, babble, min_w)
        up_d = (up_post - up_pre) if (up_pre is not None and up_post is not None) else None
        dn_d = (dn_post - dn_pre) if (dn_pre is not None and dn_post is not None) else None
        tracks = (up_d is not None and dn_d is not None and up_d > 0.3 and dn_d < -0.3)
        verdict = "TRACKS" if tracks else ("partial" if (up_d and up_d > 0.3) or (dn_d and dn_d < -0.3) else "frozen")
        if up_d is None or dn_d is None:
            verdict = "collapsed"
        rows.append({"decay": decay, "babble": babble, "min_weight": min_w,
                     "up_pre": up_pre, "up_post": up_post, "up_delta": up_d,
                     "down_pre": dn_pre, "down_post": dn_post, "down_delta": dn_d, "verdict": verdict})

        def _f(x):
            return "  -  " if x is None else f"{x:.2f}"

        def _sd(x):
            return "  -  " if x is None else f"{x:+.2f}"

        print(f"{decay:>6} {babble:>7} {min_w:>6} | "
              f"{_f(up_pre):>6} -> {_f(up_post):>5} ({_sd(up_d)}) | "
              f"{_f(dn_pre):>6} -> {_f(dn_post):>5} ({_sd(dn_d)}) | {verdict}", flush=True)
    _dump(OUT / "plasticity.csv", rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
