#!/usr/bin/env python3
"""w0.14 — does the label-free code TRACK a non-stationary channel? (capability edge #2)

Every result so far holds the channel noise p fixed for the whole run, so we only ever saw a ONE-SHOT
convergence (w0.5). A real self-organizing code should also ADAPT ONLINE: if the environment gets noisier
it should re-separate (d up, |C| down), and if it gets cleaner it should relax back (d down, |C| up).
Here we switch p half-way through a run and watch the emergent (|C|, d) trajectory.

Scenarios (switch at tick TICKS//2):
  * static_lo - p=P_LO throughout      (reference attractor for low noise)
  * static_hi - p=P_HI throughout      (reference attractor for high noise)
  * step_up   - p: P_LO -> P_HI        (does d rise to the hi attractor?)
  * step_down - p: P_HI -> P_LO        (does d relax to the lo attractor?)

We snapshot (|C|, d) on a fine tick grid, then report, per scenario: the pre-switch level, the post-switch
settled level, whether it reaches the matching static attractor, and the tracking lag (ticks after the
switch to come within BAND bits of the new attractor). Reuses the w0.1 Store / extract / transmit.

Writes results/w14/track.csv.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from experiments.w01_competitive import Store, extract, random_vector, transmit

OUT = Path("results/w14")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 12
TICKS = 8000
SWITCH = TICKS // 2
P_LO = 0.02
P_HI = 0.10
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
CHECKPOINTS = list(range(250, TICKS + 1, 250))
BAND = 0.5          # "reached" an attractor when within this many bits of it
N_NODES = w01.N_NODES


def p_schedule(scenario: str, tick: int) -> float:
    """Return the channel noise in force at ``tick`` for a scenario.

    :param scenario: one of static_lo / static_hi / step_up / step_down.
    :param tick: current tick index.
    :return: BSC flip probability at this tick.
    """
    if scenario == "static_lo":
        return P_LO
    if scenario == "static_hi":
        return P_HI
    if scenario == "step_up":
        return P_LO if tick < SWITCH else P_HI
    if scenario == "step_down":
        return P_HI if tick < SWITCH else P_LO
    raise ValueError(scenario)


def run_track(scenario: str, seed: int, params: dict) -> dict[int, dict]:
    """Run one population under a time-varying p and snapshot the code at checkpoints.

    :param scenario: noise schedule name.
    :param seed: random seed.
    :param params: babble / kappa / inhibit_radius knobs.
    :return: map checkpoint-tick -> extract() metrics.
    """
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_NODES)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), w01.NEW_WEIGHT)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    cps = set(CHECKPOINTS)
    snaps: dict[int, dict] = {}
    for t in range(1, TICKS + 1):
        p = p_schedule(scenario, t - 1)
        for _ in range(w01.INTERACTIONS):
            s, u = rng.choice(N_NODES, size=2, replace=False)
            speaker, listener = nodes[s], nodes[u]
            vec = random_vector(rng) if rng.random() < babble else speaker.choose(rng)
            if vec is None:
                vec = random_vector(rng)
            sent = transmit(vec, p, rng)
            idx, dist = listener.nearest(sent, rng)
            if idx >= 0 and dist <= w01.THETA:
                listener.reinforce(idx, sent, w01.REINFORCE)
                listener.inhibit(idx, rad, kappa)
            else:
                listener.add(sent, w01.NEW_WEIGHT)
        for nd in nodes:
            nd.forget(w01.DECAY, w01.MIN_WEIGHT)
        if t in cps:
            snaps[t] = extract(nodes)
    return snaps


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main() -> None:
    t0 = time.time()
    scenarios = ["static_lo", "static_hi", "step_up", "step_down"]
    # d[scenario][cp] = list over seeds; same for code size
    d_tbl = {sc: {cp: [] for cp in CHECKPOINTS} for sc in scenarios}
    c_tbl = {sc: {cp: [] for cp in CHECKPOINTS} for sc in scenarios}
    for sc in scenarios:
        for s in range(SEEDS):
            snaps = run_track(sc, s, PARAMS)
            for cp in CHECKPOINTS:
                m = snaps[cp]
                if m["d"] is not None:
                    d_tbl[sc][cp].append(m["d"])
                c_tbl[sc][cp].append(m["code_size"])
        print(f"[{time.time()-t0:6.1f}s] {sc} done", flush=True)

    d_mean = {sc: {cp: _agg(d_tbl[sc][cp])[0] for cp in CHECKPOINTS} for sc in scenarios}
    c_mean = {sc: {cp: _agg(c_tbl[sc][cp])[0] for cp in CHECKPOINTS} for sc in scenarios}

    # reference attractors = mean d over the settled SECOND half of the static runs
    settled = [cp for cp in CHECKPOINTS if cp > SWITCH]
    attr_lo = mean(d_mean["static_lo"][cp] for cp in settled)
    attr_hi = mean(d_mean["static_hi"][cp] for cp in settled)

    rows = []
    for sc in scenarios:
        for cp in CHECKPOINTS:
            rows.append({"scenario": sc, "tick": cp, "p": p_schedule(sc, cp - 1),
                         "d": d_mean[sc][cp], "code_size": c_mean[sc][cp]})
    _dump(OUT / "track.csv", rows)

    _report(d_mean, c_mean, attr_lo, attr_hi, scenarios)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _lag(d_mean_sc: dict, target: float) -> str:
    """Ticks after the switch until d first comes within BAND of target (post-switch only)."""
    for cp in CHECKPOINTS:
        if cp > SWITCH and d_mean_sc[cp] is not None and abs(d_mean_sc[cp] - target) <= BAND:
            return f"{cp - SWITCH}"
    return ">end"


def _report(d_mean, c_mean, attr_lo, attr_hi, scenarios) -> None:
    pre = [cp for cp in CHECKPOINTS if cp <= SWITCH]
    post = [cp for cp in CHECKPOINTS if cp > SWITCH]
    print(f"\n==== non-stationary tracking (switch at tick {SWITCH}, P_LO={P_LO}, P_HI={P_HI}) ====")
    print(f"reference attractors (settled static):  d(lo)={attr_lo:.2f}   d(hi)={attr_hi:.2f}\n")
    print(f"{'scenario':>11} | {'d pre':>6} {'d post':>7} | {'|C| pre':>8} {'|C| post':>9} | track")
    for sc in scenarios:
        d_pre = mean(d_mean[sc][cp] for cp in pre if d_mean[sc][cp] is not None)
        d_post = mean(d_mean[sc][cp] for cp in post[-4:] if d_mean[sc][cp] is not None)
        c_pre = mean(c_mean[sc][cp] for cp in pre)
        c_post = mean(c_mean[sc][cp] for cp in post[-4:])
        if sc == "step_up":
            lag = f"->hi in {_lag(d_mean[sc], attr_hi)}"
        elif sc == "step_down":
            lag = f"->lo in {_lag(d_mean[sc], attr_lo)}"
        else:
            lag = "(static)"
        print(f"{sc:>11} | {d_pre:>6.2f} {d_post:>7.2f} | {c_pre:>8.1f} {c_post:>9.1f} | {lag}")
    # per-checkpoint d trajectory around the switch for the two step scenarios
    print("\nd trajectory (tick: step_up / step_down):")
    for cp in CHECKPOINTS:
        up = d_mean["step_up"][cp]
        dn = d_mean["step_down"][cp]
        mark = " <== switch" if cp == min(c for c in CHECKPOINTS if c > SWITCH) else ""
        us = "  -  " if up is None else f"{up:.2f}"
        ds = "  -  " if dn is None else f"{dn:.2f}"
        print(f"  {cp:>5}: {us} / {ds}{mark}")


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
