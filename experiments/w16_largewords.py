#!/usr/bin/env python3
"""w0.16 — does the code work at LARGE block length (n=64), and how high can the noise go?

Earlier block-length tests reached only n=24 (w0.6, w0.9). Here we push to realistic n (12 / 32 / 64) and,
for each, sweep the channel noise p to locate the breakdown threshold: the largest p at which a nontrivial,
separated, decodable code still self-organizes. We use the w0.9 design rule (thresholds scale with n):
theta = round(n/6), inhibit_radius = round(n/3), extract_radius = round(n/6), so large words are not
strangled by rules tuned for n=12.

A code "works" at (n, p) if |C| >= 2 and blind decode word_error <= WERR_OK. The reported threshold is the
largest swept p meeting that. Reuses the w0.1 Store dynamics via monkey-patched N_BITS / THETA / EXTRACT_RADIUS.

Writes results/w16/largewords.csv.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from self_organized_codes.codes import min_distance

OUT = Path("results/w16")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 8
N_GRID = [12, 32, 64]
P_TEST = [0.02, 0.05, 0.10, 0.15, 0.20, 0.25]
WERR_OK = 0.05
BASE = dict(babble=0.05, kappa=0.4)


def rules_for(n: int) -> dict:
    """Return n-scaled thresholds (w0.9 design rule)."""
    return {"theta": max(1, round(n / 6)), "radius": max(2, round(n / 3)), "extract": max(1, round(n / 6))}


def ticks_for(n: int) -> int:
    """Larger alphabets need more time to explore; scale ticks modestly with n."""
    return 6000 + 120 * n


def run_n(n: int, p: float, seed: int) -> dict:
    """Run one population at block length n and noise p with n-scaled rules.

    :param n: block length (bits per word).
    :param p: BSC flip probability.
    :param seed: random seed.
    :return: extract() metrics of the emergent code.
    """
    r = rules_for(n)
    w01.N_BITS, w01.THETA, w01.EXTRACT_RADIUS = n, r["theta"], r["extract"]
    params = {**BASE, "inhibit_radius": r["radius"]}
    return w01.run_pop(p, seed, params, ticks=ticks_for(n))


def word_error_local(words: np.ndarray, p: float, rng: np.random.Generator, trials: int = 3000) -> float:
    """Blind nearest-neighbour decode error over BSC(p) (0.0 if <2 words)."""
    k, nb = words.shape
    if k < 2:
        return 0.0
    src = rng.integers(k, size=trials)
    sent = words[src] ^ (rng.random((trials, nb)) < p).astype(np.uint8)
    dist = (sent[:, None, :] != words[None, :, :]).sum(axis=2)
    return float(np.mean(dist.argmin(axis=1) != src))


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main() -> None:
    t0 = time.time()
    rows = []
    for n in N_GRID:
        r = rules_for(n)
        for p in P_TEST:
            cs, ds, we = [], [], []
            for s in range(SEEDS):
                m = run_n(n, p, s)
                cs.append(m["code_size"])
                if m["d"] is not None:
                    ds.append(m["d"])
                we.append(word_error_local(m["words"], p, np.random.default_rng(5000 + s)))
            rows.append({"n": n, "theta": r["theta"], "radius": r["radius"], "p": p,
                         "code_size": _agg(cs)[0], "d": _agg(ds)[0], "word_error": _agg(we)[0]})
            x = rows[-1]
            dstr = "none" if x["d"] is None else f"{x['d']:.1f}"
            print(f"[{time.time()-t0:6.1f}s] n={n:>2} (θ={r['theta']},rad={r['radius']}) p={p:.2f}: "
                  f"|C|={x['code_size']:.1f} d={dstr} werr={x['word_error']:.3f}", flush=True)
    _dump(OUT / "largewords.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    print("\n==== large block length & noise threshold (n-scaled rules) ====")
    print("d (min distance) at each p:")
    print(f"{'n':>4} | " + " | ".join(f"p={p:.2f}" for p in P_TEST))
    for n in N_GRID:
        cells = []
        for p in P_TEST:
            x = [r for r in rows if r["n"] == n and r["p"] == p][0]
            cells.append("none" if x["d"] is None else f"{x['d']:.1f}")
        print(f"{n:>4} | " + " | ".join(f"{c:>6}" for c in cells))
    print("\n|C| at each p:")
    for n in N_GRID:
        cells = [f"{[r for r in rows if r['n']==n and r['p']==p][0]['code_size']:.1f}" for p in P_TEST]
        print(f"{n:>4} | " + " | ".join(f"{c:>6}" for c in cells))
    print(f"\nnoise threshold (max p with |C|>=2 and word_error<={WERR_OK}):")
    for n in N_GRID:
        ok = [r["p"] for r in rows if r["n"] == n and r["code_size"] and r["code_size"] >= 2
              and r["word_error"] is not None and r["word_error"] <= WERR_OK]
        print(f"  n={n:>2}: up to p={max(ok) if ok else 'none'}")


if __name__ == "__main__":
    main()
