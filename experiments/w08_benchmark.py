#!/usr/bin/env python3
"""w0.8 — benchmark the LABEL-FREE emergent code against reference codes and the Plotkin bound.

v0.10 benchmarked the role-based code; the label-free code was never placed next to references. Here we
do the analogue. The label-free code size |C| is emergent, so for each run we read out the emergent code
(K words) and compare it, AT ITS OWN SIZE K, against:

  ours        : the emergent label-free code (baseline regime), per seed
  random_avg  : average min-distance / error over many random K-word codes at the same n ("do nothing")
  best_random : the best (max min-distance) random K-word code in a large draw -> near-optimal achievable
  plotkin     : the Plotkin ceiling on min distance for (n, K) -> theoretical maximum

All judged by the SAME blind nearest-neighbour decoder (self-decode word-error over a fresh BSC(p)) and by
minimum distance. rate = log2(K) / n. If ours matches best_random, self-organization is as good as
deliberately picking the best short code of that size; the gap to plotkin says what is left on the table.

Note: w02.word_error hard-codes n=12, so we use a local decoder that reads n from the words. Block length
is varied by setting w01.N_BITS (read at call time by Store / random_vector / transmit).

Writes results/w08/benchmark.csv and prints a comparison table.
"""

import csv
import sys
import time
from math import log2
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from self_organized_codes.codes import min_distance, plotkin_max_distance
from experiments.w02_robustness import run_to_nodes, extract_k

OUT = Path("results/w08")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 16
TICKS = 6000
BASELINE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
TRIALS = 4000
RAND_CODES = 200    # random codes averaged for the "do nothing" baseline
RAND_DRAWS = 2000   # draws searched for the best (near-optimal) random code

CONDITIONS = [  # (n, p)
    (10, 0.06),
    (12, 0.02),
    (12, 0.06),
    (16, 0.06),
    (20, 0.06),
]


def word_error_local(words, p, rng, trials=TRIALS):
    """Blind nearest-neighbour self-decode error of a code over a fresh BSC(p); n read from words."""
    if len(words) < 2:
        return None
    n = words.shape[1]
    idx = rng.integers(0, len(words), size=trials)
    sent = words[idx]
    flips = (rng.random((trials, n)) < p).astype(np.uint8)
    recv = sent ^ flips
    dist = (recv[:, None, :] != words[None, :, :]).sum(axis=2).astype(np.float64)
    dist += rng.random(dist.shape) * 0.5
    dec = dist.argmin(axis=1)
    return float(np.mean(dec != idx))


def best_random_code(n, k, draws, rng):
    best_w, best_d = None, -1
    for _ in range(draws):
        w = rng.integers(0, 2, size=(k, n), dtype=np.uint8)
        d = min_distance(w)
        if d is not None and d > best_d:
            best_w, best_d = w, d
    return best_w, best_d


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    rows = []
    for n, p in CONDITIONS:
        w01.N_BITS = n
        ks, d_ours, e_ours = [], [], []
        d_rand, e_rand, d_best, e_best, d_plk, rates = [], [], [], [], [], []
        for s in range(SEEDS):
            nodes = run_to_nodes(p, s, BASELINE, ticks=TICKS)
            words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
            k = len(words)
            if k < 2:
                continue
            rng = np.random.default_rng(4000 + s)
            ks.append(k)
            d_ours.append(min_distance(words))
            e_ours.append(word_error_local(words, p, rng))
            rates.append(log2(k) / n)
            # references AT THIS SIZE k
            rd, re = [], []
            for _ in range(RAND_CODES):
                w = rng.integers(0, 2, size=(k, n), dtype=np.uint8)
                rd.append(min_distance(w))
                re.append(word_error_local(w, p, rng))
            d_rand.append(mean([x for x in rd if x is not None]) if rd else None)
            e_rand.append(mean([x for x in re if x is not None]) if re else None)
            bw, bd = best_random_code(n, k, RAND_DRAWS, rng)
            d_best.append(bd)
            e_best.append(word_error_local(bw, p, rng))
            plk = plotkin_max_distance(n, k)
            d_plk.append(plk)
        rows.append({
            "n": n, "p": p, "seeds_full": len(ks),
            "k_mean": _agg(ks)[0], "rate_mean": _agg(rates)[0],
            "d_ours": _agg(d_ours)[0], "d_ours_sd": _agg(d_ours)[1],
            "d_random_avg": _agg(d_rand)[0], "d_best_random": _agg(d_best)[0],
            "d_plotkin": _agg([x for x in d_plk if x is not None])[0],
            "err_ours": _agg(e_ours)[0], "err_best_random": _agg(e_best)[0],
            "err_random_avg": _agg(e_rand)[0],
        })
        print(f"[{time.time()-t0:6.1f}s] n={n} p={p} done ({len(ks)}/{SEEDS} seeds, "
              f"mean |C|={_agg(ks)[0]:.1f})", flush=True)
    w01.N_BITS = 12

    with (OUT / "benchmark.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _report(rows):
    def f(x, nd=2):
        return "n/a" if x is None else f"{x:.{nd}f}"

    print("\nLabel-free emergent code vs references AT ITS OWN SIZE |C|, same blind decoder.\n"
          "d = min distance; err = self-decode word-error\n")
    print(f"{'n':>3} {'p':>5} {'|C|':>5} {'rate':>5} | "
          f"{'d_ours':>10} {'d_rand':>6} {'d_best':>6} {'d_plk':>5} | "
          f"{'err_ours':>9} {'err_best':>9} {'err_rand':>9}")
    print("-" * 92)
    for r in rows:
        dours = "n/a" if r["d_ours"] is None else f"{r['d_ours']:.2f}±{r['d_ours_sd']:.2f}"
        print(f"{r['n']:>3} {r['p']:>5} {f(r['k_mean'],1):>5} {f(r['rate_mean']):>5} | "
              f"{dours:>10} {f(r['d_random_avg']):>6} {f(r['d_best_random'],1):>6} "
              f"{f(r['d_plotkin'],1):>5} | "
              f"{f(r['err_ours'],3):>9} {f(r['err_best_random'],3):>9} {f(r['err_random_avg'],3):>9}")


if __name__ == "__main__":
    main()
