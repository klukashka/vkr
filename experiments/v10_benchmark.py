#!/usr/bin/env python3
"""v0.10 — benchmark the self-organized code against reference codes and bounds.

Closes the two remaining credibility blockers: (1) we never put our distance next to real reference
codes, and (2) we never located the code relative to a coding-theory bound or stated its rate. Here
every code is an R-ary code (one codeword per role), judged by the SAME role-blind decoder (nearest
neighbour, no role side-info) at the operating noise p, and by its minimum distance:

  ours        : the self-organized code (consolidate regime), top word per role
  random_avg  : average over many random R-word codes at the same n, R (the "do nothing" baseline)
  best_random : the best (max min-distance) random code found in a large draw -> near-optimal achievable
  plotkin     : the Plotkin ceiling on min distance for (n, R) -> theoretical maximum

rate = log2(R) / n. If ours matches best_random on distance and error, the self-organization is as
good as deliberately picking the best short code; the gap to plotkin says how much is left on the
table. Writes results/v10/benchmark.csv and prints a comparison table.
"""

import csv
import time
from math import log2
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from self_organized_codes.analysis import extract_code, top_word_indices
from self_organized_codes.codes import min_distance, plotkin_max_distance
from self_organized_codes.config import SimConfig
from self_organized_codes.simulation import Simulation

OUT = Path("results/v10")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 20
TICKS = 10_000
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)
RADIUS = 2
MIN_SHARE = 0.02
TRIALS = 4000
RAND_CODES = 200   # random codes averaged for the "do nothing" baseline
RAND_DRAWS = 4000  # draws searched for the best (near-optimal) random code

CONDITIONS = [  # (n, R, p)
    (12, 4, 0.04),
    (12, 4, 0.06),
    (12, 8, 0.04),
    (16, 4, 0.06),
    (12, 6, 0.05),
    (20, 4, 0.06),
]


def decode_role_error(words, word_roles, msg_words, msg_roles, noise, trials, rng):
    """Role-recovery error of a blind nearest-neighbour decoder (no role side-info), vectorised.

    :param words: ``(K, n)`` codebook decoded against.
    :param word_roles: ``(K,)`` dominant role per codeword.
    :param msg_words: ``(M, n)`` words actually transmitted (one per role/message).
    :param msg_roles: ``(M,)`` true role of each transmitted word.
    :param noise: per-bit flip probability.
    :param trials: number of transmissions.
    :param rng: random generator.
    :return: fraction of transmissions decoded to the wrong role.
    """
    n = words.shape[1]
    idx = rng.integers(0, len(msg_words), size=trials)
    sent = msg_words[idx]
    flips = (rng.random((trials, n)) < noise).astype(np.uint8)
    recv = sent ^ flips
    dist = (recv[:, None, :] != words[None, :, :]).sum(axis=2).astype(np.float64)
    dist += rng.random(dist.shape) * 0.5  # random tie-break among equal integer distances
    decoded = dist.argmin(axis=1)
    return float(np.mean(word_roles[decoded] != msg_roles[idx]))


def best_random_code(n, R, draws, rng):
    """Draw ``draws`` random R-word codes and keep the one with the largest minimum distance.

    :return: ``(words, d)`` of the best code found.
    """
    best_w, best_d = None, -1
    for _ in range(draws):
        w = rng.integers(0, 2, size=(R, n), dtype=np.uint8)
        d = min_distance(w)
        if d is not None and d > best_d:
            best_w, best_d = w, d
    return best_w, best_d


def main():
    t0 = time.time()
    rows = []
    for n, R, p in CONDITIONS:
        roles = np.arange(R)
        # --- ours: self-organized code over SEEDS runs ---
        our_d, our_e = [], []
        for s in range(SEEDS):
            sim = Simulation(SimConfig(n=n, n_roles=R, noise=p, seed=s, **BASE))
            sim.run()
            code = extract_code(sim.nodes, R, RADIUS, MIN_SHARE)
            top = top_word_indices(code)
            if len(top) < R:
                continue  # dropped a role -> cannot form the full R-ary code this seed
            w = code.words[top]
            rng = np.random.default_rng(3000 + s)
            our_d.append(min_distance(w))
            our_e.append(decode_role_error(w, code.roles[top], w, code.roles[top], p, TRIALS, rng))

        # --- random baseline + best-of-random, shared rng ---
        rng = np.random.default_rng(9000)
        rand_d, rand_e = [], []
        for _ in range(RAND_CODES):
            w = rng.integers(0, 2, size=(R, n), dtype=np.uint8)
            rand_d.append(min_distance(w))
            rand_e.append(decode_role_error(w, roles, w, roles, p, TRIALS, rng))
        bw, bd = best_random_code(n, R, RAND_DRAWS, rng)
        be = decode_role_error(bw, roles, bw, roles, p, TRIALS, rng)

        plk = plotkin_max_distance(n, R)
        rows.append({
            "n": n, "R": R, "p": p, "rate": log2(R) / n,
            "seeds_full": len(our_d),
            "d_ours": mean(our_d) if our_d else None,
            "d_ours_sd": pstdev(our_d) if len(our_d) > 1 else 0.0,
            "d_random_avg": mean(rand_d),
            "d_best_random": bd,
            "d_plotkin": plk,
            "err_ours": mean(our_e) if our_e else None,
            "err_best_random": be,
            "err_random_avg": mean(rand_e),
        })
        print(f"[{time.time()-t0:6.1f}s] n={n} R={R} p={p} done "
              f"({len(our_d)}/{SEEDS} full-role seeds)", flush=True)

    with (OUT / "benchmark.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def f(x, nd=2):
        return "n/a" if x is None else f"{x:.{nd}f}"

    print("\nR-ary codes, same role-blind decoder, operating noise p. "
          "d = min distance; err = role-recovery error\n")
    print(f"{'n':>3} {'R':>3} {'p':>5} {'rate':>5} | "
          f"{'d_ours':>10} {'d_rand':>6} {'d_best':>6} {'d_plk':>5} | "
          f"{'err_ours':>9} {'err_best':>9} {'err_rand':>9}")
    print("-" * 94)
    for r in rows:
        dours = "n/a" if r["d_ours"] is None else f"{r['d_ours']:.2f}±{r['d_ours_sd']:.2f}"
        print(f"{r['n']:>3} {r['R']:>3} {r['p']:>5} {r['rate']:>5.2f} | "
              f"{dours:>10} {f(r['d_random_avg']):>6} {f(r['d_best_random'],0):>6} "
              f"{f(r['d_plotkin'],0):>5} | "
              f"{f(r['err_ours'],3):>9} {f(r['err_best_random'],3):>9} {f(r['err_random_avg'],3):>9}")
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
