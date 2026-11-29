#!/usr/bin/env python3
"""v0.9 — does decoding rely on role side-info?

The headline distance d_top is picked using ground-truth role labels (at design/analysis time) to
choose one "top" word per role. The worry: maybe the code only looks good because the role is known,
and a receiver that is NOT told the role could not actually recover the message.

Operational framing: the message IS the role (an R-ary symbol). The sender transmits the top word of
that role through a BSC; the receiver must recover the role with NO role side-info. We compare three
decoders / codes, all role-blind at decode time:

  blind_top  : nearest-neighbour over the R top words (the claimed R-ary code; governed by d_top)
  blind_full : nearest-neighbour over the FULL extracted codebook, then read off the decoded role
               (synonyms allowed; this is what summarize() already reports as role_error)
  random     : same measurement, but the R words are a random code at the same n, R -> baseline

If blind_top is low and close to blind_full, the decoder needs no role side-info and the R-ary code
stands on its own. If it also beats the random baseline, the low error is structure, not luck.

Writes results/v09/sideinfo.csv and prints a per-condition comparison.
"""

import csv
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from self_organized_codes.analysis import extract_code, top_word_indices
from self_organized_codes.channel import transmit
from self_organized_codes.codes import min_distance
from self_organized_codes.config import SimConfig
from self_organized_codes.simulation import Simulation

OUT = Path("results/v09")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 20
TICKS = 10_000
BASE = dict(decay=0.01, new_weight=0.5, min_weight=0.2, ticks=TICKS)
RADIUS = 2
MIN_SHARE = 0.02
TRIALS = 4000

CONDITIONS = [  # (label, n, R, p)
    ("R4 p0.04", 12, 4, 0.04),
    ("R4 p0.06", 12, 4, 0.06),
    ("R8 p0.04", 12, 8, 0.04),
    ("R4 p0.06 n16", 16, 4, 0.06),
    ("R6 p0.05", 12, 6, 0.05),
]


def role_recovery_error(words, word_roles, msg_words, msg_roles, noise, trials, rng):
    """Transmit each message word through the BSC and decode by blind NN over ``words``.

    :param words: ``(K, n)`` codebook the receiver decodes against (NO role input).
    :param word_roles: ``(K,)`` dominant role of each codeword in ``words``.
    :param msg_words: ``(M, n)`` words the sender actually transmits (one per message/role).
    :param msg_roles: ``(M,)`` true role of each transmitted word.
    :param noise: per-bit flip probability.
    :param trials: number of transmissions.
    :param rng: random generator.
    :return: fraction of transmissions whose decoded role differs from the sent role.
    """
    errors = 0
    for _ in range(trials):
        i = int(rng.integers(len(msg_words)))
        received = transmit(msg_words[i], noise, rng)
        dist = np.count_nonzero(words != received, axis=1)
        cand = np.flatnonzero(dist == dist.min())
        decoded = int(rng.choice(cand))
        errors += word_roles[decoded] != msg_roles[i]
    return errors / trials


def main():
    t0 = time.time()
    rows = []
    for label, n, R, p in CONDITIONS:
        for s in range(SEEDS):
            sim = Simulation(SimConfig(n=n, n_roles=R, noise=p, seed=s, **BASE))
            sim.run()
            code = extract_code(sim.nodes, R, RADIUS, MIN_SHARE)
            if code.size == 0:
                continue
            top = top_word_indices(code)
            top_words = code.words[top]
            top_roles = code.roles[top]
            rng = np.random.default_rng(2000 + s)

            # 1) blind_top: decode against the R top words only
            e_top = role_recovery_error(top_words, top_roles, top_words, top_roles, p, TRIALS, rng)
            # 2) blind_full: decode against the full codebook, recover role; still only R messages sent
            e_full = role_recovery_error(code.words, code.roles, top_words, top_roles, p, TRIALS, rng)
            # 3) random: R random words, same role labels, same measurement
            rand_words = rng.integers(0, 2, size=(len(top), n), dtype=np.uint8)
            e_rand = role_recovery_error(rand_words, top_roles, rand_words, top_roles, p, TRIALS, rng)

            rows.append({
                "condition": label, "n": n, "R": R, "p": p, "seed": s,
                "roles_covered": len(top),
                "d_top": min_distance(top_words),
                "d_rand": min_distance(rand_words),
                "err_blind_top": e_top,
                "err_blind_full": e_full,
                "err_random": e_rand,
            })
        print(f"[{time.time()-t0:6.1f}s] {label} done", flush=True)

    with (OUT / "sideinfo.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def agg(xs):
        xs = [x for x in xs if x is not None]
        return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)

    def s(t, nd=3):
        return "n/a" if t[0] is None else f"{t[0]:.{nd}f}±{t[1]:.{nd}f}"

    print("\nrole-recovery error, decoder NEVER sees the role (blind); random = same-shape baseline\n")
    print(f"{'condition':>14} | {'d_top':>5} | {'blind_top':>14} {'blind_full':>14} | {'random':>14}")
    print("-" * 80)
    for label, n, R, p in CONDITIONS:
        g = [r for r in rows if r["condition"] == label]
        if not g:
            print(f"{label:>14} | {'collapsed':>5}")
            continue
        dt = agg([r["d_top"] for r in g])
        print(f"{label:>14} | {dt[0]:5.2f} | {s(agg([r['err_blind_top'] for r in g])):>14} "
              f"{s(agg([r['err_blind_full'] for r in g])):>14} | "
              f"{s(agg([r['err_random'] for r in g])):>14}")
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
