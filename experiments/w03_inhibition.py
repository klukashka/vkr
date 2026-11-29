#!/usr/bin/env python3
"""w0.3 — lateral inhibition as the geometric control knob of the label-free code.

w0.2 found ``inhibit_radius`` to be the main stabiliser of the emergent code. Here we isolate it:
sweep ``inhibit_radius`` directly (all other knobs fixed) at two noise levels and measure

  * |C|  — emergent code size (expected to fall as the radius grows),
  * d    — minimum Hamming distance (expected to rise with the radius),
  * d-r  — the slack between distance and radius, and
  * word-error of a blind nearest-neighbour decoder.

Mechanistic prediction. When a record wins, every neighbour within ``inhibit_radius`` is suppressed,
so two codewords can only coexist if they sit MORE than ``inhibit_radius`` apart. The read-out distance
d should therefore satisfy d > radius and grow with it until it saturates against the block length n.
If d tracks the radius, lateral inhibition — not R, not any imposed count — is literally setting the
code's separation. That is the geometric statement of the w0.1 mechanism.

Writes results/w03/inhibition.csv and prints a per-radius table for each p.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow direct `python experiments/w03_...`

from self_organized_codes.codes import min_distance
from experiments.w02_robustness import run_to_nodes, extract_k, word_error

OUT = Path("results/w03")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 16
TICKS = 6000
P_TEST = [0.02, 0.06]
RADII = [0, 1, 2, 3, 4, 5, 6, 7, 8]  # 0 == no lateral inhibition (control)
FIXED = dict(babble=0.05, kappa=0.4)  # everything except inhibit_radius held at the w0.1 regime

EXTRACT_RADIUS = 2
MIN_SHARE = 0.02


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    rows = []
    for p in P_TEST:
        for rad in RADII:
            params = {**FIXED, "inhibit_radius": rad}
            cs, ds, we = [], [], []
            for s in range(SEEDS):
                nodes = run_to_nodes(p, s, params, ticks=TICKS)
                words = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
                cs.append(len(words))
                if len(words) >= 2:
                    ds.append(min_distance(words))
                we.append(word_error(words, p, np.random.default_rng(7000 + s)))
            rows.append({"p": p, "inhibit_radius": rad,
                         "code_size": _agg(cs)[0], "code_size_sd": _agg(cs)[1],
                         "d": _agg(ds)[0], "d_sd": _agg(ds)[1],
                         "word_error": _agg(we)[0]})
            print(f"[{time.time()-t0:6.1f}s] p={p} radius={rad} done", flush=True)
    _dump(OUT / "inhibition.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    for p in P_TEST:
        g = [r for r in rows if r["p"] == p]
        print(f"\n==== inhibit_radius sweep at p={p} (babble={FIXED['babble']}, kappa={FIXED['kappa']}) ====")
        print(f"{'radius':>6} | {'|C|':>12} | {'d':>12} | {'d-radius':>9} | {'word_err':>9}")
        print("-" * 60)
        for r in g:
            d = r["d"]
            dstr = "n/a" if d is None else f"{d:.2f}±{r['d_sd']:.2f}"
            slack = "n/a" if d is None else f"{d - r['inhibit_radius']:+.2f}"
            we = "n/a" if r["word_error"] is None else f"{r['word_error']:.3f}"
            print(f"{r['inhibit_radius']:>6} | {r['code_size']:>5.1f}±{r['code_size_sd']:<4.1f} | "
                  f"{dstr:>12} | {slack:>9} | {we:>9}")
        ds = [r["d"] for r in g if r["d"] is not None]
        cs = [r["code_size"] for r in g]
        d_up = all(ds[i] <= ds[i + 1] + 0.3 for i in range(len(ds) - 1))  # tolerate small noise
        c_down = all(cs[i] >= cs[i + 1] - 0.3 for i in range(len(cs) - 1))
        print(f"trend: d rises with radius: {d_up};  |C| falls with radius: {c_down}")


if __name__ == "__main__":
    main()
