#!/usr/bin/env python3
"""w0.7 — a quantitative predictor for the label-free code: d(p, radius) and |C|.

So far the label-free findings are empirical curves. This ties them into a small closed-form model and
validates it on the data already collected (w0.1 / w0.3 / w0.6), with NO new simulation.

MODEL.

1) Minimum distance is set by the larger of two pressures.
   * Lateral inhibition: two codewords can coexist only if separated by more than ``inhibit_radius``; the
     read-out then gives d ~= inhibit_radius + SLACK (w0.3 found SLACK ~ 1.5). A floor D_FLOOR = EXTRACT
     merge radius + 1 applies because the extractor merges anything within its radius.
   * Noise selection (v0.12 mechanism, geometric form): a pair at Hamming distance d is confused by a
     blind nearest-neighbour decoder over BSC(p) with probability
         pair_err(d, p) = P(Bin(d, p) > d/2) + 0.5 * P(Bin(d, p) = d/2)
     (only the d differing bits matter). Noise pushes out any pair whose pair_err exceeds a tolerance eps,
     so the noise-set distance is d_noise(p) = min{ d : pair_err(d, p) <= eps }.
   Prediction:  d*(p, radius) = max(inhibit_radius + SLACK, d_noise(p), D_FLOOR).

2) Code size follows from a packing argument at that distance. The number of words mutually at distance
   >= d* in {0,1}^n is bracketed by the Gilbert-Varshamov lower bound and the Hamming (sphere-packing)
   upper bound. The emergent, greedily grown code should sit at the low end; we use the GV bound as the
   point predictor and the Hamming bound as the ceiling.

We then compare d* and |C|_pred to the measured values and report the mean absolute error.

Reads results/w03/inhibition.csv and results/w06/blocklength.csv. Writes results/w07/predictor.csv.
"""

import csv
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

OUT = Path("results/w07")
OUT.mkdir(parents=True, exist_ok=True)

# model constants (calibrated from w0.1/w0.3, then held fixed for validation)
SLACK = 1.5          # d ~= inhibit_radius + SLACK (w0.3)
D_FLOOR = 3          # EXTRACT_RADIUS (2) + 1: extractor merges within its radius
EPS = 0.02           # pair-confusion tolerance for the noise-set distance
N_BITS = 12
INHIBIT_RADIUS_BASE = 4  # the regime used in w0.1 / w0.6


def pair_err(d, p):
    """Blind NN pairwise confusion prob for two codewords at Hamming distance d over BSC(p)."""
    if d <= 0:
        return 1.0
    err = 0.0
    for f in range(d + 1):
        pr = math.comb(d, f) * p**f * (1 - p) ** (d - f)
        if 2 * f > d:
            err += pr
        elif 2 * f == d:
            err += 0.5 * pr
    return err


def d_noise(p, eps=EPS, nmax=N_BITS):
    for d in range(1, nmax + 1):
        if pair_err(d, p) <= eps:
            return d
    return nmax


def d_star(p, radius):
    return max(radius + SLACK, float(d_noise(p)), float(D_FLOOR))


def _vol(n, r):
    """Volume of a Hamming ball of radius r in {0,1}^n."""
    return sum(math.comb(n, i) for i in range(int(r) + 1))


def gv_lower(n, d):
    """Gilbert-Varshamov lower bound on code size at minimum distance d."""
    d = max(1, int(round(d)))
    return 2**n / _vol(n, d - 1)


def hamming_upper(n, d):
    """Sphere-packing (Hamming) upper bound on code size at minimum distance d."""
    d = max(1, int(round(d)))
    t = (d - 1) // 2
    return 2**n / _vol(n, t)


def _read_csv(path):
    with Path(path).open() as fh:
        return list(csv.DictReader(fh))


def main():
    rows = []

    # --- validate d*(radius) against w0.3 (fixed p, radius sweep, n=12) ---
    print("==== d* vs inhibit_radius (validate on w0.3, n=12) ====")
    print(f"{'p':>5} {'radius':>6} | {'d_meas':>7} {'d*_pred':>8} | {'|err|':>5}")
    w03 = _read_csv("results/w03/inhibition.csv")
    errs_d = []
    for r in w03:
        p = float(r["p"]); rad = int(r["inhibit_radius"])
        if not r["d"]:
            continue
        dm = float(r["d"]); dp = d_star(p, rad)
        e = abs(dm - dp); errs_d.append(e)
        rows.append({"check": "w03", "n": N_BITS, "p": p, "radius": rad,
                     "d_meas": round(dm, 2), "d_pred": round(dp, 2),
                     "C_meas": "", "C_gv": "", "C_ham": ""})
        print(f"{p:>5} {rad:>6} | {dm:>7.2f} {dp:>8.2f} | {e:>5.2f}")
    print(f"mean |d_meas - d*| over w0.3: {sum(errs_d)/len(errs_d):.2f} bit\n")

    # --- validate d* and |C| bracket against w0.6 (radius=4, p & n sweep) ---
    print("==== d* and |C| bracket (validate on w0.6, inhibit_radius=4) ====")
    print(f"{'n':>4} {'p':>5} | {'d_meas':>7} {'d*':>5} | {'C_meas':>7} {'C_gv':>7} {'C_ham':>7} | fits")
    w06 = _read_csv("results/w06/blocklength.csv")
    errs_d6, in_bracket, tot = [], 0, 0
    for r in w06:
        n = int(r["n"]); p = float(r["p"])
        dm = float(r["d"]) if r["d"] else None
        cm = float(r["code_size"])
        dp = d_star(p, INHIBIT_RADIUS_BASE)
        # cap predicted distance at n (can't exceed block length)
        dp = min(dp, n)
        gv = gv_lower(n, dp); ham = hamming_upper(n, dp)
        dstr = "n/a" if dm is None else f"{dm:.2f}"
        if dm is not None:
            errs_d6.append(abs(dm - dp))
        fits = ""
        if dm is not None and cm >= 2:
            tot += 1
            ok = gv - 0.5 <= cm <= ham + 0.5
            in_bracket += ok
            fits = "yes" if ok else "no"
        rows.append({"check": "w06", "n": n, "p": p, "radius": INHIBIT_RADIUS_BASE,
                     "d_meas": dstr, "d_pred": round(dp, 2),
                     "C_meas": round(cm, 1), "C_gv": round(gv, 1), "C_ham": round(ham, 1)})
        print(f"{n:>4} {p:>5} | {dstr:>7} {dp:>5.1f} | {cm:>7.1f} {gv:>7.1f} {ham:>7.1f} | {fits}")
    if errs_d6:
        print(f"mean |d_meas - d*| over w0.6: {sum(errs_d6)/len(errs_d6):.2f} bit")
    print(f"|C| within [GV, Hamming] bracket: {in_bracket}/{tot}\n")

    # --- the noise-set distance curve itself ---
    print("==== d_noise(p) = min d with pair_err <= eps (eps=%.2f) ====" % EPS)
    for p in [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]:
        print(f"  p={p:.2f}: d_noise={d_noise(p)}  (pair_err at that d = {pair_err(d_noise(p), p):.3f})")

    with (OUT / "predictor.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nwrote results/w07/predictor.csv")


if __name__ == "__main__":
    main()
