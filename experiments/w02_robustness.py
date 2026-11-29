#!/usr/bin/env python3
"""w0.2 — credibility pass for the label-free competitive model (w0.1).

Three checks in one run:

  #1 Robustness of the trend across the free knobs. The single w0.1 sweep used one regime
     (babble, kappa, inhibit_radius); absolute |C| is regime-dependent. Here we repeat the noise sweep
     over a 2x2x2 grid of those knobs and check that "more noise -> fewer, more separated codewords"
     (|C| down, d up) holds in EVERY regime, so the effect is not a lucky pick.

  #2 Extraction honesty. |C| and d are read out by clustering with (extract_radius, min_share). For the
     baseline regime we re-extract the SAME runs under a grid of those knobs and report the spread, to
     show the numbers are not an artifact of the read-out.

  #3 Operational quality. Geometry (|C|, d) is not enough; we also decode the emergent code with a blind
     nearest-neighbour decoder over a fresh BSC and report the word-error rate, i.e. that the code really
     corrects errors.

Writes results/w02/{robustness,extraction,decode}.csv and prints the three tables.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow direct `python experiments/w02_...`

from self_organized_codes.codes import min_distance
from experiments.w01_competitive import (
    Store, random_vector, transmit,
    N_BITS, N_NODES, INTERACTIONS, DECAY, MIN_WEIGHT, NEW_WEIGHT, REINFORCE, THETA,
)

OUT = Path("results/w02")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 12
TICKS = 6000
P_TEST = [0.02, 0.06, 0.10]

# #1 knob grid (2x2x2); baseline regime of w0.1 was (0.05, 0.4, 4)
BABBLE = [0.03, 0.10]
KAPPA = [0.3, 0.6]
INHIBIT = [3, 5]
BASELINE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)

# #2 extraction knobs
EXT_RADII = [1, 2, 3]
EXT_SHARES = [0.01, 0.02, 0.05]

DECODE_TRIALS = 4000


def run_to_nodes(p, seed, params, ticks=TICKS):
    """Run one label-free population and return the node stores (no extraction)."""
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_NODES)]
    for nd in nodes:
        for _ in range(3):
            nd.add(random_vector(rng), NEW_WEIGHT)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    for _ in range(ticks):
        for _ in range(INTERACTIONS):
            s, t = rng.choice(N_NODES, size=2, replace=False)
            speaker, listener = nodes[s], nodes[t]
            vec = random_vector(rng) if rng.random() < babble else speaker.choose(rng)
            if vec is None:
                vec = random_vector(rng)
            sent = transmit(vec, p, rng)
            idx, dist = listener.nearest(sent, rng)
            if idx >= 0 and dist <= THETA:
                listener.reinforce(idx, sent, REINFORCE)
                listener.inhibit(idx, rad, kappa)
            else:
                listener.add(sent, NEW_WEIGHT)
        for nd in nodes:
            nd.forget(DECAY, MIN_WEIGHT)
    return nodes


def extract_k(nodes, radius, min_share):
    """Pool and cluster records greedily; return codeword centres above min_share of total weight."""
    vecs = np.concatenate([nd.bits for nd in nodes])
    ws = np.concatenate([nd.w for nd in nodes])
    if len(ws) == 0:
        return np.zeros((0, N_BITS), np.uint8)
    centers, bit_sums, totals = [], [], []
    for i in np.argsort(-ws, kind="stable"):
        v, w = vecs[i], ws[i]
        if centers:
            d = np.count_nonzero(np.asarray(centers) != v, axis=1)
            j = int(d.argmin())
            if d[j] <= radius:
                bit_sums[j] += w * v
                totals[j] += w
                centers[j] = (bit_sums[j] / totals[j] >= 0.5).astype(np.uint8)
                continue
        centers.append(v.copy())
        bit_sums.append(w * v.astype(float))
        totals.append(float(w))
    total = np.asarray(totals)
    keep = np.flatnonzero(total >= min_share * total.sum())
    return np.asarray(centers, np.uint8)[keep]


def word_error(words, p, rng, trials=DECODE_TRIALS):
    """Blind nearest-neighbour decode error of an emergent code over a fresh BSC(p)."""
    if len(words) < 2:
        return None
    idx = rng.integers(0, len(words), size=trials)
    sent = words[idx]
    flips = (rng.random((trials, N_BITS)) < p).astype(np.uint8)
    recv = sent ^ flips
    dist = (recv[:, None, :] != words[None, :, :]).sum(axis=2).astype(float)
    dist += rng.random(dist.shape) * 0.5
    dec = dist.argmin(axis=1)
    return float(np.mean(dec != idx))


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    regimes = [dict(babble=b, kappa=k, inhibit_radius=r) for b in BABBLE for k in KAPPA for r in INHIBIT]

    # ---- #1 robustness + #3 decode, over the knob grid ----
    rob, dec_rows = [], []
    for rg in regimes:
        for p in P_TEST:
            cs, ds, we = [], [], []
            for s in range(SEEDS):
                nodes = run_to_nodes(p, s, rg)
                words = extract_k(nodes, 2, 0.02)
                cs.append(len(words))
                if len(words) >= 2:
                    ds.append(min_distance(words))
                we.append(word_error(words, p, np.random.default_rng(5000 + s)))
            rob.append({**rg, "p": p, "code_size": _agg(cs)[0], "d": _agg(ds)[0],
                        "word_error": _agg(we)[0]})
        print(f"[{time.time()-t0:6.1f}s] regime {rg} done", flush=True)
    _dump(OUT / "robustness.csv", rob)

    # ---- #2 extraction honesty on the baseline regime (keep nodes, re-extract) ----
    ext = []
    for p in P_TEST:
        pops = [run_to_nodes(p, s, BASELINE) for s in range(SEEDS)]
        for radius in EXT_RADII:
            for share in EXT_SHARES:
                cs, ds = [], []
                for nodes in pops:
                    words = extract_k(nodes, radius, share)
                    cs.append(len(words))
                    if len(words) >= 2:
                        ds.append(min_distance(words))
                ext.append({"p": p, "radius": radius, "min_share": share,
                            "code_size": _agg(cs)[0], "d": _agg(ds)[0]})
    print(f"[{time.time()-t0:6.1f}s] extraction honesty done", flush=True)
    _dump(OUT / "extraction.csv", ext)

    _report(rob, ext, regimes)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rob, ext, regimes):
    print("\n==== #1 robustness: |C| and d at p=0.02/0.06/0.10 per regime (+ trend verdict) ====")
    print(f"{'babble':>6} {'kappa':>5} {'inhib':>5} | "
          f"{'|C|(.02/.06/.10)':>20} | {'d(.02/.06/.10)':>18} | trend")
    ok = 0
    for rg in regimes:
        g = {r["p"]: r for r in rob if all(r[k] == rg[k] for k in rg)}
        cs = [g[p]["code_size"] for p in P_TEST]
        ds = [g[p]["d"] for p in P_TEST]
        c_down = all(cs[i] >= cs[i + 1] for i in range(len(cs) - 1))
        d_up = all(x is not None for x in ds) and all(ds[i] <= ds[i + 1] for i in range(len(ds) - 1))
        verdict = "OK" if (c_down and d_up) else ("|C|v" if c_down else "") + ("d^" if d_up else "")
        ok += c_down and d_up
        cstr = "/".join(f"{c:.1f}" for c in cs)
        dstr = "/".join("n/a" if d is None else f"{d:.1f}" for d in ds)
        print(f"{rg['babble']:>6} {rg['kappa']:>5} {rg['inhibit_radius']:>5} | "
              f"{cstr:>20} | {dstr:>18} | {verdict}")
    print(f"regimes with full monotone trend (|C| down AND d up): {ok}/{len(regimes)}")

    print("\n==== #3 decode: blind word-error of the emergent code (per regime) ====")
    for rg in regimes:
        g = {r["p"]: r for r in rob if all(r[k] == rg[k] for k in rg)}
        we = "/".join("n/a" if g[p]["word_error"] is None else f"{g[p]['word_error']:.3f}" for p in P_TEST)
        print(f"  b={rg['babble']} k={rg['kappa']} r={rg['inhibit_radius']}: word_err(.02/.06/.10) = {we}")

    print("\n==== #2 extraction honesty (baseline regime): |C| and d vs read-out knobs ====")
    for p in P_TEST:
        g = [r for r in ext if r["p"] == p]
        cs = [r["code_size"] for r in g]
        ds = [r["d"] for r in g if r["d"] is not None]
        print(f"  p={p}: |C| range {min(cs):.1f}..{max(cs):.1f}  |  "
              f"d range {min(ds):.2f}..{max(ds):.2f} (spread {max(ds)-min(ds):.2f})")


if __name__ == "__main__":
    main()
