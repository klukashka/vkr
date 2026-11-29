#!/usr/bin/env python3
"""w0.1 — label-free self-organized code by competitive learning (no roles, no R).

A deliberately separate line from the role-based model: here there are NO role labels and the number of
codewords is NOT imposed. Each node holds unlabelled weighted records. Dynamics per interaction:

  * a random speaker emits one of its records (drawn by weight) or, with probability ``babble``, a fresh
    random vector (exploration / "subsong");
  * the vector passes through a BSC(p) to a random listener;
  * the listener finds its nearest record. Within ``theta`` -> reinforce it (pull its centre toward the
    input, weight += reinforce). Otherwise -> store a new record (novelty detection);
  * LATERAL INHIBITION: when a record wins, every other record of that node whose centre is within
    ``inhibit_radius`` has its weight multiplied by ``kappa``. This is the label-free replacement for the
    cross-role penalty: crowding categories suppress each other, so survivors stay separated. The target
    separation is set by inhibit_radius, not by any imposed R.

Per tick all records decay and those below ``min_weight`` are forgotten. The code is read out by pooling
all records and clustering by Hamming distance; its SIZE is emergent. We then ask the headline question
WITHOUT R: as channel noise p grows, does the number of codewords fall and the minimum distance rise?

Run modes:
  (default)      -> p-sweep at PARAMS, printing |C|(p) and d(p).
  stability grid -> set RUN="grid" to search (babble, kappa, inhibit_radius) for a stable nontrivial |C|.
"""

import csv
import os
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

from self_organized_codes.codes import min_distance

OUT = Path("results/w01")
OUT.mkdir(parents=True, exist_ok=True)

N_BITS = 12
N_NODES = 20
TICKS = 8000
INTERACTIONS = 20          # per tick, fixed (independent of N_NODES)
SEEDS = 20

# memory dynamics (consolidate-like)
DECAY = 0.01
MIN_WEIGHT = 0.2
NEW_WEIGHT = 0.5
REINFORCE = 1.0
THETA = 2                  # merge radius

# competitive / label-free knobs (the regime is picked by the stability grid)
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)

EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
P_GRID = [0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.14]


def random_vector(rng):
    return rng.integers(0, 2, size=N_BITS, dtype=np.uint8)


def transmit(vec, p, rng):
    flips = (rng.random(N_BITS) < p).astype(np.uint8)
    return vec ^ flips


class Store:
    """A node's unlabelled weighted records (vector, per-bit mass, weight). No roles."""

    def __init__(self, cap=16):
        self.size = 0
        self._mass = np.zeros((cap, N_BITS))
        self._bits = np.zeros((cap, N_BITS), np.uint8)
        self._w = np.zeros(cap)

    @property
    def bits(self):
        return self._bits[: self.size]

    @property
    def w(self):
        return self._w[: self.size]

    def _grow(self):
        cap = 2 * len(self._w)
        self._mass = np.resize(self._mass, (cap, N_BITS))
        self._bits = np.resize(self._bits, (cap, N_BITS))
        self._w = np.resize(self._w, cap)

    def add(self, vec, weight):
        if self.size == len(self._w):
            self._grow()
        i = self.size
        self._mass[i] = vec
        self._bits[i] = vec
        self._w[i] = weight
        self.size += 1

    def nearest(self, vec, rng):
        if self.size == 0:
            return -1, N_BITS + 1
        dist = np.count_nonzero(self.bits != vec, axis=1)
        best = dist.min()
        cand = np.flatnonzero(dist == best)
        idx = int(cand[0]) if len(cand) == 1 else int(rng.choice(cand))
        return idx, int(best)

    def reinforce(self, idx, vec, amount):
        w = self._w[idx]
        self._mass[idx] = (w * self._mass[idx] + amount * vec) / (w + amount)
        self._bits[idx] = self._mass[idx] >= 0.5
        self._w[idx] = w + amount

    def inhibit(self, idx, radius, kappa):
        if self.size < 2:
            return
        dist = np.count_nonzero(self.bits != self._bits[idx], axis=1)
        hit = (dist > 0) & (dist <= radius)
        self._w[: self.size][hit] *= kappa

    def choose(self, rng):
        if self.size == 0:
            return None
        w = self.w
        return self._bits[rng.choice(self.size, p=w / w.sum())].copy()

    def forget(self, decay, min_weight):
        if self.size == 0:
            return
        self._w[: self.size] *= 1.0 - decay
        keep = np.flatnonzero(self._w[: self.size] >= min_weight)
        if len(keep) == self.size:
            return
        k = len(keep)
        self._mass[:k] = self._mass[keep]
        self._bits[:k] = self._bits[keep]
        self._w[:k] = self._w[keep]
        self.size = k


def run_pop(p, seed, params, ticks=TICKS):
    """Run one label-free population and return the emergent codebook metrics."""
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_NODES)]
    # seed each node with a few random records so there is something to compete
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
    return extract(nodes)


def extract(nodes):
    """Pool all records and cluster greedily by Hamming distance; drop light clusters."""
    vecs = np.concatenate([nd.bits for nd in nodes]) if nodes else np.zeros((0, N_BITS), np.uint8)
    ws = np.concatenate([nd.w for nd in nodes]) if nodes else np.zeros(0)
    if len(ws) == 0:
        return {"code_size": 0, "d": None, "words": np.zeros((0, N_BITS), np.uint8)}
    centers, bit_sums, totals = [], [], []
    for i in np.argsort(-ws, kind="stable"):
        v, w = vecs[i], ws[i]
        if centers:
            d = np.count_nonzero(np.asarray(centers) != v, axis=1)
            j = int(d.argmin())
            if d[j] <= EXTRACT_RADIUS:
                bit_sums[j] += w * v
                totals[j] += w
                centers[j] = (bit_sums[j] / totals[j] >= 0.5).astype(np.uint8)
                continue
        centers.append(v.copy())
        bit_sums.append(w * v.astype(float))
        totals.append(float(w))
    total = np.asarray(totals)
    keep = np.flatnonzero(total >= MIN_SHARE * total.sum())
    words = np.asarray(centers, np.uint8)[keep]
    return {"code_size": len(words), "d": min_distance(words), "words": words}


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def grid():
    """Search (babble, kappa, inhibit_radius) at a fixed p for a stable, nontrivial |C|."""
    p = 0.04
    print(f"stability grid at p={p}, {TICKS} ticks, {SEEDS} seeds (looking for stable nontrivial |C|)\n")
    print(f"{'babble':>7} {'kappa':>6} {'radius':>7} | {'|C|':>10} {'d':>10}")
    for babble in (0.03, 0.06, 0.10):
        for kappa in (0.3, 0.5, 0.7):
            for rad in (3, 4, 5):
                cs, ds = [], []
                for s in range(SEEDS):
                    m = run_pop(p, s, dict(babble=babble, kappa=kappa, inhibit_radius=rad))
                    cs.append(m["code_size"])
                    if m["d"] is not None:
                        ds.append(m["d"])
                print(f"{babble:>7} {kappa:>6} {rad:>7} | "
                      f"{_agg(cs)[0]:>4.1f}±{_agg(cs)[1]:<4.1f} {_agg(ds)[0] or 0:>5.2f}±{_agg(ds)[1] or 0:<4.2f}")


def sweep():
    """At PARAMS, sweep noise p and report emergent |C|(p) and minimum distance d(p)."""
    t0 = time.time()
    rows = []
    print(f"label-free competitive model, n={N_BITS}, {TICKS} ticks, {SEEDS} seeds, params={PARAMS}\n")
    print(f"{'noise p':>8} | {'|C| (emergent)':>16} | {'d (min distance)':>18}")
    print("-" * 52)
    for p in P_GRID:
        cs, ds = [], []
        for s in range(SEEDS):
            m = run_pop(p, s, PARAMS)
            cs.append(m["code_size"])
            if m["d"] is not None:
                ds.append(m["d"])
            rows.append({"p": p, "seed": s, "code_size": m["code_size"], "d": m["d"]})
        c, d = _agg(cs), _agg(ds)
        dm = "collapsed" if d[0] is None else f"{d[0]:.2f} ± {d[1]:.2f}"
        print(f"{p:>8.2f} | {c[0]:>6.1f} ± {c[1]:<6.1f} | {dm:>18}")
    with (OUT / "sweep.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    (grid if os.environ.get("RUN") == "grid" else sweep)()
