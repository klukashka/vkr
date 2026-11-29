#!/usr/bin/env python3
"""w0.10 — does SHARED MEANING self-organize? A grounded naming-game test for the label-free model.

w0.1-w0.9 showed a population self-organizes a shared, noise-robust *codebook* (a common set of words).
Open question G3: is that a code with MEANING, or just a shared alphabet? I.e. do two nodes use the SAME
word for the SAME situation? The pure label-free model has no situations, so we add the minimal grounding
layer of a naming game and keep everything else label-free:

  * There are M referents (situations). In each interaction a speaker, a listener and a referent r are
    drawn. Both nodes OBSERVE r (shared context = grounding) — but the referent is NOT transmitted as a
    label and NOT given to the decoder; success is later measured BLIND (word -> referent).
  * Each node keeps a lexicon: one label-free Store of weighted word-candidates PER referent.
  * The speaker says its best word for r (or babbles). It passes through BSC(p). The listener, observing r,
    reinforces / grows its lexicon for r toward the received word (competitive learning, as before).
  * LATERAL INHIBITION is now CROSS-REFERENT: the received word suppresses candidates used for OTHER
    referents within inhibit_radius. This is the label-free force that drives different meanings apart, so
    the lexicon stays decodable. No supervised cross-role penalty, no transmitted label.

Measured per noise level p:
  consensus   : do nodes agree on the word for each referent? (fraction matching the modal name)
  success     : communicative success over a fresh BSC(p) — the listener recovers the referent from the
                received word alone, using its OWN lexicon (blind nearest name across all referents).
                chance = 1/M. This is the operational test of SHARED, noise-robust meaning.
  d_meaning   : minimum distance among the consensus meaning-words — does the noise->separation effect
                hold for MEANING words too?
  M_eff       : number of distinct consensus words (meanings that stay distinguishable).

Writes results/w10/meaning.csv and prints the table.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from self_organized_codes.codes import min_distance
from experiments.w01_competitive import (
    Store, random_vector, transmit,
    N_BITS, N_NODES, INTERACTIONS, DECAY, MIN_WEIGHT, NEW_WEIGHT, REINFORCE, THETA,
)

OUT = Path("results/w10")
OUT.mkdir(parents=True, exist_ok=True)

SEEDS = 12
TICKS = 6000
M_REF = 6
P_TEST = [0.00, 0.02, 0.06, 0.10]
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
SUCCESS_TRIALS = 3000
TOL = 1  # two names "agree" if within this Hamming distance


def inhibit_by_vec(store, vec, radius, kappa):
    """Multiply by kappa the weight of every record in `store` within `radius` of `vec` (incl. exact)."""
    if store.size == 0:
        return
    dist = np.count_nonzero(store.bits != vec, axis=1)
    hit = dist <= radius
    store._w[: store.size][hit] *= kappa


def run_pop(p, seed, params):
    """Run the grounded naming game; return per-node names (top word per referent) or None if empty."""
    rng = np.random.default_rng(seed)
    lex = [[Store() for _ in range(M_REF)] for _ in range(N_NODES)]
    for node in lex:
        for st in node:
            for _ in range(2):
                st.add(random_vector(rng), NEW_WEIGHT)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    for _ in range(TICKS):
        for _ in range(INTERACTIONS):
            s, t = rng.choice(N_NODES, size=2, replace=False)
            r = int(rng.integers(0, M_REF))
            spk, lst = lex[s][r], lex[t][r]
            vec = random_vector(rng) if rng.random() < babble else spk.choose(rng)
            if vec is None:
                vec = random_vector(rng)
            sent = transmit(vec, p, rng)
            idx, dist = lst.nearest(sent, rng)
            if idx >= 0 and dist <= THETA:
                lst.reinforce(idx, sent, REINFORCE)
            else:
                lst.add(sent, NEW_WEIGHT)
            for r2 in range(M_REF):  # cross-referent inhibition: push other meanings away
                if r2 != r:
                    inhibit_by_vec(lex[t][r2], sent, rad, kappa)
        for node in lex:
            for st in node:
                st.forget(DECAY, MIN_WEIGHT)
    # names[node][r] = top (heaviest) word for referent r, or None
    names = []
    for node in lex:
        row = []
        for st in node:
            if st.size == 0:
                row.append(None)
            else:
                row.append(st.bits[int(np.argmax(st.w))].copy())
        names.append(row)
    return names


def _consensus(words, tol=TOL):
    """Return (consensus_word, agreement_fraction) for one referent across nodes."""
    ws = [w for w in words if w is not None]
    if not ws:
        return None, 0.0
    best_center, best_count = None, -1
    for cand in ws:
        cnt = sum(1 for w in ws if np.count_nonzero(w != cand) <= tol)
        if cnt > best_count:
            best_center, best_count = cand, cnt
    return best_center, best_count / len(words)


def success_rate(names, p, rng, trials=SUCCESS_TRIALS):
    """Blind communicative success: listener recovers referent from the received word via its own lexicon."""
    ok, tot = 0, 0
    for _ in range(trials):
        s, t = rng.choice(N_NODES, size=2, replace=False)
        r = int(rng.integers(0, M_REF))
        if names[s][r] is None:
            continue
        recv = transmit(names[s][r], p, rng)
        cand = [(r2, names[t][r2]) for r2 in range(M_REF) if names[t][r2] is not None]
        if not cand:
            continue
        dists = [(np.count_nonzero(w != recv) + rng.random() * 0.5, r2) for r2, w in cand]
        pred = min(dists)[1]
        ok += pred == r
        tot += 1
    return ok / tot if tot else None


def _agg(xs):
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main():
    t0 = time.time()
    rows = []
    for p in P_TEST:
        cons, succ, dmean, meff = [], [], [], []
        for s in range(SEEDS):
            names = run_pop(p, s, PARAMS)
            # consensus per referent + consensus meaning-code
            cwords, aggr = [], []
            for r in range(M_REF):
                cw, frac = _consensus([names[nd][r] for nd in range(N_NODES)])
                aggr.append(frac)
                if cw is not None:
                    cwords.append(cw)
            cons.append(mean(aggr))
            cw_arr = np.array(cwords, np.uint8) if cwords else np.zeros((0, N_BITS), np.uint8)
            # distinct consensus words
            uniq = []
            for w in cw_arr:
                if all(np.count_nonzero(w != u) > TOL for u in uniq):
                    uniq.append(w)
            meff.append(len(uniq))
            if len(uniq) >= 2:
                dmean.append(min_distance(np.array(uniq, np.uint8)))
            succ.append(success_rate(names, p, np.random.default_rng(8000 + s)))
        rows.append({"p": p, "M": M_REF,
                     "consensus": _agg(cons)[0], "success": _agg(succ)[0], "success_sd": _agg(succ)[1],
                     "d_meaning": _agg(dmean)[0], "M_eff": _agg(meff)[0], "chance": 1.0 / M_REF})
        print(f"[{time.time()-t0:6.1f}s] p={p} done", flush=True)
    _dump(OUT / "meaning.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path, rows):
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _report(rows):
    print(f"\n==== grounded naming game, M={M_REF} referents, n={N_BITS}, chance={1/M_REF:.2f} ====")
    print(f"{'p':>5} | {'consensus':>9} | {'success':>14} | {'d_meaning':>9} | {'M_eff':>5}")
    print("-" * 56)
    for r in rows:
        d = "n/a" if r["d_meaning"] is None else f"{r['d_meaning']:.2f}"
        print(f"{r['p']:>5} | {r['consensus']:>9.2f} | "
              f"{r['success']:.3f}±{r['success_sd']:.3f} | {d:>9} | {r['M_eff']:>5.1f}")


if __name__ == "__main__":
    main()
