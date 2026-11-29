#!/usr/bin/env python3
"""w0.20 — does a newcomer learn the MEANING, not just the codebook? (open population + grounding)

w0.17 showed a blank newcomer acquires the shared CODEBOOK (the set of words). But a codebook without
meaning is useless for communication: the real question for the open-network / language reading is whether
a newcomer learns the value→word MAPPING — i.e. can understand incumbents and be understood. This study
combines the grounded naming game of w0.10 with the open-population protocol of w0.17.

Protocol: N_INC incumbents play the grounded naming game (M referents, cross-referent inhibition) for
FORM_TICKS, forming a shared mapping. We freeze the consensus mapping as the reference, then inject blank
newcomers (empty lexicon) and keep playing. Over post-arrival time we measure:

  * newcomer_succ — blind communicative success when an INCUMBENT speaks and a NEWCOMER listens: the
                    newcomer recovers the referent from the received word using its OWN lexicon. This is the
                    operational test that the newcomer learned the meaning (chance = 1/M).
  * incumbent_succ — incumbent→incumbent success (the stable baseline the newcomer is converging toward).
  * consensus_surv — incumbents' agreement with the frozen reference mapping (did meaning survive arrival).

Reuses w0.10's lexicon dynamics. Writes results/w20/meaning_newcomer.csv and prints the table.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from experiments.w01_competitive import Store, random_vector, transmit
from experiments.w10_meaning import inhibit_by_vec, _consensus

OUT = Path("results/w20")
OUT.mkdir(parents=True, exist_ok=True)

M_REF = 6
N_INC = 20
FORM_TICKS = 3500
POST_TICKS = 3500
SEEDS = 8
PARAMS = dict(babble=0.05, kappa=0.4, inhibit_radius=4)
P_TEST = [0.02, 0.04]
NEWCOMER_FRACS = [0.25, 1.0]
TOL = 1
SUCCESS_TRIALS = 3000
CHECKPOINTS = list(range(500, POST_TICKS + 1, 500))


def _blank_lexicon() -> list:
    return [Store() for _ in range(M_REF)]


def _seed_lexicon(rng: np.random.Generator) -> list:
    node = _blank_lexicon()
    for st in node:
        for _ in range(2):
            st.add(random_vector(rng), w01.NEW_WEIGHT)
    return node


def _step(lex: list, p: float, params: dict, rng: np.random.Generator) -> None:
    """One tick of the grounded naming game over the current roster (interactions scale with roster size)."""
    n = len(lex)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    for _ in range(w01.INTERACTIONS):
        s, t = rng.choice(n, size=2, replace=False)
        r = int(rng.integers(0, M_REF))
        spk, lst = lex[s][r], lex[t][r]
        vec = random_vector(rng) if rng.random() < babble else spk.choose(rng)
        if vec is None:
            vec = random_vector(rng)
        sent = transmit(vec, p, rng)
        idx, dist = lst.nearest(sent, rng)
        if idx >= 0 and dist <= w01.THETA:
            lst.reinforce(idx, sent, w01.REINFORCE)
        else:
            lst.add(sent, w01.NEW_WEIGHT)
        for r2 in range(M_REF):
            if r2 != r:
                inhibit_by_vec(lex[t][r2], sent, rad, kappa)
    for node in lex:
        for st in node:
            st.forget(w01.DECAY, w01.MIN_WEIGHT)


def _names(lex: list) -> list:
    """names[node][r] = heaviest word for referent r, or None."""
    out = []
    for node in lex:
        out.append([None if st.size == 0 else st.bits[int(np.argmax(st.w))].copy() for st in node])
    return out


def _dir_success(names: list, speakers: list, listeners: list, p: float,
                 rng: np.random.Generator, trials: int = SUCCESS_TRIALS) -> Optional[float]:
    """Blind success: a speaker's word for r is sent over BSC(p); a listener recovers r via its own names."""
    ok, tot = 0, 0
    for _ in range(trials):
        s = int(rng.choice(speakers))
        t = int(rng.choice(listeners))
        if s == t:
            continue
        r = int(rng.integers(0, M_REF))
        if names[s][r] is None:
            continue
        recv = transmit(names[s][r], p, rng)
        cand = [(r2, names[t][r2]) for r2 in range(M_REF) if names[t][r2] is not None]
        if not cand:
            continue
        pred = min((np.count_nonzero(w != recv) + rng.random() * 0.5, r2) for r2, w in cand)[1]
        ok += pred == r
        tot += 1
    return ok / tot if tot else None


def _consensus_survival(names: list, inc: list, ref: list) -> float:
    """Fraction of referents whose incumbent consensus word still matches the frozen reference (Hamming<=TOL)."""
    ok = 0
    tot = 0
    for r in range(M_REF):
        if ref[r] is None:
            continue
        tot += 1
        cw, _ = _consensus([names[i][r] for i in inc])
        if cw is not None and np.count_nonzero(cw != ref[r]) <= TOL:
            ok += 1
    return ok / tot if tot else 0.0


def run_meaning_open(p: float, seed: int, frac: float) -> list:
    """Form a shared mapping, inject blank newcomers, and trace newcomer meaning acquisition."""
    rng = np.random.default_rng(seed)
    lex = [_seed_lexicon(rng) for _ in range(N_INC)]
    for _ in range(FORM_TICKS):
        _step(lex, p, PARAMS, rng)

    ref_names = _names(lex)
    ref = [_consensus([ref_names[i][r] for i in range(N_INC)])[0] for r in range(M_REF)]
    n_new = int(round(frac * N_INC))
    lex = lex + [_blank_lexicon() for _ in range(n_new)]
    inc = list(range(N_INC))
    new = list(range(N_INC, N_INC + n_new))

    trace = []
    for t in range(1, POST_TICKS + 1):
        _step(lex, p, PARAMS, rng)
        if t in CHECKPOINTS:
            names = _names(lex)
            trace.append({
                "tick": t,
                "newcomer_succ": _dir_success(names, inc, new, p, np.random.default_rng(8000 + seed)),
                "incumbent_succ": _dir_success(names, inc, inc, p, np.random.default_rng(8500 + seed)),
                "consensus_surv": _consensus_survival(names, inc, ref),
            })
    return trace


def _agg(xs: list) -> tuple:
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def main() -> None:
    t0 = time.time()
    rows = []
    for p in P_TEST:
        for frac in NEWCOMER_FRACS:
            by_ck = {t: {"newcomer_succ": [], "incumbent_succ": [], "consensus_surv": []} for t in CHECKPOINTS}
            for s in range(SEEDS):
                for row in run_meaning_open(p, s, frac):
                    for k in by_ck[row["tick"]]:
                        by_ck[row["tick"]][k].append(row[k])
            for t in CHECKPOINTS:
                rows.append({"p": p, "newcomers": int(round(frac * N_INC)), "tick": t, "chance": round(1 / M_REF, 3),
                             "newcomer_succ": _agg(by_ck[t]["newcomer_succ"])[0],
                             "incumbent_succ": _agg(by_ck[t]["incumbent_succ"])[0],
                             "consensus_surv": _agg(by_ck[t]["consensus_surv"])[0]})
            print(f"[{time.time()-t0:6.1f}s] p={p} newcomers={int(round(frac*N_INC))} done", flush=True)
    _dump(OUT / "meaning_newcomer.csv", rows)
    _report(rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path: Path, rows: list) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _f(x: Optional[float]) -> str:
    return "  -  " if x is None else f"{x:.2f}"


def _report(rows: list) -> None:
    print(f"\n==== w0.20 does a newcomer learn MEANING? (M={M_REF}, chance={1/M_REF:.2f}) ====")
    last = CHECKPOINTS[-1]
    print(f"{'p':>5} {'new':>4} | {'newcomer_succ':>13} {'incumbent_succ':>14} {'consensus_surv':>14}  (final)")
    for r in [r for r in rows if r["tick"] == last]:
        print(f"{r['p']:>5} {r['newcomers']:>4} | {_f(r['newcomer_succ']):>13} "
              f"{_f(r['incumbent_succ']):>14} {_f(r['consensus_surv']):>14}")
    print("\n  newcomer success over post-arrival ticks:")
    for p in P_TEST:
        for nc in sorted({r["newcomers"] for r in rows}):
            curve = sorted([r for r in rows if r["p"] == p and r["newcomers"] == nc], key=lambda r: r["tick"])
            s = "  ".join(f"{r['tick']}:{_f(r['newcomer_succ'])}" for r in curve)
            print(f"   p={p} new={nc:>2}: {s}")


if __name__ == "__main__":
    main()
