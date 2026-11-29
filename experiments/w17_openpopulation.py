#!/usr/bin/env python3
"""w0.17 — open population: can newcomers learn the self-organized language, and does it survive churn?

Edge #4 of the capability map (``notes/labelfree_capabilities.md``): every earlier study used a CLOSED
population — the same N nodes from the first tick to the last. The practical pitch ("a set of nodes
quickly invents its own robust signalling alphabet, and new nodes can join and learn it") rests on an
UNTESTED claim: that a node arriving into an already-converged population acquires the existing code, and
that the code keeps its identity while members come and go. This is the keystone of the open-network
use case, so we measure it directly. It is the SAME model (w0.1) — no new mechanism, only an open roster.

Two experiments at the baseline regime:

  A. One-shot injection. Form a code with ``N_INCUMBENT`` nodes, FREEZE it as the reference language, then
     drop in ``frac * N_INCUMBENT`` BLANK newcomers (empty memory) and keep running. We track, over
     post-arrival time:
       * newcomer coverage   — fraction of the frozen reference words that a newcomer's OWN single-node
         code holds (Hamming <= TOL). coverage -> 1 means the newcomer learned the language.
       * incumbent survival  — fraction of the frozen reference words still present in the CURRENT global
         code. survival -> 1 means the arrival did not destroy the original language.
       * |C|, d, word_error of the current global code.
     Sweeping ``frac`` from a trickle (1 node) to a flood (2x the incumbents) locates the openness
     threshold: how large a cohort of blank joiners the code can absorb before it is reset.

  B. Continuous churn. Form the code, then every ``churn_every`` ticks retire a random node and admit a
     blank one (roster size fixed). We report the steady-state (mean over the second half of the
     post-formation run) survival, fraction of CURRENT nodes that are fluent (single-node coverage >=
     FLUENT), |C|, d and word_error, across churn rates. This tests whether a persistent shared code
     survives permanent membership turnover.

Writes results/w17/{inject,churn}.csv and prints both tables.
"""

import csv
import sys
import time
from pathlib import Path
from statistics import mean, pstdev
from typing import Optional

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # allow direct `python experiments/w17_...`

from self_organized_codes.codes import min_distance
from experiments.w01_competitive import (
    Store, random_vector, transmit,
    N_BITS, INTERACTIONS, DECAY, MIN_WEIGHT, NEW_WEIGHT, REINFORCE, THETA,
)
from experiments.w02_robustness import extract_k, word_error

OUT = Path("results/w17")
OUT.mkdir(parents=True, exist_ok=True)

N_INCUMBENT = 20            # size of the population that forms the code before anyone joins
FORM_TICKS = 3500          # ticks to converge the incumbent code
POST_TICKS = 4000          # ticks observed after the roster opens
SEEDS = 10
EXTRACT_RADIUS = 2
MIN_SHARE = 0.02
TOL = 1                    # a node "has" a reference word if it holds one within this Hamming distance
FLUENT = 0.9              # a node counts as fluent if its single-node coverage of the reference >= this
BASELINE = dict(babble=0.05, kappa=0.4, inhibit_radius=4)

# experiment A: newcomer cohort size as a multiple of the incumbent count (1, 5, 10, 20, 40 nodes)
INJECT_FRACS = [0.05, 0.25, 0.5, 1.0, 2.0]
INJECT_P = [0.02, 0.06]
CHECKPOINTS = list(range(500, POST_TICKS + 1, 500))

# experiment B: ticks between one retire+admit event (None = closed control); roster size stays N_INCUMBENT
CHURN_EVERY = [None, 2000, 500, 125]
CHURN_P = [0.06]


def _agg(xs: list) -> tuple:
    xs = [x for x in xs if x is not None]
    return (mean(xs), pstdev(xs) if len(xs) > 1 else 0.0) if xs else (None, None)


def _seed(node: Store, rng: np.random.Generator, k: int = 3) -> None:
    """Give a node ``k`` random records so it has something to say; newcomers start blank (k=0)."""
    for _ in range(k):
        node.add(random_vector(rng), NEW_WEIGHT)


def _step(nodes: list, p: float, params: dict, rng: np.random.Generator) -> None:
    """One tick of the label-free dynamics over the CURRENT roster (pairs drawn from all nodes)."""
    n = len(nodes)
    babble, kappa, rad = params["babble"], params["kappa"], params["inhibit_radius"]
    for _ in range(INTERACTIONS):
        s, t = rng.choice(n, size=2, replace=False)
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


def _covered(reference: np.ndarray, subset: np.ndarray, tol: int = TOL) -> Optional[float]:
    """Fraction of ``reference`` words that have a match (Hamming <= tol) in ``subset``."""
    if len(reference) == 0:
        return None
    if len(subset) == 0:
        return 0.0
    hit = 0
    for g in reference:
        if np.count_nonzero(subset != g, axis=1).min() <= tol:
            hit += 1
    return hit / len(reference)


def run_inject(p: float, seed: int, params: dict, frac: float) -> tuple:
    """Form a code, freeze it, inject a cohort of blank newcomers, and trace learning/survival.

    :param p: BSC flip probability.
    :param seed: RNG seed (determinism).
    :param params: label-free knobs (babble, kappa, inhibit_radius).
    :param frac: newcomer cohort size as a multiple of ``N_INCUMBENT``.
    :return: (reference_size, list of per-checkpoint dicts).
    """
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_INCUMBENT)]
    for nd in nodes:
        _seed(nd, rng)
    for _ in range(FORM_TICKS):
        _step(nodes, p, params, rng)

    ref = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)       # frozen incumbent language
    n_new = int(round(frac * N_INCUMBENT))
    new_nodes = [Store() for _ in range(n_new)]             # blank: empty memory
    newcomer_idx = list(range(N_INCUMBENT, N_INCUMBENT + n_new))
    nodes = nodes + new_nodes

    trace = []
    for t in range(1, POST_TICKS + 1):
        _step(nodes, p, params, rng)
        if t in CHECKPOINTS:
            cur = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
            covs = [_covered(ref, extract_k([nodes[i]], EXTRACT_RADIUS, MIN_SHARE)) for i in newcomer_idx]
            trace.append({
                "tick": t,
                "new_cov": _agg(covs)[0],
                "survive": _covered(ref, cur),
                "code_size": len(cur),
                "d": min_distance(cur) if len(cur) >= 2 else None,
                "werr": word_error(cur, p, np.random.default_rng(7000 + seed)),
            })
    return len(ref), trace


def run_churn(p: float, seed: int, params: dict, churn_every: Optional[int]) -> list:
    """Form a code, then retire+admit a blank node every ``churn_every`` ticks; trace steady state.

    :param churn_every: ticks between one turnover event; ``None`` keeps the roster closed (control).
    :return: list of per-checkpoint dicts over the post-formation run.
    """
    rng = np.random.default_rng(seed)
    nodes = [Store() for _ in range(N_INCUMBENT)]
    for nd in nodes:
        _seed(nd, rng)
    for _ in range(FORM_TICKS):
        _step(nodes, p, params, rng)

    ref = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
    trace = []
    for t in range(1, POST_TICKS + 1):
        if churn_every and t % churn_every == 0:
            nodes[int(rng.integers(0, len(nodes)))] = Store()   # retire one, admit a blank one
        _step(nodes, p, params, rng)
        if t in CHECKPOINTS:
            cur = extract_k(nodes, EXTRACT_RADIUS, MIN_SHARE)
            fluent = [1.0 if (_covered(ref, extract_k([nd], EXTRACT_RADIUS, MIN_SHARE)) or 0.0) >= FLUENT
                      else 0.0 for nd in nodes]
            trace.append({
                "tick": t,
                "survive": _covered(ref, cur),
                "frac_fluent": mean(fluent),
                "code_size": len(cur),
                "d": min_distance(cur) if len(cur) >= 2 else None,
                "werr": word_error(cur, p, np.random.default_rng(7000 + seed)),
            })
    return trace


def main() -> None:
    t0 = time.time()
    inject_rows, churn_rows = [], []

    # ---- experiment A: one-shot injection ----
    for p in INJECT_P:
        for frac in INJECT_FRACS:
            by_ck: dict = {t: {"new_cov": [], "survive": [], "code_size": [], "d": [], "werr": []}
                           for t in CHECKPOINTS}
            ref_sizes = []
            for s in range(SEEDS):
                ref_size, trace = run_inject(p, s, BASELINE, frac)
                ref_sizes.append(ref_size)
                for row in trace:
                    for key in ("new_cov", "survive", "code_size", "d", "werr"):
                        by_ck[row["tick"]][key].append(row[key])
            for t in CHECKPOINTS:
                inject_rows.append({
                    "p": p, "newcomers": int(round(frac * N_INCUMBENT)), "incumbents": N_INCUMBENT,
                    "ref_size": _agg(ref_sizes)[0], "tick": t,
                    "new_cov": _agg(by_ck[t]["new_cov"])[0],
                    "survive": _agg(by_ck[t]["survive"])[0],
                    "code_size": _agg(by_ck[t]["code_size"])[0],
                    "d": _agg(by_ck[t]["d"])[0],
                    "werr": _agg(by_ck[t]["werr"])[0],
                })
            print(f"[{time.time()-t0:6.1f}s] inject p={p} newcomers={int(round(frac*N_INCUMBENT))} done",
                  flush=True)

    # ---- experiment B: continuous churn ----
    half = CHECKPOINTS[len(CHECKPOINTS) // 2:]              # steady state = second half of the run
    for p in CHURN_P:
        for every in CHURN_EVERY:
            acc: dict = {"survive": [], "frac_fluent": [], "code_size": [], "d": [], "werr": []}
            for s in range(SEEDS):
                trace = run_churn(p, s, BASELINE, every)
                for row in trace:
                    if row["tick"] in half:
                        for key in acc:
                            acc[key].append(row[key])
            rate = "closed" if every is None else f"1/{every}"
            churn_rows.append({
                "p": p, "churn_every": every or 0, "rate": rate,
                "survive": _agg(acc["survive"])[0], "frac_fluent": _agg(acc["frac_fluent"])[0],
                "code_size": _agg(acc["code_size"])[0], "d": _agg(acc["d"])[0],
                "werr": _agg(acc["werr"])[0],
            })
            print(f"[{time.time()-t0:6.1f}s] churn p={p} every={every} done", flush=True)

    _dump(OUT / "inject.csv", inject_rows)
    _dump(OUT / "churn.csv", churn_rows)
    _report(inject_rows, churn_rows)
    print(f"\nDONE in {time.time()-t0:.1f}s", flush=True)


def _dump(path: Path, rows: list) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def _f(x: Optional[float], nd: int = 2) -> str:
    return "  -  " if x is None else f"{x:.{nd}f}"


def _report(inject_rows: list, churn_rows: list) -> None:
    print("\n==== A. one-shot injection: did newcomers learn, did the code survive? ====")
    print("(newcomer coverage & incumbent survival at the FINAL checkpoint; 1.0 = full)")
    print(f"{'p':>5} {'new':>4} {'ref|C|':>7} | {'new_cov':>8} {'survive':>8} {'|C|':>6} {'d':>6} {'werr':>6}")
    last = CHECKPOINTS[-1]
    for r in [r for r in inject_rows if r["tick"] == last]:
        print(f"{r['p']:>5} {r['newcomers']:>4} {_f(r['ref_size'],1):>7} | "
              f"{_f(r['new_cov']):>8} {_f(r['survive']):>8} {_f(r['code_size'],1):>6} "
              f"{_f(r['d'],1):>6} {_f(r['werr'],3):>6}")

    print("\n  learning curve (newcomer coverage over post-arrival ticks):")
    for p in INJECT_P:
        for nc in sorted({r["newcomers"] for r in inject_rows}):
            curve = [r for r in inject_rows if r["p"] == p and r["newcomers"] == nc]
            curve.sort(key=lambda r: r["tick"])
            s = "  ".join(f"{r['tick']}:{_f(r['new_cov'])}" for r in curve)
            print(f"   p={p} new={nc:>2}: {s}")

    print("\n==== B. continuous churn: steady-state shared code under membership turnover ====")
    print(f"{'p':>5} {'rate':>8} | {'survive':>8} {'fluent':>7} {'|C|':>6} {'d':>6} {'werr':>6}")
    for r in churn_rows:
        print(f"{r['p']:>5} {r['rate']:>8} | {_f(r['survive']):>8} {_f(r['frac_fluent']):>7} "
              f"{_f(r['code_size'],1):>6} {_f(r['d'],1):>6} {_f(r['werr'],3):>6}")


if __name__ == "__main__":
    main()
