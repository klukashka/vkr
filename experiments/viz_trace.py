#!/usr/bin/env python3
"""Record a REAL label-free run as a trajectory for the interactive visualization.

Produces a compact JSON (frames of the emergent codebook over time + sampled interaction events) for a
few noise levels, so the HTML artifact can play back how codes actually form and how noise selects for
separation. Uses a small, legible configuration (short words, few nodes) but the SAME dynamics as w0.1.
"""

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import experiments.w01_competitive as w01
from self_organized_codes.codes import min_distance

# legible config (same rules, smaller for clarity)
w01.N_BITS = 8
w01.N_NODES = 12
N_BITS, N_NODES = w01.N_BITS, w01.N_NODES
TICKS = 2500
INTER = 16
PARAMS = dict(babble=0.06, kappa=0.4, inhibit_radius=3)
P_LEVELS = [0.02, 0.06, 0.12]
SNAP_EVERY = 50          # frame every 50 ticks
EVENT_EVERY = 125        # log one sample interaction near these ticks
SEED = 7
OUT = Path("results/viz/trace.json")


def _bits(v) -> str:
    return "".join(str(int(x)) for x in v)


def extract_weighted(nodes):
    """Pool records and greedily cluster by Hamming; return words with pooled weight share."""
    vecs = np.concatenate([nd.bits for nd in nodes]) if nodes else np.zeros((0, N_BITS), np.uint8)
    ws = np.concatenate([nd.w for nd in nodes]) if nodes else np.zeros(0)
    if len(ws) == 0:
        return []
    centers, bit_sums, totals = [], [], []
    for i in np.argsort(-ws, kind="stable"):
        v, w = vecs[i], ws[i]
        if centers:
            d = np.count_nonzero(np.asarray(centers) != v, axis=1)
            j = int(d.argmin())
            if d[j] <= w01.EXTRACT_RADIUS:
                bit_sums[j] += w * v
                totals[j] += w
                centers[j] = (bit_sums[j] / totals[j] >= 0.5).astype(np.uint8)
                continue
        centers.append(v.copy())
        bit_sums.append(w * v.astype(float))
        totals.append(float(w))
    total = np.asarray(totals)
    keep = np.flatnonzero(total >= w01.MIN_SHARE * total.sum())
    out = [{"bits": _bits(centers[i]), "w": round(float(total[i]), 2)} for i in keep]
    out.sort(key=lambda r: -r["w"])
    return out


def run_trace(p: float) -> dict:
    """Run one population and record frames + sampled interaction events."""
    rng = np.random.default_rng(SEED)
    nodes = [w01.Store() for _ in range(N_NODES)]
    for nd in nodes:
        for _ in range(2):
            nd.add(w01.random_vector(rng), w01.NEW_WEIGHT)
    babble, kappa, rad = PARAMS["babble"], PARAMS["kappa"], PARAMS["inhibit_radius"]
    frames, events = [], []
    for t in range(1, TICKS + 1):
        log_this_tick = (t % EVENT_EVERY == 0)
        for k in range(INTER):
            s, u = rng.choice(N_NODES, size=2, replace=False)
            speaker, listener = nodes[s], nodes[u]
            babbled = rng.random() < babble
            vec = w01.random_vector(rng) if babbled else speaker.choose(rng)
            if vec is None:
                vec = w01.random_vector(rng)
                babbled = True
            flips = (rng.random(N_BITS) < p).astype(np.uint8)
            sent = vec ^ flips
            idx, dist = listener.nearest(sent, rng)
            if idx >= 0 and dist <= w01.THETA:
                listener.reinforce(idx, sent, w01.REINFORCE)
                listener.inhibit(idx, rad, kappa)
                action = "reinforce"
            else:
                listener.add(sent, w01.NEW_WEIGHT)
                action = "new"
            if log_this_tick and k == 0:
                events.append({"t": t, "spk": int(s), "lis": int(u),
                               "word": _bits(vec), "sent": _bits(sent),
                               "flips": [int(i) for i in np.flatnonzero(flips)],
                               "babble": bool(babbled), "action": action, "dist": int(dist)})
        for nd in nodes:
            nd.forget(w01.DECAY, w01.MIN_WEIGHT)
        if t % SNAP_EVERY == 0 or t == 1:
            cb = extract_weighted(nodes)
            words = np.array([[int(c) for c in r["bits"]] for r in cb], np.uint8)
            d = int(min_distance(words)) if len(words) >= 2 else None
            frames.append({"t": t, "C": len(cb), "d": d, "code": cb})
    return {"frames": frames, "events": events}


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    data = {"meta": {"n_bits": N_BITS, "n_nodes": N_NODES, "ticks": TICKS,
                     "params": PARAMS, "p_levels": P_LEVELS, "seed": SEED,
                     "theta": w01.THETA},
            "runs": {}}
    for p in P_LEVELS:
        data["runs"][f"{p}"] = run_trace(p)
        last = data["runs"][f"{p}"]["frames"][-1]
        print(f"p={p}: final |C|={last['C']}, d={last['d']}, frames={len(data['runs'][f'{p}']['frames'])}")
    OUT.write_text(json.dumps(data, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
