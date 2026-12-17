"""Paired interventions on memory and local pauses in resource exchange."""

import argparse
import csv
import json
import logging
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from random import Random

from experiments.exchange_learning import Learner, Study, feasible
from experiments.resource_exchange import Row, probe, swap, totals

logger = logging.getLogger(__name__)


class RetentionLearner(Learner):
    """Isolate the historical retention intervention from the current exchange model."""

    protect_after: int | None = None

    def _weaken(self, index: int, word: str) -> None:
        if self.protect_after is None or len(self.support.get((index, word), ())) < self.protect_after:
            super()._weaken(index, word)


@dataclass(frozen=True)
class Settings:
    maximum: int = 10000
    switch: int = 50000
    limit: int = 200000
    interval: int = 25000
    protect: int = 2
    failures: int = 8
    pause: int = 31
    follow: int = 10000
    patience: int = 256
    utility: str = "minimum"
    credit: str = "need"

    def __post_init__(self) -> None:
        if self.credit not in ('need', 'actual', 'match'):
            raise ValueError('Expected need, actual or match credit')
        if self.utility not in ("minimum", "log"):
            raise ValueError("Expected minimum or log utility")
        if (
            min(
                self.maximum,
                self.interval,
                self.limit,
                self.protect,
                self.failures,
                self.pause,
                self.follow,
                self.patience,
            )
            < 1
            or not 0 <= self.switch < self.limit
        ):
            raise ValueError('Invalid intervention settings')


class Rest:
    """Delay another attempt with one peer. Own inventory changes reset all delays."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.misses: dict[int, int] = defaultdict(int)
        self.remaining: dict[int, int] = defaultdict(int)

    def waiting(self, peer: int) -> bool:
        if self.remaining[peer]:
            self.remaining[peer] -= 1
            return True
        return False

    def update(self, peer: int, improved: bool) -> None:
        if improved:
            self.misses.clear()
            self.remaining.clear()
        else:
            self.misses[peer] += 1
            if self.misses[peer] >= self.settings.failures:
                self.remaining[peer] = self.settings.pause
                self.misses[peer] = 0


def diagnose(nodes: list[Learner], reference: list[Learner], seed: int, t: int, trained: set[tuple[int, int]]) -> Row:
    """Evaluate the learned policy, plus offline replacements of vocabulary or send scores."""

    def test(pop: list[Learner]) -> Row:
        return probe(pop, Random(f'{seed}/test/{t}'), trained)

    out = test(nodes)
    if reference:
        copies = deepcopy(nodes)
        for a, old in zip(copies, reference):
            a.scores = old.scores
        out['old_scores'] = test(copies)['accuracy']
        for a, now, old in zip(copies, nodes, reference):
            a.scores = now.scores
            a.words = old.words
        out['old_words'] = test(copies)['accuracy']
    else:
        out['old_scores'] = out['old_words'] = out['accuracy']
    return out


def run(cfg: Settings, seed: int, mode: str) -> list[Row]:
    """Track actual equilibrium externally. Local policies never receive feasibility information."""
    c = Study(maximum=cfg.maximum, spread=True, logarithmic=cfg.utility == "log")
    init, pairs, rng = [Random(f'{seed}/{s}') for s in ('stocks', 'pairs', 'policy')]
    nodes = [RetentionLearner([init.randint(0, c.maximum) for _ in range(c.resources)], c) for _ in range(c.nodes)]
    rest = [Rest(cfg) for _ in nodes]
    edges = [(i, j) for i, j in combinations(range(c.nodes), 2) if min(j - i, c.nodes - j + i) > c.holdout]
    trained = {(i, j) for a, b in edges for i, j in ((a, b), (b, a))}
    initial = totals(nodes)
    initial_min = sum(min(n.stock) for n in nodes)
    off_target = 0
    rows = []
    anchor: list[Learner] = []
    idle = [0] * c.nodes
    last_signal = early_quiet = 0
    protect = {
        'quiet': cfg.protect,
        'original': None,
        'positive': 0,
        'stable': cfg.protect,
        'pause': None,
        'both': cfg.protect,
    }[mode]
    trades = messages = eligible = skipped = missed = 0
    eq = -1
    marks = {0, cfg.switch, cfg.limit, *range(cfg.interval, cfg.limit, cfg.interval)}
    witness = next(((i, j) for i, j in edges if feasible(nodes[i], nodes[j])), None)
    t = 0
    while True:
        if witness is None and eq < 0:
            eq = t
            marks.update([eq, eq + cfg.follow])
        if t == cfg.switch:
            anchor = deepcopy(nodes)
        if t in marks:
            assert totals(nodes) == initial and all(min(n.stock) >= 0 for n in nodes)
            metrics = diagnose(nodes, anchor, seed, t, trained)
            rows.append(
                dict(
                    seed=seed,
                    utility=cfg.utility,
                    credit=cfg.credit,
                    minimum_gain=sum(min(n.stock) for n in nodes) - initial_min,
                    off_target=off_target,
                    mode=mode,
                    steps=t,
                    eq=eq,
                    trades=trades,
                    messages=messages,
                    last_signal=last_signal,
                    early_quiet=early_quiet,
                    eligible=eligible,
                    skipped=skipped,
                    missed=missed,
                    pairs=sum(feasible(nodes[i], nodes[j]) for i, j in edges),
                    active=sum(bool(n.options) for n in nodes),
                    **metrics,
                )
            )
        if (eq < 0 and t == cfg.limit) or (eq >= 0 and t == eq + cfg.follow):
            break
        i, j = pairs.choice(edges)
        a, b = nodes[i], nodes[j]
        can = feasible(a, b)
        eligible += can
        intervention = t >= cfg.switch
        pause = intervention and mode in ('pause', 'both')
        quiet = intervention and mode == 'quiet'
        if quiet and eq < 0 and all(not n.options or idle[h] >= cfg.patience for h, n in enumerate(nodes)):
            early_quiet += 1
        t += 1
        wait_a = pause and rest[i].waiting(j)
        wait_b = pause and rest[j].waiting(i)
        x = '' if wait_a or (quiet and idle[i] >= cfg.patience) else a.send(rng)
        y = '' if wait_b or (quiet and idle[j] >= cfg.patience) else b.send(rng)
        if x or y:
            last_signal = t
        messages += bool(x) + bool(y)
        # A waiting node re-engages on any incoming word. Otherwise it offers nothing.
        if (wait_a and not y) or (wait_b and not x):
            skipped += 1
            missed += can
            continue
        u, v = a.offer(y, rng), b.offer(x, rng)
        av, an, bv, bn = a.value, a.need, b.value, b.need
        # A gain can only be in the resource visibly offered by the partner.
        stock_a = a.stock[v] if v is not None else 0
        stock_b = b.stock[u] if u is not None else 0
        if swap(a, b, u, v):
            trades += 1
            off_target += int(v != an) + int(u != bn)
            if witness and (i in witness or j in witness) and not feasible(nodes[witness[0]], nodes[witness[1]]):
                witness = next(((h, k) for h, k in edges if feasible(nodes[h], nodes[k])), None)
        if quiet:
            idle[i] = 0 if a.value > av else idle[i] + 1
            idle[j] = 0 if b.value > bv else idle[j] + 1
        if pause:
            rest[i].update(j, a.value > av)
            rest[j].update(i, b.value > bv)
        a.protect_after = b.protect_after = protect if intervention else None
        if u is not None:
            a.observe(
                av,
                an,
                x,
                y,
                u,
                j,
                credit=cfg.credit,
                gained=v if v is not None and a.stock[v] > stock_a else None,
            )
        if v is not None:
            b.observe(
                bv,
                bn,
                y,
                x,
                v,
                i,
                credit=cfg.credit,
                gained=u if u is not None and b.stock[u] > stock_b else None,
            )
    return rows


def job(params: tuple[Settings, int, str]) -> list[Row]:
    return run(*params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key, v in asdict(Settings()).items():
        parser.add_argument('--' + key, type=type(v), default=v)
    parser.add_argument('--seeds', type=int, default=20)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('results/retention'))
    choices = ('original', 'positive', 'stable', 'pause', 'both', 'quiet')
    parser.add_argument('--modes', nargs='+', choices=choices, default=choices)
    args = parser.parse_args()
    cfg = Settings(**{k: getattr(args, k) for k in asdict(Settings())})
    if min(args.seeds, args.workers) < 1:
        parser.error('Invalid experiment size')
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    modes = args.modes
    with ProcessPoolExecutor(args.workers) as pool, (args.out / 'curves.csv').open('w', newline='') as f:
        jobs = [(cfg, seed, m) for seed in range(args.seeds) for m in modes]
        writer = None
        for idx, rows in enumerate(pool.map(job, jobs)):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if (idx + 1) % len(modes) == 0:
                logger.info('Completed %d/%d seeds', (idx + 1) // len(modes), args.seeds)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
