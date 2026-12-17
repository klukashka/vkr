"""Factorial study of learning in closed exchange. See notes/exchange_learning.md."""

import argparse
import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations, product
from math import log1p
from pathlib import Path
from random import Random

from experiments.resource_exchange import Config, Node, Row, probe, swap, totals, transmit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Study(Config):
    resources: int = 4
    maximum: int = 10000
    lot: int = 1
    lengths: tuple[int, ...] = (8,)
    noise: float = 0.0
    cost: float = 0.0
    limit: int = 50000
    interval: int = 10000
    logarithmic: bool = False
    gradual: bool = False
    spread: bool = False
    decay: float = 0.002
    scale: int = 50
    floor: float = 0.03
    holdout: int = 2

    def __post_init__(self) -> None:
        super().__post_init__()
        if not 0 <= self.decay < 1 or not 0 <= self.floor <= self.explore or self.scale < 1:
            raise ValueError("Invalid learning parameters")
        if not 0 <= self.holdout < (self.nodes - 1) / 2 or len(self.lengths) != 1:
            raise ValueError("Need training pairs and one fixed signal length")


class Learner(Node):
    cfg: Study

    def __init__(self, stock: list[int], cfg: Study) -> None:
        super().__init__(stock, cfg)
        self.support: dict[tuple[int, str], set[int]] = {}
        self.successes = 0
        self.age = 0
        self.epsilon = cfg.explore

    def refresh(self) -> None:
        super().refresh()
        if self.cfg.logarithmic:
            self.options = tuple(i for i, x in enumerate(self.stock) if x > self.value + self.cfg.lot)
            self.value = sum(map(log1p, self.stock))

    def accepts(self, give: int | None, take: int | None) -> bool:
        if self.cfg.logarithmic:
            # (1+x-L)(1+y+L) > (1+x)(1+y) iff x-y > L.
            return give is not None and take is not None and self.stock[give] - self.stock[take] > self.cfg.lot
        return super().accepts(give, take)

    def send(self, rng: Random, train: bool = True) -> str:
        if not self.options:
            return ''
        size = self.cfg.lengths[0]
        q = self.scores[self.need]
        delta = q.get(size, 0) - q.get(0, 0)
        explore = train and rng.random() < self.epsilon
        silent = rng.randrange(2) == 0 if explore or delta == 0 else delta < 0
        if silent:
            return ''
        pool = self.words[self.need]
        if pool and not explore:
            return max(pool, key=pool.__getitem__)
        return format(rng.getrandbits(size), f'0{size}b')

    def offer(self, word: str, rng: Random, train: bool = True) -> int | None:
        if not self.options:
            return None
        if not word or (train and rng.random() < self.epsilon):
            return rng.choice(self.options)
        # Exact matches dominate all more distant prototypes.
        exact = [i for i in self.options if word in self.words[i]]
        if exact:
            return max(exact, key=lambda i: (self.words[i][word], rng.random()))
        return super().offer(word, rng, False)

    def observe(
        self,
        before: float,
        need: int,
        sent: str,
        received: str,
        offer: int,
        peer: int,
        *,
        credit: str = 'need',
        gained: int | None = None,
    ) -> None:
        """Use only own utility change and local experience with an identifiable neighbour."""
        c = self.cfg
        reward = self.value - before - c.cost * len(sent)
        q = self.scores[need]
        old = q.get(len(sent), 0.0)
        q[len(sent)] = old + c.rate * (reward - old)
        self.age += 1
        if c.gradual:
            if reward > 0:
                self.successes += 1
                self.epsilon = c.floor + (c.explore - c.floor) / (1 + self.successes / c.scale)
            if self.age % 50 == 0:
                for i, pool in enumerate(self.words):
                    for w in list(pool):
                        pool[w] *= (1 - c.decay) ** 50
                        if pool[w] < 0.05:
                            del pool[w]
                            self.support.pop((i, w), None)
        # Credit the send decision in its original context, but learn the word separately.
        meaning = need
        if reward > 0 and credit != 'need':
            if gained is None:
                raise ValueError('Positive reinforcement requires a locally observed gain')
            if credit == 'actual':
                meaning = gained
            elif credit == 'match' and gained != need:
                sent = ''
        for i, w in ((meaning, sent), (offer, received)):
            if not w:
                continue
            pool = self.words[i]
            if reward > 0:
                weight = 1.0
                if c.spread:
                    peers = self.support.setdefault((i, w), set())
                    peers.add(peer)
                    weight = len(peers)
                pool[w] += weight
            elif not c.gradual and w in pool:
                self._weaken(i, w)

    def _weaken(self, index: int, word: str) -> None:
        pool = self.words[index]
        pool[word] *= 1 - self.cfg.rate
        if pool[word] < 0.05:
            del pool[word]
            self.support.pop((index, word), None)


def feasible(a: Learner, b: Learner) -> bool:
    if not a.cfg.logarithmic:
        return b.need in a.options and a.need in b.options
    return any(a.accepts(u, v) and b.accepts(v, u) for u in a.options for v in b.options)


def simulate(c: Study, seed: int, silent: bool = False) -> list[Row]:
    """Use identical inventories and pair schedules across treatments for a given seed."""
    init, pairs, rng, noise = [Random(f'{seed}/{s}') for s in ('stocks', 'pairs', 'policy', 'channel')]
    nodes = [Learner([init.randint(0, c.maximum) for _ in range(c.resources)], c) for _ in range(c.nodes)]
    edges = [(i, j) for i, j in combinations(range(c.nodes), 2) if min(j - i, c.nodes - j + i) > c.holdout]
    trained = {(i, j) for a, b in edges for i, j in ((a, b), (b, a))}
    initial = totals(nodes)
    start = sum(n.value for n in nodes)
    rows = []
    trades = messages = 0
    checkpoints = {0, 100, 1000, 5000, c.limit, *range(c.interval, c.limit, c.interval)}

    def witness() -> tuple[int, int] | None:
        return next(((i, j) for i, j in edges if feasible(nodes[i], nodes[j])), None)

    # A feasible pair stays feasible until one of its stocks changes.
    viable = witness()
    for t in range(c.limit + 1):
        if t in checkpoints or viable is None:
            assert totals(nodes) == initial and all(min(n.stock) >= 0 for n in nodes)
            done = viable is None
            # During balanced probes both utilities have the same feasible offers.
            metrics = {} if silent else probe(nodes, Random(f'{seed}/test/{t}'), trained)
            rows.append(
                dict(
                    seed=seed,
                    log=int(c.logarithmic),
                    gradual=int(c.gradual),
                    spread=int(c.spread),
                    silent=int(silent),
                    steps=t,
                    trades=trades,
                    messages=messages,
                    equilibrium=int(done),
                    gain=sum(n.value for n in nodes) - start,
                    **metrics,
                )
            )
            if done or t == c.limit:
                break
        i, j = pairs.choice(edges)
        a, b = nodes[i], nodes[j]
        x, y = ('', '') if silent else (a.send(rng), b.send(rng))
        messages += bool(x) + bool(y)
        rx, ry = y, x
        if c.noise:
            rx, ry = transmit(y, c.noise, noise), transmit(x, c.noise, noise)
        u, v = a.offer(rx, rng), b.offer(ry, rng)
        av, an, bv, bn = a.value, a.need, b.value, b.need
        if swap(a, b, u, v):
            trades += 1
            if viable and (i in viable or j in viable) and not feasible(nodes[viable[0]], nodes[viable[1]]):
                viable = witness()
        if not silent:
            if u is not None:
                a.observe(av, an, x, rx, u, j)
            if v is not None:
                b.observe(bv, bn, y, ry, v, i)
    return rows


def job(args: tuple[Study, int, bool]) -> list[Row]:
    return simulate(*args)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    for k, v in asdict(Study()).items():
        if not isinstance(v, (bool, tuple)):
            p.add_argument('--' + k, type=type(v), default=v)
    p.add_argument('--bits', type=int, default=8)
    p.add_argument('--seeds', type=int, default=20)
    p.add_argument('--workers', type=int, default=8)
    p.add_argument('--out', type=Path, default=Path('results/learning'))
    args = p.parse_args()
    if args.seeds < 1:
        p.error('Need at least one seed')
    kw = {k: getattr(args, k) for k in asdict(Study()) if hasattr(args, k)}
    variants = [
        (Study(**kw, lengths=(args.bits,), logarithmic=log, gradual=g, spread=s), silent)
        for log, g, s, silent in product((False, True), repeat=4)
        if not silent or not (g or s)
    ]
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / 'config.json').write_text(json.dumps(vars(args), default=str, indent=2))
    with ProcessPoolExecutor(args.workers) as pool, (args.out / 'curves.csv').open('w', newline='') as f:
        jobs = [(c, seed, m) for seed in range(args.seeds) for c, m in variants]
        writer = None
        for idx, rows in enumerate(pool.map(job, jobs)):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if (idx + 1) % len(variants) == 0:
                logger.info('Completed %d/%d seeds', (idx + 1) // len(variants), args.seeds)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
