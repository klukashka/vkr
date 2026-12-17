"""Closed resource exchange. Run python -m experiments.resource_exchange --help."""

import argparse
import csv
import json
import logging
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean

logger = logging.getLogger(__name__)
Row = dict[str, str | int | float]


@dataclass(frozen=True)
class Config:
    nodes: int = 20
    resources: int = 3
    maximum: int = 100
    lot: int = 5
    lengths: tuple[int, ...] = (3, 6, 12)
    noise: float = 0.02
    cost: float = 0.01
    explore: float = 0.25
    rate: float = 0.2
    limit: int = 100000
    interval: int = 25

    def __post_init__(self) -> None:
        if min(self.nodes, self.resources) < 2 or min(self.lot, self.maximum, self.limit, self.interval) < 1:
            raise ValueError("Invalid dimensions or time horizon")
        if not self.lengths or min(self.lengths) < 1 or len(set(self.lengths)) != len(self.lengths):
            raise ValueError("Expected distinct positive lengths")
        if not all(0 <= p <= 1 for p in (self.explore, self.noise, self.rate)) or not self.cost >= 0:
            raise ValueError("Invalid learning or channel parameters")


def transmit(word: str, noise: float, rng: Random) -> str:
    """Flip each transmitted bit independently. Empty string denotes silence."""
    return ''.join(str(int(b) ^ int(rng.random() < noise)) for b in word)


class Node:
    """Private stocks and a local associative memory shared across both directions."""

    def __init__(self, stock: list[int], cfg: Config) -> None:
        self.cfg = cfg
        self.stock = stock.copy()
        self.words: list[Counter[str]] = [Counter() for _ in stock]
        self.scores: list[dict[int, float]] = [{} for _ in stock]
        self.refresh()

    def refresh(self) -> None:
        self.value = min(self.stock)
        self.need = self.stock.index(self.value)
        # A tied minimum cannot increase by receiving just one resource.
        self.options = (
            tuple(i for i, x in enumerate(self.stock) if x - self.cfg.lot > self.value)
            if self.stock.count(self.value) == 1
            else ()
        )

    def send(self, rng: Random, train: bool = True) -> str:
        if not self.options:
            return ''
        scores = self.scores[self.need]
        actions = (0, *self.cfg.lengths)
        probe = train and rng.random() < self.cfg.explore
        best = max(scores.get(n, 0) for n in actions)
        size = rng.choice(actions if probe else [n for n in actions if scores.get(n, 0) == best])
        if not size:
            return ''
        pool = self.words[self.need]
        known = [w for w in pool if len(w) == size]
        if known and not probe:
            return max(known, key=pool.__getitem__)
        return format(rng.getrandbits(size), f'0{size}b')

    def offer(self, word: str, rng: Random, train: bool = True) -> int | None:
        if not self.options:
            return None
        if word and not (train and rng.random() < self.cfg.explore):
            candidates = [
                ((int(w, 2) ^ int(word, 2)).bit_count(), -v, rng.random(), i)
                for i in self.options
                for w, v in self.words[i].items()
                if len(w) == len(word)
            ]
            if candidates:
                return min(candidates)[-1]
        return rng.choice(self.options)

    def accepts(self, give: int | None, take: int | None) -> bool:
        return give in self.options and take == self.need

    def learn(self, old_min: int, need: int, sent: str, received: str, offered: int | None) -> None:
        reward = self.value - old_min - self.cfg.cost * len(sent)
        q = self.scores[need]
        old = q.get(len(sent), 0.0)
        q[len(sent)] = old + self.cfg.rate * (reward - old)
        for i, word in ((need, sent), (offered, received)):
            if i is None or not word:
                continue
            pool = self.words[i]
            if reward > 0:
                pool[word] += 1
            elif word in pool:
                pool[word] *= 1 - self.cfg.rate
                if pool[word] < 0.05:
                    del pool[word]


def swap(a: Node, b: Node, u: int | None, v: int | None) -> bool:
    """Settle both transfers together after independent decisions."""
    if u is None or v is None or not a.accepts(u, v) or not b.accepts(v, u):
        return False
    lot = a.cfg.lot
    if a.stock[u] < lot or b.stock[v] < lot:
        return False
    a.stock[u] -= lot
    b.stock[u] += lot
    b.stock[v] -= lot
    a.stock[v] += lot
    a.refresh()
    b.refresh()
    return True


def possible(nodes: list[Node]) -> bool:
    """Observer only. Test whether any mutually improving fixed-lot swap exists."""
    return any(b.need in a.options and a.need in b.options for a, b in combinations(nodes, 2))


def totals(nodes: list[Node]) -> tuple[int, ...]:
    return tuple(map(sum, zip(*(a.stock for a in nodes))))


def probe(nodes: list[Node], rng: Random, partners: set[tuple[int, int]]) -> Row:
    """Test frozen memories on balanced private stocks without touching the live population."""
    cfg = nodes[0].cfg
    k = cfg.resources
    copies = []
    for a in nodes:
        group = []
        for i in range(k):
            x = Node([0 if j == i else cfg.lot + 1 for j in range(k)], cfg)
            x.words, x.scores = a.words, a.scores
            group.append(x)
        copies.append(group)
    fresh_hits = fresh_trials = 0
    fresh_shuffled = 0.0
    hits = shuffled = signals = trials = 0
    for i, senders in enumerate(copies):
        for j, receivers in enumerate(copies):
            if i == j:
                continue
            words = [transmit(a.send(rng, False), cfg.noise, rng) for a in senders]
            active = [d for d, w in enumerate(words) if w]
            signals += len(active)
            for r, b in enumerate(receivers):
                # Reuse each reaction for every possible permutation among non-silent slots.
                offers = [b.offer(w, rng, False) for w in words]
                for d, w in enumerate(words):
                    if d == r:
                        continue
                    trials += 1
                    hits += offers[d] == d
                    control = sum(offers[t] == d for t in active) / len(active) if w else int(offers[d] == d)
                    shuffled += control
                    if (i, j) not in partners:
                        fresh_shuffled += control
                        fresh_trials += 1
                        fresh_hits += offers[d] == d
    return dict(
        accuracy=hits / trials,
        fresh_hits=fresh_hits,
        fresh_trials=fresh_trials,
        fresh_shuffled_hits=fresh_shuffled,
        shuffled=shuffled / trials,
        lift=(hits - shuffled) / trials,
        speaking=signals / (len(nodes) * (len(nodes) - 1) * k),
    )


def run(cfg: Config, seed: int, silent: bool = False) -> list[Row]:
    """Run one independent population to equilibrium or the meeting limit."""
    init, pairs, policy, channel = [Random(f'{seed}/{s}') for s in ('stocks', 'pairs', 'policy', 'channel')]
    nodes = [Node([init.randint(0, cfg.maximum) for _ in range(cfg.resources)], cfg) for _ in range(cfg.nodes)]
    ids = {n: i for i, n in enumerate(nodes)}
    partners: set[tuple[int, int]] = set()
    initial = totals(nodes)
    start = sum(a.value for a in nodes)
    rows = []
    steps = trades = bits = messages = 0
    viable = possible(nodes)

    def record() -> None:
        assert totals(nodes) == initial and min(min(a.stock) for a in nodes) >= 0
        metrics = probe(nodes, Random(f'{seed}/probe/{trades}'), partners) if not silent else {}
        rows.append(
            dict(
                seed=seed,
                mode='silent' if silent else 'learn',
                lot=cfg.lot,
                steps=steps,
                trades=trades,
                equilibrium=int(not viable),
                gain=sum(a.value for a in nodes) - start,
                bits=bits,
                messages=messages,
                **metrics,
            )
        )

    record()
    while viable and steps < cfg.limit:
        steps += 1
        a, b = pairs.sample(nodes, 2)
        if not a.options and not b.options:
            continue
        x, y = ('', '') if silent else (a.send(policy), b.send(policy))
        bits += len(x) + len(y)
        messages += bool(x) + bool(y)
        rx, ry = transmit(y, cfg.noise, channel), transmit(x, cfg.noise, channel)
        u, v = a.offer(rx, policy), b.offer(ry, policy)
        old_a, old_b = (a.value, a.need), (b.value, b.need)
        done = swap(a, b, u, v)
        if not silent:
            if u is not None:
                a.learn(*old_a, x, rx, u)
            if v is not None:
                b.learn(*old_b, y, ry, v)
        if done:
            partners.update(((ids[a], ids[b]), (ids[b], ids[a])))
            trades += 1
            viable = possible(nodes)
            if not viable or trades in (1, 5, 10) or trades % cfg.interval == 0:
                record()
    if rows[-1]['steps'] != steps:
        record()
    return rows


def experiment(job: tuple[Config, int, bool]) -> list[Row]:
    return run(*job)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key, value in asdict(Config()).items():
        if key in ('lot', 'lengths'):
            continue
        parser.add_argument('--' + key, type=type(value), default=value)
    parser.add_argument('--lengths', type=int, nargs='+', default=Config.lengths)
    parser.add_argument('--lots', type=int, nargs='+', default=[1, 5, 20])
    parser.add_argument('--seeds', type=int, default=30)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--out', type=Path, default=Path('results/exchange'))
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("seeds must be positive")
    configs = [Config(lot=lot, **{k: getattr(args, k) for k in asdict(Config()) if k != 'lot'}) for lot in args.lots]
    jobs = [(c, s, m) for c in configs for s in range(args.seeds) for m in (False, True)]
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "config.json").write_text(json.dumps(vars(args), default=str, indent=2))
    with ProcessPoolExecutor(args.workers) as pool:
        runs = list(pool.map(experiment, jobs))
    for name, rows in [('curves', [r for series in runs for r in series]), ('final', [series[-1] for series in runs])]:
        with (args.out / f'{name}.csv').open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    for c in configs:
        for mode in ('learn', 'silent'):
            ends = [s[-1] for s in runs if s[-1]['lot'] == c.lot and s[-1]['mode'] == mode]
            logger.info(
                '%s %s %s',
                c.lot,
                mode,
                {key: round(mean(float(r[key]) for r in ends), 5) for key in ends[0] if key != 'mode'},
            )


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
