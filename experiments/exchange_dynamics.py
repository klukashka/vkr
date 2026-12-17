"""Closed exchange with integer or fractional initial stocks and fixed unit trades."""

import argparse
import csv
import json
import logging
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean

from experiments.exchange_learning import Learner, Study, feasible
from experiments.resource_exchange import Row, probe, swap, totals, transmit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Trial:
    nodes: int = 20
    resources: int = 4
    bits: int = 8
    maximum: int = 10000
    steps: int = 50000
    fractional: bool = True
    noise: float = 0.0
    silent: bool = False

    def config(self) -> Study:
        """Use K ticks per unit for fractional stocks, avoiding floating point ties."""
        return Study(
            nodes=self.nodes,
            resources=self.resources,
            maximum=self.maximum,
            lot=self.resources if self.fractional else 1,
            lengths=(self.bits,),
            limit=self.steps,
            noise=self.noise,
            spread=True,
            holdout=max(1, round(self.nodes / 10)),
        )


def population(trial: Trial, seed: int) -> list[Learner]:
    """Preserve integer parts across conditions and sample private offsets only once."""
    c = trial.config()
    init = Random(f'{seed}/stocks')
    offsets = Random(f'{seed}/offsets')
    nodes = []
    for _ in range(c.nodes):
        fractions = offsets.sample(range(c.lot), c.resources) if trial.fractional else [0] * c.resources
        stock = [c.lot * init.randint(0, c.maximum) + f for f in fractions]
        nodes.append(Learner(stock, c))
    return nodes


def structure(nodes: list[Learner]) -> Row:
    """Measure dominant learned words, including repeated words across meanings."""
    same = []
    different = []
    local = []
    minima = []
    complete = 0
    words = []
    for a in nodes:
        prototypes = [max(pool, key=pool.__getitem__) if pool else None for pool in a.words]
        words.append(prototypes)
        distances = [(int(x, 2) ^ int(y, 2)).bit_count() for x, y in combinations(prototypes, 2) if x and y]
        local.extend(distances)
        if all(prototypes):
            complete += 1
            minima.append(min(distances))
    for left, right in combinations(words, 2):
        for i, x in enumerate(left):
            if x:
                for j, y in enumerate(right):
                    if y:
                        (same if i == j else different).append((int(x, 2) ^ int(y, 2)).bit_count())

    def avg(xs: list[int]) -> float | str:
        return mean(xs) if xs else ''

    return dict(
        coverage=sum(bool(w) for group in words for w in group) / (len(nodes) * len(words[0])),
        complete=complete / len(nodes),
        unique=sum(d > 0 for d in minima) / len(nodes),
        minimum_distance=avg(minima),
        local_distance=avg(local),
        same_distance=avg(same),
        other_distance=avg(different),
        agreement=same.count(0) / len(same) if same else '',
    )


def run(trial: Trial, seed: int, checkpoints: tuple[int, ...] = (), test_noise: tuple[float, ...] = ()) -> list[Row]:
    """Measure learning without changing partner selection or exposing evaluation labels."""
    nodes = population(trial, seed)
    c = nodes[0].cfg
    pairs, rng, channel = [Random(f'{seed}/{name}') for name in ('pairs', 'policy', 'channel')]
    edges = [(i, j) for i, j in combinations(range(c.nodes), 2) if min(j - i, c.nodes - j + i) > c.holdout]
    trained = {(i, j) for a, b in edges for i, j in ((a, b), (b, a))}
    initial = totals(nodes)
    start = sum(n.value for n in nodes)
    seen = [{n.need} if n.options else set() for n in nodes]
    changes = [0] * c.nodes
    trades = messages = 0
    rows = []
    marks = {*checkpoints, c.limit}
    for t in range(c.limit + 1):
        if t in marks:
            assert totals(nodes) == initial and all(min(n.stock) >= 0 for n in nodes)
            active = sum(bool(n.options) for n in nodes)
            available = sum(feasible(nodes[i], nodes[j]) for i, j in edges)
            stats = structure(nodes) if not trial.silent else {}
            for p in sorted({c.noise, *(test_noise if t == c.limit else ())}):
                if p != c.noise:
                    for n in nodes:
                        n.cfg = replace(c, noise=p)
                metrics = probe(nodes, Random(f'{seed}/test/{t}'), trained) if not trial.silent else {}
                for n in nodes:
                    n.cfg = c
                rows.append(
                    dict(
                        **asdict(trial),
                        seed=seed,
                        t=t,
                        test_noise=p,
                        trades=trades,
                        messages=messages,
                        gain=(sum(n.value for n in nodes) - start) / c.lot,
                        active=active,
                        pairs=available,
                        changed=sum(bool(x) for x in changes) / c.nodes,
                        switches=mean(changes),
                        contexts=mean(map(len, seen)),
                        **stats,
                        **metrics,
                    )
                )
            if t == c.limit:
                break
        i, j = pairs.choice(edges)
        a, b = nodes[i], nodes[j]
        if not a.options and not b.options:
            continue
        x, y = ('', '') if trial.silent else (a.send(rng), b.send(rng))
        messages += bool(x) + bool(y)
        rx, ry = y, x
        if c.noise:
            rx, ry = transmit(y, c.noise, channel), transmit(x, c.noise, channel)
        u, v = a.offer(rx, rng), b.offer(ry, rng)
        av, an, bv, bn = a.value, a.need, b.value, b.need
        if swap(a, b, u, v):
            trades += 1
            for idx, node, old in ((i, a, an), (j, b, bn)):
                if node.options:
                    changes[idx] += node.need != old
                    seen[idx].add(node.need)
        if not trial.silent:
            if u is not None:
                a.observe(av, an, x, rx, u, j)
            if v is not None:
                b.observe(bv, bn, y, ry, v, i)
    return rows


def job(params: tuple[Trial, int, tuple[int, ...], tuple[float, ...]]) -> list[Row]:
    return run(*params)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('series', choices=['dynamics', 'scale', 'length', 'noise'])
    parser.add_argument('--seeds', type=int, default=10)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--out', type=Path, default=Path('results/dynamics'))
    parser.add_argument('--steps', type=int, default=50000)
    parser.add_argument('--maximum', type=int, default=10000)
    parser.add_argument('--sizes', type=int, nargs='+', default=[10, 20, 40])
    parser.add_argument('--types', type=int, nargs='+', default=[3, 4, 6, 8])
    parser.add_argument('--lengths', type=int, nargs='+', default=list(range(1, 17)))
    parser.add_argument('--train-noise', type=float, default=0.0, help='Channel error rate for the length series')
    parser.add_argument('--errors', type=float, nargs='+', default=[0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    args = parser.parse_args()
    if min(args.seeds, args.workers, args.steps, args.maximum) < 1 or not all(0 <= p <= 1 for p in args.errors):
        parser.error('Invalid experiment parameters')
    base = Trial(steps=args.steps, maximum=args.maximum)
    marks: tuple[int, ...] = ()
    noise: tuple[float, ...] = ()
    if args.series == 'dynamics':
        marks = (0, 5000, 25000, 50000, 100000, 150000)
        trials = [replace(base, fractional=f, silent=s) for s in [False, True] for f in [False, True]]
    elif args.series == 'scale':
        trials = [
            replace(base, nodes=n, resources=k, steps=args.steps * n // 20) for n in args.sizes for k in args.types
        ]
    elif args.series == 'length':
        trials = [replace(base, bits=b, noise=args.train_noise) for b in args.lengths]
        noise = tuple(args.errors)
    else:
        trials = [replace(base, noise=p) for p in args.errors]
        noise = (0.0,)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f'{args.series}.json').write_text(json.dumps(vars(args), default=str, indent=2))
    jobs = [(trial, seed, marks, noise) for seed in range(args.seeds) for trial in trials]
    with ProcessPoolExecutor(args.workers) as pool, (args.out / f'{args.series}.csv').open('w', newline='') as f:
        writer = None
        for idx, rows in enumerate(pool.map(job, jobs)):
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
            writer.writerows(rows)
            f.flush()
            if (idx + 1) % len(trials) == 0:
                logger.info('Completed %d/%d seeds', (idx + 1) // len(trials), args.seeds)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO)
    main()
