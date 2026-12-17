"""Summarize dynamics CSVs. Plotting requires matplotlib."""

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from random import Random
from statistics import mean, stdev

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

KEYS = ('nodes', 'resources', 'bits', 'maximum', 'steps', 'fractional', 'noise', 'silent', 't', 'test_noise')
METRICS = (
    'accuracy',
    'shuffled',
    'lift',
    'unseen',
    'fresh_lift',
    'trades',
    'gain',
    'messages',
    'changed',
    'switches',
    'contexts',
    'pairs',
    'active',
    'complete',
    'unique',
    'minimum_distance',
    'local_distance',
    'same_distance',
    'other_distance',
    'agreement',
)
Record = dict[str, float]


def summarize(root: Path) -> dict[str, list[Record]]:
    """Aggregate independent runs without treating pairwise probes as replications."""
    result: dict[str, list[Record]] = defaultdict(list)
    with (root / 'summary.csv').open('w', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['series', *KEYS, 'metric', 'seeds', 'mean', 'standard_error'])
        for series in ('dynamics', 'scale', 'length', 'noise', 'trained/length'):
            groups: dict[tuple[float, ...], list[Record]] = defaultdict(list)
            with (root / f'{series}.csv').open() as source:
                for row in csv.DictReader(source):
                    r = {k: float({'True': 1, 'False': 0}.get(v, v)) for k, v in row.items() if v}
                    if r.get('fresh_trials'):
                        r['unseen'] = r['fresh_hits'] / r['fresh_trials']
                        r['fresh_lift'] = r['unseen'] - r['fresh_shuffled_hits'] / r['fresh_trials']
                    groups[tuple(r[k] for k in KEYS)].append(r)
            for key, rows in groups.items():
                avg = dict(zip(KEYS, key))
                for metric in METRICS:
                    xs = [r[metric] for r in rows if metric in r]
                    if xs:
                        avg[metric] = mean(xs)
                        writer.writerow(
                            [series, *key, metric, len(xs), mean(xs), stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else '']
                        )
                result[series].append(avg)
    return result


def random_minimum(bits: int, count: int = 100000) -> float:
    """Expected minimum distance for four independent words estimated with fixed seed."""
    rng = Random(0)
    return mean(
        min((x ^ y).bit_count() for x, y in combinations([rng.getrandbits(bits) for _ in range(4)], 2))
        for _ in range(count)
    )


def plot(root: Path, data: dict[str, list[Record]]) -> None:
    """Draw the four principal comparisons for the default study grid."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.subplots_adjust(top=0.82, bottom=0.09, left=0.07, right=0.97, hspace=0.56, wspace=0.22)
    fig.text(0.02, 0.938, 'Как смена дефицита и шум влияют на понимание', fontsize=19, weight='bold', color='#16344d')
    fig.text(
        0.02,
        0.895,
        'Доля верных предложений в контрольных встречах   /   4 вида ресурсов, кроме панели 2',
        fontsize=11,
        color='#536578',
    )
    teal, blue, rust, purple = '#00796b', '#455f83', '#b14a25', '#80569a'

    def line(
        ax: plt.Axes, rows: list[Record], key: str, title: str, col: str, metric: str = 'accuracy', factor: float = 1
    ) -> None:
        rows = sorted(rows, key=lambda r: r[key])
        ax.plot(
            [r[key] * factor for r in rows],
            [100 * r[metric] for r in rows],
            color=col,
            lw=2,
            ms=4,
            marker='o',
            label=title,
        )

    a, b, c, d = axes.flat
    for f, name, color in [(0, 'Целые запасы', blue), (1, 'Дробные остатки', teal)]:
        rows = [r for r in data['dynamics'] if r['fractional'] == f and not r['silent']]
        line(a, rows, 't', name, color, factor=0.001)
    for n, color in zip((10, 20, 40), (blue, teal, rust)):
        line(b, [r for r in data['scale'] if r['nodes'] == n], 'resources', f'{n} узлов', color)
    b.plot([3, 4, 6, 8], [50, 100 / 3, 20, 100 / 7], ls=':', color='#617185', label='Случайно')
    b.set_xticks([3, 4, 6, 8])
    for p, color in [(0, teal), (0.1, rust), (0.2, purple)]:
        line(c, [r for r in data['length'] if r['test_noise'] == p], 'bits', f'{p:.0%} шума', color)
    c.set_xticks(range(1, 17))
    noisy = [r for r in data['noise'] if r['test_noise'] == r['noise']]
    line(d, [r for r in data['length'] if r['bits'] == 8], 'test_noise', 'Шум после обучения', teal, factor=100)
    line(d, noisy, 'noise', 'Шум с начала', rust, factor=100)
    line(d, noisy, 'noise', 'Перестановка слов', blue, 'shuffled', 100)
    for ax, title, label in zip(
        axes.flat,
        [
            '1   Динамика потребностей · 8 бит',
            '2   Масштаб сети · 8 бит',
            '3   Шум после обучения',
            '4   Когда появляется шум · 8 бит',
        ],
        ['Встречи, тыс.', 'Виды ресурсов', 'Длина сообщения, бит', 'Вероятность инверсии бита, %'],
    ):
        ax.set_title(title, loc='left', fontsize=12, weight='bold', pad=9)
        ax.set_xlabel(label)
        ax.yaxis.set_major_formatter(PercentFormatter(100, 0))
        if ax is not b:
            ax.set_ylim(30, 70)
            ax.axhline(100 / 3, ls=':', color='#778899')
        ax.grid(axis='y', alpha=0.18)
        ax.spines[['left', 'top', 'right']].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc='best')
    fig.savefig(root / 'comparison.png', dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/dynamics'))
    root = parser.parse_args().root
    plot(root, summarize(root))
    (root / 'random_minimum.txt').write_text(f'{random_minimum(8)}\n')


if __name__ == '__main__':
    main()
