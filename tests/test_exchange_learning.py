from dataclasses import replace
from itertools import product
from math import prod

from experiments.exchange_learning import Learner, Study, feasible, simulate
from experiments.resource_exchange import swap, totals


def test_logarithmic_decisions_and_equilibrium() -> None:
    cfg = Study(resources=3, lot=2, logarithmic=True)
    states = [Learner(list(x), cfg) for x in product(range(4), repeat=3)]
    for a in states:
        for u, v in product(range(3), repeat=2):
            after = [x + cfg.lot * ((i == v) - (i == u)) for i, x in enumerate(a.stock)]
            better = min(after) >= 0 and prod(1 + x for x in after) > prod(1 + x for x in a.stock)
            assert a.accepts(u, v) == better
        for b in states:
            assert feasible(a, b) == any(a.accepts(u, v) and b.accepts(v, u) for u, v in product(range(3), repeat=2))


def test_tied_minima_can_trade() -> None:
    cfg = Study(resources=3, lot=1, logarithmic=True)
    a, b = Learner([0, 0, 5], cfg), Learner([5, 0, 0], cfg)
    before = totals([a, b])
    old = a.value, b.value
    assert swap(a, b, 2, 0)
    assert a.value > old[0] and b.value > old[1]
    assert totals([a, b]) == before


def test_peer_support_and_gradual_forgetting() -> None:
    c = Study(spread=True, gradual=True, resources=3)
    a = Learner([1, 2, 3], c)
    for peer in (1, 1, 2):
        a.observe(0, 0, '10101010', '11110000', 2, peer)
    assert a.words[0]['10101010'] == 4 and a.words[2]['11110000'] == 4
    assert c.floor < a.epsilon < c.explore
    a.observe(1, 0, '10101010', '11110000', 2, 1)
    assert a.words[0]['10101010'] == 4
    for _ in range(46):
        a.observe(1, 0, '', '', 2, 1)
    assert 0 < a.words[0]['10101010'] < 4


def test_factorial_holdout_and_measurement_independence() -> None:
    for log, g, s in product((False, True), repeat=3):
        c = Study(nodes=6, holdout=1, maximum=30, limit=200, logarithmic=log, gradual=g, spread=s)
        end = simulate(c, 2)[-1]
        assert simulate(replace(c, interval=65), 2)[-1] == end
        assert end['fresh_trials'] == 6 * 2 * 4 * 3
        assert 0 <= end['fresh_shuffled_hits'] <= end['fresh_trials']
        assert end['gain'] > 0 and end['messages'] > 0
        assert simulate(c, 2, True)[-1]['messages'] == 0
