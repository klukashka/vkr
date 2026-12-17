from dataclasses import replace
from itertools import permutations

from experiments.exchange_dynamics import Trial, population, run, structure
from experiments.exchange_learning import Learner, Study
from experiments.resource_exchange import swap, totals


def test_unit_trade_cannot_switch_integer_active_need() -> None:
    cfg = Study(resources=3)
    for stock in permutations(range(6), 3):
        a = Learner(list(stock), cfg)
        for i in a.options:
            updated = a.stock.copy()
            updated[i] -= 1
            updated[a.need] += 1
            b = Learner(updated, cfg)
            assert b.value > a.value
            assert not b.options or b.need == a.need


def test_fractional_swap_switches_both_needs_without_ties() -> None:
    cfg = Study(resources=3, lot=3)
    a = Learner([0, 4, 8], cfg)
    b = Learner([4, 0, 8], cfg)
    initial = totals([a, b])
    assert swap(a, b, 1, 0)
    assert (a.need, b.need) == (1, 0)
    assert a.options and b.options
    assert (a.value, b.value) == (1, 1)
    assert totals([a, b]) == initial


def test_private_fractions_and_independent_measurements() -> None:
    trial = Trial(nodes=6, resources=4, steps=400, maximum=60)
    base = population(replace(trial, fractional=False), 0)
    nodes = population(trial, 0)
    for a, b in zip(base, nodes):
        assert [x // 4 for x in b.stock] == a.stock
        assert sorted(x % 4 for x in b.stock) == [0, 1, 2, 3]
    rows = run(trial, 0, (5, 100), (0.1, 0.5))
    assert rows[2] == run(trial, 0)[0]
    assert rows[2]['trades'] > 0
    assert rows[-1]['test_noise'] == 0.5 and rows[-1]['trades'] == rows[2]['trades']
    assert run(replace(trial, silent=True), 0)[0]['messages'] == 0


def test_hamming_statistics_count_collisions() -> None:
    nodes = population(Trial(resources=3, nodes=6, bits=3), 1)
    for n in nodes:
        for pool, w in zip(n.words, ('001', '001', '110')):
            pool[w] = 1
    r = structure(nodes)
    assert r['agreement'] == 1 and r['complete'] == 1 and r['unique'] == 0
    assert r['local_distance'] == 2 and r['minimum_distance'] == 0


def test_repeated_failures_erase_both_words_even_after_multiple_partners() -> None:
    node = Learner([1, 5, 8, 4], Trial().config())
    for peer in (1, 2, 3):
        node.observe(0, 0, '11110000', '00001111', 1, peer)
    for failures in (1, 30):
        for _ in range(failures):
            node.observe(1, 0, '11110000', '00001111', 1, 3)
        for index, word in ((0, '11110000'), (1, '00001111')):
            if failures == 1:
                assert node.words[index][word] == 6 * 0.8
            else:
                assert word not in node.words[index]
                assert (index, word) not in node.support
