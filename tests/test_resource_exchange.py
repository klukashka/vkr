from itertools import product
from random import Random

from experiments.resource_exchange import Config, Node, possible, probe, run, swap, totals, transmit


def test_mutual_consent_and_conservation() -> None:
    cfg = Config(lot=5)
    a, b = Node([0, 20, 10], cfg), Node([20, 0, 10], cfg)
    before = totals([a, b])
    assert not swap(a, b, 1, 2)
    assert (a.stock, b.stock) == ([0, 20, 10], [20, 0, 10])
    assert swap(a, b, 1, 0)
    assert (a.stock, b.stock) == ([5, 15, 10], [15, 5, 10])
    assert totals([a, b]) == before


def test_equilibrium_against_exhaustive_swaps() -> None:
    cfg = Config(lot=1)
    states = [list(x) for x in product(range(4), repeat=3)]
    for x, y in product(states, repeat=2):

        def improves(give: int, take: int, stock: list[int]) -> bool:
            return min(v + (i == take) - (i == give) for i, v in enumerate(stock)) > min(stock)

        assert possible([Node(x, cfg), Node(y, cfg)]) == any(
            improves(u, v, x) and improves(v, u, y) for u, v in product(range(3), repeat=2)
        )


def test_probe_identifies_shared_code_and_preserves_memory() -> None:
    cfg = Config(noise=0, lengths=(3,))
    nodes = [Node([0, 20, 10], cfg) for _ in range(5)]
    for a in nodes:
        for i, w in enumerate(('001', '010', '100')):
            a.words[i][w] = 1
            a.scores[i][3] = 1
    before = repr([vars(a) for a in nodes])
    scores = probe(nodes, Random(5), set())
    assert scores['accuracy'] == 1
    assert 0.4 < float(scores['shuffled']) < 0.6
    assert before == repr([vars(a) for a in nodes])


def test_silence_noise_and_observation_independence() -> None:
    assert transmit('01001', 1, Random(4)) == '10110'
    assert transmit('', 1, Random(4)) == ''
    cfg = Config(nodes=6, lot=5)
    assert run(cfg, 1, True)[-1]['bits'] == 0
    end = run(cfg, 1)[-1]
    assert end['equilibrium'] and end['trades']
    assert end == run(Config(nodes=6, lot=5, interval=2), 1)[-1]
    assert not run(Config(nodes=6, lot=5, limit=1), 1)[-1]['equilibrium']
