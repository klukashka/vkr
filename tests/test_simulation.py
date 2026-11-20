"""Tests for the population dynamics and code extraction."""

import numpy as np

from self_organized_codes.analysis import extract_code
from self_organized_codes.channel import corrupt_label
from self_organized_codes.codes import hamming74
from self_organized_codes.config import SimConfig
from self_organized_codes.node import Node
from self_organized_codes.simulation import Simulation

SMALL = SimConfig(n=10, n_roles=3, n_nodes=8, ticks=300, seed=1)


def test_same_seed_is_reproducible():
    """Check that two runs with the same seed give identical metrics."""
    a = Simulation(SMALL).run().metrics
    b = Simulation(SMALL).run().metrics
    assert a == b


def test_empty_init_bootstraps_a_repertoire():
    """Check that a population starting with empty memory still builds a code."""
    result = Simulation(SMALL.with_(init="empty")).run()
    assert result.metrics["code_size"] >= 1
    assert result.metrics["records_mean"] > 0


def test_turnover_replaces_nodes():
    """Check that full turnover replaces every node with an empty one."""
    sim = Simulation(SMALL.with_(turnover=1.0, ticks=1))
    sim.run()
    assert all(node.size == 0 for node in sim.nodes)


def test_corrupt_label_never_keeps_true_role_when_always_corrupting():
    """With noise=1 the delivered label is always a different, valid role; a single role is never changed."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        out = corrupt_label(2, 5, 1.0, rng)
        assert out != 2 and 0 <= out < 5
    assert corrupt_label(0, 1, 1.0, rng) == 0  # single role: nothing to corrupt


def test_corrupt_label_zero_noise_draws_no_random():
    """noise=0 returns the true role without consuming the RNG, so unrelated draws stay aligned."""
    a = np.random.default_rng(3)
    b = np.random.default_rng(3)
    assert corrupt_label(1, 4, 0.0, a) == 1
    assert a.random() == b.random()  # the generator was not advanced by corrupt_label


def test_role_noise_zero_matches_baseline_stream():
    """role_noise=0 reproduces a run that does not corrupt labels at all (RNG stream preserved)."""
    assert Simulation(SMALL).run().metrics == Simulation(SMALL.with_(role_noise=0.0)).run().metrics


def test_role_noise_degrades_purity():
    """Heavy role-label noise lowers code purity relative to a clean label channel."""
    base = SimConfig(n=12, n_roles=4, n_nodes=20, noise=0.04, ticks=2000, seed=0)
    clean = Simulation(base).run().metrics["purity_mean"]
    noisy = Simulation(base.with_(role_noise=0.3)).run().metrics["purity_mean"]
    assert noisy < clean


def test_extract_code_recovers_seeded_codebook():
    """Check that code extraction recovers a known codebook exactly, with full purity."""
    words = hamming74()
    node = Node(7)
    for i, w in enumerate(words):
        node.add(w, i % 4, weight=1.0)
    code = extract_code([node, node], n_roles=4, radius=1, min_share=0.01)
    assert code.size == 16
    assert {w.tobytes() for w in code.words} == {w.tobytes() for w in words}
    assert np.all(code.purity == 1.0)
