from experiments.exchange_learning import Learner, Study
from experiments.exchange_retention import Rest, RetentionLearner, Settings, run


def test_only_independently_supported_words_survive() -> None:
    a = RetentionLearner([1, 5, 8, 4], Study(spread=True))
    a.protect_after = 2
    for peer in (2, 2):
        a.observe(0, 0, '11110000', '', 1, peer)
    a.observe(1, 0, '11110000', '', 1, 2)
    assert a.words[0]['11110000'] == 1.6
    a.observe(0, 0, '11110000', '', 1, 3)
    expected = a.words[0]['11110000']
    for _ in range(100):
        a.observe(1, 0, '11110000', '', 1, 2)
    assert a.words[0]['11110000'] == expected


def test_pause_is_local_and_reset_on_gain() -> None:
    state = Rest(Settings(failures=1, pause=2))
    state.update(2, False)
    assert state.waiting(2) and not state.waiting(1)
    assert state.waiting(2) and not state.waiting(2)
    state.update(2, False)
    state.update(1, True)
    assert not state.waiting(2)


def test_common_history_and_equilibrium_followup() -> None:
    c = Settings(maximum=12, switch=5, limit=20000, interval=10000, patience=5, follow=1000)
    baseline = run(c, 0, 'original')
    quiet = run(c, 0, 'quiet')
    assert dict(quiet[1], mode='original') == baseline[1]
    assert quiet[-1]['eq'] >= 0 and quiet[-1]['pairs'] == 0
    eq = next(r for r in quiet if r['steps'] == quiet[-1]['eq'])
    assert quiet[-1]['steps'] == eq['steps'] + 1000
    assert quiet[-1]['trades'] == eq['trades']
    assert quiet[-1]['last_signal'] < eq['steps'] + 500
    assert quiet[-1]['missed'] == 0


def test_utility_comparison_keeps_probes_and_counts_received_resources() -> None:
    common = dict(switch=0, limit=500, interval=500)
    minimum = run(Settings(**common), 1, 'stable')
    logarithmic = run(Settings(**common, utility='log'), 1, 'stable')
    assert minimum[0]['accuracy'] == logarithmic[0]['accuracy']
    assert minimum[-1]['minimum_gain'] == 2 * minimum[-1]['trades'] > 0
    assert minimum[-1]['off_target'] == 0
    assert logarithmic[-1]['utility'] == 'log'
    assert 0 < logarithmic[-1]['off_target'] < 2 * logarithmic[-1]['trades']
    assert 0 < logarithmic[-1]['minimum_gain'] < 2 * logarithmic[-1]['trades']


def test_word_credit_does_not_change_utility_learning() -> None:
    cfg = Study(logarithmic=True, spread=True)
    for credit, credited in [('need', 0), ('actual', 1), ('match', None)]:
        a = Learner([1, 4, 7, 9], cfg)
        a.observe(a.value - 1, 0, '10110101', '10001110', 2, 3, credit=credit, gained=1)
        assert a.scores[0][8] == cfg.rate
        assert a.words[2]['10001110'] == 1
        assert [i for i, words in enumerate(a.words) if '10110101' in words] == ([] if credited is None else [credited])
        a.observe(a.value - 1, 0, '11111111', '', 2, 3, credit=credit, gained=0)
        assert a.words[0]['11111111'] == 1
        a.observe(a.value, 0, '11111111', '', 2, 3, credit=credit)
        assert a.words[0]['11111111'] == 1 - cfg.rate


def test_minimum_only_receives_the_requested_resource() -> None:
    histories = []
    for credit in ('need', 'actual', 'match'):
        c = Settings(switch=0, limit=1000, interval=500, credit=credit)
        rows = run(c, 1, 'stable')
        assert rows[-1]['trades'] > 0
        histories.append([dict(row, credit='need') for row in rows])
    assert histories[0] == histories[1] == histories[2]
