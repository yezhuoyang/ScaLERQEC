"""The exact part: all histories with few faults, against a referee that runs every history of a
circuit in Stim.
"""

import itertools
import math

import numpy as np
import pytest
import stim

from scalerqec.decoding import Decoder
from scalerqec.Stratified import LinearNoiseModel, few_faults
from scalerqec.Stratified.few_faults import group, judge_few_faults

from .history_referee import problem


def surface(d, p=0.001):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )


def equal_flips(n, p):
    """One qubit that n equal errors flip: it is wrong if their number is odd."""
    return LinearNoiseModel(
        f"R 0\nREPEAT {n} {{\nX_ERROR({p}) 0\n}}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", p
    )


def never(det):
    return np.zeros((len(det), 1), bool)


def check(few, model, p, h):
    """Everything that `few` says, against the referee."""
    judged = h.faults <= few.most
    assert few.histories == judged.sum()
    assert few.complete == judged.all()
    ps = [0.0, 1e-7, 0.01, model.max_p / 2, model.max_p]
    np.testing.assert_allclose(
        few.total(model, np.array(ps)),
        [h.probabilities(q)[judged & p.failed].sum() for q in ps],
        rtol=1e-12,
        atol=2e-16,
    )
    found, expected = {}, {}
    for (w, k), x in zip(few.keys[:, :2].tolist(), np.exp(few.logs)):
        found[w, k] = found.get((w, k), 0) + x
    for w, k, x in zip(
        h.weight[judged & p.failed],
        h.faults[judged & p.failed],
        h.probabilities(0.01)[judged & p.failed],
    ):
        expected[w, k] = expected.get((w, k), 0) + x
    assert found == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("seed", range(30))
def test_every_budget_gives_whole_levels_with_the_right_probabilities(seed):
    p = problem(seed)
    h, model, calls, levels = p.histories, LinearNoiseModel(p.circuit, 0.01), 0, set()

    def decoder(det):
        nonlocal calls
        calls += len(det)
        return p.decoder(det)

    for budget in (0, 1, 3, 10, 30, 100, 300, 1000, 10**6):
        calls = 0
        few = judge_few_faults(model, decoder, budget)
        # some failures are judged twice
        assert few.decoded <= budget and 0 <= calls - few.decoded <= 64 * (few.most + 1)
        levels.add(few.most)
        check(few, model, p, h)
        if few.most >= 0:  # the budget that is just enough, and one call less
            assert judge_few_faults(model, p.decoder, few.decoded).most == few.most
            assert judge_few_faults(model, p.decoder, few.decoded - 1).most < few.most
    assert few.complete and few.most == h.faults.max() and len(levels) > 3


@pytest.mark.parametrize("seed", range(12))
def test_small_pieces_give_the_same(seed, monkeypatch):
    p = problem(seed)
    model = LinearNoiseModel(p.circuit, 0.01)
    whole = judge_few_faults(model, p.decoder, 10**6)
    monkeypatch.setattr(few_faults, "BLOCK", 7)
    monkeypatch.setattr(few_faults, "PIECE", 5)
    few = judge_few_faults(model, p.decoder, 10**6)
    check(few, model, p, p.histories)
    np.testing.assert_array_equal(few.keys, whole.keys)
    np.testing.assert_allclose(few.logs, whole.logs, rtol=1e-13)


def test_a_level_is_given_up_if_too_many_of_its_histories_fail(monkeypatch):
    p = problem(5)
    h, model = p.histories, LinearNoiseModel(p.circuit, 0.01)
    failing = np.bincount(h.faults[p.failed])
    for most in (0, 5, 40, 150):
        monkeypatch.setattr(few_faults, "MOST_FAILING", most)
        few = judge_few_faults(model, p.decoder, 10**6)
        check(few, model, p, h)
        assert (failing[: few.most + 1] <= most).all()
        assert failing[few.most + 1] > most / 24  # the estimate for a level may be too large by k!
    monkeypatch.setattr(few_faults, "MOST_FAILING", 10**6)
    assert judge_few_faults(model, p.decoder, 10**6).complete


@pytest.mark.parametrize("n", [1, 7, 15, 19])
def test_many_equal_faults(n):
    """One failing combination of effects can stand for a hundred thousand histories."""
    model = equal_flips(n, 0.1)
    few = judge_few_faults(model, never, 1000)
    assert few.complete and few.histories == 2**n and few.decoded == n + 1
    ps = np.array([1e-9, 0.01, 0.1, 0.5, 1.0])
    np.testing.assert_allclose(
        few.total(model, ps),
        [-math.expm1(n * math.log1p(-2 * p)) / 2 if p < 0.5 else p if n % 2 else 1 - p for p in ps],
        rtol=1e-12,
        atol=1e-15,
    )


def test_at_most_40_faults():
    """A decoder that is always right, and 50 places for a fault: the exact part ends, and it knows
    that this is not all.
    """
    model = LinearNoiseModel(
        "R 0\nX_ERROR(0.1)" + " 0" * 50 + "\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        0.1,
    )
    few = judge_few_faults(model, lambda det: det, 10**6)
    assert (
        few.most == 40
        and not few.complete
        and few.decoded == 41
        and few.histories == sum(math.comb(50, k) for k in range(41))
    )


def test_equal_effects_at_one_location_exclude_each_other():
    # X and Y flip the measurement, and only one of them can happen at each of the two places.
    model = LinearNoiseModel(
        "R 0\nPAULI_CHANNEL_1(0.1, 0.2, 0.3) 0 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1
    )
    few = judge_few_faults(model, never, 1000)
    assert few.complete and few.histories == 16
    assert few.total(model, np.array([0.1]))[0] == pytest.approx(2 * 0.3 * 0.7, rel=1e-14)


def test_all_pairs_of_faults_of_a_surface_code():
    """The combinations of effects against all pairs of faults, one by one."""
    model, decoder = LinearNoiseModel(surface(3), 0.001), Decoder(surface(3))
    few = judge_few_faults(model, decoder, 30_000)
    assert few.most == 2 and few.decoded < 0.03 * few.histories
    n = len(model._owner)
    a, b = np.triu_indices(n, 1)
    a, b = a[a > 0], b[a > 0]
    single = np.array([[i] for i in range(n)])
    apart = model._owner[a] != model._owner[b]
    pairs = np.column_stack([a[apart], b[apart]])
    probability = np.exp(model._log_quiet + model._log_odds)
    exact = probability[model._judge(decoder, model._flips(single))].sum()  # "no fault" is number 0
    assert exact == 0
    rows, which = np.unique(model._flips(pairs), axis=0, return_inverse=True)
    failed = model._judge(decoder, rows)[which.ravel()]
    exact += np.exp(model._log_quiet + model._log_odds[pairs[failed]].sum(axis=1)).sum()
    assert few.histories == 1 + (n - 1) + len(pairs)
    assert few.total(model, np.array([0.001]))[0] == pytest.approx(exact, rel=1e-11)


def test_no_pair_of_faults_breaks_a_distance_5_code():
    """GN-6: 25 million histories, proved right with 1.4 million calls of the decoder."""
    model = LinearNoiseModel(surface(5), 0.001)
    few = judge_few_faults(model, Decoder(surface(5)), 2_000_000)
    effects = len(np.unique(model._signatures[1:], axis=0))
    assert few.most == 2 and few.decoded == 1 + effects + effects * (effects + 1) // 2
    assert few.histories > 24_000_000 and not len(few.keys)


class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.mark.parametrize(
    "overhead, cost, limit, most",
    [(0, 1e-6, 10, 2), (0, 0.01, 10, 1), (0, 1, 10, 0), (0.1, 1e-6, 10, 2), (3, 0, 1000, 2)],
)
def test_a_level_that_would_take_too_long_is_given_up_in_time(
    monkeypatch, overhead, cost, limit, most
):
    """GN-11, with decoders that take `overhead` seconds for every call and `cost` seconds for every
    syndrome.
    """
    clock = Clock()
    monkeypatch.setattr(few_faults, "perf_counter", clock)

    class Slow(Decoder):
        def failures(self, det, obs):
            clock.now += overhead + cost * len(det)
            return super().failures(det, obs)

    model, slow = LinearNoiseModel(surface(3), 0.001), Slow(surface(3))
    few = judge_few_faults(model, slow, 30_000, deadline=limit)
    assert few.most == most
    assert clock.now < limit * 1.3


@pytest.mark.parametrize("late", range(1, 9))
def test_a_single_slow_call_does_not_mean_that_all_are(monkeypatch, late):
    """0.1 s per call, and once 0.25 s: time enough for a level of 2 faults, which takes 2 s."""
    clock, calls = Clock(), itertools.count(1)
    monkeypatch.setattr(few_faults, "perf_counter", clock)

    class Slow(Decoder):
        def failures(self, det, obs):
            clock.now += 0.25 if next(calls) == late else 0.1
            return super().failures(det, obs)

    assert (
        judge_few_faults(
            LinearNoiseModel(surface(3), 0.001), Slow(surface(3)), 30_000, deadline=10
        ).most
        == 2
    )


def test_the_time_limit_holds_while_histories_are_written_out(monkeypatch):
    ticks = itertools.count()
    monkeypatch.setattr(few_faults, "perf_counter", lambda: 0.01 * next(ticks))
    monkeypatch.setattr(few_faults, "PIECE", 10)
    few = judge_few_faults(equal_flips(16, 0.1), never, 1000, deadline=2.0)
    assert 1 <= few.most < 16 and next(ticks) < 250


def test_a_decoder_that_guesses():
    """Two of ten errors: this decoder throws a coin.

    To judge every pair once would give a wrong rate with the error bar 0.
    """
    qubits, rng = " ".join(map(str, range(10))), np.random.default_rng(1)
    model = LinearNoiseModel(
        f"R {qubits}\nX_ERROR(0.1) {qubits}\nM {qubits}\n"
        + "".join(f"DETECTOR rec[-{i}]\n" for i in range(1, 11))
        + "OBSERVABLE_INCLUDE(0) rec[-1]",
        0.1,
    )

    def decoder(det):
        return (det[:, 0] ^ ((det.sum(axis=1) == 2) & (rng.random(len(det)) < 0.5)))[:, None]

    for judge in (
        lambda **o: model.sample_until_accuracy(decoder, [0.1], **o),
        lambda **o: model.sample_profile(decoder, shots_per_weight=100, **o),
    ):
        with pytest.raises(ValueError, match="different answers to the same syndrome"):
            judge()
    # random histories, each with its own guess
    (e,) = model.sample_until_accuracy(decoder, [0.1], exact_budget=0, seed=1).estimates
    assert e.accuracy_met and e.lower <= 45 * 0.1**2 * 0.9**8 / 2 <= e.upper


def test_worth_is_asked_before_every_large_level(monkeypatch):
    monkeypatch.setattr(few_faults, "CHEAP", 100)
    model, asked = LinearNoiseModel(surface(3), 0.001), []

    def worth(few, calls):
        asked.append((few.most, calls))
        return few.most < 1

    assert judge_few_faults(model, Decoder(surface(3)), 30_000, worth=worth).most == 1
    effects = len(np.unique(model._signatures[1:], axis=0))
    assert asked == [(0, effects), (1, effects * (effects + 1) // 2)]


def test_grouping_keys():
    rng = np.random.default_rng(1)
    # 90 columns: more than numpy has dimensions
    long, short = rng.integers(0, 3, (400, 90)), rng.integers(0, 2, (300, 3))
    long[200:] = long[:200]
    shots, logs = rng.integers(1, 9, 700), rng.normal(0, 200, 700)
    keys, total, sums = group([long, short], 7, shots, logs=logs)
    padded = np.concatenate([long, np.pad(short, ((0, 0), (0, 87)), constant_values=7)])
    expected = np.unique(padded, axis=0)
    np.testing.assert_array_equal(keys, expected)
    for key, n, log in zip(keys, total, sums):
        same = (padded == key).all(axis=1)
        assert n == shots[same].sum()
        assert log == pytest.approx(np.logaddexp.reduce(logs[same]), abs=1e-12)
    assert [len(x) for x in group([], 7, np.zeros(0, int), logs=np.zeros(0))] == [0, 0, 0]


def test_sums_of_many_equal_probabilities_do_not_drift():
    # A running sum of a million times 0.1 is wrong by 1.3e-11.
    _, logs = group([np.zeros((10**6, 2), int)], 0, logs=np.full(10**6, math.log(0.1) - 700))
    assert logs[0] + 700 == pytest.approx(math.log(1e5), abs=3e-13)


def test_the_pieces_of_a_sum_over_many_histories():
    model = equal_flips(5, 0.1)
    keys = np.tile([[2, 2, 0, 0]], (150_000, 1))
    few = few_faults.FewFaults(2, False, 0, 0, keys, np.full(len(keys), math.log(0.1**2 * 0.9**3)))
    ps = np.array([0, 0.03, 0.1, *np.linspace(0.2, 1, 30)])
    np.testing.assert_allclose(
        few.total(model, ps), len(keys) * ps**2 * (1 - ps) ** 3, rtol=1e-12, atol=1e-300
    )
