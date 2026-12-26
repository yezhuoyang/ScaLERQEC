"""`splitting` and `importance`."""

import re
import sys
import time
from collections import Counter

import numpy as np
import pytest
import stim

from scalerqec.rare import (
    Exact,
    Experiment,
    ansatz,
    importance,
    ladder,
    min_weight,
    splitting,
    stratified,
)
from scalerqec.rare.estimate import poisson_weights
from scalerqec.rare.strata import TooLittleTime

from .small import (
    ORDER,
    Moody,
    Quiet,
    RandomCase,
    SevenOrMost,
    SlowComputer,
    coin_toss,
    crosstalk,
    exclusive,
    failing_sets,
    faulty_checks,
    repetition,
    surface,
)

splitting_module, importance_module = (
    sys.modules[f"scalerqec.rare.{name}"] for name in ("splitting", "importance")
)
Noise, Lists = splitting_module._Noise, splitting_module._Lists


def odds_product(experiment, rate, faults):
    """The probability that exactly these faults are present, up to a factor: the odds of all of
    them multiplied.
    """
    group = experiment.table.group
    share = np.array([rate[group == g].sum() for g in group])
    return np.where(group > 0, np.expm1(share) * rate / share, np.tanh(rate))[faults].prod()


def as_sets(experiment, lists):
    """The faults that are left of every list: two equal ones without a group cancel, and the first
    one of a group keeps the others out.
    """
    group, found = experiment.table.group, []
    for end, n in zip(np.cumsum(lists.counts), lists.counts):
        present = {}
        for c in lists.events[end - n : end].tolist():
            if group[c]:
                present.setdefault(-int(group[c]), c)
            elif present.pop(c, None) is None:
                present[c] = c
        found.append(tuple(sorted(present.values())))
    return found


@pytest.mark.parametrize(
    "seed, postselect",
    [(608, ()), (613, ()), (620, ()), (613, (0, 1)), (673, (0, 1)), (707, (0, 1))],
)
def test_moves_keep_the_law_of_the_failing_lists(seed, postselect):
    """Ten thousand lists that start with a wrong law, against the exact one on all failing sets.

    Every class of faults may move at its own pace. Lists that the post-selection discards have a
    weight of q for every detector that fired.
    """
    case, size, rng = RandomCase(seed), 10_000, np.random.default_rng(seed)
    experiment, everything = (
        Experiment(case.circuit, case.decoder, postselect=postselect),
        Experiment(case.circuit, case.decoder),
    )
    # with exclusive faults, and well connected
    sets = [s for n in range(len(experiment.rates) + 1) for s in failing_sets(everything, n)]
    alarms = experiment.judge(np.concatenate(sets), np.array([len(s) for s in sets]))[1]
    assert (
        experiment.table.group.any()
        and len(sets) >= 28
        and np.bincount(alarms, minlength=3)[: len(postselect) + 1].min() >= 6
    )
    noise = Noise(experiment, 0.5, 6 / experiment.total_rate, 2 / experiment.total_rate)
    for scale, change in (
        ((1.5, [0.3]), (0.6, [0.5]), (1.0, [0.9, 0.15]))
        if not postselect
        else (
            (noise.high, [0.4]),
            (1.8 * noise.strict, [0.9, 0.15]),
            (1.1 * noise.strict, [0.3]),
            (0.9 * noise.strict, [0.5]),
        )
    ):
        q = noise.mercy(scale)
        possible = np.flatnonzero(alarms == 0) if q == 0 else np.arange(len(sets))
        start = rng.choice(possible, size)
        lists = Lists(
            noise,
            rng,
            scale,
            np.concatenate([sets[i] for i in start]),
            np.array([len(sets[i]) for i in start]),
            alarms[start],
            None,
        )
        lists.classes = np.arange(len(lists.classes)) % len(change)
        # kept lists change slowly, and every class has its turn
        for number in range((150 if postselect else 50) * len(change)):
            lists.move(np.array(change), number)
        np.testing.assert_array_equal(lists.alarms, experiment.judge(lists.events, lists.counts)[1])
        law = np.array([odds_product(experiment, noise.rates(scale), s) for s in sets]) * q**alarms
        expected = size * law / law.sum()
        seen = Counter(as_sets(experiment, lists))
        z = (np.array([seen[tuple(s)] for s in sets]) - expected) / np.sqrt(
            expected * (1 - expected / size) + 1e-9
        )
        often = expected > 5
        assert (
            sum(seen.values()) == size
            and np.abs(z[often]).max() < 4.5
            and np.mean(z[often] ** 2) < 1.8
        )


@pytest.mark.parametrize(
    "circuit, decoder, postselect, families",
    [
        (exclusive(3, 2, 2e-2), None, (), 6000),
        (coin_toss(3, 2, 2e-2), None, (), 6000),
        (surface(3, 1, 1e-2), None, (), 6000),
        (ORDER, Quiet(), (), 40_000),
        (exclusive(3, 2, 2e-2), None, (0, 1, 3), 60_000),
        (coin_toss(3, 2, 2e-2), None, (0, 2, 3), 60_000),
        (surface(3, 1, 1e-2), None, (0, 2), 60_000),
    ],
)
def test_families_are_unbiased(circuit, decoder, postselect, families):
    """However few lists a family has, and however few moves they make: here 3 lists, and one move
    at each of 4 scales. With post-selection the first lists may be discarded ones. Then many
    families lose all their lists, and the others make up for them.
    """
    experiment = Experiment(circuit, decoder, postselect=postselect)
    path = [4 / experiment.total_rate if postselect else 5.0, 2.5, 1.0, 0.5, 0.2]
    log, few, _, tried, *_ = splitting_module._follow(
        experiment,
        (1,),
        2.0 if postselect else 5.0,
        0.5 * path[0] if postselect else path[0],
        path,
        [(np.array([0.4]), 1)] * 4,
        0.05,
        families,
        3,
        4,
    )
    exact, ratio, start = (
        Exact(experiment),
        np.exp(log),
        Exact(Experiment(circuit, decoder)).ler(path[0]),
    )
    # how often a shot is kept and fails
    ler = np.array([start, *(exact.ler(s) * exact.acceptance(s) for s in path[1:])])
    assert bool(postselect) == np.isneginf(log).any()
    first = (3 * families - 1) / (tried - 1)
    assert first == pytest.approx(ler[0], rel=4 / np.sqrt(3 * families))
    error = ratio.std(axis=0) / np.sqrt(families)
    assert (error[1:] < 0.05 * ler[1:] / ler[0]).all()
    assert (np.abs(ratio.mean(axis=0) - ler / ler[0]) < 4 * error + 1e-12).all()
    # P(n events, and the shot is kept and fails) at the last scale, for n < 4
    part = ratio[:, -1:] * few
    expected = poisson_weights(path[-1] * experiment.total_rate, 3) * exact.f(3) / ler[0]
    assert (
        np.abs(part.mean(axis=0) - expected) < 4 * part.std(axis=0) / np.sqrt(families) + 1e-12
    ).all()


def test_rates_end_at_two_above_the_wanted_noise(monkeypatch):
    """There the path has other rates than the noise at this scale, and LER(s) is still right at the
    wanted scales.
    """
    monkeypatch.setattr(splitting_module, "MOST", 0.2)
    experiment, families = Experiment(faulty_checks(3, 2, 1e-2, 5e-2)), 6000
    noise, checks = Noise(experiment, 1.0, 40.0, 40.0), experiment.rates > 0.03
    np.testing.assert_allclose(
        noise.rates(40.0), np.where(checks, 0.2, 40 * experiment.rates).clip(max=0.2)
    )
    # if this noise is wanted, nothing is changed
    np.testing.assert_allclose(
        Noise(experiment, 10.0, 10.0, 10.0).rates(10.0), 10 * experiment.rates
    )
    np.testing.assert_allclose(
        np.exp(noise.ratio(2.0, 8.0)), np.where(checks, 2 * experiment.rates / 0.2, 0.25)
    )
    path, exact = [40.0, 15.0, 8.0, 4.0, 2.0, 1.0, 0.5], Exact(experiment)
    log, _, _, tried, *_ = splitting_module._follow(
        experiment, (1,), 1.0, path[0], path, [(np.array([0.4]), 2)] * 6, 0.05, families, 3, 4
    )
    ratio, found = np.exp(log), 3 * families
    ler, error = (
        ratio.mean(axis=0) * (found - 1) / (tried - 1),
        np.hypot(ratio.std(axis=0) / ratio.mean(axis=0) / np.sqrt(families), 1 / np.sqrt(found)),
    )
    assert (
        error[-2:].max() < 0.05
        and np.abs(ler[-2:] / [exact.ler(1.0), exact.ler(0.5)] - 1).max() < 4 * error[-2:].max()
    )
    assert ler[0] < 0.7 * exact.ler(40.0)  # the noise at the start is another one


def test_a_step_is_as_long_as_the_weights_allow():
    """The weights differ by STEP, also where rates only begin to fall.

    Lists of equal length can go far, but not beyond the next wanted scale.
    """
    experiment, rng = Experiment(faulty_checks(5, 3, 1e-4, 1e-2)), np.random.default_rng(1)
    for scale in (800.0, 210.0, 199.0, 50.0):
        lists = splitting_module._start(Noise(experiment, 1.0, scale, scale), rng, 0.04, 400)[0]
        weights = np.exp(lists.weights(lists.next(1.0)))
        assert (
            0.94 * splitting_module.STEP < weights.std() / weights.mean() <= splitting_module.STEP
        )
        assert lists.next(0.999 * scale) == 0.999 * scale
    lists.counts, lists.events = np.full(400, 2), lists.events[:800]
    lists.events[:] = 0
    assert lists.next(1.0) == pytest.approx(50 * np.exp(-splitting_module.STEP / 0.6))


def test_the_weight_of_discarded_lists_falls_step_by_step():
    """If one detector discards every list, all weights fall alike, and by a factor of five at most.

    If only few lists are discarded, one step gets rid of them.
    """
    experiment, rng = (
        Experiment(repetition(5, 2, 1e-3), postselect=range(12)),
        np.random.default_rng(1),
    )
    noise = Noise(experiment, 1.0, 3 / experiment.total_rate, 2 / experiment.total_rate)
    assert [noise.mercy(s) for s in (noise.high, noise.strict, 0.9 * noise.strict, 1.0)] == [
        1,
        0,
        0,
        0,
    ]
    lists = splitting_module._start(noise, rng, 0.3, 400)[0]
    lists.events, lists.counts, lists.alarms = (
        np.zeros(2000, np.uint32),
        np.full(400, 5),
        np.ones(400, int),
    )
    lists.scale = noise.strict * (noise.high / noise.strict) ** 0.01
    assert noise.mercy(lists.scale) == pytest.approx(0.01) and noise.mercy(
        lists.next(1.0)
    ) == pytest.approx(0.01 * splitting_module.FALL, rel=0.05)
    lists.alarms[:350] = 0
    assert noise.mercy(lists.next(1.0)) == 0
    assert Noise(experiment, 1.0, 5.0, 5.0).mercy(5.0) == 0  # only kept lists are followed


def test_the_pilot_run_finds_out_what_can_change():
    """Many wrong checks and few data faults, which decide: all checks can change at the same time,
    and only some of the data. But they do change.
    """
    experiment, rng = Experiment(faulty_checks(5, 3, 1e-4, 1e-2)), np.random.default_rng(1)
    lists = splitting_module._start(Noise(experiment, 1.0, 500.0, 500.0), rng, 0.04, 400)[0]
    data = experiment.rates < 1e-3
    assert 0 < data.sum() < len(data) and (lists.classes == data).all()
    path, moves, typical, cost = splitting_module._plan(lists, [1.0, 0.1])
    assert path[0] == 500 and 1.0 in path and path[-1] == 0.1 and (np.diff(path) < 0).all()
    change = np.array([x for x, _ in moves])
    assert (
        np.median(change[:, 0]) > 0.7
        and 0.15 < np.median(change[:, 1]) < 0.6
        and (change <= 1).all()
    )
    assert all(2 <= number <= splitting_module.MOVES for _, number in moves) and 2 * len(
        moves
    ) < cost < splitting_module.MOVES * len(moves)
    # mostly data faults
    assert typical[0] == 1 and typical[path.index(1.0)] == pytest.approx(1 / 500, rel=0.5)


def test_rare_faults_that_hardly_matter_do_not_stop_the_others():
    """Failures seldom need crosstalk, so all of it can change at once.

    The other faults change nevertheless: at least one in every move, or nearly. When every move
    changed both, it was one in 20 moves, and at distance 9 the results had three times the error.
    """
    experiment = Experiment(crosstalk(surface(7, 3, 1e-3), 7e-5))
    for seed in range(3):
        lists = splitting_module._start(
            Noise(experiment, 1.0, 25.0, 25.0), np.random.default_rng(seed), 0.04, 400
        )[0]
        assert np.bincount(lists.classes)[1] > 100 and lists.classes.max() == 1
        _, moves, _, _ = splitting_module._plan(lists, [1.0, 0.1])
        change = np.array([x for x, _ in moves])
        assert change[len(change) // 2 :, 0].min() > 0.2 and np.median(change[:, 1]) > 0.7


def test_the_classes_take_turns():
    """A move changes the faults of one class only, and says how many events have changed."""
    experiment, rng = Experiment(faulty_checks(5, 3, 1e-4, 1e-2)), np.random.default_rng(1)
    lists = splitting_module._start(Noise(experiment, 1.0, 500.0, 500.0), rng, 0.04, 400)[0]
    for number in range(4):
        k, before = (
            number % 2,
            [
                np.bincount(
                    np.repeat(np.arange(400), lists.counts)[lists.classes[lists.events] == c],
                    minlength=400,
                )
                for c in (0, 1)
            ],
        )
        moved, events = lists.move(np.array([0.5, 0.5]), number)
        after = [
            np.bincount(
                np.repeat(np.arange(400), lists.counts)[lists.classes[lists.events] == c],
                minlength=400,
            )
            for c in (0, 1)
        ]
        assert (
            (before[1 - k] == after[1 - k]).all()
            and (before[k] != after[k]).any()
            and 20 < moved <= events
        )


@pytest.mark.parametrize("distance, rounds, data", [(5, 3, 1e-4), (3, 5, 1e-5), (4, 4, 1e-5)])
def test_splitting_if_the_checks_are_much_worse_than_the_data(distance, rounds, data):
    """The failures at strong noise look quite unlike those that matter.

    Without larger moves for the checks, the values were up to 1e40 times too small. One run in 40
    still misses many of them. It is refused, because it contradicts what is known.
    """
    experiment, results = Experiment(faulty_checks(distance, rounds, data, 1e-2)), []
    for seed in range(8):
        try:
            results.append(splitting(experiment, shots=1, seed=seed))
        except ValueError as refusal:
            assert "splitting misses failures" in str(refusal)
    exact = Exact(experiment).ler()
    assert (
        len(results) >= 7
        and sum(result.low < exact < result.high for result in results) >= len(results) - 1
    )
    assert (
        0.5 < np.mean([result.ler for result in results]) / exact < 2
        and np.median([result.rel_err for result in results]) < 0.6
    )


class Fussy:
    """Reports a failure if detector 1 fires while detector 0 does, or detector 2 while detector 0
    does not.
    """

    def decode_batch(self, det):
        return np.where(det[:, 0], det[:, 1], det[:, 2]).astype(np.uint8)[:, None]


@pytest.mark.parametrize("postselect", [(), (0, 1)])
def test_every_list_fails_at_any_time(postselect):
    """Here a coin decides which of two faults does harm, so a list has to keep its own seed.

    And it knows how many detectors discard it.
    """
    checks = "".join(f"DETECTOR rec[{i}]\n" for i in (-4, -3, -2))
    experiment = Experiment(
        f"R 0 1 2 3\nE(0.5) X0\nX_ERROR(0.1) 1 2\nM 0 1 2 3\n{checks}OBSERVABLE_INCLUDE(0) rec[-1]",
        Fussy(),
        postselect=postselect,
    )
    noise, rng = (
        Noise(experiment, 0.5, 20.0, 5.0) if postselect else Noise(experiment, 2.0, 2.0, 2.0),
        np.random.default_rng(1),
    )
    lists, most = splitting_module._start(noise, rng, 0.3, 3000)[0], []
    for scale in (19.0, 12.0, 2.0, 0.5) if postselect else (2.0, 1.5, 0.5):
        lists.go_to(scale, 30)
        for number in range(8):
            wrong, alarms = experiment.judge(lists.events, lists.counts, lists.seeds)
            assert wrong.all() and (alarms == lists.alarms).all()
            assert lists.move(np.array([0.5]), number)[0] > 0
        most.append(alarms.max())
    assert most == ([2, 2, 0, 0] if postselect else [0, 0, 0])
    if not postselect:  # otherwise the coin is the same in all lists that are kept
        assert not experiment.fails(lists.events, lists.counts, lists.seeds[::-1]).all()


def test_failures_that_one_more_fault_repairs():
    """The ladder has to refuse here. For splitting they are failing lists like all others."""
    text = (
        "R 0 1 2 3 4 5 6 7\nX_ERROR(0.004) 1\nX_ERROR(0.02) 2 3 4 5 6 7\nM 0 1 2 3 4 5 6 7\n"
        + "".join(f"DETECTOR rec[{i}]\n" for i in range(-8, 0))
    )
    experiment = Experiment(text + "OBSERVABLE_INCLUDE(0) rec[-8]", Moody())
    exact, scales = Exact(experiment), (1.0, 0.1, 0.01)
    assert exact.f(4)[1] > 0.03 > exact.f(4)[2]
    for seed in range(3):
        result = splitting(experiment, shots=100_000, scales=scales, seed=seed)
        assert all(
            abs(result.at(s).ler - exact.ler(s)) < 4 * result.at(s).std_err < 0.6 * exact.ler(s)
            for s in scales
        )


def test_splitting_tells_what_failures_of_fewer_faults_could_add(monkeypatch):
    """25 bits.

    A shot fails if 13 of them are flipped, or the first seven, as about one in 100 of the first
    lists. At low noise only these seven count. If a short run met them, the upper limit allows for
    more of them, although hardly any list keeps them. If not, it cannot know, and a warning tells
    what failures of fewer than 13 faults would mean.
    """
    every = " ".join(map(str, range(25)))
    checks = "".join(f"DETECTOR rec[{i - 26}]\n" for i in range(25))
    experiment = Experiment(
        f"R {every} 25\nX_ERROR(1e-3) {every}\nM {every} 25\n{checks}OBSERVABLE_INCLUDE(0) rec[-1]",
        SevenOrMost(),
    )
    with monkeypatch.context() as patch:
        patch.setattr(splitting_module, "_fewest", lambda steps: 2)
        patch.setattr(splitting_module, "LISTS", (2, 2))
        results = [splitting(experiment, shots=1, seed=seed) for seed in range(20)]
    met = np.array([result.details["fewest faults"] for result in results])
    assert set(met) == {7, 13} and np.sum(met == 13) >= 3
    for result, fewest in zip(results, met):
        (said,) = (w for w in result.warnings if "nothing excludes" in w)
        assert f"({fewest} or more)" in said and float(re.search(r"up to (\S+),", said)[1]) > 1e-16
        assert result.high < 1e-30 if fewest == 13 else result.high > 1e-22
    result = splitting(experiment, shots=1_000_000, seed=2)
    assert result.low <= 1e-21 <= result.high and result.ler == pytest.approx(1e-21, rel=0.6)


def test_what_one_more_list_could_add():
    """Of the failures of m faults, x^m are left if the rates fall by x; and of these, those that
    survive the post-selection.
    """
    kept = np.array([1, 0.4, 0.6])
    typical, one_more = np.array([1.0, 0.5, 0.25]), splitting_module._one_more
    np.testing.assert_allclose(one_more(typical, 3, np.ones(3)), [1, 1 / 8, 1 / 64])
    np.testing.assert_allclose(one_more(typical, 0, np.ones(3)), 1)
    np.testing.assert_allclose(one_more(typical, 1, kept), [1, 0.2, 0.15])


def test_the_shortest_list_of_every_family_tells_how_few_faults_a_failure_needs():
    """Failures of a distance-5 code with many more faults than the three that are necessary."""
    experiment = Experiment(repetition(5, 2, 1e-2))
    lists = splitting_module._start(
        Noise(experiment, 1.0, 10.0, 10.0), np.random.default_rng(3), 0.1, 200
    )[0]
    before = lists.judged
    assert (
        np.median(lists.counts) > 5
        and lists.fewest_faults(20) == 3
        and 20 * 3 <= lists.judged - before < 20 * np.median(lists.counts)
    )


@pytest.mark.parametrize("wrong", [1.6, 0.0])
def test_splitting_refuses_when_short_lists_contradict_what_is_known(wrong, monkeypatch):
    monkeypatch.setattr(
        sys.modules["scalerqec.rare.strata"],
        "enumerate_strata",
        lambda e, budget: (Exact(e).f(3) * wrong, [0] * 4, 0),
    )
    monkeypatch.setattr(sys.modules["scalerqec.rare.strata"], "chains_of", lambda e, seconds: None)
    with pytest.raises(
        ValueError, match="splitting misses failures or finds impossible ones: .* 3 fault events"
    ):
        splitting(Experiment(repetition(5, 2, 2e-2)), shots=200_000, scales=(0.1,))


def test_the_check_of_short_lists_is_no_false_alarm():
    """All families share the error of the first scale, and a few of them can agree by chance.

    More lists or more families show the same difference clearly.
    """
    check, half = splitting_module._check, np.tile([0.0, 0.5], (16, 1))
    check(1e-3, np.zeros(16), half, 10, 1600, np.array([0, 6.5e-4]))
    with pytest.raises(ValueError, match="splitting misses failures"):
        check(1e-3, np.zeros(16), half, 1000, 160_000, np.array([0, 6.5e-4]))
    for families in (8, 64):  # an error of 10 %, and a difference of 80 %
        few = 0.5 + 0.05 * np.sqrt(families - 1) * np.array([[0, 1], [0, -1]] * (families // 2))
        if families == 8:
            check(1e-3, np.zeros(8), few, 10**6, 10**8, np.array([5e-4, 9e-4]))
        else:
            with pytest.raises(ValueError, match="splitting misses failures"):
                check(1e-3, np.zeros(64), few, 10**6, 10**8, np.array([5e-4, 9e-4]))


def test_splitting_when_a_seed_decides_more_than_coins():
    """As with leakage: only f(0) is known without sampling, so nothing excludes failures of one or
    two faults, which would decide at low noise. Every one that was met needs three, so the interval
    does not contain what they could add, but a warning tells it.
    """
    experiment = Experiment(repetition(5, 2, 2e-2))
    exact, experiment.cancels = Exact(experiment), False
    result = splitting(experiment, shots=100_000, scales=(1.0, 0.03))
    assert abs(result.ler - exact.ler()) < 4 * result.std_err < 0.4 * exact.ler()
    low = result.at(0.03)
    assert (
        low.ler == pytest.approx(exact.ler(0.03), rel=0.3)
        and low.std_err < 0.1 * low.ler
        and low.low < exact.ler(0.03) < low.high
    )
    assert result.details["fewest faults"] == 3 and not result.warnings
    (said,) = low.warnings
    assert (
        "fewer faults than those that were met (3 or more): at noise scale 0.03" in said
        and float(re.search(r"up to (\S+),", said)[1]) > low.ler
    )


@pytest.mark.parametrize(
    "method, budget, runs, most",
    [(splitting, {"shots": 100_000}, 8, 0.1), (importance, {"shots": 25_000}, 8, 0.15)],
)
@pytest.mark.parametrize(
    "circuit, postselect",
    [(exclusive(5, 2, 5e-3), ()), (coin_toss(5, 2, 5e-3), ()), (surface(3, 2, 3e-3), (0, 1, 2, 3))],
)
def test_agrees_with_the_exact_answer(method, budget, runs, most, circuit, postselect):
    experiment = Experiment(circuit, postselect=postselect)
    exact, z = Exact(experiment), []
    for seed in range(runs):
        result = method(experiment, scales=(1.0, 0.1), seed=seed, **budget)
        assert not result.warnings and result.rel_err < most
        z.append([(result.at(s).ler - exact.ler(s)) / result.at(s).std_err for s in (1.0, 0.1)])
    assert (np.abs(np.mean(z, axis=0)) < 3.5 / np.sqrt(runs)).all() and np.abs(z).max() < 4


def test_the_errors_of_importance_sampling():
    """How often the intervals contain the exact value, and how far off the results are in standard
    errors.
    """
    experiment = Experiment(repetition(3, 2, 1e-2))
    exact = Exact(experiment).ler()
    results = [importance(experiment, shots=20_000, seed=seed) for seed in range(100)]
    z = [(r.ler - exact) / r.std_err for r in results]
    assert sum(r.low <= exact <= r.high for r in results) >= 91
    assert 0.7 < np.std(z) < 1.1 and abs(np.mean(z)) < 0.4


def test_weights_belong_to_the_numbers_really_drawn():
    """Of two shots, there are not one and a half with one law and half a shot with the other.

    With these shares in the weights the mean would be a third too high.
    """
    experiment = Experiment(repetition(3, 2, 5e-2))
    law, share, runs = (
        np.array([2 * experiment.rates, experiment.rates]),
        np.array([0.75, 0.25]),
        4000,
    )
    values = np.array(
        [
            importance_module._weigh(experiment, (j,), 2, law, share, [1.0])[0][0] / 2
            for j in range(runs)
        ]
    )
    ratio = values / Exact(experiment).ler()
    assert ratio.std() / np.sqrt(runs) < 0.04 and abs(ratio.mean() - 1) < 3 * ratio.std() / np.sqrt(
        runs
    )


@pytest.mark.parametrize("method", [ladder, stratified, importance, splitting])
def test_no_silent_errors_on_random_circuits_with_random_decoders(method):
    """Failures that one more fault repairs, failures without any fault, post-selection of nearly
    everything: a method may refuse, but its intervals must be right.
    """
    missed, refused, tested = 0, 0, 30
    for seed in range(tested):
        case = RandomCase(
            seed, coins=seed % 2 == 0, postselect=seed % 3 == 0, conditions=seed % 5 < 2
        )
        experiment = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        try:
            result = method(experiment, shots=5000, seed=seed)
        except ValueError:
            refused += 1
        else:
            missed += not result.low - 1e-12 <= Exact(experiment).ler() <= result.high + 1e-12
    assert missed <= 0.12 * (tested - refused) and refused <= {ladder: 12}.get(method, 3)


def test_failures_without_any_fault_get_a_weight():
    """An observable that is always flipped: the learned law has no events at all."""
    experiment = Experiment(
        stim.Circuit(
            "R 0 1\nX_ERROR(1) 0\nX_ERROR(0.1) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) "
            "rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
        ),
        Quiet(),
    )
    result = importance(experiment, shots=20_000)
    assert result.low <= 0.9 <= result.high and result.rel_err < 0.05


def test_too_little_time_or_too_few_failures_are_refused():
    experiment = Experiment(surface(7, 7, 1e-4))
    for method, limit in ((splitting, 0.1), (importance, 1)):
        start = time.process_time()
        with pytest.raises(ValueError, match="more time|more shots"):
            method(experiment, seconds=limit)
        assert time.process_time() - start < 3
    noiseless = Experiment(repetition(3, 2, 1e-2).without_noise(), Quiet())
    for method in (splitting, importance):
        with pytest.raises(ValueError, match="no faults that matter"):
            method(noiseless)


@pytest.mark.parametrize("method", [ladder, stratified, importance, min_weight, splitting])
def test_methods_use_their_time_and_keep_to_it(method, monkeypatch):
    computer = SlowComputer(monkeypatch, repetition(5, 2, 5e-3))
    # nobody reaches the last precision in this time
    for limit, rel_err in ((30, None), (60, None), (30, 1e-5)):
        result, used = computer.seconds(method, seconds=limit, rel_err=rel_err)
        assert 0.7 * limit < used < 1.1 * limit and result.low < 7.542e-5 < result.high


def test_refusals_tell_the_time_that_is_needed(monkeypatch):
    computer = SlowComputer(monkeypatch, repetition(5, 2, 2e-3))
    for method, limit in (
        (ladder, 1.5),
        (importance, 2),
        (splitting, 2),
        (splitting, 4),
        (stratified, 0.1),
    ):
        refusal, used = computer.seconds(method, seconds=limit)
        assert used < limit and re.search(
            rf"needs about {np.ceil(refusal.seconds):.0f} s here: give it more time or use `",
            str(refusal),
        )
        assert not isinstance(
            computer.seconds(method, seconds=1.1 * refusal.seconds)[0], TooLittleTime
        )
    with pytest.raises(TooLittleTime, match="a fit needs about"):
        ansatz(computer.experiment, seconds=2)


def test_the_ladder_keeps_to_its_time_if_most_shots_are_discarded(monkeypatch):
    """Four of the twelve detectors discard a shot when they fire: 15 of 16 long lists."""
    computer = SlowComputer(monkeypatch, repetition(5, 2, 5e-3), postselect=range(4))
    exact = Exact(computer.experiment).ler()
    for limit in (3, 30, 90):
        result, used = computer.seconds(ladder, seconds=limit)
        assert used < 1.1 * limit and (
            limit < 30 and isinstance(result, TooLittleTime) or result.low < exact < result.high
        )


def test_the_search_for_frequent_failures_ends(monkeypatch):
    """If all detectors discard, hardly any shot with many faults survives.

    More noise does not help, and it takes time.
    """
    circuit = repetition(5, 2, 1e-3)
    experiment = Experiment(circuit, postselect=range(circuit.num_detectors))
    fails, judged = experiment.fails, []
    monkeypatch.setattr(
        experiment,
        "fails",
        lambda events, counts, seeds=None: (
            judged.append(len(events)) or fails(events, counts, seeds)
        ),
    )
    with pytest.raises(ValueError, match="`stratified`"):
        importance(experiment, shots=100_000)
    assert sum(judged) < 3e6
    computer = SlowComputer(monkeypatch, circuit, postselect=range(circuit.num_detectors))
    try:
        refusal, used = computer.seconds(importance, seconds=3)
        assert isinstance(refusal, TooLittleTime)
    except ValueError as error:
        used = computer.now
        assert "`stratified`" in str(error)
    assert used < 9


@pytest.mark.parametrize(
    "circuit, postselect, discarded",
    [
        (surface(3, 2, 3e-3), range(0, 16, 4), False),
        (repetition(5, 2, 1e-2), (0, 3), False),
        (repetition(9, 1, 1.7e-3), (0, 2, 4, 5, 9, 10, 11, 12), True),
        (surface(3, 2, 3e-3), range(16), True),
        (repetition(5, 2, 1e-3), range(12), True),
        # here a shot has more than two faults already at the wanted noise
        (repetition(5, 2, 0.06), range(12), True),
    ],
)
def test_splitting_if_most_failures_are_discarded(circuit, postselect, discarded, monkeypatch):
    """If hardly any failure with strong noise survives the post-selection, the lists that are
    `discarded` are followed as well. At last all have to survive, and very different ones are left:
    failures without any alarm. Families that began with the few kept ones missed most of them.
    """
    noises, noise = [], splitting_module._Noise
    monkeypatch.setattr(
        splitting_module, "_Noise", lambda *args: noises.append(noise(*args)) or noises[-1]
    )
    experiment, runs, scales = Experiment(circuit, postselect=postselect), 6, (1.0, 0.1)
    exact, results = (
        Exact(experiment),
        [splitting(experiment, shots=200_000, scales=scales, seed=seed) for seed in range(runs)],
    )
    assert (noises[-1].high > noises[-1].strict) == discarded
    for scale in scales:
        found, truth = [result.at(scale) for result in results], exact.ler(scale)
        assert sum(x.low < truth < x.high for x in found) >= runs - 1
        assert abs(np.mean([x.ler for x in found]) - truth) < 4 * np.sqrt(
            np.mean([x.std_err**2 for x in found]) / runs
        )
        assert np.std([x.ler for x in found]) < truth


def test_one_more_list_survives_the_post_selection_like_any_shot(monkeypatch):
    seen, one_more = [], splitting_module._one_more
    monkeypatch.setattr(
        splitting_module,
        "_one_more",
        lambda typical, known, kept: seen.append((typical, kept)) or one_more(typical, known, kept),
    )
    experiment = Experiment(repetition(5, 2, 1e-2), postselect=(0, 3))
    splitting(experiment, shots=1, scales=(1.0, 0.1))
    (typical, kept), exact = seen[0], Exact(experiment)
    assert (
        len(typical) == len(kept)
        and kept[-1] == pytest.approx(exact.acceptance(0.1), rel=0.01)
        and exact.acceptance(1.0) < 0.95
    )
    assert kept[kept < 1].tolist() == pytest.approx(
        [exact.acceptance(1.0), exact.acceptance(0.1)], rel=0.01
    )


def test_splitting_ends_if_no_failure_is_kept():
    """The detector that discards sees every fault that does harm.

    More steps to less mercy would never find a list that is kept.
    """
    text = (
        "R 0 1\nX_ERROR(0.01) 0 1\nM 0 1\nDETECTOR rec[-2]\nDETECTOR "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    with pytest.raises(
        ValueError,
        match="did not find failing shots that the post-selection keeps. Use `min_weight` or `ladder`",
    ):
        splitting(Experiment(text, Quiet(), postselect=(0,)), shots=100_000)


def factory(p):
    """The 15-to-1 distillation with errors only on its T gates: four checks discard, and the parity
    of all bits is the output.
    """
    bits = range(1, 16)
    sums = [[b for b in bits if b >> k & 1] for k in range(4)]
    text = f"X_ERROR({p}) " + " ".join(map(str, range(15))) + "\nM " + " ".join(map(str, range(15)))
    for name, part in [*(("DETECTOR", s) for s in sums), ("OBSERVABLE_INCLUDE(0)", bits)]:
        text += f"\n{name} " + " ".join(f"rec[{b - 16}]" for b in part)
    return stim.Circuit(text)


@pytest.mark.parametrize("method, shots", [(importance, 50_000), (splitting, 100_000)])
@pytest.mark.parametrize("endless", [False, True])
def test_circuits_in_which_few_shots_can_ever_fail(method, shots, endless, monkeypatch):
    """At strong noise 1/16 of the shots is kept, and half of these fail.

    A search for more failures than that would climb to noise from which no list comes back. With
    leakage (`endless`) nobody can tell at which noise everything is random.
    """
    if endless:
        monkeypatch.setattr(
            sys.modules["scalerqec.rare.strata"], "random_from", lambda experiment: np.inf
        )
    experiment, z, inside = Experiment(factory(0.02), Quiet(), postselect=range(4)), [], 0
    exact = Exact(experiment).ler()
    assert exact == pytest.approx(2.98e-4, rel=0.01)
    for seed in range(12):
        result = method(experiment, shots=shots, seed=seed)
        z.append((result.ler - exact) / result.std_err)
        inside += result.low < exact < result.high
    assert inside >= 10 and abs(np.mean(z)) < 1.2


def test_splitting_with_little_time_or_a_precision(monkeypatch):
    """With little time there are fewer families, and smaller ones.

    For a precision, more are added until it is reached.
    """
    computer = SlowComputer(monkeypatch, repetition(5, 2, 2e-3))
    exact = Exact(computer.experiment).ler()
    short, times = zip(*[computer.seconds(splitting, seconds=10, seed=seed) for seed in range(10)])
    enough, used = computer.seconds(splitting, shots=1, seconds=1000)
    assert max(times) < 11 and 15 < used < 200 and 16 <= enough.details["families"] < 24
    assert (
        min(x.details["families"] for x in short) >= 8
        and max(x.details["lists"] for x in short) < 16 <= enough.details["lists"]
    )
    assert sum(x.low < exact < x.high for x in short) >= 8 and enough.low < exact < enough.high
    # so that the first families are not enough
    monkeypatch.setattr(splitting_module, "LISTS", (8, 8))
    for rel_err in (0.2, 0.05):
        result = splitting(computer.experiment, rel_err=rel_err)
        assert (
            0.4 * rel_err < result.rel_err < 1.1 * rel_err
            and not result.warnings
            and result.low < exact < result.high
        )
    assert result.details["families"] > 50
    result = splitting(computer.experiment, rel_err=0.01, shots=100_000)
    assert (
        re.match(r"the relative error is 0\.0\d+, not 0.01", result.warnings[0])
        and result.shots < 150_000
    )


def test_long_paths_need_large_families(monkeypatch):
    """The more steps a path has, the more the weights of its lists differ, and the more lists make
    a family. If there is no time for them, that is said at once.
    """
    assert [splitting_module._fewest(steps) for steps in (1, 17, 22, 31, 50)] == [8, 8, 12, 24, 62]
    computer = SlowComputer(monkeypatch, repetition(3, 2, 2e-3))
    steps = []
    for size in (40, 80):
        monkeypatch.setattr(splitting_module, "_fewest", lambda n: steps.append(n) or size)
        monkeypatch.setattr(splitting_module, "LISTS", (8, 10))
        result, used = computer.seconds(splitting, shots=1)
        assert result.details["lists"] == size and 16 <= result.details["families"] < 24
        # roughly known before the pilot run
        assert steps[-1] == len(result.details["path"]) - 1 and 0.4 < steps[-2] / steps[-1] < 2.5
        assert computer.seconds(splitting, seconds=1.7 * used)[0].details["families"] >= 14
        for share in (0.05, 0.3, 0.6):
            refusal, late = computer.seconds(splitting, seconds=share * used)
            assert (
                isinstance(refusal, TooLittleTime)
                and late < 0.4 * used
                and (share == 0.05 or 0.7 * used < refusal.seconds < 2.5 * used)
            )
    sizes = iter([8, 80])
    # only the pilot run finds out how long the path is
    monkeypatch.setattr(splitting_module, "_fewest", lambda n: next(sizes))
    refusal, late = computer.seconds(splitting, seconds=0.5 * used)
    assert (
        isinstance(refusal, TooLittleTime)
        and late < 0.4 * used
        and 0.7 * used < refusal.seconds < 2.5 * used
    )


@pytest.mark.parametrize("delay, families", [(0.0, (14, 24)), (1.5, (8, 13)), (100.0, (8, 11))])
def test_the_computer_becomes_slow(delay, families, monkeypatch):
    """The pilot run found time for 16 families, but then every family takes some seconds longer.

    Eight have to do, and these are awaited.
    """
    computer = SlowComputer(monkeypatch, repetition(5, 2, 2e-3))
    usual, exact = computer.experiment.map, Exact(computer.experiment).ler()

    def slow(function, jobs, *limits):
        for result in usual(function, jobs, *limits):
            computer.now += delay * len(result[0])
            yield result

    monkeypatch.setattr(computer.experiment, "map", slow)
    computer.patience = 1000
    result, used = computer.seconds(splitting, seconds=20)
    assert (
        families[0] <= result.details["families"] < families[1] and result.low < exact < result.high
    )
    assert used < 22 + 11 * delay


def test_a_family_beyond_the_largest_one(monkeypatch):
    """Weights with a long upper tail: their mean is mostly too small, because the largest are
    missing, and so is their variance. With twice the largest family as the measure for what is
    missing the upper limits are right. A run without it, and with it.
    """
    rng, sigma = np.random.default_rng(1), 1.1
    log = rng.normal(-(sigma**2) / 2, sigma, (4000, 16, 1))
    right = []
    for allowed in (False, True):
        below = 0
        for x in log:
            ler, error, doubt, beyond = splitting_module._combine(x, 1000, 160_000, np.zeros(1))
            assert doubt[0] == 0 and beyond[0] == pytest.approx(
                2 * (np.exp(x).max() / np.exp(x).mean() - 1) / 16
            )
            below += (
                0.1
                > ler[0]
                * splitting_module.gamma_interval(1.0, error[0] ** 2, allowed * beyond[0], 15)[1]
            )
        right.append(1 - below / len(log))
    assert right[0] < 0.91 and right[1] > 0.955
    experiment = Experiment(repetition(3, 2, 2e-3))
    usual, combine = splitting(experiment, shots=1), splitting_module._combine
    monkeypatch.setattr(
        splitting_module,
        "_combine",
        lambda *args: (*combine(*args)[:3], np.full(len(args[3]), 5.0)),
    )
    result = splitting(experiment, shots=1)
    assert (result.ler, result.std_err) == (
        usual.ler,
        usual.std_err,
    ) and result.high > 5 * result.ler > 2 * usual.high


@pytest.mark.filterwarnings("error")
def test_splitting_says_if_its_value_means_nothing(monkeypatch):
    """One more list could add many times the value: then only the upper limit is worth something.

    It is a probability, however large the doubt is.
    """
    experiment, one_more = Experiment(repetition(5, 2, 2e-3)), splitting_module._one_more
    exact = Exact(experiment).ler()
    for much, limit in ((1e5, 1.0), (1e200, 1.0)):
        monkeypatch.setattr(splitting_module, "_one_more", lambda *args: much * one_more(*args))
        result = splitting(experiment, shots=1)
        assert result.rel_err > 1 and "only the upper limit means something" in result.warnings[0]
        assert exact < 0.1 * result.high and result.high <= limit
    monkeypatch.setattr(splitting_module, "_first_rate", lambda found, tried: (1e-299, 0.1))
    with pytest.raises(ValueError, match="too small for floating-point numbers"):
        splitting(experiment, shots=1)


@pytest.mark.filterwarnings("error")
def test_weights_whose_squares_vanish():
    """Failures of probability 1e-180: the relative variance of the weights is still a number."""
    experiment = Experiment(repetition(3, 2, 1e-90))
    try:
        result = importance(experiment, shots=20_000)
        assert result.low < Exact(experiment).ler() < result.high
    except ValueError as error:
        assert "effective failures" in str(error)


def test_other_noise_scales_need_to_be_asked_for():
    result = importance(Experiment(repetition(3, 2, 1e-2)), shots=20_000, scales=(1.0, 0.5))
    assert result.at(0.5).ler < result.ler and result.at(0.5).scale == 0.5
    with pytest.raises(ValueError, match="only at the noise scales that it was asked for"):
        result.at(0.7)


def test_noise_scales_without_a_result_are_named():
    """Only the last one was, and `at` said of the others that nobody had asked for them."""
    result = importance(Experiment(surface(5, 5, 1e-3)), shots=30_000, scales=(5.0, 1.0, 0.1, 0.01))
    lost = [
        scale
        for scale in (1.0, 0.1, 0.01)
        if any(
            f"no result at noise scale {scale:g}: only" in warning for warning in result.warnings
        )
    ]
    assert len(lost) >= 2 and {estimate.scale for estimate in result.curve} == {
        5.0,
        1.0,
        0.1,
        0.01,
    } - set(lost)
    with pytest.raises(ValueError, match="as far as they gave a result: 5"):
        result.at(0.01)
