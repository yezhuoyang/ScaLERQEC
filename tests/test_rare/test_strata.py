"""`stratified` and `ladder`: failure probabilities for given numbers of faults."""

import re
import sys
import time
from collections import Counter
from contextlib import nullcontext
from dataclasses import replace
from math import comb, factorial

import numpy as np
import pytest
import stim

from scalerqec.rare import (
    Exact,
    Experiment,
    exact,
    importance,
    ladder,
    min_weight,
    monte_carlo,
    splitting,
    stratified,
)
from scalerqec.rare.chains import Chains
from scalerqec.rare.classes import far_rarer, needed, part_of
from scalerqec.rare.estimate import Spectrum, poisson_weights
from scalerqec.rare.strata import (
    Run,
    TooLittleTime,
    enumerate_strata,
    sampled_strata,
    shrunk,
    unmeasured,
)

from .small import (
    ORDER,
    ExactlyOne,
    Hidden,
    Moody,
    Quiet,
    RandomCase,
    SevenOrMost,
    SlowComputer,
    SlowTeam,
    burst,
    coin_toss,
    crosstalk,
    exclusive,
    failing_sets,
    faulty_checks,
    repetition,
    surface,
)

ladder_module, stratified_module = (
    sys.modules["scalerqec.rare.ladder"],
    sys.modules["scalerqec.rare.stratified"],
)


def test_enumeration_is_exact():
    """Pairs of equal faults cancel, of exclusive faults only the first one counts, and all outcomes
    of coins are tried.
    """
    grouped = 0
    for seed in range(400, 520):
        case = RandomCase(seed, coins=seed >= 480)
        experiment = Experiment(case.circuit, case.decoder)
        f, failing, tried = enumerate_strata(experiment, 500)
        grouped += experiment.table.group.any()
        np.testing.assert_allclose(f, Exact(experiment).f(len(f) - 1), atol=1e-14)
        assert len(f) > 1 and tried <= 500
        if len(f) > 2 and not experiment.seeded:
            assert failing[2] == len(failing_sets(experiment, 2))
    assert grouped > 25
    six = "\n".join(f"X_ERROR(0.01) {q}\nM {q}\nOBSERVABLE_INCLUDE({q}) rec[-1]" for q in range(6))
    f = enumerate_strata(Experiment(six), 500)[0]
    assert (0 <= f).all() and (f <= 1).all() and len(f) > 3  # f(3) used to be 1.0000000000000004


@pytest.mark.parametrize("method", [stratified, ladder])
@pytest.mark.parametrize(
    "circuit, postselect",
    [
        (repetition(5, 2, 2e-2), ()),
        (exclusive(5, 2, 5e-3), ()),
        (surface(3, 2, 3e-3), (0, 1, 2, 3)),
        (coin_toss(5, 2, 1e-2), ()),
    ],
)
def test_agrees_with_the_exact_answer_at_all_noise_scales(method, circuit, postselect):
    experiment = Experiment(circuit, postselect=postselect)
    exact, z, runs = Exact(experiment), [], 6
    for seed in range(runs):
        result = method(experiment, shots=20_000, scales=(1.0, 0.1), seed=seed)
        assert not result.warnings and 10_000 < result.shots < 40_000
        for scale in (1.0, 0.1):
            here = result.at(scale)
            assert here.low < here.ler < here.high and here.rel_err < 0.1
            z.append((here.ler - exact.ler(scale)) / here.std_err)
    z = np.reshape(z, (runs, 2))
    assert (
        (np.abs(z.mean(axis=0)) < 3.5 / np.sqrt(runs)).all()
        and (np.abs(z) < 4).all()
        and (z.std(axis=0) > 0.4).all()
    )


def test_the_ladder_reaches_the_precision_that_was_asked_for(monkeypatch):
    """Nothing excludes failures of three faults here, and that is said."""
    circuit = repetition(7, 1, 2e-3)
    experiment = Experiment(circuit, Hidden(circuit))
    monkeypatch.setattr(
        sys.modules["scalerqec.rare.strata"],
        "enumerate_strata",
        lambda e, budget: (np.zeros(3), [0] * 3, 1),
    )
    for scale in (1.0, 0.3):
        result = ladder(experiment, rel_err=0.25, scales=(scale,), seed=1)
        assert (
            0.1 < result.rel_err < 0.28
            and "failures with fewer faults than those that were met (4 or more)"
            in result.warnings[0]
            and result.low < Exact(experiment).ler(scale) < result.high
        )


@pytest.mark.parametrize(
    "circuit, precision, scales",
    [
        (surface(5, 5, 1e-3), 0.05, (1.0,)),
        (surface(7, 7, 1e-3), 0.2, (1.0, 0.1)),
        (repetition(15, 1, 1e-2), 0.1, (1.0,)),
        (repetition(7, 3, 1e-2), 0.05, (1.0, 0.1)),
    ],
)
def test_a_precision_is_reached_without_waste(circuit, precision, scales):
    """The plan is made from a few small islands.

    They scatter much more than larger ones, which are used afterwards, and often none of the
    largest ones is among them. If the plan was too optimistic, there have to be more islands. And
    of the longest lists, which are simply sampled, no single one may decide.
    """
    results = [
        ladder(Experiment(circuit), rel_err=precision, scales=scales, seed=seed)
        for seed in range(1, 5)
    ]
    errors = [max(result.at(scale).rel_err for scale in scales) for result in results]
    assert (
        0.6 * precision < np.mean(errors) < 1.05 * precision
        and max(errors) < 1.15 * precision
        and not any(result.warnings for result in results)
    )


def test_the_ladder_tells_what_failures_of_fewer_faults_could_add():
    """25 bits.

    A shot fails if 13 of them are flipped, or the first seven: so do about one in 100 lists of 13
    faults, and all shorter ones. This causes nearly the whole logical error rate, 1e-21. The
    interval contains it if the lists met it, even if they lost it on their way down. That three or
    four other bits do harm as well is only a possibility: a warning tells what it would mean.
    """
    every = " ".join(map(str, range(25)))
    checks = "".join(f"DETECTOR rec[{i - 26}]\n" for i in range(25))
    experiment = Experiment(
        f"R {every} 25\nX_ERROR(1e-3) {every}\nM {every} 25\n{checks}OBSERVABLE_INCLUDE(0) rec[-1]",
        SevenOrMost(),
    )
    right, lost, truth = 0, 0, factorial(7) / 25**7
    for seed in range(12):
        result = ladder(experiment, shots=30_000, seed=seed)
        right += (
            result.low <= 1e-21 <= result.high
            and result.strata[7].low <= truth <= result.strata[7].high
        )
        lost += result.rel_err > 0.8
        (said,) = (w for w in result.warnings if "nothing excludes" in w)
        assert (
            result.high < 1e-19
            and "than those that were met (7 or more): at noise scale 1 they could add up to"
            in said
        )
        assert float(re.search(r"up to (\S+),", said)[1]) > 1e3 * result.high
    assert right >= 11 and lost > 1
    result = ladder(experiment, shots=300_000)
    assert result.low <= 1e-21 <= result.high and result.ler == pytest.approx(1e-21, rel=0.5)


@pytest.mark.parametrize(
    "known, proved, needs",
    [
        ([0.0, 0.0], False, (5, 2)),
        ([0.0, 0.0], True, (2, 2)),
        ([0.0, 0.0, 1e-3], False, (2, 2)),
        ([0.0] * 7, False, (7, 7)),
        ([], False, (0, 0)),
    ],
)
def test_how_few_faults_must_be_expected(known, proved, needs):
    """The smallest failure that was met needs five faults.

    Smaller ones must be expected if they are known to exist, by trial or by theory.
    """
    run = Run(Experiment(repetition(3, 1, 1e-2)), 0)
    run.proved = proved
    assert run.fewest(np.array(known), 5) == needs


def test_how_few_faults_are_enough():
    """Failing lists lose one fault after the other.

    Of two exclusive faults only the first one counts, so their order has to stay.
    """
    circuit = repetition(7, 1, 1e-2)
    experiment = Experiment(circuit, Hidden(circuit))
    lists = experiment.draw(np.random.default_rng(2), (500, 30))
    failing = lists[experiment.fails(lists.ravel(), np.full(500, 30))]
    assert len(failing) > 5 and shrunk(experiment.fails, failing, None) == (4, failing.size)
    # the first one is too long to be searched
    assert shrunk(experiment.fails, [np.tile(failing[0], 11), *failing], None) == (4, failing.size)
    experiment = Experiment(ORDER, Quiet())
    (harm,), (none,) = (
        np.flatnonzero(experiment.fails(np.arange(2), np.ones(2, int)) == bad)
        for bad in (True, False)
    )
    assert experiment.table.group.all() and shrunk(
        experiment.fails, [np.array([harm, none, none, none])], None
    ) == (1, 4)
    assert not experiment.fails(np.array([none, harm]), np.array([2]))[0]


def test_direct_sampling_may_meet_a_failure_of_fewer_faults(monkeypatch):
    """Then they must be expected."""
    circuit = repetition(7, 1, 1e-2)
    some = ladder_module._Sweeps(Run(Experiment(circuit, Hidden(circuit)), 0), 8, 0.3, (1.0,))
    some.run([(16, 8)])
    assert some.fewest_faults == 4
    monkeypatch.setattr(
        some.books,
        "count",
        lambda plan, deadline: (
            setattr(some.books, "done", plan) or np.where(np.arange(len(plan)) == 3, 1, 0)
        ),
    )
    some._check(np.zeros(9), np.ones(9), np.ones(9), np.zeros(2), np.inf)
    assert some.fewest_faults == 3


LONG = repetition(7, 1, 1e-2)


@pytest.mark.parametrize(
    "circuit, top, size, dense, postselect",
    [
        (exclusive(3, 2, 2e-2), 6, 2, 6, (1,)),
        (surface(3, 1, 1e-2), 6, 1, 6, (0, 1)),
        (coin_toss(3, 2, 2e-2), 5, 3, 5, (0, 5)),
        (LONG, 21, 1, 21, ()),
        (LONG, 21, 2, 21, (2,)),
        (LONG, 21, 3, 21, ()),
        (LONG, 21, 5, 21, (0, 3)),
        (LONG, 21, 70, 13, (0, 3)),
    ],
)
def test_sweeps_of_the_ladder_are_unbiased(circuit, top, size, dense, postselect):
    """E[weight] = f(n - 1) / f(n) for any number of lists, with exclusive faults, coins, equal
    faults in a list, and with long steps: from 21 events the sweep goes to 18, 16, 14, 12, and the
    lengths in between are estimated, too, above the length `dense` with fewer lists. The sweep
    follows all lists that the decoder gets wrong and tells how many of them the post-selection
    keeps.
    """
    experiment = Experiment(circuit, postselect=postselect)
    everything, islands = Exact(Experiment(circuit)).f(top), 2000 // size
    wrong, kept, found, tried, *_ = ladder_module._sweep(
        experiment, (size, 0, 0), top, everything[top], dense, islands, size
    )
    assert found == islands * size and tried == pytest.approx(found / everything[top], rel=0.1)
    for f, ratios in ((everything, wrong), (Exact(experiment).f(top), kept)):
        want = (f / everything[top]).clip(1e-300)
        ratio, error = ratios.mean(axis=0) / want, ratios.std(axis=0) / np.sqrt(islands) / want
        reached = f > 0.02 * everything[top]  # below, one lucky list in thousands decides
        assert (
            reached.sum() >= 3 and (np.abs(ratio - 1)[reached] <= 4 * error[reached] + 1e-9).all()
        )
        assert (ratios[:, f == 0] == 0).all()
    assert (
        (kept == wrong).all()
        if not postselect
        else (kept <= wrong).all() and kept.sum() < 0.9 * wrong.sum()
    )


def test_the_ladder_does_not_lose_its_way_if_shots_are_discarded():
    """Five of 18 detectors discard a shot.

    Of the failing lists that are kept, few are one fault away from another one: a ladder that
    follows only these is wrong by a factor of two in most runs, and by a factor of ten in some.
    """
    experiment = Experiment(repetition(7, 2, 3e-3), postselect=(0, 3, 5, 8, 11))
    truths = Exact(experiment)
    exact, ratios, inside, runs = [truths.ler(s) for s in (1.0, 0.1)], [], 0, 8
    for seed in range(runs):
        result = ladder(experiment, shots=100_000, scales=(1.0, 0.1), seed=seed)
        ratios.append([result.at(s).ler / truth for s, truth in zip((1.0, 0.1), exact)])
        inside += sum(
            result.at(s).low < truth < result.at(s).high for s, truth in zip((1.0, 0.1), exact)
        )
        assert result.rel_err < 0.3
    assert (
        inside >= 2 * runs - 2
        and np.abs(np.mean(ratios, axis=0) - 1).max() < 0.15
        and np.std(ratios, axis=0).max() < 0.25
    )


def test_ladder_reaches_rates_that_no_direct_sampling_can():
    experiment = Experiment(repetition(9, 1, 1e-3))
    result, exact = ladder(experiment, shots=150_000, seed=2), Exact(experiment).ler()
    assert exact < 1e-10 and result.low < exact < result.high < 2 * exact and result.rel_err < 0.15
    assert all(s.f == 0 for s in result.strata if s.n < 5)  # matching corrects four faults


@pytest.mark.parametrize("method", [stratified, ladder, min_weight, lambda e, shots: exact(e)])
def test_no_rate_is_too_small(method):
    """A majority vote over 15 bits that flip with probability 1e-9.

    Eight of them must flip: 6.4e-69.
    """
    bits, p = 15, 1e-9
    checks = "".join(f"DETECTOR rec[{i - bits}] rec[{i + 1 - bits}]\n" for i in range(bits - 1))
    every = " ".join(map(str, range(bits)))
    experiment = Experiment(
        f"R {every}\nX_ERROR({p}) {every}\nM {every}\n{checks}OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    truth = sum(comb(bits, k) * p**k * (1 - p) ** (bits - k) for k in range(8, bits + 1))
    result = method(experiment, shots=20_000)
    assert (
        result.low * (1 - 1e-7) <= truth <= result.high * (1 + 1e-7)
        and result.rel_err < 0.05
        and result.ler == pytest.approx(truth, rel=0.2)
    )


def test_strata_without_failures_raise_the_errors():
    experiment, empty, covered = Experiment(repetition(9, 1, 1e-3)), 0, 0
    for seed in range(40):
        result = stratified(experiment, shots=200, seed=seed)
        covered += result.low <= 3.4971e-11 <= result.high
        assert 3.4971e-11 - result.ler < 4 * result.std_err
        if result.ler == 0:
            empty += 1
            assert (
                result.high > 3.5e-11
                and "only the upper limit means something" in result.warnings[0]
            )
    assert empty > 1 and covered >= 37


@pytest.mark.parametrize("method", [stratified, ladder])
def test_precision(method):
    experiment = Experiment(surface(3, 2, 1e-2))
    result = method(experiment, rel_err=0.02, seed=1)
    assert (
        0.002 < result.rel_err < 0.03
        and result.shots < 150_000
        and result.low < Exact(experiment).ler() < result.high
    )


def test_allowances_of_the_ladder_are_probabilities():
    """If an insertion hardly ever keeps a failure, what one more list adds grows from length to
    length, up to 1.
    """
    n = np.arange(301)
    some = sweeps(
        np.ones((16, 301)), np.stack([np.full(301, 100.0), np.ones(301), np.full(301, 1000.0)])
    )
    f = np.where(n > 200, 0.01, 0.0)
    some.wrong = np.tile(f, (16, 1))
    some.fewest_faults, some.found = 1, 1  # single faults were met
    more, first, hidden = some._one_more(f, np.where(n > 200, 1e-8, 0.0), np.zeros(1))
    assert (
        more.max() == more[150] == first.max() == first[299] == 1
        and more[0] == first[0] == 0
        and not hidden.any()
    )


@pytest.mark.parametrize(
    "circuit", [surface(3, 3, 1e-3), surface(5, 5, 1e-3), repetition(5, 3, 1e-2)]
)
def test_the_ladder_takes_all_shots_that_it_is_given(circuit):
    """If the sweeps came out better than expected, it left up to two thirds of them."""
    few, many = (ladder(Experiment(circuit), shots=shots, seed=4) for shots in (30_000, 120_000))
    assert (
        0.95 < few.shots / 30_000 < 1.1
        and 0.95 < many.shots / 120_000 < 1.1
        and many.rel_err < 0.7 * few.rel_err
    )


def test_additional_rounds_keep_to_the_number_of_shots():
    """For a precision that needs far more shots than there may be, the run ends when these are
    used, and says what it has reached.
    """
    for circuit in (repetition(9, 3, 1e-2), surface(5, 5, 1e-3)):
        result = ladder(Experiment(circuit), shots=40_000, rel_err=0.002, seed=2)
        assert result.shots < 1.15 * 40_000 and any(
            "the relative error is" in warning and "not 0.002" in warning
            for warning in result.warnings
        )


def test_sweeps_that_found_nothing_need_at_least_as_many_again():
    run = Run(Experiment(repetition(9, 3, 1e-2)), 0)
    sweeps = ladder_module._Sweeps(run, 8, 0.02, (1.0,))
    sweeps.run([(16, 50)])
    assert 1 < sweeps.missing(0.01, np.zeros(4)) < 1e4 and sweeps.missing(1.0, np.zeros(4)) == 0
    sweeps.ratios, sweeps.wrong = 0 * sweeps.ratios, 0 * sweeps.wrong
    assert sweeps.missing(1.0, np.zeros(4)) == 1


def test_longer_lists_get_the_work_that_they_deserve():
    """If two parts have the variances a / x and b / y, sqrt(a / b) is the best ratio of x and y
    (for a given x + y).
    """
    circuit = repetition(9, 3, 4e-2)
    run = Run(Experiment(circuit), 0)
    top, easy = ladder_module._find_top(run, np.inf)
    exact = run.known(50_000)
    main = ladder_module._Sweeps(run, top, easy, (1.0,))
    main.run([(16, 200)])
    cost, _ = main.per_list(())
    ratio = main.beyond(exact, cost)
    spectrum = main.joined(exact)
    value, variance, *_ = spectrum.total(1.0)
    matter, need = main.longer(spectrum, (1.0,))
    assert matter[0, : top + 1].max() == 0 and matter[0, top + 1 :].min() > 0
    total = main.found * cost  # judged lists of the sweeps
    # the relative variance that one judged list would give
    here, there = variance / value**2 * total, need.sum() ** 2
    assert ratio == pytest.approx(np.sqrt(there / here), rel=0.05) and 0.1 < ratio < 3
    assert main.beyond(exact, cost / 4) == pytest.approx(2 * ratio)


def test_what_the_ladder_allows_for():
    """At every length the 16 islands find wrong decisions with probability 0.01, and half of the
    insertions keep them. One more island adds 0.01 / 16 at its own length and twice as much at the
    next one. Kinds of failure that no kept list has shown count like the others.
    """
    n, wrong = np.arange(11), np.full(11, 0.01)
    some = sweeps(
        np.ones((16, 11)), np.stack([np.full(11, 100.0), np.full(11, 50.0), np.full(11, 100.0)])
    )
    some.wrong = np.tile(wrong, (16, 1))
    for f in (wrong, np.where(n > 5, 0.001, 0.0)):
        more, first, hidden = some._one_more(f, np.zeros(11), np.zeros(0))
        np.testing.assert_allclose(more, 0.01 / 16 * np.where(n < 10, 2.0, 0.0), rtol=1e-12)
        # one of a billion first lists. Half of the longer lists fail that contain it
        np.testing.assert_allclose(first, 1e-9 * np.where(n < 10, 2, 1), rtol=1e-12)
        assert not hidden.any()
    # fewer than two faults never fail: then some deletions repair a failing list
    more, first, _ = some._one_more(wrong, np.zeros(11), np.array([0, 0, 0.1]))
    np.testing.assert_allclose(
        more[:10], 0.01 / 16 * 2 * (n[:10] - 1).clip(min=0) / (n[:10] + 1), rtol=1e-12
    )
    # one of the 45 pairs in ten events
    assert first[2] == pytest.approx(2e-9 / 45) and first[1] == 0
    # here one more kept list would add 0.002, more than an island
    more, *_ = some._one_more(np.full(11, 0.001), np.where(n == 7, 2e-6, 0.0), np.zeros(0))
    assert (
        more[7] == pytest.approx(0.002)
        and more[6] == pytest.approx(2 * (0.002 + 0.01 / 16))
        and more[5] == pytest.approx(2 * 0.01 / 16)
    )


def test_the_trace_of_an_island_goes_on_where_failures_need_rare_faults():
    """Of the insertions, 80 % keep a failure.

    What one more island adds grows by 1 / 0.8 at the next length, and if its kind needs rare
    faults, on and on until twice as much: then it fails alone. This is so at the lengths at which
    lists without rare faults are missing: 3 of 100 are to be expected of any lists with ten faults,
    11 with seven. Where the lists passed by, and further down than they came, it is as at the next
    longer one.
    """
    n = np.arange(11)
    some = sweeps(np.ones((16, 11)), np.zeros((9, 11)))
    some.counts[:3], some.counts[7], some.rare = np.array([100, 80, 100])[:, None], 400, 0.3
    some.wrong, usual, carried = (
        np.full((16, 11), 0.01),
        np.where(n < 10, 1.25, 0.0),
        np.where(n < 10, np.minimum(1.25 ** (10.0 - n), 2), 0.0),
    )
    chance = 0.7**n
    for without, need in (
        (400 * chance, np.zeros(11, bool)),
        (0 * chance, np.ones(11, bool)),
        (np.where(n < 5, 0.2, 0.3) * 400 * chance, n < 5),
        (np.where(n < 5, 0.3, 0.2) * 400 * chance, n >= 5),
    ):
        some.counts[6] = without
        assert some.need_rare().tolist() == need.tolist()
        np.testing.assert_allclose(
            some._one_more(np.full(11, 0.01), np.zeros(11), np.zeros(0))[0],
            0.01 / 16 * np.where(need, carried, usual),
            rtol=1e-12,
        )
    # the same if two faults must fail together: of the pairs among n + 1 faults, n - 1 of n + 1 are
    # still among n
    some.counts[6] = 0
    expected = [
        max(
            [
                0.0,
                *(
                    comb(k, 2) / comb(m, 2) * min(1.25 ** (m - k), 2)
                    for m in range(max(k + 1, 2), 11)
                ),
            ]
        )
        for k in n
    ]
    np.testing.assert_allclose(
        some._one_more(np.full(11, 0.01), np.zeros(11), np.array([0, 0, 0.1]))[0],
        0.01 / 16 * np.array(expected),
        rtol=1e-12,
    )
    # the smallest failure that was met has five faults, and one or two do no harm. One with three
    # or four is expected only where failures need rare faults
    some.wrong[:, :5] = 0
    for without, expected, possible in (
        (np.where(n < 5, 0.2, 0.3), n >= 3, n >= 5),
        (np.where(n < 5, 0.3, 0.2), n >= 5, (n >= 3) & (n < 5)),
    ):
        some.counts[6] = without * 400 * chance
        more, first, hidden = some._one_more(np.where(n < 5, 0, 0.01), np.zeros(11), np.zeros(3))
        assert (
            ((more[:10] > 0) == expected[:10]).all()
            and ((first > 0) == expected).all()
            and ((hidden > 0) == possible).all()
        )
        assert some.fewest(np.zeros(3)) == (5, 3)
    some.wrong[:] = 0.01
    some.counts[6] = np.where(n < 5, 0.2, 0.3) * 400 * chance
    some.counts[7, [0, 1, 2, 4, 7]] = 0
    # 4 is like 5, and 0, 1 and 2 are like 3
    assert some.need_rare().tolist() == [True] * 4 + [False] * 7
    some.rare = 0.0
    assert not some.need_rare().any()


def test_whether_failures_need_rare_faults():
    """They do if lists without any of them fail less than a quarter as often as others, and nobody
    can tell if there are not even ten such lists among all.
    """
    assert [needed(1000, x, 0.4) for x in (0, 99, 101, 400)] == [True, True, False, False]
    assert needed(1000, 9, 0.0099) and not needed(1000, 9, 0.0101)


def test_failures_of_fewer_faults_than_all_that_were_met_are_only_possible():
    """The lists failed with six faults and more, and up to two are known to do no harm.

    Whether three, four or five can is not known: what they could add is not in the interval. If one
    of the lists of six also fails with four of its faults, or theory says that three can fail, it
    is.
    """
    n, wrong = np.arange(11), np.where(np.arange(11) > 5, 0.01, 0.0)
    some = sweeps(
        np.ones((16, 11)), np.stack([np.full(11, 100.0), np.full(11, 50.0), np.full(11, 100.0)])
    )
    some.wrong = np.tile(wrong, (16, 1))
    for some.fewest_faults, some.books.proved, least in (
        (1 << 30, False, 6),
        (4, False, 4),
        (1 << 30, True, 3),
    ):
        more, first, hidden = some._one_more(wrong, np.zeros(11), np.zeros(3))
        for x in (more, first):
            assert ((x[:10] > 0) == (n[:10] >= least)).all()
        assert first[least] == pytest.approx(2e-9 / comb(10, least)) and hidden.any() == (least > 3)
        if least > 3:
            # none of 100 lists of five failed, and each would count twice
            assert ((hidden > 0) == (n >= 3)).all() and hidden[least - 1] >= wrong[6] / 50
            np.testing.assert_allclose(
                hidden[least:],
                [1e-9 * (2 if k < 10 else 1) * comb(k, 3) / 120 for k in range(least, 11)],
            )
    more, _, _ = some._one_more(wrong, np.zeros(11), np.zeros(3))
    assert more[5] == pytest.approx(max(wrong[6] / 50, 0.01 / 16 * 2 * 3 / 6))


def test_the_note_names_the_smallest_failure_that_was_met():
    """It has as few faults as must be expected, and this can be fewer than the shortest list with a
    measured value has.
    """
    f, expected, possible = np.zeros(11), np.zeros(11), np.zeros(11)
    f[6:], expected[4:], possible[3:] = 0.01, 1e-12, 1e-3
    (said,) = unmeasured(
        Spectrum(1.0, f, np.zeros((11, 11)), np.zeros(11), joint=expected, hidden=possible),
        (1.0, 0.5),
    )
    assert (
        "fewer faults than those that were met (4 or more): at noise scale 1 and 0.5 they could "
        "add up to 3.0e-04 and 5.3e-05, which" in said
    )
    # What is in the interval may begin earlier than with the smallest failure that was met. Then
    # the result tells how many faults that one has.
    (said,) = unmeasured(
        Spectrum(1.0, f, np.zeros((11, 11)), np.zeros(11), joint=expected, hidden=possible, met=9),
        (1.0,),
    )
    assert "those that were met (9 or more)" in said
    assert ladder(Experiment(repetition(5, 2, 1e-2)), shots=20_000).spectrum.met == 3


def test_faults_that_are_far_rarer_than_the_others():
    """They get shots of their own if there are few of them.

    Not so if every failure needs some, and not if there are many.
    """
    count = lambda circuit: far_rarer(Experiment(circuit)).sum()
    assert (
        count(faulty_checks(5, 3, 1e-4, 1e-2)) == 15
        and not count(faulty_checks(5, 3, 1e-3, 1e-2))
        and count(crosstalk(surface(5, 5, 1e-3), 7e-5)) > 100
    )
    seldom = Experiment(burst(repetition(5, 2, 1e-3), 1e-7, (0, 2, 4, 6, 8)))
    # the burst gets shots of its own
    assert not any(far_rarer(part_of(seldom, chosen)).any() for chosen in ((), (1,), (1, 1)))
    assert not count(repetition(5, 3, 1e-3)) and not count(surface(5, 5, 1e-3))


def test_the_ladder_counts_lists_without_rare_faults():
    """If data errors are 100 times rarer than wrong checks, every failure has at least three.

    Crosstalk only helps: lists without it are nearly as frequent as among all lists. But two faults
    fail only if one of them is crosstalk. They are not counted at the lengths that the sweeps pass
    over: these are like the next longer one.
    """
    for circuit in (faulty_checks(5, 3, 1e-4, 1e-2), crosstalk(surface(5, 5, 1e-3), 7e-5)):
        experiment = Experiment(circuit)
        some = ladder_module._Sweeps(Run(experiment, 1), 22, 0.02, (1.0,))
        some.run([(20, 40)] * 2)
        n = np.array([n for n, _ in ladder_module._lengths(22) if some.counts[5, n] > 300])[::-1]
        aside = np.setdiff1d(np.arange(n[0], 23), n)
        assert (
            aside.tolist() == [14, 16, 18, 20, 21]
            and some.counts[5, aside].all()
            and not some.counts[6, aside].any()
            and not some.between
        )
        share, need = some.counts[6, n] / some.counts[5, n] / (1 - some.rare) ** n, some.need_rare()
        assert (
            len(n) > 7
            and some.rare
            == pytest.approx(experiment.rates[far_rarer(experiment)].sum() / experiment.total_rate)
            and some.rare > 0.01
        )
        if circuit.num_observables == 1 and experiment.model.num_detectors < 30:
            assert need.all() and not share.any()
        else:
            assert (
                n[0] == 2
                and not need[3:].any()
                and share[0] < 0.4
                and 0.6 < share[1:].min()
                and share.max() < 1.1
            )


@pytest.mark.parametrize("method", [ladder, splitting])
def test_the_interval_knows_whether_failures_need_rare_faults(method, monkeypatch):
    """Data errors are 100 times rarer than wrong results of the checks: the lists that the ladder
    follows hardly change between kinds of failure, and long runs were 0.3 % too low with claimed
    errors of 0.1 %. So the interval allows for much more. Crosstalk is as rare, but it only helps,
    and most failures do without it. With the same caution the upper limit was 0.3 for the surface
    code with distance 17, whose LER is 6e-10.
    """
    answers, module = [], sys.modules[method.__module__]
    monkeypatch.setattr(
        module, "needed", lambda *args: answers.append(needed(*args)) or answers[-1]
    )
    experiment = Experiment(faulty_checks(3, 8, 1e-4, 1e-2))
    result = method(experiment, shots=60_000 if method is ladder else 200_000)
    assert (
        result.low < Exact(experiment).ler() < result.high < 5 * result.ler
        and answers
        and np.mean(answers) > 0.7
    )
    answers.clear()
    experiment = Experiment(crosstalk(surface(7, 3, 1e-3), 7e-5))
    result = method(experiment, shots=200_000 if method is ladder else 600_000)
    # only the shortest lists need it
    assert (
        answers and not answers[-1] and result.high < 1.8 * result.ler and 4e-6 < result.ler < 4e-5
    )


def test_splitting_asks_at_every_noise_scale_whether_failures_need_rare_faults(monkeypatch):
    """These lists failed with three faults and more.

    Whether two can do harm is not known. If failures need rare faults, the interval allows for
    that, else it is only possible.
    """
    asked, results, experiment = [], [], Experiment(crosstalk(surface(9, 3, 1e-3), 7e-5))
    for answer in (needed, lambda *args: False, lambda *args: True):
        monkeypatch.setattr(
            sys.modules["scalerqec.rare.splitting"],
            "needed",
            lambda *args: asked.append(args) or answer(*args),
        )
        results.append(splitting(experiment, shots=150_000))
    path, rate = np.array(results[0].details["path"]), experiment.rates[far_rarer(experiment)].sum()
    lists, without, chance = np.transpose(asked[: len(path)])
    np.testing.assert_allclose(chance, np.exp(-rate * path))
    assert (
        path[-1] == 1
        and np.ptp(without) > 0.1 * lists[0]
        and (without > 0.3 * lists).all()
        and (without < 0.8 * lists).all()
    )
    assert (
        results[0].details["fewest faults"] == 3
        and results[0].possible == results[1].possible > 0 == results[2].possible
    )


def sweeps(ratios, counts=None):
    """The results of sweeps that did not take place: f(n) / f(top) from every island."""
    self = object.__new__(ladder_module._Sweeps)
    self.top, self.ratios, self.wrong, self.f_top, self.found, self.rare = (
        ratios.shape[1] - 1,
        ratios,
        ratios,
        1.0,
        10**9,
        0.0,
    )
    self.counts, self.between = np.ones((3, ratios.shape[1])) if counts is None else counts, []
    self.books, self.fewest_faults = Run(Experiment(repetition(3, 1, 1e-2)), 0), 1 << 30
    return self


def test_an_island_beyond_the_largest_one_is_allowed_for():
    """Islands with a long upper tail, as in the shortest runs for large codes: 16 of them often
    miss the largest ones, and then both their mean and their scatter are too small.
    """
    rng, sigma, right = np.random.default_rng(5), np.sqrt(np.log(1 + 2.5**2)), np.zeros(2)
    for islands in np.exp(rng.normal(-(sigma**2) / 2, sigma, (2000, 16))) * 1e-9:  # E = 1e-9
        mean, variance = np.array([islands.mean()]), np.array([[islands.var(ddof=1) / 16]])
        for k, groups in enumerate((None, islands[:, None] / 16)):
            _, low, high = Spectrum(0.0, mean, variance, np.zeros(1), 14, groups).interval()
            right[k] += low < 1e-9 < high
    assert right[0] < 0.89 * 2000 and right[1] > 0.92 * 2000


@pytest.mark.parametrize(
    "circuit, parts",
    [(repetition(5, 2, 1e-2), 1), (burst(repetition(5, 2, 1e-3), 1e-6, (0, 2, 4, 6, 8)), 2)],
)
def test_the_spectrum_knows_what_every_island_adds(circuit, parts):
    """Also if rare faults get shots of their own: then the islands of all parts count, each with
    the probability of its part.
    """
    result = ladder(Experiment(circuit), shots=100_000)
    spectrum = result.spectrum
    islands = [
        part.details["islands"] for part in result.details.get("parts", {(): result}).values()
    ]
    assert len(spectrum.groups) == sum(islands) and len(islands) == parts
    for s in result.strata:
        if s.source == "enumerated":
            assert (spectrum.groups[:, s.n] == 0).all()
        elif s.n <= result.details["top"]:  # longer lists are simply sampled
            assert spectrum.groups[:, s.n].sum() == pytest.approx(s.f, rel=0.5, abs=1e-12)


def test_the_search_for_the_first_length_is_cheap(monkeypatch):
    """800 lists of every length are enough.

    A slow decoder is one that asks for small batches: then a tenth of a batch has to do, or 200.
    They come in eight portions, and if failures are clearly frequent or clearly rare, some of these
    are enough. The search can also be limited to short lists, and to fewer.
    """
    experiment = Experiment(repetition(7, 2, 1e-3))
    for batch, options, lists in (
        (16384, {}, 800),
        (4000, {}, 400),
        (128, {}, 200),
        (128, {"few": 80}, 80),
    ):
        monkeypatch.setattr(experiment.decoder, "batch", batch)
        run, plans = Run(experiment, 0), []
        count = run.count
        monkeypatch.setattr(
            run,
            "count",
            lambda plan, *args, **options: (
                plans.append((len(plan) - 1, plan.max())) or count(plan, *args, **options)
            ),
        )
        top, easy = ladder_module._find_top(run, 100.0, **options)
        tried = Counter(n for n, _ in plans)
        assert (
            {shots for _, shots in plans} == {lists // 8}
            and 4 <= top <= 6
            and 0.01 < easy < (0.4 if lists == 80 else 0.15)
        )
        # no single fault fails, and many sets of eight do
        assert 4 <= len(tried) <= 6 and max(tried.values()) <= 8 and tried[1] == 4 and tried[8] <= 3
    monkeypatch.setattr(experiment.decoder, "batch", 16384)
    monkeypatch.setattr(ladder_module, "EASY", 0.05)
    top, seldom = ladder_module._find_top(Run(experiment, 0), 100.0, most=4)
    assert top == 4 and 0.003 < seldom < 0.012  # failures are still rare there


def test_strata_that_are_known_correct_the_others():
    """Many times the results of 32 islands, whose errors grow from length to length. f(1) is known.

    Then f(2) is much better than without this knowledge, f(3) somewhat, and the errors are the
    right ones.
    """
    rng, truth, runs = np.random.default_rng(3), np.array([0.0, 1e-3, 1e-2, 0.1, 1.0]), 3000
    steps = np.exp(rng.normal(-0.02, 0.2, (runs, 32, 4)))  # E = 1
    ratios = np.zeros((runs, 32, 5))
    ratios[:, :, 4] = 1
    for n in (3, 2, 1):
        ratios[:, :, n] = truth[n] * steps[:, :, n:].prod(axis=2)
    known, z, gain = truth[:2], [], []
    for one in ratios:
        (f, cov, *_), (plain, *_) = (
            sweeps(one).spectrum(known),
            sweeps(one).spectrum(known, corrected=False),
        )
        z.append((f[2:4] - truth[2:4]) / np.sqrt(np.diag(cov)[2:4]))
        gain.append([(f[2:4] / truth[2:4] - 1) ** 2, (plain[2:4] / truth[2:4] - 1) ** 2])
        assert (
            f[1] == pytest.approx(truth[1])
            and np.linalg.eigvalsh(cov / np.outer(f + 1e-9, f + 1e-9)).min() > -1e-9
        )
    better = np.mean(gain, axis=0)
    assert better[0, 0] < 0.45 * better[1, 0] and better[0, 1] < 0.8 * better[1, 1]
    assert np.abs(np.mean(z, axis=0)).max() < 0.15 and np.std(z, axis=0) == pytest.approx(
        [1, 1], abs=0.08
    )


@pytest.mark.parametrize("spread", [1.1, 9.0])
def test_corrected_strata_stay_probabilities(spread):
    """The correction is at most as large, relatively, as the deviation at the known length, also if
    the other strata vary more. A large one also shows that the islands are not typical: the errors
    grow.
    """
    ratios = np.column_stack(
        [np.ones(20), np.linspace(1, 3, 20), np.linspace(1, spread, 20), np.ones(20)]
    ) * [0.01, 0.02, 0.05, 1.0]
    plain, errors = sweeps(ratios).spectrum(np.zeros(0))[0], []
    for known in (0.04, 0.4, 1e-4):  # the sweeps give 0.04 on average for one event
        f, cov, more, *_ = sweeps(ratios).spectrum(np.array([0.0, known]))
        change = known / plain[1] - 1
        assert (
            (f >= 0).all()
            and (np.abs(f / plain - 1) <= abs(change) + 1e-9).all()
            and f[1] == pytest.approx(known)
            and (more >= 0).all()
        )
        errors.append(np.sqrt(cov[2, 2]))
    assert errors[1] > 10 * errors[0] and errors[2] > 1.5 * errors[0]
    # f(0) = f(1) = 0: there is nothing to learn from
    np.testing.assert_array_equal(sweeps(ratios).spectrum(np.zeros(2))[0], plain)


@pytest.mark.filterwarnings("error")
def test_the_ladder_keeps_to_its_time_if_most_insertions_are_in_vain():
    """Failures need data errors, which are ten thousand times rarer than wrong results of the
    checks. A list that still fails after a deletion often needs thousands of insertions until one
    leaves it failing.
    """
    experiment = Experiment(faulty_checks(5, 3, 1e-6, 1e-2))
    start = time.process_time()
    with pytest.raises(TooLittleTime, match="the ladder needs about") as refusal:
        ladder(experiment, seconds=2)
    assert time.process_time() - start < 3.5 and refusal.value.seconds > 2
    with pytest.raises(TooLittleTime):
        ladder_module._sweep(Experiment(repetition(5, 2, 1e-2)), (0,), 8, 0.05, 8, 1, 1, limit=0.0)


@pytest.mark.parametrize(
    "circuit, workers, first",
    [(surface(5, 5, 1e-3), 1, 0.05), (surface(9, 9, 1e-3), 1, 5.0), (surface(9, 9, 1e-3), 4, 1.5)],
)
def test_the_ladder_soon_has_the_time_that_it_asks_for(circuit, workers, first, monkeypatch):
    """The refusal after the search for the longest lists has to tell what comes after it.

    It used to ask for 1.6 times what it had, whatever it needed.
    """
    computer = SlowTeam(monkeypatch, circuit, workers)
    refused, spent = computer.seconds(ladder, seconds=first)
    assert isinstance(refused, TooLittleTime) and spent < 1.1 * first + 0.1
    seconds = refused.seconds
    result, spent = computer.seconds(ladder, seconds=seconds)
    assert result.ler > 0 and 0.3 * seconds < spent < 1.1 * seconds
    for share in (0.2, 0.4, 0.7):  # not enough, or just enough: it must not take longer
        result, spent = computer.seconds(ladder, seconds=share * seconds)
        assert spent < 1.1 * share * seconds + 0.1 and (
            isinstance(result, TooLittleTime) or result.ler > 0
        )


def test_speed_is_that_of_one_process(monkeypatch):
    """Not that of all together, and the time until they are there does not count.

    With four processes, the ladder used to plan for sixteen.
    """
    plan, speeds = np.bincount([10]) * 400, []
    for workers, start in ((1, 0.0), (4, 0.0), (4, 5.0)):
        computer = SlowTeam(monkeypatch, repetition(5, 2, 1e-2), workers, start)
        run = Run(computer.experiment, 0)
        run.count(plan)
        speeds.append(run.speed)
        assert (computer.now > 5) == (start > 0)
    assert speeds == pytest.approx([1 / (2e-4 * 11)] * 3)


def test_long_times_are_not_given_in_seconds():
    for seconds, text in (
        (0.2, "1 s"),
        (292.4, "293 s"),
        (48724, "13.5 hours"),
        (3e5, "3.47 days"),
        (1e12, "3.17e+04 years"),
    ):
        assert (
            str(TooLittleTime("the ladder", seconds))
            == f"the ladder needs about {text} here: give it more time or use `ladder`"
        )


def test_how_many_shots_the_time_allows(monkeypatch):
    """Shots with three faults more than usual are tried, or with as many as we say, and every
    process does as many.
    """
    for workers in (1, 4):
        experiment = SlowTeam(monkeypatch, repetition(5, 2, 1e-2), workers).experiment
        run = Run(experiment, 0)
        assert (
            run.affordable(10.0)
            == pytest.approx(10 * workers / (2e-4 * (int(experiment.total_rate) + 4)))
            and run.shots < 1000
        )
        assert run.affordable(10.0, 30) == pytest.approx(10 * workers / (2e-4 * 31))


def test_strong_noise_takes_longer(monkeypatch):
    """At 50 times the noise a shot has 20 faults and not less than one, and the first shots are
    divided among all numbers up to 80.
    """
    computer = SlowComputer(monkeypatch, repetition(5, 2, 1e-2))
    with pytest.raises(TooLittleTime) as error:
        stratified(computer.experiment, seconds=5, scales=(1.0, 50.0))
    result, used = computer.seconds(
        stratified, seconds=1.2 * error.value.seconds, scales=(1.0, 50.0)
    )
    assert (
        10 < error.value.seconds < 40
        and used < 1.3 * error.value.seconds
        and result.at(50.0).rel_err < 0.05
    )


def test_single_shots_are_spread_over_the_jobs():
    """One shot for each of many numbers of faults: all of them used to be in the last job, which
    took gigabytes for 50,000 numbers.
    """

    class Listed(Experiment):
        def map(self, function, jobs, *limits):
            jobs = list(jobs)
            self.sizes = [int(shots.sum()) for _, shots, _ in jobs]
            return super().map(function, jobs, *limits)

    experiment, rng = Listed(repetition(5, 2, 1e-2)), np.random.default_rng(1)
    for plan in (np.ones(640, int), rng.integers(0, 3, 500), rng.integers(0, 100, 100)):
        run = Run(experiment, 0)
        run.count(plan, time.perf_counter() + 1000)
        assert (
            (run.done == plan).all()
            and len(experiment.sizes) == 16
            and max(experiment.sizes) < 1.4 * plan.sum() / 16
        )


def test_the_warning_about_kinds_that_were_not_met_tells_the_statistical_error():
    """The value may be good all the same, if theory excludes what the run cannot exclude."""
    f, joint = np.zeros(30), np.append(0, np.full(29, 0.01))
    f[2] = 1e-3
    spectrum = Spectrum(1.0, f, np.diag(1e-4 * f**2), np.zeros(30), joint=joint)
    ((said,), nothing) = (
        unmeasured(one, (0.25, 0.1)) for one in (spectrum, replace(spectrum, joint=None))
    )
    assert (
        said
        == "kinds of failure that were not met may decide at noise scale 0.25 and 0.1: only the upper limit allows for them. If there are none, the relative error is 0.01 and 0.01"
    )
    assert nothing == ()


def test_strata_without_a_shot_are_mentioned(monkeypatch):
    """If the time is over before all numbers of faults were measured, the value lacks the others,
    and only the upper limit allows for them.
    """
    experiment = Experiment(repetition(5, 2, 1e-2))
    spectrum = stratified(experiment, shots=20_000).spectrum
    # three faults can fail. The more noise, the more the others matter
    for measured, said in ((3, []), (4, ["1"]), (5, ["1"]), (6, []), (len(spectrum.f), [])):
        cut = replace(
            spectrum, f=np.where(np.arange(len(spectrum.f)) < measured, spectrum.f, np.nan)
        )
        result = Run(experiment, 0).finish(cut, [], [], (0.1, 1.0), "stratified")
        assert (
            re.findall(
                r"before all strata were measured: at noise scale (\S+) the others can add up to",
                " ".join(result.warnings),
            )
            == said
        )
    original = stratified_module.sampled_strata
    monkeypatch.setattr(
        stratified_module,
        "sampled_strata",
        lambda rate, k, m: original(rate, k, np.where(np.arange(len(m)) < 4, m, 0)),
    )
    # the parts of a sum do not speak for themselves
    result = stratified(Experiment(burst(repetition(5, 2, 1e-2), 1e-6, (0, 2, 4))), shots=20_000)
    assert len(result.details["parts"]) > 1 and [w.split(":")[0] for w in result.warnings] == [
        "the run ended before all strata were measured"
    ]


@pytest.mark.parametrize("method", [stratified, ladder, min_weight])
def test_too_many_faults_to_look_at_every_number(method):
    """The matrix of errors would need gigabytes."""
    with pytest.raises(
        ValueError, match="about 4581 faults happen in every shot, .* use `monte_carlo`"
    ):
        method(
            Experiment("REPEAT 10000 {\nX_ERROR(0.3) 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"),
            shots=3000,
        )
    experiment = Experiment(repetition(5, 2, 1e-2))
    with pytest.raises(ValueError, match="about 5000 faults happen in every shot"):
        method(experiment, shots=3000, scales=(1.0, 5000 / experiment.total_rate))


def test_trying_all_sets_ends_in_time(monkeypatch):
    """Trying all pairs of faults takes about 25 seconds here.

    Without them, f(2) has to be sampled.
    """
    circuit = surface(3, 3, 1e-3)
    computer = SlowComputer(monkeypatch, circuit, decoder=Hidden(circuit))
    for limit, top in ((0.05, 0), (3.0, 1), (60.0, 2)):
        run = Run(computer.experiment, 0)
        run.affordable(limit)
        begun = computer.now
        assert len(run.known(50_000, limit)) == top + 1 and computer.now - begun < 1.5 * limit


def test_a_stratum_in_which_every_shot_failed_is_not_certain():
    spectrum, strata = sampled_strata(5.0, np.array([0, 0, 40, 100]), np.array([0, 100, 100, 100]))
    np.testing.assert_allclose(spectrum.f, [np.nan, 0, 0.4, 1])
    # nothing is said about n = 0, and `more` allows for failures at n = 1
    np.testing.assert_allclose(np.diag(spectrum.cov), [0, 0, 0.0024, 1e-4])
    np.testing.assert_allclose(spectrum.more, [0, 0.01, 0.01, 0.01])
    assert [x.n for x in strata] == [1, 2, 3] and strata[-1].low < 0.97 and strata[-1].high == 1


def test_all_processes_share_the_pilot_run(monkeypatch):
    """With four processes, a run has four times as many lists.

    That one of them alone did the pilot run took more time than it could have, and it was in vain.
    """
    lists, run = [], ladder_module._Sweeps.run
    monkeypatch.setattr(
        ladder_module._Sweeps, "run", lambda self, *job: (run(self, *job), lists.append(self.found))
    )
    for workers in (1, 4):
        computer = SlowTeam(monkeypatch, surface(5, 5, 1e-3), workers)
        result, spent = computer.seconds(ladder, seconds=30, seed=1)
        assert result.ler > 0 and 25 < spent < 31
    assert max(computer.took) < 0.15 * spent and sum(computer.took) > 0.7 * 4 * spent
    pilot, main, larger_pilot, larger_main = lists
    assert 2 * pilot < larger_pilot < 8 * pilot and 3 * main < larger_main < 5 * main


def test_stratified_plans_for_all_processes(monkeypatch):
    """For a precision that it cannot reach, it takes all the time of all processes."""
    shots = []
    for workers in (1, 4):
        result, spent = SlowTeam(monkeypatch, surface(3, 3, 1e-2), workers).seconds(
            stratified, seconds=30, rel_err=1e-3, seed=1
        )
        assert 15 < spent < 33
        shots.append(result.shots)
    assert 3 * shots[0] < shots[1] < 5 * shots[0]


@pytest.mark.parametrize(
    "circuit, seconds",
    [
        (surface(9, 9, 1e-3), 15),
        (repetition(25, 1, 1e-2), 60),
        (faulty_checks(4, 4, 1e-5, 1e-2), 1000),
    ],
)
def test_four_processes_ask_for_a_quarter_of_the_time(circuit, seconds, monkeypatch):
    """Wherever the ladder gives up: while it looks for the longest lists, after the pilot run, or
    in it, because most insertions are in vain.
    """
    one, four = (
        SlowTeam(monkeypatch, circuit, workers)
        .seconds(ladder, seconds=seconds / workers, seed=1)[0]
        .seconds
        for workers in (1, 4)
    )
    assert one > seconds and 2 < one / four < 7  # these are rough forecasts


def test_the_forecast_of_a_sweep_that_gives_up(monkeypatch):
    """The first steps, those of the longest lists, take most of the time.

    It used to ask for 23 times as much as it needed.
    """
    computer = SlowComputer(monkeypatch, surface(9, 9, 1e-3))
    job = (computer.experiment, (0,), 40, 0.05, 40, 4, 8)
    ladder_module._sweep(*job)
    needed = computer.now
    for share in (0.2, 0.4, 0.8):
        with pytest.raises(TooLittleTime) as refusal:
            ladder_module._sweep(*job, limit=share * needed)
        assert 0.5 * needed < refusal.value.seconds < 2 * needed


def test_the_time_that_is_missing_for_enough_islands(monkeypatch):
    """The pilot run is short, and then a list turns out to take 7 seconds on its way down.

    All lists of all islands need that time.
    """
    monkeypatch.setattr(ladder_module._Sweeps, "per_list", lambda self, between: (50.0, 7.0))
    with pytest.raises(TooLittleTime) as info:
        ladder(Experiment(repetition(25, 1, 1e-2)), seconds=3.0)
    lists = info.value.seconds / 7
    assert 5 * ladder_module.ISLANDS < lists < 40 * ladder_module.ISLANDS
    assert "island" not in str(info.value)


def test_islands_are_large_enough():
    """At least 16 of them, however short the run is, and the longer the ladder, the more lists has
    each one: the lists of small islands drift apart on a long way, and nearly all of them miss what
    carries the result. A run that cannot afford that is refused, and told what it needs.
    """
    details = {}
    for name, bits, p in (("short", 3, 1e-3), ("long", 25, 1e-2)):
        experiment = Experiment(repetition(bits, 1, p))
        with pytest.raises(ValueError, match="needs about") if bits > 3 else nullcontext():
            ladder(experiment, shots=2_000)
        for run, shots in (("least", 30_000 if bits == 3 else 60_000), ("usual", 300_000)):
            result = ladder(experiment, shots=shots)
            details[name, run] = (
                result.details["islands"],
                result.details["lists"] / result.details["islands"],
            )
            assert 0.5 * shots < result.shots < 1.4 * shots
    assert (
        16 <= details["long", "least"][0] <= 24
        and details["long", "least"][1] >= 8
        and details["short", "least"][0] > 100
    )
    assert details["long", "usual"][0] > 35 and details["long", "usual"][1] > 25


def test_a_run_tells_how_many_shots_it_needs():
    experiment = Experiment(repetition(25, 1, 1e-2))
    with pytest.raises(ValueError, match="needs about") as info:
        ladder(experiment, shots=3_000)
    enough = float(re.search(r"about ([\d.e+]+) shots", str(info.value)).group(1))
    assert 6_000 < enough < 100_000 and ladder(experiment, shots=int(enough)).shots < 1.3 * enough


@pytest.mark.parametrize("scales", [(1.0,), (0.1, 1.0)])
def test_lengths_that_do_not_matter_take_few_lists(scales, monkeypatch):
    """With many faults the ladder goes down in long steps, and it looks closely at the lengths in
    between only if they contribute.
    """
    experiment = Experiment(repetition(7, 1, 1e-2))
    # to begin with long lists, although the code is small
    monkeypatch.setattr(ladder_module, "_find_top", lambda *_, **__: (25, 0.48))
    result, exact = ladder(experiment, shots=300_000, scales=scales), Exact(experiment)
    top, f = result.details["top"], exact.f(result.details["top"])
    # the spectrum contains them, but a comparison with other methods would say little
    rough = sorted(set(range(top)) - {s.n for s in result.strata})
    assert top == 25 and len(rough) > 5 and min(rough) > 5
    error = np.sqrt(np.diag(result.spectrum.cov))[rough]
    assert (np.abs(result.spectrum.f[rough] - f[rough]) < 4.5 * error).all() and (
        error < 0.3 * f[rough]
    ).all()
    assert poisson_weights(experiment.total_rate, top)[rough] @ f[rough] < 1e-3 * exact.ler()
    assert all(s.f == pytest.approx(f[s.n], rel=0.3) for s in result.strata)
    for scale in scales:
        assert (
            result.at(scale).low < exact.ler(scale) < result.at(scale).high
            and result.at(scale).rel_err < 0.03
        )


@pytest.mark.parametrize(
    "circuit, postselect, most",
    [
        (repetition(9, 1, 1e-2), (), 1.7),
        (burst(repetition(9, 1, 1e-2), 1e-5, (0, 2, 4)), (), 2.0),
        (repetition(7, 1, 1e-2), (0, 1), 2.0),
        (burst(repetition(7, 1, 1e-2), 1e-5, (0, 2, 4)), (0, 1), 2.5),
    ],
)
def test_a_rough_value_for_louder_noise_costs_nothing(circuit, postselect, most, monkeypatch):
    """It is for a comparison with direct sampling.

    What was asked for stays the same: the values, the lengths that are measured, and the time.
    """
    monkeypatch.setattr(ladder_module, "EASY", 0.45)
    experiment, loud = Experiment(circuit, postselect=postselect), 8.0
    truth, wrong = Exact(experiment).ler(loud), 0
    for seed in range(1, 4):
        plain, both = (
            ladder(experiment, shots=60_000, seed=seed, rough=rough) for rough in ((), (loud,))
        )
        # see the next test
        assert (
            both.ler == pytest.approx(plain.ler, rel=0.02)
            and both.decodes < 1.02 * plain.decodes + 1 / truth / 0.07**2
        )
        missing, there = (
            {*range(plain.details["top"])} - {s.n for s in result.strata}
            for result in (plain, both)
        )
        assert missing == there and missing
        assert both.at(loud).high < 1.4 * most * truth
        wrong += not both.at(loud).low < truth < both.at(loud).high
        with pytest.raises(ValueError, match="noise scales up to 1"):
            plain.at(loud)
    assert wrong <= 1


@pytest.mark.parametrize(
    "circuit, postselect",
    [
        (repetition(9, 1, 1e-2), ()),
        (burst(repetition(9, 1, 1e-2), 1e-5, (0, 2, 4)), ()),
        (burst(repetition(7, 1, 1e-2), 1e-5, (0, 2, 4)), (0, 1)),
    ],
)
def test_a_rough_value_takes_no_more_shots_than_monte_carlo(circuit, postselect):
    """The longest lists are simply sampled, and at loud noise nothing else matters.

    They once took a third of all shots.
    """
    experiment, loud = Experiment(circuit, postselect=postselect), 8.0
    truth = Exact(experiment).ler(loud)
    for seed in range(4):
        plain, both = (
            ladder(experiment, shots=60_000, seed=seed, rough=rough) for rough in ((), (loud,))
        )
        assert (
            both.shots - plain.shots < 1.1 / truth / 0.07**2 and 0.02 < both.at(loud).rel_err < 0.08
        )


@pytest.mark.parametrize("rare", ["", "E(4e-8) X0 X2 X4"])
def test_odd_numbers_of_faults_can_do_more_harm_than_even_ones(rare):
    """A majority vote over 25 bits: 14 flips do less harm than 13.

    A ladder that guesses the f(n) that it jumps over finds 1.3 times the logical error rate at loud
    noise, and is taken for wrong when it is compared with Monte Carlo there.
    """
    every, checks = (
        " ".join(map(str, range(25))),
        "".join(f"DETECTOR rec[{i - 25}] rec[{i - 24}]\n" for i in range(24)),
    )
    experiment, loud = (
        Experiment(
            f"R {every}\nX_ERROR(0.01) {every}\n{rare}\nM {every}\n{checks}OBSERVABLE_INCLUDE(0) "
            "rec[-1]"
        ),
        35.0,
    )
    ratios = []
    for seed in range(8):
        result = ladder(experiment, shots=60_000 if rare else 30_000, rough=(loud,), seed=seed)
        for scale in (1.0, loud):
            here, p = result.at(scale), (1 - 0.98**scale) / 2
            # the burst adds 0.6 % to it, and much to the upper limit
            truth = sum(comb(25, k) * p**k * (1 - p) ** (25 - k) for k in range(13, 26))
            assert here.low / 1.1 < truth < 1.1 * here.high
            ratios.append(here.ler / truth)
    assert (
        np.abs(np.mean(np.reshape(ratios, (8, 2)), axis=0) - 1).max() < 0.1
        and np.std(ratios[1::2]) < 0.1
    )


def test_which_lengths_matter():
    """Up to the largest n for which n and all longer lists still contribute a ten-thousandth of the
    logical error rate, at any of the noise scales.
    """
    # f(n), also if no island came below 3
    measured, dead = (
        np.array([0.0, 1e-6, 1e-4, 1e-2, 0.1, 1.0]),
        np.array([0.0, 0.0, 0.0, 1e-2, 0.1, 1.0]),
    )
    # contributions 3e-7, 2e-5, 1e-6, 1e-9, 1e-12 and 1e-7, 1e-7, 1e-12, 0, 0
    high, low = [0.4, 0.3, 0.2, 1e-4, 1e-8, 1e-12], [0.9, 0.1, 1e-3, 1e-10, 0.0, 0.0]
    for f, weights, known, longest in (
        (measured, [high], [0.0], 3),
        (measured, [low], [0.0], 2),
        (measured, [low, high], [0.0], 3),
        (dead, [high], [0.0, 1e-6, 0.1], 2),
    ):
        some = sweeps(np.tile(f, (16, 1)))
        some.weights = np.array(weights)
        assert some.matter(np.array(known)) == longest


def test_how_many_lists_tell_about_a_length():
    """The sweeps stop at 50, 43, 37, 32, ...

    A quarter of the lists is asked about the lengths in between, but one of 32 above the last stop
    that is not below `dense`: a rough value is enough there.
    """
    stops = [50, *(n - k for n, k in ladder_module._lengths(50))]
    for dense in (50, 37, 34, 20):
        some = ladder_module._Sweeps(
            Run(Experiment(repetition(9, 1, 1e-2)), 1), 50, 0.4, (1.0,), dense=dense
        )
        some.run([(8, 64)])
        for n in set(range(20, 50)) - set(stops):
            few = max(stop for stop in stops if stop < n) >= dense
            assert (
                some.counts[0, n] == 8 * 64 / (32 if few else 4)
                and (n in some.between) == few
                and (some.ratios[:, n] > 0).any()
            )


@pytest.mark.parametrize(
    "bits, p, rare, shots", [(9, 1e-4, 1.5e-6, 200_000), (15, 1e-3, 1.5e-5, 60_000)]
)
def test_groups_of_all_parts(bits, p, rare, shots):
    """What the islands of a part add to f(n) is what they say about n less the chosen faults, times
    the factor of the part; and nothing where f(n) is known.
    """
    # two bursts are a failure, or one with other faults
    circuit = burst(burst(repetition(bits, 1, p), rare, range(0, 8, 2)), rare, range(8, 16, 2))
    experiment = Experiment(circuit)
    result, first = ladder(experiment, shots=shots), 0
    known = sum(s.source == "enumerated" for s in result.strata)
    assert len(result.details["parts"]) == 3 and known > 3
    for chosen, part in result.details["parts"].items():
        groups, size = part.spectrum.groups, len(result.spectrum.f)
        expected = np.zeros((len(groups), size))
        expected[:, len(chosen) : len(chosen) + groups.shape[1]] = groups
        expected *= part_of(experiment, chosen).factors(np.arange(size))
        expected[:, :known] = 0
        np.testing.assert_allclose(
            result.spectrum.groups[first : first + len(groups)], expected, rtol=1e-12
        )
        first += len(groups)
    assert first == len(result.spectrum.groups)


def test_a_pilot_run_tells_what_longer_runs_cost():
    """Of its islands with one or two lists, many die out on their way.

    Larger ones hardly do, so a list costs more there.
    """
    experiment, results = Experiment(repetition(9, 3, 3e-3)), []
    for size in (1, 16):
        some = ladder_module._Sweeps(Run(experiment, 1), 16, 0.25, (1.0,))
        some.run([(40, size)] * 2)
        results.append(some)
        judged, seconds, _ = some.counts[3:6].sum(axis=1)
        # the rest belongs to the search for the first lists
        assert some.tried <= some.judged - judged and seconds < some.seconds
        # per list and length
        steps = np.array(
            [some.counts[3 + i, 1:] / np.maximum(some.counts[5, 1:], 1) for i in range(2)]
        )
        start = np.array(some.per_list([])) - steps.sum(axis=1)
        np.testing.assert_allclose(
            start,
            ((some.judged - judged) / some.found, (some.seconds - seconds) / some.found),
            rtol=1e-9,
        )
        assert 3 < start[0] < 8 and start[1] > 0
        # one of 32 lists, not a quarter
        np.testing.assert_allclose(
            some.per_list([7, 10]), start + steps.sum(axis=1) - 7 / 8 * steps[:, [6, 9]].sum(axis=1)
        )
    small, large = results
    assert (
        small.per_list([])[0] == pytest.approx(large.judged / large.found, rel=0.2)
        and small.judged / small.found < 0.8 * large.judged / large.found
    )


@pytest.mark.filterwarnings("error")
def test_a_plan_for_a_precision_if_no_list_got_far():
    """All islands may have died before they reached the lengths that matter, and f may be too small
    for its square.
    """
    for f in (0.0, 1e-200):
        some = sweeps(
            np.column_stack([np.zeros(16), np.full(16, f) * np.linspace(1, 2, 16), np.ones(16)])
        )
        some.weights = np.array([[1.0, 1e-3, 1e-280]])
        assert 0 < some.lists_for(0.1, np.zeros(1), 10.0, 30.0) <= 10 * ladder_module.USUAL


@pytest.mark.parametrize("method", [stratified, ladder, importance, splitting])
def test_nothing_is_said_if_no_shot_survives(method):
    """The first detector always fires, and shots in which it does are discarded."""
    circuit = f"R 9\nX_ERROR(1) 9\nM 9\nDETECTOR rec[-1]\n{repetition(3, 2, 1e-2)}"
    with pytest.raises(
        ValueError,
        match="post-selection discards|failures stay rare|no place to start|too few|did not find failing shots that the post-selection keeps",
    ):
        method(Experiment(circuit, postselect=(0,)), shots=20_000)
    result = monte_carlo(Experiment(circuit, postselect=(0,)), shots=100)
    assert (
        np.isnan(result.ler)
        and (result.low, result.high) == (0, 1)
        and "kept no shot" in result.warnings[0]
    )


def test_circuits_that_cannot_fail():
    noise = stim.Circuit(
        "R 0 1\nX_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    for circuit, methods in ((noise, [stratified]), (noise.without_noise(), [stratified, ladder])):
        for method in methods:
            result = method(Experiment(circuit, Quiet()))
            assert result.ler == result.low == 0 and result.method == method.__name__
            assert (
                "no failure was seen" in result.warnings[0]
                if circuit is noise
                else result.high == 0 and not result.warnings
            )
            assert result.high < 2e-5
    assert ladder(Experiment(noise.without_noise(), Quiet()), rough=(5.0,)).at(5.0).high == 0
    with pytest.raises(ValueError, match="no place to start"):
        ladder(Experiment(noise, Quiet()))


def test_ladder_refuses_when_every_further_fault_repairs_a_failure():
    """The decoder is wrong if a single one of 40 detectors fires.

    One more fault mends that, unless it is the same one.
    """
    every = " ".join(map(str, range(40)))
    checks = "".join(f"DETECTOR rec[{i - 41}]\n" for i in range(40))
    experiment = Experiment(
        f"R {every} 40\nX_ERROR(1e-3) {every}\nM {every} 40\n{checks}OBSERVABLE_INCLUDE(0) rec[-1]",
        ExactlyOne(),
    )
    with pytest.raises(
        ValueError, match="stop failing with nearly any additional fault.*`stratified`"
    ):
        ladder(experiment, shots=100_000)


@pytest.mark.parametrize("circuit", [repetition(5, 2, 1e-2), repetition(3, 2, 1e-3)])
def test_the_ladder_if_every_detector_discards(circuit):
    """Then only undetected failures count.

    Hardly any list with many faults is one of them, but the sweep passes through others.
    """
    experiment = Experiment(circuit, postselect=range(circuit.num_detectors))
    exact, wrong = Exact(experiment).ler(), 0
    for seed in range(4):
        result = ladder(experiment, shots=100_000, seed=seed)
        wrong += not result.low <= exact <= result.high
    assert wrong <= 1 and (result.rel_err < 0.13 or circuit.num_qubits > 5)


@pytest.mark.parametrize("wrong", ["enumeration", "proof"])
def test_ladder_refuses_when_its_strata_contradict_what_is_known(wrong, monkeypatch):
    circuit = repetition(5, 2, 2e-2)
    if wrong == "enumeration":
        monkeypatch.setattr(
            sys.modules["scalerqec.rare.strata"],
            "enumerate_strata",
            lambda e, budget: (Exact(e).f(3) * 1.5, [0] * 4, 0),
        )
    else:
        circuit = repetition(7, 2, 2e-2)
        monkeypatch.setattr(Chains, "bound", lambda self, limit: 5)  # it is 4
    with pytest.raises(ValueError, match="the ladder misses failures or finds impossible ones"):
        ladder(Experiment(circuit), shots=100_000)


@pytest.mark.parametrize("coin", ["", "E(0.5) X0"])
def test_ladder_notices_failures_that_it_cannot_reach(coin, monkeypatch):
    """The first fault fails if it is alone, and any other one repairs that.

    With many coins no stratum is enumerated, so direct sampling must find out.
    """
    monkeypatch.setattr(ladder_module, "EASY", 0.1)  # the ladder must not begin with single faults
    if coin:
        monkeypatch.setattr(Experiment, "worlds", lambda self, limit: None)
    text = (
        f"R 0 1 2 3 4 5 6 7\n{coin}\nX_ERROR(0.004) 1\nX_ERROR(0.02) 2 3 4 5 6 7\nM 0 1 2 3 4 5 6 "
        "7\n" + "".join(f"DETECTOR rec[{i}]\n" for i in range(-8, 0))
    )
    experiment = Experiment(text + "OBSERVABLE_INCLUDE(0) rec[-8]", Moody())
    f = Exact(experiment).f(4)
    assert f[1] > 0.03 and f[4] > 0.05 > f[3]
    with pytest.raises(
        ValueError, match="the ladder misses failures or finds impossible ones: for 1 fault"
    ):
        ladder(experiment, shots=100_000)
    assert stratified(experiment, shots=100_000).low < Exact(experiment).ler()


def test_what_is_known_without_sampling():
    """Matching corrects any two faults of a code of distance 5.

    For another decoder nothing is proven.
    """
    circuit = surface(5, 5, 1e-3)
    assert Run(Experiment(circuit), 0).known(1).tolist() == [0, 0, 0]
    assert Run(Experiment(circuit, Hidden(circuit)), 0).known(1).tolist() == [0]


def test_all_single_faults_are_tried_if_there_is_time(monkeypatch):
    """They are judged much faster than typical shots, but at d = 17 a run of a minute left them
    out, because it reckoned with the speed of long lists.
    """
    circuit = surface(5, 5, 1e-3)
    run = Run(Experiment(circuit, Hidden(circuit)), 0)
    run.speed, faults = 100.0, np.count_nonzero(run.experiment.rates)
    assert (
        run.known(faults / 5, 30.0).tolist() == [0, 0]
        and run.failing_sets == [0, 0]
        and run.shots == faults + 1
    )
    # here the number of shots is what counts
    assert run.known(faults / 5).tolist() == run.known(faults / 11, 30.0).tolist() == [0]
    monkeypatch.setattr(time, "perf_counter", iter(np.arange(0, 1e6, 100.0).tolist()).__next__)
    assert run.known(faults / 5, 30.0).tolist() == [0]  # the first few already took 100 seconds
