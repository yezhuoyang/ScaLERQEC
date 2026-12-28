"""Faults that are much rarer than the others: no method may overlook them."""

import re
import sys
from dataclasses import replace
from itertools import combinations_with_replacement

import numpy as np
import pytest

from scalerqec.rare import Exact, Experiment, importance, ladder, min_weight, splitting, stratified
from scalerqec.rare.classes import (
    Part,
    _find_classes,
    _join,
    _join_spectra,
    _warn,
    by_classes,
    part_of,
)
from scalerqec.rare.estimate import Estimate, Spectrum
from scalerqec.rare.strata import TooFewShots, acceptance, enumerate_strata
from tests.fair import covers

from .small import Quiet, RandomCase, SevenOrMost, burst, coin_toss, repetition, surface

ROW = (0, 2, 4, 6, 8)  # the data qubits of a repetition code of distance 5
FATAL = burst(repetition(5, 2, 1e-3), 1e-7, ROW)
WEAK = burst(repetition(7, 1, 2e-3), 3e-6, (4, 6, 8))  # needs one more fault
# the two together are fatal
PAIR = burst(burst(repetition(9, 1, 1e-3), 1e-5, (0, 2, 4)), 1e-5, (6, 8, 10))
# `scalerqec.rare.splitting` is the function
splitting_module = sys.modules["scalerqec.rare.splitting"]


# `importance` learned rates of 0 for FATAL, and divided by them
@pytest.mark.filterwarnings("error::RuntimeWarning")
@pytest.mark.parametrize(
    "circuit, method, shots",
    [
        *(
            (circuit, *method)
            for circuit in (FATAL, WEAK, PAIR)
            for method in ((ladder, 30_000), (stratified, 30_000), (min_weight, 5000))
        ),
        (FATAL, importance, 30_000),
        (WEAK, importance, 30_000),
        (FATAL, splitting, 100_000),
        (WEAK, splitting, 100_000),
        (PAIR, splitting, 100_000),
    ],
)
def test_results_agree_with_the_exact_answer(circuit, method, shots):
    """At a tenth of the noise, more than 90 % of the failures need faults that one shot in a
    million contains.
    """
    experiment, runs, missed, mean = Experiment(circuit), 3, 0, 0.0
    exact, without = Exact(experiment), Exact(part_of(experiment))
    assert without.ler(0.1) < 0.1 * exact.ler(0.1)
    for seed in range(runs):
        result = method(experiment, shots=shots, scales=(1.0, 0.1), seed=seed)
        missed += any(not result.at(s).low < exact.ler(s) < result.at(s).high for s in (1.0, 0.1))
        assert result.at(0.1).high < 5 * exact.ler(0.1)
        mean += result.at(0.1).ler / runs
    assert missed <= 1 and 0.55 * exact.ler(0.1) < mean < 1.2 * exact.ler(0.1)


@pytest.mark.parametrize("method", [ladder, importance, splitting])
def test_coins_and_post_selection(method):
    column = (1, 8, 15)  # a logical operator of the surface code
    for circuit, postselect in (
        (burst(coin_toss(5, 2, 2e-3), 1e-7, ROW), ()),
        (burst(surface(3, 2, 1e-3), 1e-6, column), (0, 1, 2, 3)),
    ):
        experiment = Experiment(circuit, postselect=postselect)
        assert part_of(experiment) is not experiment
        result, exact = (
            method(
                experiment,
                shots=100_000 if method is splitting else 40_000,
                scales=(0.1, 0.01),
                seed=1,
            ),
            Exact(experiment),
        )
        for scale in (0.1, 0.01):
            here = result.at(scale)
            assert covers(here, exact.ler(scale)) and here.ler == pytest.approx(
                exact.ler(scale), rel=0.4
            )


def test_parts_add_up_to_the_whole():
    """f(n) is the sum of all parts, for exclusive faults, coins and any decoder, also with many
    rare faults in one shot.
    """
    rng, n, shots, z, tested = np.random.default_rng(5), 4, 30_000, [], 0
    for seed in range(700, 740):
        case = RandomCase(
            seed, coins=seed % 3 == 0, postselect=seed % 2 == 0, conditions=seed % 5 < 2
        )
        whole = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        classes = rng.integers(0, 3, len(whole.rates))
        if len(set(classes.tolist())) < 3:
            continue
        tested += 1
        value = variance = 0.0
        for chosen in ((), *((1,), (2,)), *combinations_with_replacement((1, 2), 2)):
            part, m = Part(whole, classes, chosen), n - len(chosen)
            shot = (
                part.draw(rng, m * shots),
                np.full(shots, m),
                rng.integers(0, 2**64, shots, np.uint64),
            )
            failed, (wrong, alarms) = part.fails(*shot), part.judge(*shot)
            assert (failed == (wrong & (alarms == 0))).all()
            f = failed.mean()
            factor = part.factors(np.array([n]))[0]
            value, variance = value + factor * f, variance + factor**2 * f * (1 - f) / shots
        z.append((value - Exact(whole).f(n)[n]) / np.sqrt(variance + 1e-12))
    assert tested >= 12 and np.abs(z).max() < 5 and np.std(z) < 1.6


def test_some_choices_are_too_many_to_try():
    """All outcomes are looked for in random numbers.

    So there must not be more of them than `limit`, and none of them may be too rare.
    """
    whole = Experiment(repetition(5, 2, 1e-3))
    classes = np.arange(len(whole.rates)) % 2
    number = np.count_nonzero(classes)
    seeds, chances = Part(whole, classes, (1,)).worlds(number)
    assert (
        len(seeds) == len(chances) == number
        and chances.sum() == pytest.approx(1)
        and Part(whole, classes, (1,)).worlds(number - 1) is None
    )
    whole.rates = np.where(np.arange(len(classes)) == 1, 1e-6 * whole.rates, whole.rates)
    assert Part(whole, classes, (1,)).worlds(number) is None


def test_exact_strata_of_the_parts():
    """f(0), f(1), ... of shots with one chosen rare fault by trying all of them, and f(0) with two.

    Coins, faults of different rates, any decoder. If a chosen fault excludes others, the order
    matters, and nothing is known.
    """
    rng, shots, z, unknown = np.random.default_rng(6), 20_000, [], 0
    for seed in range(800, 980):
        case = RandomCase(
            seed, coins=seed % 3 == 0, postselect=seed % 2 == 0, conditions=seed % 5 > 2
        )
        whole = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        classes = rng.integers(0, 3, len(whole.rates))
        if len(set(classes.tolist())) < 3:
            continue
        for chosen in ((1,), (2,), (1, 1), (1, 2)):
            part = Part(whole, classes, chosen)
            f, _, tried = enumerate_strata(part, 1500)
            exclusive = any(whole.table.group[classes == k].any() for k in chosen)
            unknown += exclusive
            assert tried <= 1500 and (
                len(f) == 0 if exclusive else len(f) == 1 if len(chosen) == 2 else len(f) >= 1
            )
            for n in range(min(len(f), 4)):
                found = part.fails(
                    part.draw(rng, n * shots),
                    np.full(shots, n),
                    rng.integers(0, 2**64, shots, np.uint64),
                ).mean()
                if 1e-9 < f[n] < 1 - 1e-9:
                    z.append((found - f[n]) / np.sqrt(f[n] * (1 - f[n]) / shots))
                else:
                    assert found == round(f[n])
    assert len(z) > 60 and unknown > 5 and np.abs(z).max() < 4.2 and 0.8 < np.std(z) < 1.2


@pytest.mark.parametrize("method", [ladder, stratified])
def test_a_harmless_burst_does_not_spoil_the_upper_limit(method):
    """With five flips, the burst needs six more faults.

    All shots with it that have fewer are tried, and none of them fails.
    """
    experiment = Experiment(burst(repetition(21, 1, 1e-3), 1e-7, range(0, 10, 2)))
    assert len(enumerate_strata(part_of(experiment, (1,)), 50_000)[0]) >= 2
    with_burst, without = (
        method(experiment, shots=100_000),
        method(Experiment(repetition(21, 1, 1e-3)), shots=100_000),
    )
    assert with_burst.high < 1e4 * without.high and with_burst.high < 1e-17


@pytest.mark.parametrize("method", [stratified, splitting])
def test_classes_without_a_shot_are_in_the_upper_limit(method):
    """What is too rare to matter much gets no shots. But then nobody knows that it is harmless."""
    experiment = Experiment(burst(repetition(5, 2, 1e-2), 1e-4, (0, 2)))
    ordinary, rare = part_of(experiment), part_of(experiment, (1,))
    found = method.__wrapped__(ordinary, shots=30_000)
    result = _join(experiment, {ordinary: found}, [rare], (1.0,), (), 0)
    if found.spectrum is None:
        alone = _join(experiment, {ordinary: found}, [], (1.0,), (), 0)
        assert result.ler == alone.ler and result.high - alone.high == pytest.approx(
            rare.factor(1.0), rel=1e-3
        )
    else:
        n = np.array([s.n for s in result.strata if s.source != "enumerated"])
        assert len(n) > 3 and (rare.factors(n) > found.spectrum.more[n]).any()
        np.testing.assert_allclose(
            result.spectrum.more[n],
            np.maximum(ordinary.factors(n) * found.spectrum.more[n], rare.factors(n)),
        )


def test_the_sum_allows_for_failures_that_no_part_has_met():
    """Of what must be expected (`joint`) and of what is only possible (`hidden`), the sum keeps the
    largest that any part could add.
    """
    experiment = Experiment(FATAL)
    ordinary, rare = part_of(experiment), part_of(experiment, (1,))

    def found(joint, hidden):
        joint, hidden = (None if x is None else np.full(6, x) for x in (joint, hidden))
        return Estimate(
            0.1,
            0.1,
            0.1,
            "test",
            spectrum=Spectrum(
                1.0, np.full(6, 0.1), np.zeros((6, 6)), np.zeros(6), joint=joint, hidden=hidden
            ),
        )

    n = np.arange(7)
    # a part with one rare fault begins at one fault
    usual, one = np.where(n < 6, ordinary.factors(n), 0), np.where(n > 0, rare.factors(n), 0)
    spectrum = _join_spectra(experiment, {ordinary: found(3e-6, 1e-6), rare: found(0.5, 0.25)}, [])
    np.testing.assert_allclose(spectrum.joint, np.maximum(3e-6 * usual, 0.5 * one), rtol=1e-12)
    np.testing.assert_allclose(spectrum.hidden, np.maximum(1e-6 * usual, 0.25 * one), rtol=1e-12)
    assert 3e-6 * usual[1] > 0.5 * one[1] and 3e-6 * usual[5] < 0.5 * one[5]  # both matter
    spectrum = _join_spectra(experiment, {ordinary: found(None, 1e-6), rare: found(0.5, None)}, [])
    np.testing.assert_allclose(
        [spectrum.joint, spectrum.hidden], [0.5 * one, 1e-6 * usual], rtol=1e-12
    )


@pytest.mark.parametrize("postselect", [(), (0, 1)])
def test_warnings_are_about_the_sum(postselect):
    """A part of the shots may tell little about itself, because it hardly matters.

    What counts is what the sum does not know, and its numbers are for the shots that are kept.
    """
    experiment = Experiment(FATAL, postselect=postselect)
    ordinary, rare = part_of(experiment), part_of(experiment, (1,))
    kept = acceptance(experiment, (1.0,), 0).total(1.0)[0] if postselect else 1.0

    def add(value, *others):
        """The sum of 1e-3 +- 1e-5 for the ordinary faults and `value` for shots with the rare one,
        whose factor is 1e-7.
        """
        one = Estimate(1e-3, 0.98e-3, 1.02e-3, "test", 1e-5, warnings=("careful",))
        return _join(
            experiment,
            {
                ordinary: replace(one, possible=others[0]),
                rare: Estimate(value, 0.0, 1.0, "test", others[1], possible=others[2]),
            },
            [],
            (1.0,),
            (),
            0,
        )

    little, much = add(0.5, 1e-5, 2.0, 0.0), add(0.5, 2e-4, 2.0, 0.0)
    # the large error of the rare part does not matter
    assert little.warnings == ("careful",) and little.possible == pytest.approx(
        1e-5 / kept, rel=1e-5
    )
    assert (
        much.warnings[0] == "careful"
        and f"those that were met: at noise scale 1 they could add up to {2e-4 / kept:.1e}, which is not in"
        in much.warnings[1]
    )
    assert (
        little.ler == much.ler
        and little.high - much.high == pytest.approx(1e-5 / kept, rel=1e-3)
        and len(much.warnings) == 2
    )
    assert add(0.5, 0.0, 2.0, 1.0).possible == pytest.approx(rare.factor(1.0) / kept, rel=1e-9)
    (_, said) = add(0.5, 0.0, 2e5, 0.0).warnings
    assert (
        said
        == "the failures that matter at noise scale 1 were hardly met: the rate is probably below `high`, and more is not known"
    )


@pytest.mark.parametrize("method", [ladder, stratified])
def test_no_part_complains_that_it_saw_no_failure(method):
    """Without the burst, no failure is found in so few shots of this long code.

    With it, there are many.
    """
    experiment = Experiment(burst(repetition(15, 1, 1e-4), 1e-9, range(0, 29, 2)))
    result = method(experiment, shots=20_000)
    assert (
        result.details["parts"][(1,)].ler > 0.9
        and result.ler == pytest.approx(1e-9, rel=0.1)
        and not any("no failure was seen" in w for w in result.warnings)
    )


def test_no_part_complains_about_what_does_not_matter_for_the_sum(monkeypatch):
    """What `splitting` and `importance` did not see among the ordinary faults can be much more than
    what these add, and nothing next to the rare fault.
    """
    every = " ".join(map(str, range(25)))
    text = (
        f"R {every} 25\nX_ERROR(1e-3) {every}\nE(1e-9) {' '.join(f'X{q}' for q in range(25))}\nM "
        f"{every} 25\n"
    )
    experiment = Experiment(
        text
        + "".join(f"DETECTOR rec[{i - 26}]\n" for i in range(25))
        + "OBSERVABLE_INCLUDE(0) rec[-1]",
        SevenOrMost(),
    )
    monkeypatch.setattr(splitting_module, "_fewest", lambda steps: 2)
    monkeypatch.setattr(splitting_module, "LISTS", (2, 2))
    result = splitting(experiment, shots=1)
    ordinary = result.details["parts"][()]
    assert (
        result.ler == pytest.approx(1e-9, rel=1e-3)
        and ordinary.possible > ordinary.ler
        and not any("nothing excludes" in w for w in (*result.warnings, *ordinary.warnings))
    )

    result = importance(Experiment(WEAK), shots=20_000, scales=(0.1, 1.0), seed=1)
    for e in result.details["parts"][()].curve:
        assert not any("not met" in w for w in e.warnings)
        (few,) = (w for w in e.warnings if "effective failures" in w)
        # the sum repeats what is said about its parts at the same noise scale
        assert few in result.at(e.scale).warnings
    # nearly all of it is what was not met
    assert result.details["parts"][()].std_err > 0.9 * result.details["parts"][()].ler


def test_errors_of_the_parts_add_up_in_squares():
    """The parts have different random numbers."""
    factors = {}

    @by_classes
    def known(part, **options):
        factors[part.chosen] = part.factor(1.0)
        if part.chosen:
            return Estimate(0.4, 0.2, 0.7, "test", 0.12)
        return Estimate(2e-6, 1e-6, 4e-6, "test", 7e-7)

    result, rare = known(Experiment(WEAK)), factors[(1,)]
    assert factors == pytest.approx({(): 1 - rare, (1,): 3e-6}, rel=0.01)
    value = 2e-6 * (1 - rare) + 0.4 * rare
    assert result.ler == pytest.approx(value)
    assert result.low == pytest.approx(value - np.hypot(1e-6, 0.2 * rare), rel=1e-4)
    assert result.high == pytest.approx(value + np.hypot(2e-6, 0.3 * rare), rel=1e-4)
    assert result.std_err == pytest.approx(np.hypot(7e-7, 0.12 * rare), rel=1e-4)


def test_parts_are_not_cut_off_at_one():
    """All shots with the burst fail, so every second run finds a little more than 1 for them.

    Cut off, these runs made the sum too small on average. A result itself is never above 1.
    """
    results = [
        splitting(Experiment(FATAL), shots=30_000, scales=(1.0, 0.01), seed=seed)
        for seed in range(12)
    ]
    parts = np.array([result.details["parts"][(1,)].at(0.01).ler for result in results])
    assert 2 <= np.sum(parts > 1) <= 10 and abs(parts.mean() - 1) < 4 * parts.std(ddof=1) / 12**0.5

    @by_classes
    def always(part, **options):
        return Estimate(1.02, 0.98, 1.0, "test", 0.02)

    for circuit in (FATAL, repetition(5, 2, 1e-3)):  # with parts and without
        assert always(Experiment(circuit)).ler == 1


def test_a_precision_that_was_not_reached_is_said_once():
    """For the sum, and with the noise scale where it is worst.

    The parts say nothing about theirs.
    """
    for method, scales in (
        (stratified, (1.0, 0.1)),
        (stratified, (0.1, 1.0)),
        (splitting, (1.0, 0.1)),
    ):
        result = method(Experiment(WEAK), shots=20_000, rel_err=1e-3, scales=scales)
        found = [w for w in result.warnings if "the relative error is" in w]
        assert len(found) == 1 and not any(
            "the relative error is" in w
            for part in result.details["parts"].values()
            for w in part.warnings
        )
        worst = (
            max((result.at(s).rel_err, s) for s in (1.0, 0.1))
            if method is stratified
            else (result.rel_err, 1.0)
        )
        there = f" at noise scale {worst[1]:g}" if method is stratified else ""
        assert found[0] == f"the relative error is {worst[0]:.2g}{there}, not 0.001"


def test_factors_of_the_parts():
    """All parts together have the probability 1, if each failure is counted once."""
    experiment = Experiment(burst(burst(repetition(5, 3, 1e-3), 1e-6, ROW), 1e-10, ROW[:3]))
    parts = [
        part_of(experiment, chosen)
        for size in range(3)
        for chosen in combinations_with_replacement((1, 2), size)
    ]
    assert [part.rate for part in parts] == pytest.approx(
        [1, 1e-6, 1e-10, 5e-13, 1e-16, 5e-21], rel=1e-3
    )
    rare = 1e-6 + 1e-10
    assert sum(part.factor(2.0) for part in parts[:3]) == pytest.approx(
        np.exp(-2 * rare) * (1 + 2 * rare), rel=1e-12
    )
    assert sum(part.factor(2.0) for part in parts[3:]) == pytest.approx(
        (2 * rare) ** 2 / 2, rel=1e-12
    )


def test_which_faults_are_rare():
    for circuit in (surface(5, 5, 1e-3), repetition(5, 3, 1e-2)):
        experiment = Experiment(circuit)
        assert part_of(experiment) is experiment
    # If nothing can fail without the rare fault, it needs no shots of its own.
    text = (
        "R 0 1\nX_ERROR(0.01) 0\nX_ERROR({}) 1\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) "
        "rec[-1]"
    )
    experiment = Experiment(text.format(1e-6), Quiet())
    assert part_of(experiment) is experiment
    assert stratified(experiment, shots=1000).ler == pytest.approx(1e-6, rel=1e-3)


def test_seldom_faults_are_special_only_if_there_are_few():
    """Below 0.3 times the typical rate a fault gets shots of its own, but not if such faults and
    all rarer ones make up 1 % of the noise.
    """
    ordinary, text = (
        "X_ERROR(0.01) " + " ".join(map(str, range(12))),
        "R {0}\n{1}\nM {0}\n{2}OBSERVABLE_INCLUDE(0) rec[-24]",
    )
    for more, expected in (
        ({12: 2.5e-3}, {}),  # a fourth of the usual rate, but 2 % of all faults
        ({12: 1e-3}, {1: 1}),  # 0.8 %
        ({12: 4e-3}, {}),  # more than 0.3
        ({12: 1e-3, 13: 3.5e-4}, {}),  # 1.1 % together
        ({12: 1e-3, 13: 1e-4}, {1: 1, 2: 1}),  # 0.9 % together, and the second one is below 0.03
        # 1.2 % together, but few of them are below 0.03: only this one is special
        ({12: 1.15e-3, 13: 2.9e-4}, {1: 1}),
        ({12: 1e-6, 13: 2e-8, 14: 1e-8}, {1: 1, 2: 2}),
    ):
        noise = "\n".join([ordinary, *(f"X_ERROR({p}) {q}" for q, p in more.items())])
        experiment = Experiment(
            text.format(
                " ".join(map(str, range(24))),
                noise,
                "".join(f"DETECTOR rec[{i - 24}]\n" for i in range(24)),
            ),
            Quiet(),
        )
        classes = _find_classes(experiment)
        assert (
            len(classes) == 12 + len(more)
            and dict(zip(*np.unique(classes[classes > 0], return_counts=True))) == expected
        )


def test_what_may_be_missing_is_said():
    """Three rare faults at once: the result has a warning unless this is much less probable than a
    failure.
    """
    for rate, expected in ((5e-5, True), (1e-7, False)):
        circuit = burst(
            burst(burst(repetition(9, 1, 1e-3), rate, (0, 2)), rate, (4, 6)), rate, (8, 10)
        )
        for method in (stratified, importance):
            result = method(Experiment(circuit), shots=100_000, scales=(1.0, 0.1))
            assert (
                any("three rare faults" in w for w in result.warnings + result.at(0.1).warnings)
                == expected
            )
    # If few shots are kept, more of these can be among them.
    circuit = burst(burst(repetition(5, 2, 3e-2), 1e-4, (0, 2)), 1e-4, (4, 6))
    kept, limits = Experiment(circuit, postselect=range(6)), []
    for experiment in (kept, Experiment(circuit)):
        limits.append(
            next(
                float(
                    re.search(
                        r"three rare faults at once may be missing: at noise scale 1 up to (\S+)", w
                    )[1]
                )
                for w in _warn(
                    Estimate(1e-9, 0, 1, "test"), 2e-4, (1.0,), acceptance(experiment, (1.0,), 0)
                ).warnings
            )
        )
    assert (
        limits
        == pytest.approx([8e-12 / 6 / acceptance(kept, (1.0,), 0).total()[0], 8e-12 / 6], rel=0.05)
        and limits[0] > 1.5 * limits[1]
    )


@pytest.mark.parametrize(
    "circuit, postselect",
    [
        (burst(repetition(9, 1, 1e-2), 1e-5, (0, 2, 4)), ()),
        (burst(repetition(7, 1, 1e-2), 1e-5, (0, 2, 4)), (0, 1)),
    ],
)
def test_every_part_gets_its_share_of_the_shots(circuit, postselect):
    """Also if the first part takes more than planned.

    And if there are too few for a part, the message is about all shots.
    """
    experiment = Experiment(circuit, postselect=postselect)
    truth, wrong = Exact(experiment).ler(), 0
    for seed in range(3):
        result = ladder(experiment, shots=60_000, seed=seed)
        wrong += not result.low < truth < result.high
        first, second = (part.shots for part in result.details["parts"].values())
        assert first > 0.4 * 60_000 and second > 0.3 * 60_000 and result.shots < 65_000
        with pytest.raises(
            TooFewShots,
            match="the ladder needs about .* shots here: give it more or use `monte_carlo`",
        ) as refusal:
            ladder(experiment, shots=2000, seed=seed)
        result = ladder(experiment, shots=int(1.2 * refusal.value.shots), seed=seed)
        wrong += not result.low < truth < result.high
        assert 3000 < result.shots < 15_000
    assert wrong <= 1


def test_a_greedy_method_leaves_the_others_their_shares():
    """The limits are not strict: a method may take more shots than it was given, or need hardly
    any.
    """
    given = []

    @by_classes
    def greedy(part, *, shots, seconds, rel_err, scales, seed):
        given.append(shots)
        return replace(
            stratified.__wrapped__(part, shots=2000, scales=scales, seed=seed),
            shots=3 * shots if shots else 10,
        )

    greedy(Experiment(PAIR), shots=100_000)
    assert given == [70_000, 15_000, 15_000]  # no rare fault, one of the two, both
    given.clear()
    greedy(Experiment(PAIR), rel_err=0.1)
    assert given == [None, 50_000, 50_000]
