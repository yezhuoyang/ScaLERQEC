"""Do reports find a wrong method, and do they leave right ones in peace?"""

import dataclasses
import sys

import numpy as np
import pytest

from scalerqec.rare import Estimate, Exact, Experiment, Report, ansatz, cross_check, ladder
from scalerqec.rare.cross_check import Comparison
from scalerqec.rare.estimate import Stratum, binomial_interval

from .small import SlowComputer, coin_toss, repetition, surface

module = sys.modules["scalerqec.rare.cross_check"]
EXPERIMENT = Experiment(repetition(5, 2, 1e-2))


@pytest.fixture
def by_shots(monkeypatch):
    """All methods stop after 200,000 shots, whatever time they get: the load of the computer does
    not matter.
    """
    for name, method in module.METHODS.items():
        monkeypatch.setitem(
            module.METHODS,
            name,
            lambda experiment, *, seconds, method=method, **options: method(
                experiment, shots=200_000, **options
            ),
        )


def test_all_methods_agree_with_the_exact_answer(by_shots):
    report = cross_check(EXPERIMENT, seconds=5, seed=1, scales=(1.0, 0.1))
    assert {*report.estimates, *report.skipped} == {
        "exact",
        "ladder",
        "min_weight",
        "splitting",
        "importance",
        "stratified",
        "monte_carlo",
    }
    # Monte Carlo does stop by the clock, so a busy computer may be too slow for it
    assert len(report.estimates) >= 6
    assert report.consistent and report.verdict.startswith("consistent")
    assert report.estimates["exact"].at(0.1).ler == pytest.approx(Exact(EXPERIMENT).ler(0.1))
    text = str(report)
    assert all(
        word in text
        for word in (
            "noise scale 0.1",
            "95 % interval",
            "z: row - column",
            "take the lowest f(n) from the same enumeration",
            "verdict: consistent",
        )
    )


def test_methods_share_the_time(monkeypatch):
    report, used = SlowComputer(monkeypatch, repetition(5, 2, 5e-3)).seconds(
        cross_check, methods=["ladder", "stratified"], seconds=60
    )
    assert 42 < used < 66 and [21 < e.seconds < 33 for e in report.estimates.values()] == [
        True,
        True,
    ]


def test_a_wrong_method_is_found(by_shots, monkeypatch):
    def wrong(experiment, *, seconds, **options):
        result = ladder(experiment, shots=200_000, **options)
        spectrum = dataclasses.replace(result.spectrum, f=1.3 * result.spectrum.f)
        return dataclasses.replace(result, spectrum=spectrum).at(result.scale)

    monkeypatch.setitem(module.METHODS, "ladder", wrong)
    report = cross_check(EXPERIMENT, ["exact", "ladder", "stratified", "importance"])
    assert not report.consistent and {
        name for c in report.disagreements for name in (c.first, c.second)
    } >= {"exact", "ladder"}
    assert (
        report.verdict.startswith("NOT consistent: exact is below ladder")
        and "all others agree without ladder" in report.verdict
    )


def test_methods_get_different_random_numbers(monkeypatch):
    seeds = {}
    for name in module.METHODS:
        monkeypatch.setitem(
            module.METHODS,
            name,
            lambda experiment, name=name, **options: (
                seeds.setdefault(name, options["seed"]) and Estimate(1.0, 0.9, 1.1, name, 0.05)
            ),
        )
    cross_check(EXPERIMENT, list(module.METHODS), seconds=1, seed=7)
    first = dict(seeds)
    seeds.clear()
    cross_check(EXPERIMENT, ["stratified"], seconds=1, seed=7)
    assert len(set(first.values())) == len(module.METHODS) and seeds == {
        "stratified": first["stratified"]
    }


def test_strata_are_paired_by_their_numbers(monkeypatch):
    """A method may leave some of them out."""
    for name, numbers in (("ladder", (0, 1, 2, 5, 8)), ("stratified", (0, 1, 2, 3, 4, 5, 6, 7, 8))):
        strata = tuple(Stratum(n, 0.1 * n, 0.09 * n, 0.11 * n, source="sampled") for n in numbers)
        monkeypatch.setitem(
            module.METHODS,
            name,
            lambda experiment, name=name, strata=strata, **options: Estimate(
                1e-3, 0.9e-3, 1.1e-3, name, 5e-5, strata=strata
            ),
        )
    for methods in (["ladder", "stratified"], ["stratified", "ladder"]):
        report = cross_check(EXPERIMENT, methods, seconds=1)
        assert [c.where for c in report.comparisons if c.where[0] == "f"] == [
            "f(1)",
            "f(2)",
            "f(5)",
            "f(8)",
        ] and report.consistent


def test_reasons_are_given_for_missing_methods():
    report = cross_check(
        Experiment(coin_toss(9, 3, 1e-4)), ["exact", "min_weight", "stratified"], seconds=1
    )
    assert (
        "too many for the exact method" in report.skipped["exact"]
        and "no smallest failing set" in report.skipped["min_weight"]
    )
    assert "no result from exact: " in str(report)
    with pytest.raises(ValueError, match="at most .* failures expected in 1 s"):
        module._check_monte_carlo(EXPERIMENT, [1e-3, 1e-12], 1.0)
    with pytest.raises(ValueError, match="unknown method 'guess'"):
        cross_check(EXPERIMENT, ["guess"])


def test_extrapolations_do_not_count(monkeypatch):
    # within two seconds, a busy computer has no time for it
    fit = ansatz(Experiment(surface(5, 3, 2e-3)), shots=20_000)
    monkeypatch.setitem(module.METHODS, "ansatz", lambda *_, **__: fit)
    report = cross_check(
        Experiment(surface(5, 3, 2e-3)), ["ladder", "stratified", "ansatz"], seconds=2
    )
    assert "ansatz" in report.estimates and all(
        "ansatz" not in (c.first, c.second) for c in report.comparisons
    )


def estimate(ler, relative, name="a"):
    return Estimate(
        ler, ler / np.exp(1.96 * relative), ler * np.exp(1.96 * relative), name, relative * ler
    )


def test_scores_are_differences_of_logarithms():
    a, b = estimate(2e-9, 0.1), estimate(1e-9, 0.2)
    assert (
        module._distance(a, b)
        == pytest.approx(np.log(2) / np.hypot(0.1, 0.2), rel=1e-3)
        == -module._distance(b, a)
    )
    nothing = Estimate(0.0, 0.0, 3.69e-6, "none")  # a million shots without a failure
    assert abs(module._distance(nothing, estimate(1e-9, 0.1))) < 0.1
    assert (
        module._distance(nothing, estimate(2e-5, 0.1)) < -5
        and module._distance(estimate(2e-5, 0.1), nothing) > 5
    )
    exact = Estimate(1e-9, 1e-9, 1e-9, "exact", 0.0)
    # the same up to rounding
    assert module._distance(exact, dataclasses.replace(exact, ler=exact.ler * (1 + 1e-15))) == 0
    assert module._distance(exact, exact) == 0 and module._distance(a, exact) == pytest.approx(
        np.log(2) / 0.1, rel=1e-3
    )


def test_nothing_against_a_single_failure_is_no_disagreement():
    """The single one says little about the rate: with 95 % it is 0.025 to 5.6 times as large."""
    nothing = Estimate(0.0, 0.0, 3e-3, "none")
    single = Estimate(9.7e-3, 2.5e-4, 5.3e-2, "one", 9.7e-3)
    assert -2.5 < module._distance(nothing, single) < -1
    assert module._distance(single, nothing) == -module._distance(nothing, single)
    # A result with a small error differs as much as an exact value, and one without any lower
    # limit not at all
    assert module._distance(nothing, estimate(9.7e-3, 0.01)) == pytest.approx(
        module._distance(nothing, estimate(9.7e-3, 1e-9)), rel=0.02
    )
    assert module._distance(nothing, dataclasses.replace(single, low=0.0)) == 0


def test_single_failures_give_no_false_alarms():
    """Two runs with the same true rate. Sometimes the short one has met a failure and the long one
    has not.
    """
    rng, alarms, runs = np.random.default_rng(3), 0, 4000
    for met in rng.poisson([0.05, 1.0], (runs, 2)).tolist():
        a, b = (
            Estimate(k / n, *binomial_interval(k, n), "a")
            for k, n in zip(met, (1_000_000, 20_000_000))
        )
        alarms += abs(module._distance(a, b)) > 2.58
    assert alarms / runs < 0.01


def test_errors_beyond_all_bounds_are_readable():
    text = str(
        Report(
            {"a": Estimate(1e-12, 0.0, 1e-6, "a", 1e10 * 1e-12), "b": estimate(1e-9, 0.1)}, (1.0,)
        )
    )
    assert "[0.000e+00, 1.000e-06]   > 999 %" in text and " 10.0 %" in text


def test_false_alarms_are_rare():
    """1 % of all reports, whatever the number of comparisons."""
    rng, names, alarms, reports = np.random.default_rng(1), "abcd", 0, 4000
    for x in rng.normal(size=(reports, 4)):
        comparisons = [
            Comparison(names[i], names[j], (x[i] - x[j]) / np.sqrt(2), "scale 1")
            for i in range(4)
            for j in range(i)
        ]
        alarms += bool(Report({}, (1.0,), comparisons).disagreements)
    assert 0.003 < alarms / reports < 0.012


def test_verdict_says_how_sharp_the_test_is():
    def verdict(relative):
        a, b = estimate(1e-9, relative, "a"), estimate(1.01e-9, relative, "b")
        return Report(
            {"a": a, "b": b}, (1.0,), [Comparison("a", "b", module._distance(a, b), "scale 1")]
        ).verdict

    assert "would not have shown a difference below 2.8 %" in verdict(0.01)
    assert "would not have shown a difference below a factor of 1.7" in verdict(0.2)
    assert "the errors are so large that this means little" in verdict(1.0)
    assert "fewer than two methods" in Report({"a": estimate(1, 1)}, (1.0,)).verdict


def test_verdict_repeats_what_all_methods_may_have_missed():
    """Methods that start from the failures at stronger noise can miss the same ones."""

    def verdict(*possible, exact=False, scales=(1.0,)):
        results = {
            name: dataclasses.replace(estimate(1e-10, 0.02, name), possible=x)
            for name, x in zip("abc", possible)
        }
        if exact:
            results["exact"] = Estimate(1e-10, 1e-10, 1e-10, "exact", 0.0)
        return Report(results, scales, [Comparison("a", "b", 0.5, "scale 1")]).verdict

    text = verdict(2e-7, 1e-8, 3e-7)
    assert text.startswith("consistent")
    assert "none of them excludes failures with fewer faults than those that were met" in text
    assert "at scale 1 they could add up to 1.0e-08" in text
    # One method that has excluded them is enough, and a small part is in the intervals
    for excluded in (verdict(2e-7, 0.0), verdict(1e-12, 1e-12), verdict(2e-7, 1e-8, exact=True)):
        assert excluded.startswith("consistent") and "excludes" not in excluded


def test_strata_are_compared_too(by_shots):
    """Two methods whose sums agree although their f(n) do not are not consistent.

    Exact strata count for nothing.
    """
    report = cross_check(EXPERIMENT, ["ladder", "stratified"])
    inside = [c.where for c in report.comparisons if c.where.startswith("f(")]
    assert (
        inside
        and "f(3)" not in inside
        and report.estimates["ladder"].strata[3].source == "enumerated"
    )
