"""The S-curve: its formula, fits, their errors, and how well it extrapolates to strata that were
not sampled.
"""

from dataclasses import replace
from math import factorial
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.special import comb

from scalerqec.auto import experiment
from scalerqec.leakage import experiment as leaking
from scalerqec.QEC import SIDNoiseModel, bicycle_code
from scalerqec.rare import min_weight
from scalerqec.rare.estimate import Estimate, Spectrum, Stratum, binomial_interval
from scalerqec.Stratified import fitting
from scalerqec.Stratified.fitting import (
    NO_GRAPH,
    Strata,
    count_chains,
    extrapolate,
    half_distance,
    is_graphlike,
)
from scalerqec.Stratified.scurve import ScurveModel, r_squared

from .scurves import BY_COUNTING, CASES, STEEP

# of numpy: division by zero, overflow
pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")
CODES = Path(__file__).parents[2] / "stimprograms"
T = 2  # up to two faults never fail
PARAMS = {"A": 2e-3, "drift": 0.3}


def example(saturation=0.5, t=T):
    curve = ScurveModel(t, saturation=saturation)
    curve.set_params(**PARAMS)
    return curve


def formula(n, a):
    """f(n) for n > T, written down again."""
    r = 2.2 / 3**0.5
    return a * (1 + (a / (2e-3 * comb(n, 3) * (n / 3) ** 0.3)) ** r) ** (-1 / r)


def counts(f, shots, seed=0):
    return np.random.default_rng(seed).binomial(shots, f)


# The formula


@pytest.mark.parametrize("a", [0.5, 0.75])
def test_the_formula(a):
    curve, n = example(a), np.arange(3, 200)
    np.testing.assert_allclose(curve.predict(n), formula(n, a), rtol=1e-12)
    assert (curve.predict(np.arange(T + 1)) == 0).all()  # up to t faults never fail
    assert (np.diff(curve.predict(n)) >= 0).all() and curve.predict(5000) == pytest.approx(a)
    assert isinstance(curve.predict(5), float) and curve.predict(5) == pytest.approx(
        curve.predict(np.array([5]))[0]
    )


@pytest.mark.parametrize("n0", [1, 2, 4, 9])
def test_the_formula_for_other_codes(n0):
    """The drift is a power by which it rises faster than the number of sets of n0 faults. For codes
    without a graph, this power grows by 0.55 per unit of log n, in small steps.
    """
    curve, n, r = example(t=n0 - 1), np.arange(n0, 300), 2.2 / n0**0.5
    g = 2e-3 * comb(n, n0) * (n / n0) ** 0.3
    np.testing.assert_allclose(curve.predict(n), 0.5 * (1 + (0.5 / g) ** r) ** (-1 / r), rtol=1e-12)
    curve, r, x = (
        ScurveModel(t=n0 - 1, saturation=0.75, graphlike=False),
        3.2 / n0**0.5,
        np.log(n / n0),
    )
    curve.set_params(A=2e-3, drift=0.3)
    rise = sum(0.55 * 0.15 * np.maximum(x - 0.15 * j, 0) for j in range(1, 41))
    g = 2e-3 * comb(n, n0) * np.exp(0.3 * x + rise)
    np.testing.assert_allclose(
        curve.predict(n), 0.75 * (1 + (0.75 / g) ** r) ** (-1 / r), rtol=1e-12
    )
    assert np.abs(rise - 0.55 * x * (x - 0.15) / 2).max() < 0.003


@pytest.mark.parametrize("graphlike,drift,bend,early", [(True, 1, 1.2, 4), (False, 0.7, 0.7, 0)])
def test_the_spread_of_the_drift_between_circuits(graphlike, drift, bend, early):
    """Only f(4) is known.

    Then the interval of the others comes from the drift, which is usually 0 +- `drift` in the
    beginning, and changes by 0 +- `bend` per unit of log n, soon after the onset by `early` more.
    """
    curve, n = ScurveModel(t=3, graphlike=graphlike), np.array([8, 20, 60])
    curve.fit([4, 4], [1e-12, 1e-12], [0, 0], [0, 0], covariance=np.zeros((2, 2)))
    assert curve.is_fitted and curve.predict(4) == pytest.approx(1e-12, rel=1e-3)
    x, spread = np.log(n / 4), np.log(np.divide(*curve.interval(n)[::-1])) / 2 / 1.96
    changes = sum(
        0.15 * ((bend + early * np.exp(-j / 2)) * np.maximum(x - 0.15 * j, 0)) ** 2
        for j in range(1, 41)
    )
    np.testing.assert_allclose(spread, np.sqrt(0.02**2 / 2 + (drift * x) ** 2 + changes), rtol=0.1)


def test_the_curve_and_its_transformation():
    curve, f = example(), np.array([1e-9, 1e-3, 0.2, 0.45])
    np.testing.assert_allclose(curve._failing(curve._inverse(f)), f, rtol=1e-9)
    eta, h = curve._inverse(f), 1e-5
    np.testing.assert_allclose(
        curve._slope(eta), (curve._failing(eta + h) - curve._failing(eta - h)) / 2 / h, rtol=1e-6
    )


def test_parameters_by_hand():
    curve = example()
    f = curve.predict(9)
    curve.set_params(**PARAMS)  # a second time changes nothing (TB-15: it did)
    assert curve.get_params() == pytest.approx(PARAMS) and curve.predict(9) == f
    curve.set_params(A=4e-3)
    assert curve.get_params() == pytest.approx(PARAMS | {"A": 4e-3}) and curve.predict(9) > f
    for wrong in ({"A": -1.0}, {"A": np.nan}, {"unknown": 1.0}):
        with pytest.raises(ValueError):
            curve.set_params(**wrong)
        assert curve.get_params()["A"] == pytest.approx(4e-3)  # nothing was changed
    assert not curve.is_fitted
    with pytest.raises(RuntimeError, match="without a fit"):
        curve.interval(5)


def test_the_sweet_spot():
    """It is where 1 % / gamma of the shots fail, so it moves down with gamma, but it stays above t."""
    curve, spots = example(), []
    for gamma in (0.05, 0.2, 1, 5):
        curve.gamma = gamma
        spots.append(curve.calculate_sweet_spot())
        often = min(0.01 / gamma, 0.25)
        assert curve.predict(spots[-1] - 1) < often <= curve.predict(spots[-1])
    assert spots == sorted(spots, reverse=True) and T < spots[-1] <= spots[0] <= 60
    curve.set_params(A=1e-300, drift=-3.0)
    assert curve.calculate_sweet_spot() == 9999  # it never fails so often


def test_r_squared():
    assert r_squared([1, 2, 3], [1, 2, 3]) == 1 and r_squared([1, 2, 3], [2, 2, 2]) == 0
    assert r_squared([1, 2, 3], [3, 2, 1]) == -3 and r_squared([1, 2, 3], [3, 2, 1], clip=True) == 0
    assert r_squared([2, 2], [2, 2]) == 1 and r_squared([2, 2], [2, 3]) == 0
    with pytest.raises(ValueError):
        r_squared([1, 2], [1])


# Fits


def test_a_fit_finds_the_curve_behind_the_data():
    truth, curve, n = example(), ScurveModel(T), np.arange(1, 60, 2)
    shots = np.full(len(n), 10**12)  # SC-30: from 400,000 on, the old fit overflowed
    failures = np.round(truth.predict(n) * shots).astype(np.int64)
    curve.fit(n, failures / shots, shots, failures)
    assert curve.is_fitted and curve.misfit == 1 and curve.r_squared > 0.9999
    every = np.arange(3, 100)
    np.testing.assert_allclose(curve.predict(every), truth.predict(every), rtol=0.03)
    low, high = curve.interval(every)
    assert (low <= truth.predict(every)).all() and (truth.predict(every) <= high).all()
    # no formula is exactly right, however many shots there are
    assert (high[:5] > 1.01 * low[:5]).all()


def test_the_errors_of_a_fit():
    """The interval of the curve covers the truth in 95 % of the cases, and it is not much too wide."""
    truth, n, shots = example(), np.arange(6, 30, 3), 1000
    f, inside, width = truth.predict(n), [], []
    for seed in range(100):
        curve, failures = ScurveModel(T), counts(f, shots, seed)
        curve.fit(n, failures / shots, np.full(len(n), shots), failures)
        low, high = curve.interval(n)
        inside.append((low <= f) & (f <= high))
        width.append(np.log(high / low))
    assert np.mean(inside) >= 0.92
    # of the strata one by one
    alone = np.mean([np.log(np.divide(*binomial_interval(int(k), shots)[::-1])) for k in shots * f])
    assert np.mean(width) < alone  # so the curve combines them


def test_data_that_scatter_widen_the_interval():
    """If the strata miss the curve by more than their errors allow, the errors of the curve grow by
    the same factor.
    """
    truth, n, shots, width, misfit = example(), np.arange(5, 26, 2), 10**6, [], []
    for wobble in (0, 0.1):
        curve, f = ScurveModel(T), truth.predict(n) * (1 + wobble * (-1.0) ** np.arange(len(n)))
        curve.fit(n, f, np.full(len(n), shots), np.round(f * shots).astype(int))
        width.append(np.log(np.divide(*curve.interval(9)[::-1])))
        misfit.append(curve.misfit)
    assert (
        misfit[0] == 1
        and misfit[1] > 3
        and width[1] == pytest.approx(misfit[1] * width[0], rel=0.15)
    )


def test_precise_strata_count_more_than_vague_ones():
    """SC-30: the first version gave the same weight to 1 failure in 10 shots as to 10,000 in 10^6."""
    truth, n = example(), np.array([4, 6, 9, 12, 16])
    shots = np.array([10**6, 10, 10**6, 10, 10**6])
    failures = np.round(truth.predict(n) * shots).astype(int)
    failures[[1, 3]] = 4, 1  # far off, but only 10 shots
    curve = ScurveModel(t=T)
    curve.fit(n, failures / shots, shots, failures)
    np.testing.assert_allclose(curve.predict(n), truth.predict(n), rtol=0.05)


def test_strata_near_saturation_do_not_count_too_much():
    """The data saturate faster than the formula allows, by up to 3 % of f.

    No formula is better than that, so this is no reason to distrust the fit or to bend it where
    failures are rare.
    """

    class Other(ScurveModel):
        _softness = 1.4 * 2.2 / 3**0.5

    truth, curve = Other(t=T, saturation=1 - 2**-12), ScurveModel(t=T, saturation=1 - 2**-12)
    n, shots = np.array([7, 9, 12, 15, 20, 26, 34, 45, 60]), 10**5
    failures = np.round(truth.predict(n) * shots).astype(int)
    curve.fit(n, failures / shots, np.full(len(n), shots), failures)
    assert failures[0] < 0.04 * shots and failures[-1] > 0.99 * shots and curve.misfit < 1.3
    np.testing.assert_allclose(
        curve.predict(np.arange(3, 8)), truth.predict(np.arange(3, 8)), rtol=0.15
    )


@pytest.mark.parametrize("graphlike", [True, False])
def test_the_onsets_are_weighed_by_their_probability(graphlike):
    """That is the probability of the data, averaged over all curves with this onset that are usual
    for such circuits. Here, this integral over 42 parameters is computed by sampling.
    """
    n, shots, likelihood = np.array([6, 8, 11, 15, 20, 27, 36]), 3000, []
    truth = ScurveModel(t=T, saturation=0.75, graphlike=graphlike)
    truth.set_params(A=1e-3, drift=0.3)
    failures = counts(truth.predict(n), shots, 3)
    for t in range(5):
        curve = ScurveModel(t=t, saturation=0.75, graphlike=graphlike)
        curve.fit(n, failures / shots, np.full(len(n), shots), failures)
        design, offset = curve._design(n.astype(float))
        values, vectors = np.linalg.eigh(curve._cov / curve.misfit**2)
        noise = np.random.default_rng(1).standard_normal((4000, len(values)))
        beta, f, known = (
            curve._beta + noise * np.sqrt(values) @ vectors.T,
            curve.predict(n),
            curve._stiffness(len(values)),
        )
        chi2 = (
            (failures / shots - curve._failing(beta @ design.T + offset)) ** 2
            / ((0.02 * f) ** 2 + f * (1 - f) / shots)
        ).sum(axis=1)
        log = (
            np.log(known[1:]).sum()
            + np.log(values).sum()
            + (noise**2).sum(axis=1)
            - chi2
            - beta**2 @ known
        ) / 2
        likelihood.append(np.exp(log).mean())
        assert curve.evidence == pytest.approx(np.log(likelihood[-1]), abs=0.25)
    strata = Strata(
        tuple(
            Stratum(int(i), k / shots, *binomial_interval(int(k), shots), shots, int(k), "sampled")
            for i, k in zip(n, failures)
        )
    )
    curve = strata.fit([1, 2, 3, 4, 5], 1, 0.75, graphlike)
    # the curves that begin with so many faults, or fewer
    found = np.mean(curve.curves(np.arange(1, 6)) > 0, axis=0)
    np.testing.assert_allclose(found, np.cumsum(likelihood) / sum(likelihood), atol=0.03)
    # for a code that is like a graph, only the graph tells the onset
    assert curve.t == T and len(curve.rivals) == (4 if graphlike else 3)


def test_which_onsets_are_tried():
    """If the strata do not tell where the curve begins, it may be anywhere between the last f(n) =
    0 and the first failures, but not after half the distance. For codes that are like a graph, it
    is there.
    """
    truth, shots = ScurveModel(t=3), 1000
    truth.set_params(A=1e-4, drift=0.0)
    never, special = (
        (Stratum(0, 0.0, 0.0, 0.0), Stratum(1, 0.0, 0.0, 0.0)),
        Stratum(2, 1e-9, 1e-9, 1e-9, source="exact"),
    )
    n = np.arange(9, 40, 3)
    counted = tuple(
        Stratum(int(i), k / shots, *binomial_interval(int(k), shots), shots, int(k), "sampled")
        for i, k in zip(n, counts(truth.predict(n), shots))
    )
    strata = Strata(never + counted)
    assert strata.onset is None and not strata.alone
    assert (
        strata.onsets(4, True) == [4]
        and strata.onsets(12, True) == [9]
        and strata.onsets(4, False) == [2, 3, 4]
    )
    assert strata.onsets(NO_GRAPH, True) == strata.onsets(12, False) == list(range(2, 10))
    # two faults can fail. But is this the beginning of the curve, or a rare exception?
    more = Strata((*never, special, *counted))
    assert more.onset is None and more.alone
    assert more.onsets(4, True) == [2, 3, 4] and more.onsets(NO_GRAPH, False) == list(range(2, 10))
    curve, same = (s.fit([2, 3, 4, 5, 6], 1, 0.5, False) for s in (strata, more))
    # the most likely ones come first
    assert curve.t == 3 and [c.t for c in curve.rivals] == [2, 4, 1]
    # all onsets are judged by the same strata, without f(2)
    assert [(c.t, c.evidence) for c in same.rivals] == [(c.t, c.evidence) for c in curve.rivals]


def test_a_gap_after_a_few_special_sets():
    """One fault can fail, but only a special one: the next strata would not rise so fast otherwise.

    The curve begins later, and only the distance may tell where.
    """
    counted = [
        Stratum(n, k / 1000, *binomial_interval(k, 1000), 1000, k, "sampled")
        for n, k in ((4, 2), (5, 6), (7, 40))
    ]
    strata = Strata(
        (
            Stratum(0, 0, 0, 0, source="enumerated"),
            Stratum(1, 1e-6, 1e-6, 1e-6, source="enumerated"),
            *counted,
        )
    )
    assert strata.bounds == (2, 4) and strata.onset is None and not strata.alone
    assert (
        strata.onsets(3, True) == [3]
        and strata.onsets(6, True) == [4]
        and strata.onsets(1, True) == [2]
    )
    assert strata.onsets(3, False) == [2, 3] and strata.onsets(NO_GRAPH, True) == [2, 3, 4]
    known = Strata(
        (
            *strata.strata,
            *(Stratum(n, x, x, x, source="enumerated") for n, x in ((2, 2e-6), (3, 5e-4))),
        )
    )
    assert known.bounds == (3, 3) and known.onset == 3 and known.onsets(4, True) == [3]


def test_many_strata_are_thinned_out(monkeypatch):
    """A shot can have thousands of faults.

    A fit takes 200 strata: all of the first ones, and fewer and fewer of the others.
    """
    truth, n, shots, used = example(), np.arange(2001), 2000, []
    strata = Strata(
        tuple(
            Stratum(int(i), k / shots, *binomial_interval(int(k), shots), shots, int(k), "sampled")
            for i, k in zip(n, counts(truth.predict(n), shots))
        )
    )
    fit = ScurveModel.fit
    monkeypatch.setattr(
        ScurveModel,
        "fit",
        lambda self, weights, *args, **options: (
            used.extend(weights),
            fit(self, weights, *args, **options),
        ),
    )
    curve = strata.fit([3], 1, 0.5)
    assert len(used) < 200 and used[:20] == list(range(20)) and used[-1] == 2000
    np.testing.assert_allclose(curve.predict(n[5:]), truth.predict(n[5:]), rtol=0.1)


def test_strata_without_failures_are_data_too():
    """SC-09: they mean "fewer than about 3 in so many", neither zero nor nothing."""
    truth, n, shots = example(), np.array([4, 7, 11]), np.array([200, 1000, 1000])
    failures = np.round(truth.predict(n) * shots).astype(int)
    with_zero, without = ScurveModel(t=T), ScurveModel(t=T)
    failures[0] = 0  # where 1.7 are expected
    with_zero.fit(n, failures / shots, shots, failures)
    without.fit(n[1:], failures[1:] / shots[1:], shots[1:], failures[1:])
    assert 0 < with_zero.predict(4) < without.predict(4)
    assert with_zero.interval(4)[1] < without.interval(4)[1]


def test_strata_that_were_not_measured_by_counting():
    """Their errors come as a covariance matrix.

    They are worth as much as counts with the same errors.
    """
    truth, n = example(), np.arange(4, 13, 2)  # below saturation: there, such strata are not used
    f, shots = truth.predict(n), 10**5
    counted, other = ScurveModel(T), ScurveModel(T)
    counted.fit(n, f, np.full(len(n), shots), np.round(f * shots).astype(int))
    nothing = np.zeros(len(n), int)
    other.fit(n, f, nothing, nothing, covariance=np.diag(f * (1 - f) / shots))
    np.testing.assert_allclose(other.predict(n), counted.predict(n), rtol=2e-3)
    np.testing.assert_allclose(other.interval(n), counted.interval(n), rtol=5e-3)


def test_a_method_that_saw_few_failures_is_trusted_less():
    """The ladder says what one more failure would have added to f(n).

    That belongs to the errors, even if the failures that it saw agree with each other.
    """
    f, width = example().predict(np.arange(12)), []
    for more in (0 * f, 0.3 * f):
        strata = tuple(
            Stratum(n, float(x), 0.98 * float(x), 1.02 * float(x), source="ladder")
            for n, x in enumerate(f)
        )
        curve = Strata(strata, Spectrum(1.0, f, np.diag((0.01 * f) ** 2), more)).fit([3], 1, 0.5)
        width.append(np.log(np.divide(*curve.interval(5)[::-1])))
    assert width[1] > 5 * width[0]


def test_too_few_data_give_no_curve():
    """SC-23 and SC-28: this is said by `is_fitted`, and nothing is left of an earlier fit."""
    curve, truth, n = ScurveModel(T), example(), np.array([5, 9, 14, 20])
    f = truth.predict(n)
    curve.fit(n, f, [1000] * 4, np.round(1000 * f).astype(int))
    assert curve.is_fitted and curve.r_squared > 0.9
    # 480 of 1000 could as well be saturation
    for failures in (
        [0, 0, 0, 0],
        [500, 500, 500, 500],
        [0, 0, 0, 2],
        [40, 495, 480, 505],
        [380, 420, 450, 505],
    ):
        curve.fit(n, np.array(failures) / 1000, [1000] * 4, failures)
        assert not curve.is_fitted and curve.r_squared == 0
    curve.fit([], [], [], [])
    assert not curve.is_fitted
    with pytest.raises(ValueError, match="the same length"):
        curve.fit([5, 9], [0.1], [10, 10], [1, 2])


@pytest.mark.parametrize("seed", range(3))
def test_data_that_are_no_curve_at_all(seed):
    """Random numbers instead of f(n).

    Then there is no curve, or one with finite numbers, and no error.
    """
    rng, fitted = np.random.default_rng(seed), 0
    for _ in range(60):
        size, a = int(rng.integers(1, 14)), float(rng.choice([0.5, 1 - 2**-12]))
        n, shots = (
            np.sort(rng.choice(60, size, replace=False)),
            (10 ** rng.uniform(0, 9, size)).astype(np.int64),
        )
        f = rng.uniform(0, 1, size) if rng.random() < 0.5 else 10 ** rng.uniform(-12, 0, size)
        # `other`: not measured by counting
        failures, other = rng.binomial(shots, f), rng.random(size) < 0.3
        covariance = np.outer(other * f, other * f) * 0.1 + np.diag(other * f**2 * 0.01)
        curve = ScurveModel(
            t=int(rng.integers(0, 6)), saturation=a, graphlike=bool(rng.random() < 0.5)
        )
        before = curve.get_params()
        curve.fit(
            n,
            np.where(other, f, failures / shots),
            np.where(other, 0, shots),
            np.where(other, 0, failures),
            covariance=covariance,
        )
        if curve.is_fitted:
            fitted += 1
            assert (
                np.isfinite([*curve.interval(n), curve.predict(n)]).all()
                and curve.calculate_sweet_spot() > curve.t
            )
        else:
            assert curve.get_params() == before
    assert 10 < fitted < 50


def test_a_fit_that_does_not_converge_is_no_fit():
    """These shots fail more often than with random guessing, f = 1/2."""
    curve, failures = ScurveModel(), [53, 150, 662]
    curve.fit([11, 15, 25], np.array(failures) / 1000, [1000] * 3, failures)
    assert not curve.is_fitted


# Extrapolation: 29 circuits, described in scurves.py

LARGE = [name for name in CASES if name.endswith(("9", "11", "13", "15", "17"))]
SMALL = [name for name in CASES if name not in LARGE]


def leave_out(often, names):
    """Fit only strata in which at least a fraction `often` of the shots fails, and compare with
    those below, which are known from long runs of other methods. Returns how often the 95 %
    intervals of the curve contain f(n), and how often those of the logical error rate at 1, 0.1 and
    0.01 times the noise contain that.
    """
    below, total = {}, {}
    for name in names:
        case = {**CASES, **STEEP}[name]
        known = np.array(case["strata"]).reshape(-1, 4)  # n, f, and its 95 % interval
        for n, shots, failures in case["runs"][:3] or simulated(name, known, often):
            strata = Strata(
                tuple(
                    Stratum(n, k / m, *binomial_interval(k, m), m, k, "sampled")
                    for n, m, k in sorted(zip(n, shots, failures))
                )
            )
            start = strata.first_with(often)
            curve = strata.direct_from(start).fit(
                [case["onset"]], 1, 0.5, expected=case.get("expected")
            )
            if not curve.is_fitted:
                continue
            n, f, low, high = known[
                (known[:, 0] < start) & (known[:, 1] > 0) & (known[:, 3] < 1.6 * known[:, 2])
            ].T
            least, most = curve.interval(n)
            error = np.sqrt(high / low)
            below.setdefault(name, []).extend((least <= f * error) & (f / error <= most))
            for scale, (ler, rel_err) in zip((1, 0.1, 0.01), case["ler"]):
                if rel_err > 0.3:
                    continue
                e = extrapolate(curve, scale * case["rate"], 1, start)
                total.setdefault((name, scale), []).append(
                    e.low <= ler * (1 + 2 * rel_err) and ler * (1 - 2 * rel_err) <= e.high
                )
    return np.mean([np.mean(x) for x in below.values() if x]), {
        s: np.mean([np.mean(x) for (_, scale), x in total.items() if scale == s])
        for s in (1, 0.1, 0.01)
    }


def simulated(name, known, often):
    """Three runs from known f(n), for the circuits without stored ones."""
    rng, use = np.random.default_rng(len(name)), known[known[:, 1] >= often]
    if len(use) < 2:
        return
    for _ in range(3):
        shots = np.minimum(3000 / use[:, 1], 1e7).astype(int)
        yield (
            use[:, 0].astype(int).tolist(),
            shots.tolist(),
            rng.binomial(shots, use[:, 1]).tolist(),
        )


def test_where_the_curves_begin():
    """With the smallest number of faults that can fail, or later if only a few special sets of so
    many do.
    """
    strata = {
        name: tuple(Stratum(int(n), *f) for n, *f in case["strata"])
        for name, case in CASES.items()
        if case["strata"]
    }
    never = {
        name: tuple(Stratum(n, 0.0, 0.0, 0.0) for n in range(some[0].n))
        for name, some in strata.items()
    }
    found = {name: Strata(never[name] + some).onset for name, some in strata.items()}
    assert found == {name: CASES[name]["onset"] for name in found} and len(found) == 28
    first = {name: CASES[name]["strata"][0][0] for name in found}
    assert sum(first[name] < found[name] for name in found) == 16
    # If it is not known that fewer faults never fail, failures with them may have been missed,
    # unless even the first strata are too small for the curve.
    assert {name: Strata(some).onset for name, some in strata.items()} == {
        name: n0 if first[name] < n0 or n0 == 1 else None for name, n0 in found.items()
    }
    # two strata must do if there are no more
    few = {name: Strata(never[name] + some[:2]).onset for name, some in strata.items()}
    assert [name for name in found if few[name] != found[name]] == ["SID-13"]
    # its f(6) is not known well enough
    rng, right = np.random.default_rng(1), {name: 0 for name in found if name != "SID-13"}
    for name in right:
        for _ in range(50):  # with ten failures in every stratum, give or take three
            some = tuple(replace(s, f=s.f * max(1, rng.poisson(10)) / 10) for s in strata[name][:8])
            right[name] += Strata(never[name] + some).onset == found[name]
    assert np.mean(list(right.values())) > 0.97 * 50 and min(right.values()) >= 45


@pytest.mark.parametrize("names", [SMALL, LARGE], ids=["d < 9", "d >= 9"])
@pytest.mark.parametrize("often", [0.003, 0.01, 0.03])
def test_the_curve_covers_the_strata_that_it_did_not_see(often, names):
    strata, lers = leave_out(often, names)
    assert strata >= 0.9 and min(lers.values()) >= 0.9, (strata, lers)


@pytest.mark.parametrize("often", [0.003, 0.01, 0.03])
def test_the_curve_falls_steeply_if_there_are_few_shortest_chains(often):
    """Repetition codes and unrotated surface codes.

    (An earlier version took them for rotated surface codes. Its intervals contained 28 % of the
    strata and 17 % of the logical error rates, and most of the others were far too high.)
    """
    strata, lers = leave_out(often, STEEP)
    assert strata >= 0.95 and min(lers.values()) >= 0.95, (strata, lers)


def test_extrapolations_for_a_surface_code_stay_within_a_factor_of_two():
    """d = 7, from the strata with f >= 0.01 to the logical error rates at p = 1e-3, 1e-4 and 1e-5
    (geometric mean of five runs).
    """
    case, ratios = CASES["surface7"], []
    for n, shots, failures in case["runs"]:
        strata = Strata(
            tuple(
                Stratum(n, k / m, *binomial_interval(k, m), m, k, "sampled")
                for n, m, k in sorted(zip(n, shots, failures))
            )
        )
        start = strata.first_with(0.01)
        curve = strata.direct_from(start).fit([case["onset"]], 1, 0.5)
        measured = [
            Estimate(ler, ler * (1 - 2 * error), ler * (1 + 2 * error), "ladder")
            for ler, error in case["ler"]
        ]
        results = [
            extrapolate(curve, scale * case["rate"], 1, start, m)
            for scale, m in zip((1, 0.1, 0.01), measured)
        ]
        ratios.append([e.ler / m.ler for e, m in zip(results, measured)])
        assert not any("NOT consistent" in e.warnings[-1] for e in results)
    mean = np.exp(np.mean(np.log(ratios), axis=0))
    assert (0.5 < mean).all() and (mean < 2).all()


# The same for 35 circuits that were decoded with BP+OSD. The errors of all but the surface codes
# flip more than two detectors

SURFACE = [name for name in BY_COUNTING if name.startswith("surface")]
OTHERS = [name for name in BY_COUNTING if name not in SURFACE]


def leave_out_counts(often, names, graphlike, distance=True):
    """As `leave_out`, for circuits of which many shots were counted.

    Without the `distance`, the curve may begin anywhere below the first stratum that it is fitted
    to. Also returns the ratio of extrapolated and true logical error rates (geometric mean).
    """
    below, total, ratio = [], [], []
    for name in names:
        case = BY_COUNTING[name]
        strata = Strata(
            tuple(
                Stratum(n, k / m, *binomial_interval(k, m), m, k, "sampled")
                for n, k, m in case["counts"]
            )
        )
        start = strata.first_with(often)
        seen = strata.direct_from(start)
        curve = seen.fit(
            seen.onsets(case["half"] if distance and case["half"] else NO_GRAPH, graphlike),
            1,
            case["saturation"],
            graphlike,
        )
        if n := [s.n for s in strata.strata if s.n < start and s.failures >= 5]:
            f, error = np.array(
                [(strata.best[i].f, 2 / strata.best[i].failures ** 0.5) for i in n]
            ).T
            low, high = curve.interval(np.array(n))
            below.append(np.mean((low <= f * (1 + error)) & (f * (1 - error) <= high)))
        for scale, ler, error in case["ler"]:
            e = extrapolate(curve, scale * case["rate"], 1, start)
            total.append(e.low <= ler * (1 + 2 * error) and ler * (1 - 2 * error) <= e.high)
            ratio.append(np.log(e.ler / ler))
    return np.mean(below), np.mean(total), np.exp(np.mean(ratio))


@pytest.mark.parametrize("often,distance", [(0.003, True), (0.01, False), (0.03, False)])
def test_codes_without_a_graph(often, distance):
    """Bicycle codes, color codes and hypergraph products: f(n) rises faster and faster, and it says
    by itself where it begins.
    """
    strata, lers, ratio = leave_out_counts(often, OTHERS, False, distance)
    assert strata >= 0.9 and lers >= 0.9 and 0.7 < ratio < 1.4, (strata, lers, ratio)


def test_the_curve_depends_on_the_code_and_not_on_the_decoder():
    """Surface codes that are decoded with BP+OSD have the curves of matching.

    What is usual for the other codes would be wrong for them, and a little the other way round.
    """
    for often in (0.003, 0.01, 0.03):
        strata, lers, ratio = leave_out_counts(often, SURFACE, True)
        assert strata >= 0.9 and lers >= 0.9 and 0.8 < ratio < 1.25, (strata, lers, ratio)
    # too high, too low
    assert (
        leave_out_counts(0.03, SURFACE, False)[2] > 1.5
        and leave_out_counts(0.03, OTHERS, True)[2] < 0.9
    )


def test_an_extrapolation_says_what_it_is():
    truth, n = example(), np.array([10, 11, 13, 16, 20])
    failures = np.round(truth.predict(n) * 1000).astype(int)
    curve = ScurveModel(t=T)
    curve.fit(n, failures / 1000, [1000] * len(n), failures)
    e = extrapolate(curve, 2.0, 1, 10)
    assert (
        e.method == "extrapolation"
        and "this is an extrapolation: 100 % of it comes from fewer than 10 faults" in e.warnings[0]
    )
    # that 1 and 2 faults never fail is proven, not assumed: then the interval is narrower
    known = extrapolate(curve, 2.0, 3, 10)
    assert known.ler == e.ler and known.high < e.high and known.low == e.low
    # one fault can fail, but only a special one: then nothing has to be assumed about n = 1
    rate, special = 2.0 * np.exp(-2.0), Stratum(1, 1e-3, 5e-4, 2e-3)
    with_it = extrapolate(curve, 2.0, 1, 10, early=(special, Stratum(T + 1, 1.0, 1.0, 1.0)))
    assert with_it.ler == pytest.approx(e.ler + rate * 1e-3) and with_it.low == pytest.approx(
        e.low + rate * 5e-4
    )
    assert with_it.high == pytest.approx(e.high + rate * (2e-3 - curve.interval(1)[1]))
    assert extrapolate(curve, 2.0, T + 1, T + 1).warnings == (
        "this comes from a fitted curve, though it was fitted to all numbers of faults that matter",
    )
    # it is not known that fewer faults never fail
    for zeros, some in ((1, "1 to 2"), (2, "2")):
        assert T == 2 and extrapolate(curve, 2.0, zeros, T + 1).warnings == (
            f"this comes from a curve that was fitted to 3 faults and more. Failures of {some} faults "
            "are not in it: they count as 0, and only the upper limit allows for them",
        )
    # Special sets that were seen among T faults may need fewer, and nobody looked: then f(1) may be
    # as large as a single fault that always fails makes it.
    unseen = extrapolate(
        curve, 2.0, 1, 10, early=(Stratum(T, 0.3, 0.2, 0.4), Stratum(T + 1, 1.0, 1.0, 1.0))
    )
    assert "Failures of 1 fault were not looked for" in unseen.warnings[0]
    weights = np.exp(-2.0) * 2.0 ** np.arange(T + 1) / [factorial(i) for i in range(T + 1)]
    assert unseen.ler == pytest.approx(e.ler + weights[T] * 0.3) and unseen.high > e.ler + weights[
        1:T
    ] @ (0.4 * np.arange(1, T) / T)


def smallest(source):
    try:
        return (len(source.shortest_graphlike_error(ignore_ungraphlike_errors=True)) + 1) // 2
    except ValueError:
        return NO_GRAPH


def test_half_the_distance_of_a_graph(monkeypatch):
    """It is the one that Stim finds, for codes and for random errors."""
    for name in ("surface/surface5", "color/color5", "square/square3", "toric/toric5"):
        e = experiment(CODES / name, 1e-3)
        assert half_distance(e) == smallest(stim.Circuit(e.text)) < 4
    monkeypatch.setattr(fitting, "BLOCK", 2)
    rng, found = np.random.default_rng(1), []
    for _ in range(60):
        errors = [
            f"error(0.01) {' '.join(f'D{d}' for d in rng.choice(10, k, replace=False))} "
            f"{'L0' * (rng.random() < 0.15)} {'L1' * (rng.random() < 0.1)}"
            for k in rng.choice([1, 2, 2, 2, 3], 14)
        ]
        model = stim.DetectorErrorModel(
            "\n".join([*errors, "detector D9", "logical_observable L1"])
        )
        e = experiment(model)
        if e.sees.all():  # else, a fault can flip fewer detectors for the decoder than for Stim
            assert half_distance(e) == smallest(model)
            found.append(smallest(model))
    assert len(found) > 25 and set(found) == {1, 2, 3, NO_GRAPH}


def generated(task, d, rounds):
    return stim.Circuit.generated(
        task, distance=d, rounds=rounds, after_clifford_depolarization=1e-3
    )


@pytest.mark.parametrize(
    "task,d,rounds",
    [
        ("repetition_code:memory", 5, 3),
        ("repetition_code:memory", 13, 13),
        ("surface_code:rotated_memory_z", 6, 4),
        ("surface_code:unrotated_memory_z", 5, 5),
    ],
)
def test_the_number_of_chains_tells_where_the_curve_begins(task, d, rounds):
    e, n0 = experiment(generated(task, d, rounds)), (d + 1) // 2
    f, error = count_chains(e, [n0])
    truth = min_weight(e, shots=20_000, scales=(0.1,)).strata
    assert next(s.f for s in truth if s.n == n0) == pytest.approx(f, rel=np.expm1(1.96 * error))


def test_when_chains_cannot_be_counted():
    circuit = generated("surface_code:rotated_memory_z", 5, 5)
    f, error = count_chains(experiment(circuit), [3])
    # nobody knows where the curve begins, or there is no time
    assert count_chains(experiment(circuit), [2, 3]) is None
    assert count_chains(experiment(circuit), [3], 0.0) is None
    # another decoder knows more than matching, and nobody knows how much that helps
    better, wider = count_chains(experiment(circuit, decoder="correlated"), [3])
    assert better < f / 2 and wider > 1.5 * error
    # a fault flips more than two detectors, or a qubit leaks
    assert count_chains(experiment(CODES / "square/square3", 1e-3), [2]) is None
    leaks = (
        "R 0 1\nI_ERROR[leak:0.1] 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    assert count_chains(leaking(leaks), [1]) is None


def test_what_is_known_about_the_onset_is_used():
    """f(3) was measured within 2 %, and 4 % more were expected, within 2 %. A curve describes f only
    within 2 %, so the measurement counts half as much as the expected value.
    """
    curve, n = ScurveModel(t=2), [3, 4]
    curve.fit(n, [1e-4, 4e-4], [0, 0], [0, 0], covariance=np.diag([2e-6, 8e-6]) ** 2)
    alone = curve.predict(3)
    curve.fit(
        n,
        [1e-4, 4e-4],
        [0, 0],
        [0, 0],
        covariance=np.diag([2e-6, 8e-6]) ** 2,
        expected=(1.04e-4, 0.02),
    )
    assert alone == pytest.approx(1e-4, rel=0.004)
    assert curve.predict(3) == pytest.approx(1.04 ** (2 / 3) * 1e-4, rel=0.004)


def test_which_codes_are_like_a_graph():
    """Stim splits all errors of the small color codes, too, but matching does not correct them.

    If the decoder is matching, the curve is that of matching in any case.
    """
    for name, decoder, expected in (
        ("surface/surface5", "bposd", True),
        ("toric/toric3", "bposd", True),
        ("color/color3", "bposd", False),
        ("color/color5", "bposd", False),
        ("color/color5", "pymatching", True),
    ):
        assert is_graphlike(experiment(CODES / name, 1e-3, decoder=decoder)) == expected, (
            name,
            decoder,
        )
    assert not is_graphlike(
        experiment(
            SIDNoiseModel(1e-3).apply(bicycle_code(3, 3, "1 + x + y", "1 + y + x^2 y").memory(2))
        )
    )


def test_special_sets_that_were_seen_may_need_fewer_faults():
    """A few sets were seen to fail among 4 faults. If two of these are enough, f(2) and f(3) are
    smaller by the number of pairs, and only the upper limit can allow for that.
    """
    f, shots, rate = ScurveModel(4), 100_000, 0.1
    f.set_params(A=1e-6, drift=0.1)
    n = np.arange(8, 80, 5)
    failures = counts(f.predict(n), shots, 1)
    curve = ScurveModel(4)
    curve.fit(n, failures / shots, np.full(len(n), shots), failures)
    most = 2e-6
    result = extrapolate(curve, rate, zeros=2, start=8, early=[Stratum(4, 1e-6, 5e-7, most)])
    needed = sum(
        np.exp(-rate) * rate**k / factorial(k) * most * comb(k, 2) / comb(4, 2) for k in (2, 3, 4)
    )
    assert needed <= result.high < 1.5 * needed and result.ler < 0.1 * needed
    assert "Failures of 2 to 3 faults were not looked for" in result.warnings[0]


def test_half_the_distance_of_unusual_circuits():
    unseen = "R 0 1\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    assert half_distance(experiment(unseen)) == 1
    # every fault is seen, and no two of them cancel
    assert (
        half_distance(
            experiment("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
        )
        == NO_GRAPH
    )
