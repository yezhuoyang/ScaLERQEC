"""The forms of S-curves: formulas, fits, their errors, and how well they extrapolate to strata that were not sampled."""

from dataclasses import replace
from math import factorial
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.special import comb

from scalerqec.auto import experiment
from scalerqec.QEC import SIDNoiseModel, bicycle_code
from scalerqec.rare.estimate import Estimate, Spectrum, Stratum, binomial_interval
from scalerqec.Stratified import fitting
from scalerqec.Stratified.fitting import NO_GRAPH, Strata, extrapolate, half_distance, is_graphlike
from scalerqec.Stratified.models import IBMScurveModel, ModelFactory, ModelType, OnsetScurveModel, OurScurveModel, ScurveModelBase
from scalerqec.Stratified.models.base import r_squared

from .scurves import BY_COUNTING, CASES

pytestmark = pytest.mark.filterwarnings("error::RuntimeWarning")  # of numpy: division by zero, overflow
CODES = Path(__file__).parents[2] / "stimprograms"
T = 2  # up to two faults never fail
PARAMS = {
    ModelType.ONSET: {"A": 2e-3, "drift": 0.3},
    ModelType.OUR_MODEL: {"alpha": 7.0, "mu": 20.0, "beta": 4.0},
    ModelType.IBM_MODEL: {"f0": 1e-3, "w0": 3.0, "gamma_ibm": 2.5},
}
each = pytest.mark.parametrize("kind", PARAMS, ids=lambda kind: kind.value)


def curve_of(kind, saturation=0.5, t=T):
    curve = ModelFactory.create(kind, t=t, saturation=saturation)
    curve.set_params(**PARAMS[kind])
    return curve


def formula(kind, n, a):
    """f(n) for n > T, written down again."""
    if kind is ModelType.ONSET:
        r = 2.2 / 3**0.5
        return a * (1 + (a / (2e-3 * comb(n, 3) * (n / 3) ** 0.3)) ** r) ** (-1 / r)
    if kind is ModelType.OUR_MODEL:
        return a / (1 + np.exp(-(n - 20.0) / 7.0 + 4.0 / np.sqrt(n - T)))
    return a * (1 - np.exp(-1e-3 * (n / 3) ** 2.5 / a))


def counts(f, shots, seed=0):
    return np.random.default_rng(seed).binomial(shots, f)


# Formulas


@each
@pytest.mark.parametrize("a", [0.5, 0.75])
def test_formulas(kind, a):
    curve, n = curve_of(kind, a), np.arange(3, 200)
    np.testing.assert_allclose(curve.predict(n), formula(kind, n, a), rtol=1e-12)
    assert (curve.predict(np.arange(T + 1)) == 0).all()  # up to t faults never fail
    assert (np.diff(curve.predict(n)) >= 0).all() and curve.predict(5000) == pytest.approx(a)
    assert isinstance(curve.predict(5), float) and curve.predict(5) == pytest.approx(curve.predict(np.array([5]))[0])


@pytest.mark.parametrize("n0,more", [(1, 0), (2, 0), (4, 0.1), (9, 0.6)])
def test_the_onset_form_of_other_codes(n0, more):
    """If n0 > 3, it rises faster than the number of sets of n0 faults: by the power 0.1 (n0 - 3), from exp(0.15) n0 on. For codes without a
    graph, this power grows by 0.55 per unit of log n, in small steps."""
    curve, n, r = curve_of(ModelType.ONSET, t=n0 - 1), np.arange(n0, 300), 2.2 / n0**0.5
    g = 2e-3 * comb(n, n0) * (n / n0) ** 0.3 * np.maximum(1, n / n0 / np.exp(0.15)) ** more
    np.testing.assert_allclose(curve.predict(n), 0.5 * (1 + (0.5 / g) ** r) ** (-1 / r), rtol=1e-12)
    curve, r, x = ModelFactory.create(ModelType.ONSET, t=n0 - 1, saturation=0.75, graphlike=False), 3.2 / n0**0.5, np.log(n / n0)
    curve.set_params(A=2e-3, drift=0.3)
    rise = sum(0.55 * 0.15 * np.maximum(x - 0.15 * j, 0) for j in range(1, 41))
    g = 2e-3 * comb(n, n0) * np.exp(0.3 * x + rise)
    np.testing.assert_allclose(curve.predict(n), 0.75 * (1 + (0.75 / g) ** r) ** (-1 / r), rtol=1e-12)
    assert np.abs(rise - 0.55 * x * (x - 0.15) / 2).max() < 0.003


@pytest.mark.parametrize("graphlike,drift,bend", [(True, 0.15, 0.04 * 5), (False, 0.7, 0.7)])
def test_the_spread_of_the_drift_between_circuits(graphlike, drift, bend):
    """Only f(4) is known. Then the interval of the others comes from the drift, which is usually 0 +- `drift` in the beginning, and changes by 0 +- `bend` per unit of log n."""
    curve, n = OnsetScurveModel(t=3, graphlike=graphlike), np.array([8, 20, 60])
    curve.fit([4, 4], [1e-12, 1e-12], [0, 0], [0, 0], covariance=np.zeros((2, 2)))
    assert curve.is_fitted and curve.predict(4) == pytest.approx(1e-12, rel=1e-3)
    x, spread = np.log(n / 4), np.log(np.divide(*curve.interval(n)[::-1])) / 2 / 1.96
    changes = sum(0.15 * np.maximum(x - 0.15 * j, 0) ** 2 for j in range(1, 41))
    np.testing.assert_allclose(spread, np.sqrt(0.02**2 / 2 + (drift * x) ** 2 + bend**2 * changes), rtol=0.1)


@each
def test_the_transformed_curve(kind):
    curve, n = curve_of(kind), np.array([3, 5, 10, 20])
    np.testing.assert_allclose(curve.transform(curve.predict(n)), curve.linear_prediction(n), rtol=1e-9)
    np.testing.assert_allclose(curve.inverse_transform(curve.linear_prediction(n)), curve.predict(n), rtol=1e-9)
    assert curve.linear_prediction(T) == np.inf and curve.transform(0.25) == pytest.approx(0)  # half of the saturation
    assert isinstance(curve.transform(0.1), float) and isinstance(curve.inverse_transform(1.0), float)


@each
def test_parameters_by_hand(kind):
    curve, before = curve_of(kind), PARAMS[kind]
    f = curve.predict(9)
    curve.set_params(**before)  # a second time changes nothing (TB-15: it did)
    assert curve.get_params() == pytest.approx(before) and curve.predict(9) == f
    first = curve.param_names[0]
    curve.set_params(**{first: 2 * before[first]})
    assert curve.get_params() == pytest.approx(before | {first: 2 * before[first]}) and curve.predict(9) != f
    for wrong in ({first: -1.0}, {first: np.nan}, {"unknown": 1.0}):
        with pytest.raises(ValueError):
            curve.set_params(**wrong)
        assert curve.get_params()[first] == 2 * before[first]  # nothing was changed
    assert not curve.is_fitted
    with pytest.raises(RuntimeError, match="without a fit"):
        curve.interval(5)


def test_the_linear_parameters_of_the_published_form():
    curve = curve_of(ModelType.OUR_MODEL)
    linear = curve.get_internal_params()
    n = np.array([3, 7, 30])
    np.testing.assert_allclose(linear["a"] * n + linear["b"] + linear["c"] / np.sqrt(n - T), curve.linear_prediction(n))
    other = OurScurveModel(t=T)
    other.set_internal_params(**linear)
    assert other.get_params() == pytest.approx(curve.get_params())


def test_factory():
    curves = ModelFactory.create_all(t=4, gamma=0.3)
    assert {type(c) for c in curves.values()} == {OnsetScurveModel, OurScurveModel, IBMScurveModel}
    assert list(curves) == ModelFactory.available_models() == list(ModelType)
    assert all(isinstance(c, ScurveModelBase) and (c.t, c.gamma, c.saturation) == (4, 0.3, 0.5) for c in curves.values())
    assert curves[ModelType.IBM_MODEL].get_onset_weight() == curves[ModelType.ONSET].get_onset_weight() == 5
    with pytest.raises(ValueError, match="unknown model type"):
        ModelFactory.create("a parabola")


def test_another_class_for_a_type(monkeypatch):
    class Mine(OnsetScurveModel):
        name = "Mine"

    monkeypatch.setattr(ModelFactory, "_registry", ModelFactory._registry.copy())
    ModelFactory.register(ModelType.ONSET, Mine)
    assert ModelFactory.create(ModelType.ONSET).name == "Mine"


@each
def test_the_sweet_spot_moves_down_with_gamma(kind):
    curve, spots = curve_of(kind), []
    for gamma in (0.05, 0.2, 1, 5):
        curve.gamma = gamma
        spots.append(curve.calculate_sweet_spot())
    assert spots == sorted(spots, reverse=True) and T < spots[-1] <= spots[0] <= 60


def test_the_sweet_spot_of_the_onset_form_is_where_one_shot_in_a_hundred_fails():
    curve = OnsetScurveModel(t=T, gamma=1)
    curve.set_params(**PARAMS[ModelType.ONSET])
    n = curve.calculate_sweet_spot()
    assert curve.predict(n - 1) < 0.01 <= curve.predict(n)


def test_r_squared():
    assert r_squared([1, 2, 3], [1, 2, 3]) == 1 and r_squared([1, 2, 3], [2, 2, 2]) == 0
    assert r_squared([1, 2, 3], [3, 2, 1]) == -3 and r_squared([1, 2, 3], [3, 2, 1], clip=True) == 0
    assert r_squared([2, 2], [2, 2]) == 1 and r_squared([2, 2], [2, 3]) == 0
    with pytest.raises(ValueError):
        r_squared([1, 2], [1])


# Fits


@each
def test_a_fit_finds_the_curve_behind_the_data(kind):
    truth, curve, n = curve_of(kind), ModelFactory.create(kind, t=T), np.arange(1, 60, 2)
    shots = np.full(len(n), 10**12)  # SC-30: from 400,000 on, the old fit overflowed
    failures = np.round(truth.predict(n) * shots).astype(np.int64)
    curve.fit(n, failures / shots, shots, failures)
    assert curve.is_fitted and curve.misfit == 1 and curve.r_squared > 0.9999
    every = np.arange(3, 100)
    np.testing.assert_allclose(curve.predict(every), truth.predict(every), rtol=0.03)
    if kind is not ModelType.ONSET:
        assert curve.get_params() == pytest.approx(truth.get_params(), rel=0.02)
    low, high = curve.interval(every)
    assert (low <= truth.predict(every)).all() and (truth.predict(every) <= high).all()
    assert (high[:5] > 1.01 * low[:5]).all()  # no form is exactly right, however many shots there are


@each
def test_the_errors_of_a_fit(kind):
    """The interval of the curve covers the truth in 95 % of the cases, and it is not much too wide."""
    truth, n, shots = curve_of(kind), np.arange(6, 30, 3), 1000
    f, inside, width = truth.predict(n), [], []
    for seed in range(100):
        curve, failures = ModelFactory.create(kind, t=T), counts(f, shots, seed)
        curve.fit(n, failures / shots, np.full(len(n), shots), failures)
        low, high = curve.interval(n)
        inside.append((low <= f) & (f <= high))
        width.append(np.log(high / low))
    assert np.mean(inside) >= 0.92
    alone = np.mean([np.log(np.divide(*binomial_interval(int(k), shots)[::-1])) for k in shots * f])  # of the strata one by one
    assert np.mean(width) < alone  # so the curve combines them


@each
def test_data_that_scatter_widen_the_interval(kind):
    """If the strata miss the curve by more than their errors allow, the errors of the curve grow by the same factor."""
    truth, n, shots, width, misfit = curve_of(kind), np.arange(5, 26, 2), 10**6, [], []
    for wobble in (0, 0.1):
        curve, f = ModelFactory.create(kind, t=T), truth.predict(n) * (1 + wobble * (-1.0) ** np.arange(len(n)))
        curve.fit(n, f, np.full(len(n), shots), np.round(f * shots).astype(int))
        width.append(np.log(np.divide(*curve.interval(9)[::-1])))
        misfit.append(curve.misfit)
    assert misfit[0] == 1 and misfit[1] > 3 and width[1] == pytest.approx(misfit[1] * width[0], rel=0.15)


def test_precise_strata_count_more_than_vague_ones():
    """SC-30: the first version gave the same weight to 1 failure in 10 shots as to 10,000 in 10^6."""
    truth, n = curve_of(ModelType.ONSET), np.array([4, 6, 9, 12, 16])
    shots = np.array([10**6, 10, 10**6, 10, 10**6])
    failures = np.round(truth.predict(n) * shots).astype(int)
    failures[[1, 3]] = 4, 1  # far off, but only 10 shots
    curve = OnsetScurveModel(t=T)
    curve.fit(n, failures / shots, shots, failures)
    np.testing.assert_allclose(curve.predict(n), truth.predict(n), rtol=0.05)


def test_strata_near_saturation_do_not_count_too_much():
    """The data saturate faster than the form allows, by up to 3 % of f. No form is better than that, so this is no reason to distrust the fit or to bend it where failures are rare."""

    class Other(OnsetScurveModel):
        _softness = 1.4 * 2.2 / 3**0.5

    truth, curve = Other(t=T, saturation=1 - 2**-12), OnsetScurveModel(t=T, saturation=1 - 2**-12)
    n, shots = np.array([7, 9, 12, 15, 20, 26, 34, 45, 60]), 10**5
    failures = np.round(truth.predict(n) * shots).astype(int)
    curve.fit(n, failures / shots, np.full(len(n), shots), failures)
    assert failures[0] < 0.04 * shots and failures[-1] > 0.99 * shots and curve.misfit < 1.3
    np.testing.assert_allclose(curve.predict(np.arange(3, 8)), truth.predict(np.arange(3, 8)), rtol=0.15)


@pytest.mark.parametrize("graphlike", [True, False])
def test_the_onsets_are_weighed_by_their_probability(graphlike):
    """That is the probability of the data, averaged over all curves with this onset that are usual for such circuits. Here, this
    integral over 42 parameters is computed by sampling."""
    n, shots, likelihood = np.array([6, 8, 11, 15, 20, 27, 36]), 3000, []
    truth = OnsetScurveModel(t=T, saturation=0.75, graphlike=graphlike)
    truth.set_params(A=1e-3, drift=0.3)
    failures = counts(truth.predict(n), shots, 3)
    for t in range(5):
        curve = OnsetScurveModel(t=t, saturation=0.75, graphlike=graphlike)
        curve.fit(n, failures / shots, np.full(len(n), shots), failures)
        design, offset = curve._design(n.astype(float))
        values, vectors = np.linalg.eigh(curve._cov / curve.misfit**2)
        noise = np.random.default_rng(1).standard_normal((4000, len(values)))
        beta, f, known = curve._beta + noise * np.sqrt(values) @ vectors.T, curve.predict(n), curve._stiffness(len(values))
        chi2 = ((failures / shots - curve._failing(beta @ design.T + offset)) ** 2 / ((0.02 * f) ** 2 + f * (1 - f) / shots)).sum(axis=1)
        log = (np.log(known[1:]).sum() + np.log(values).sum() + (noise**2).sum(axis=1) - chi2 - beta**2 @ known) / 2
        likelihood.append(np.exp(log).mean())
        assert curve.evidence == pytest.approx(np.log(likelihood[-1]), abs=0.25)
    strata = Strata(tuple(Stratum(int(i), k / shots, *binomial_interval(int(k), shots), shots, int(k), "sampled") for i, k in zip(n, failures)))
    curve = strata.fit(ModelType.ONSET, [1, 2, 3, 4, 5], 1, 0.75, graphlike)
    found = np.mean(curve.curves(np.arange(1, 6)) > 0, axis=0)  # the curves that begin with so many faults, or fewer
    np.testing.assert_allclose(found, np.cumsum(likelihood) / sum(likelihood), atol=0.03)
    assert curve.t == T and len(curve.rivals) == (0 if graphlike else 3)


def test_which_onsets_are_tried():
    """If the strata do not tell where the curve begins, it may be anywhere between the last f(n) = 0 and the first failures, but not after
    half the distance. For codes that are like a graph, it is there."""
    truth, shots = OnsetScurveModel(t=3), 1000
    truth.set_params(A=1e-4, drift=0.0)
    never, special = (Stratum(0, 0.0, 0.0, 0.0), Stratum(1, 0.0, 0.0, 0.0)), Stratum(2, 1e-9, 1e-9, 1e-9, source="exact")
    n = np.arange(9, 40, 3)
    counted = tuple(Stratum(int(i), k / shots, *binomial_interval(int(k), shots), shots, int(k), "sampled") for i, k in zip(n, counts(truth.predict(n), shots)))
    strata = Strata(never + counted)
    assert strata.onset is None and not strata.alone
    assert strata.onsets(4, True) == [4] and strata.onsets(12, True) == [9] and strata.onsets(4, False) == [2, 3, 4]
    assert strata.onsets(NO_GRAPH, True) == strata.onsets(12, False) == list(range(2, 10))
    more = Strata((*never, special, *counted))  # two faults can fail. But is this the beginning of the curve, or a rare exception?
    assert more.onset is None and more.alone
    assert more.onsets(4, True) == [2, 3, 4] and more.onsets(NO_GRAPH, False) == list(range(2, 10))
    curve, same = (s.fit(ModelType.ONSET, [2, 3, 4, 5, 6], 1, 0.5, False) for s in (strata, more))
    assert curve.t == 3 and [c.t for c in curve.rivals] == [2, 1, 4]  # the most likely ones come first
    assert [(c.t, c.evidence) for c in same.rivals] == [(c.t, c.evidence) for c in curve.rivals]  # all onsets are judged by the same strata, without f(2)


def test_a_gap_after_a_few_special_sets():
    """One fault can fail, but only a special one: the next strata would not rise so fast otherwise. The curve begins later, and only the distance may tell where."""
    counted = [Stratum(n, k / 1000, *binomial_interval(k, 1000), 1000, k, "sampled") for n, k in ((4, 2), (5, 6), (7, 40))]
    strata = Strata((Stratum(0, 0, 0, 0, source="enumerated"), Stratum(1, 1e-6, 1e-6, 1e-6, source="enumerated"), *counted))
    assert strata.bounds == (2, 4) and strata.onset is None and not strata.alone
    assert strata.onsets(3, True) == [3] and strata.onsets(6, True) == [4] and strata.onsets(1, True) == [2]
    assert strata.onsets(3, False) == [2, 3] and strata.onsets(NO_GRAPH, True) == [2, 3, 4]
    known = Strata((*strata.strata, *(Stratum(n, x, x, x, source="enumerated") for n, x in ((2, 2e-6), (3, 5e-4)))))
    assert known.bounds == (3, 3) and known.onset == 3 and known.onsets(4, True) == [3]


def test_many_strata_are_thinned_out(monkeypatch):
    """A shot can have thousands of faults. A fit takes 200 strata: all of the first ones, and fewer and fewer of the others."""
    truth, n, shots, used = curve_of(ModelType.ONSET), np.arange(2001), 2000, []
    strata = Strata(tuple(Stratum(int(i), k / shots, *binomial_interval(int(k), shots), shots, int(k), "sampled") for i, k in zip(n, counts(truth.predict(n), shots))))
    fit = OnsetScurveModel.fit
    monkeypatch.setattr(OnsetScurveModel, "fit", lambda self, weights, *args, **options: (used.extend(weights), fit(self, weights, *args, **options)))
    curve = strata.fit(ModelType.ONSET, [3], 1, 0.5)
    assert len(used) < 200 and used[:20] == list(range(20)) and used[-1] == 2000
    np.testing.assert_allclose(curve.predict(n[5:]), truth.predict(n[5:]), rtol=0.1)


def test_strata_without_failures_are_data_too():
    """SC-09: they mean "fewer than about 3 in so many", neither zero nor nothing."""
    truth, n, shots = curve_of(ModelType.ONSET), np.array([4, 7, 11]), np.array([200, 1000, 1000])
    failures = np.round(truth.predict(n) * shots).astype(int)
    with_zero, without = OnsetScurveModel(t=T), OnsetScurveModel(t=T)
    failures[0] = 0  # where 1.7 are expected
    with_zero.fit(n, failures / shots, shots, failures)
    without.fit(n[1:], failures[1:] / shots[1:], shots[1:], failures[1:])
    assert 0 < with_zero.predict(4) < without.predict(4)
    assert with_zero.interval(4)[1] < without.interval(4)[1]


@each
def test_strata_that_were_not_measured_by_counting(kind):
    """Their errors come as a covariance matrix. They are worth as much as counts with the same errors."""
    truth, n = curve_of(kind), np.arange(4, 13, 2)  # below saturation: there, such strata are not used
    f, shots = truth.predict(n), 10**5
    counted, other = ModelFactory.create(kind, t=T), ModelFactory.create(kind, t=T)
    counted.fit(n, f, np.full(len(n), shots), np.round(f * shots).astype(int))
    nothing = np.zeros(len(n), int)
    other.fit(n, f, nothing, nothing, covariance=np.diag(f * (1 - f) / shots))
    np.testing.assert_allclose(other.predict(n), counted.predict(n), rtol=2e-3)
    np.testing.assert_allclose(other.interval(n), counted.interval(n), rtol=5e-3)


def test_a_method_that_saw_few_failures_is_trusted_less():
    """The ladder says what one more failure would have added to f(n). That belongs to the errors, even if the failures that it saw agree with each other."""
    f, width = curve_of(ModelType.ONSET).predict(np.arange(12)), []
    for more in (0 * f, 0.3 * f):
        strata = tuple(Stratum(n, float(x), 0.98 * float(x), 1.02 * float(x), source="ladder") for n, x in enumerate(f))
        curve = Strata(strata, Spectrum(1.0, f, np.diag((0.01 * f) ** 2), more)).fit(ModelType.ONSET, [3], 1, 0.5)
        width.append(np.log(np.divide(*curve.interval(5)[::-1])))
    assert width[1] > 5 * width[0]


@each
def test_too_few_data_give_no_curve(kind):
    """SC-23 and SC-28: this is said by `is_fitted`, and nothing is left of an earlier fit."""
    curve, truth, n = ModelFactory.create(kind, t=T), curve_of(kind), np.array([5, 9, 14, 20])
    f = truth.predict(n)
    curve.fit(n, f, [1000] * 4, np.round(1000 * f).astype(int))
    assert curve.is_fitted and curve.r_squared > 0.9
    for failures in ([0, 0, 0, 0], [500, 500, 500, 500], [0, 0, 0, 2], [40, 495, 480, 505], [380, 420, 450, 505]):  # 480 of 1000 could as well be saturation
        curve.fit(n, np.array(failures) / 1000, [1000] * 4, failures)
        assert not curve.is_fitted and curve.r_squared == 0
    curve.fit([], [], [], [])
    assert not curve.is_fitted
    with pytest.raises(ValueError, match="the same length"):
        curve.fit([5, 9], [0.1], [10, 10], [1, 2])


def test_the_published_form_only_accepts_rising_curves():
    n, shots = np.array([5, 10, 15, 20]), np.full(4, 1000)
    curve = OurScurveModel(t=T)
    curve.fit(n, [0.4, 0.3, 0.2, 0.1], shots, [400, 300, 200, 100])
    assert not curve.is_fitted and curve.get_params() == OurScurveModel(t=T).get_params()
    convex = 0.5 / (1 + np.exp(-(n - 12) / 3 - 2 / np.sqrt(n - T)))  # with beta = -2
    curve.fit(n, convex, shots, np.round(1000 * convex).astype(int))
    assert curve.is_fitted and curve.get_params()["beta"] == 0


@pytest.mark.parametrize("seed", range(3))
def test_data_that_are_no_curve_at_all(seed):
    """Random numbers instead of f(n). Then there is no curve, or one with finite numbers, and no error."""
    rng, fitted = np.random.default_rng(seed), 0
    for _ in range(20):
        size, a = int(rng.integers(1, 14)), float(rng.choice([0.5, 1 - 2**-12]))
        n, shots = np.sort(rng.choice(60, size, replace=False)), (10 ** rng.uniform(0, 9, size)).astype(np.int64)
        f = rng.uniform(0, 1, size) if rng.random() < 0.5 else 10 ** rng.uniform(-12, 0, size)
        failures, other = rng.binomial(shots, f), rng.random(size) < 0.3  # `other`: not measured by counting
        covariance = np.outer(other * f, other * f) * 0.1 + np.diag(other * f**2 * 0.01)
        for kind in PARAMS:
            curve = ModelFactory.create(kind, t=int(rng.integers(0, 6)), saturation=a)
            before = curve.get_params()
            curve.fit(n, np.where(other, f, failures / shots), np.where(other, 0, shots), np.where(other, 0, failures), covariance=covariance)
            if curve.is_fitted:
                fitted += 1
                assert np.isfinite([*curve.interval(n), curve.predict(n)]).all() and curve.calculate_sweet_spot() > curve.t
            else:
                assert curve.get_params() == before
    assert 10 < fitted < 50


def test_a_fit_that_does_not_converge_is_no_fit():
    """These shots fail more often than with random guessing, f = 1/2."""
    for kind, n, failures in (
        (ModelType.ONSET, [11, 15, 25], [53, 150, 662]),
        (ModelType.IBM_MODEL, [11, 15, 25], [53, 150, 662]),
        (ModelType.OUR_MODEL, [2, 6, 10, 18], [93, 36, 35, 767]),
    ):
        curve = ModelFactory.create(kind)
        curve.fit(n, np.array(failures) / 1000, [1000] * len(n), failures)
        assert not curve.is_fitted


# Extrapolation: 29 circuits, described in scurves.py

LARGE = [name for name in CASES if name.endswith(("9", "11", "13", "15", "17"))]
SMALL = [name for name in CASES if name not in LARGE]


def leave_out(kind, often, names):
    """Fit only strata in which at least a fraction `often` of the shots fails, and compare with those below, which are
    known from long runs of other methods. Returns how often the 95 % intervals of the curve contain f(n), and how
    often those of the logical error rate at 1, 0.1 and 0.01 times the noise contain that."""
    below, total = {}, {}
    for name in names:
        case = CASES[name]
        known = np.array(case["strata"]).reshape(-1, 4)  # n, f, and its 95 % interval
        for n, shots, failures in case["runs"][:3] or simulated(name, known, often):
            strata = Strata(tuple(Stratum(n, k / m, *binomial_interval(k, m), m, k, "sampled") for n, m, k in sorted(zip(n, shots, failures))))
            start = strata.first_with(often)
            curve = strata.direct_from(start).fit(kind, [case["onset"]], 1, 0.5)
            if not curve.is_fitted:
                continue
            n, f, low, high = known[(known[:, 0] < start) & (known[:, 1] > 0) & (known[:, 3] < 1.6 * known[:, 2])].T
            least, most = curve.interval(n)
            error = np.sqrt(high / low)
            below.setdefault(name, []).extend((least <= f * error) & (f / error <= most))
            for scale, (ler, rel_err) in zip((1, 0.1, 0.01), case["ler"]):
                if rel_err > 0.3:
                    continue
                e = extrapolate(curve, scale * case["rate"], 1, start)
                total.setdefault((name, scale), []).append(e.low <= ler * (1 + 2 * rel_err) and ler * (1 - 2 * rel_err) <= e.high)
    return np.mean([np.mean(x) for x in below.values() if x]), {s: np.mean([np.mean(x) for (_, scale), x in total.items() if scale == s]) for s in (1, 0.1, 0.01)}


def simulated(name, known, often):
    """Three runs from known f(n), for the circuits without stored ones."""
    rng, use = np.random.default_rng(len(name)), known[known[:, 1] >= often]
    if len(use) < 2:
        return
    for _ in range(3):
        shots = np.minimum(3000 / use[:, 1], 1e7).astype(int)
        yield use[:, 0].astype(int).tolist(), shots.tolist(), rng.binomial(shots, use[:, 1]).tolist()


def test_where_the_curves_begin():
    """With the smallest number of faults that can fail, or later if only a few special sets of so many do."""
    strata = {name: tuple(Stratum(int(n), *f) for n, *f in case["strata"]) for name, case in CASES.items() if case["strata"]}
    never = {name: tuple(Stratum(n, 0.0, 0.0, 0.0) for n in range(some[0].n)) for name, some in strata.items()}
    found = {name: Strata(never[name] + some).onset for name, some in strata.items()}
    assert found == {name: CASES[name]["onset"] for name in found} and len(found) == 28
    first = {name: CASES[name]["strata"][0][0] for name in found}
    assert sum(first[name] < found[name] for name in found) == 16
    # If it is not known that fewer faults never fail, failures with them may have been missed, unless even the first strata are too small for the curve.
    assert {name: Strata(some).onset for name, some in strata.items()} == {name: n0 if first[name] < n0 or n0 == 1 else None for name, n0 in found.items()}
    few = {name: Strata(never[name] + some[:2]).onset for name, some in strata.items()}  # two strata must do if there are no more
    assert [name for name in found if few[name] != found[name]] == ["SID-13"]
    rng, right = np.random.default_rng(1), {name: 0 for name in found if name != "SID-13"}  # its f(6) is not known well enough
    for name in right:
        for _ in range(50):  # with ten failures in every stratum, give or take three
            some = tuple(replace(s, f=s.f * max(1, rng.poisson(10)) / 10) for s in strata[name][:8])
            right[name] += Strata(never[name] + some).onset == found[name]
    assert np.mean(list(right.values())) > 0.97 * 50 and min(right.values()) >= 45


@pytest.mark.parametrize("names", [SMALL, LARGE], ids=["d < 9", "d >= 9"])
@pytest.mark.parametrize("often", [0.003, 0.01, 0.03])
def test_the_onset_form_covers_the_strata_that_it_did_not_see(often, names):
    strata, lers = leave_out(ModelType.ONSET, often, names)
    assert strata >= 0.9 and min(lers.values()) >= 0.9, (strata, lers)


@pytest.mark.parametrize("kind", [ModelType.OUR_MODEL, ModelType.IBM_MODEL], ids=lambda kind: kind.value)
def test_the_older_forms_do_not(kind):
    """SC-01: this is why nothing is extrapolated any more. It also shows that the test above can fail."""
    assert leave_out(kind, 0.03, LARGE)[0] < 0.85


def test_the_published_form_misses_the_logical_error_rate_by_large_factors():
    """SC-01: for a surface code with d = 7, the paper's extrapolation from f >= 0.01 keeps about 45 % of the logical error
    rate at p = 1e-3, 1.3 % at 1e-4 and 0.06 % at 1e-5 (geometric mean of five runs). The onset form stays within a factor
    of 2. The result says how little it is worth: by a very wide interval, or by a warning if it knows the measured value."""
    case = CASES["surface7"]
    found, width, wrong = ({kind: [] for kind in (ModelType.OUR_MODEL, ModelType.ONSET, ModelType.IBM_MODEL)} for _ in range(3))
    for n, shots, failures in case["runs"]:
        strata = Strata(tuple(Stratum(n, k / m, *binomial_interval(k, m), m, k, "sampled") for n, m, k in sorted(zip(n, shots, failures))))
        start = strata.first_with(0.01)
        for kind, ratios in found.items():
            curve = strata.direct_from(start).fit(kind, [case["onset"]], 1, 0.5)
            measured = [Estimate(ler, ler * (1 - 2 * error), ler * (1 + 2 * error), "ladder") for ler, error in case["ler"]]
            results = [extrapolate(curve, scale * case["rate"], 1, start, m) for scale, m in zip((1, 0.1, 0.01), measured)]
            ratios.append([e.ler / m.ler for e, m in zip(results, measured)])
            width[kind].append([e.high / e.low for e in results])
            wrong[kind] += ["it is NOT consistent with the measured value" in e.warnings[-1] for e in results]
    old, new, power_law = (np.exp(np.mean(np.log(ratios), axis=0)) for ratios in found.values())
    assert (old < [0.7, 0.05, 0.01]).all() and (0.5 < new).all() and (new < 2).all() and power_law[2] > 3
    assert (np.median(width[ModelType.OUR_MODEL], axis=0) > 1 / old).all()
    assert not any(wrong[ModelType.ONSET]) and any(wrong[ModelType.IBM_MODEL])


# The same for 35 circuits that were decoded with BP+OSD. The errors of all but the surface codes flip more than two detectors

SURFACE = [name for name in BY_COUNTING if name.startswith("surface")]
OTHERS = [name for name in BY_COUNTING if name not in SURFACE]


def leave_out_counts(often, names, graphlike, distance=True):
    """As `leave_out`, for circuits of which many shots were counted. Without the `distance`, the curve may begin anywhere below the first
    stratum that it is fitted to. Also returns the ratio of extrapolated and true logical error rates (geometric mean)."""
    below, total, ratio = [], [], []
    for name in names:
        case = BY_COUNTING[name]
        strata = Strata(tuple(Stratum(n, k / m, *binomial_interval(k, m), m, k, "sampled") for n, k, m in case["counts"]))
        start = strata.first_with(often)
        seen = strata.direct_from(start)
        curve = seen.fit(ModelType.ONSET, seen.onsets(case["half"] if distance and case["half"] else NO_GRAPH, graphlike), 1, case["saturation"], graphlike)
        if n := [s.n for s in strata.strata if s.n < start and s.failures >= 5]:
            f, error = np.array([(strata.best[i].f, 2 / strata.best[i].failures ** 0.5) for i in n]).T
            low, high = curve.interval(np.array(n))
            below.append(np.mean((low <= f * (1 + error)) & (f * (1 - error) <= high)))
        for scale, ler, error in case["ler"]:
            e = extrapolate(curve, scale * case["rate"], 1, start)
            total.append(e.low <= ler * (1 + 2 * error) and ler * (1 - 2 * error) <= e.high)
            ratio.append(np.log(e.ler / ler))
    return np.mean(below), np.mean(total), np.exp(np.mean(ratio))


@pytest.mark.parametrize("often,distance", [(0.003, True), (0.01, False), (0.03, False)])
def test_codes_without_a_graph(often, distance):
    """Bicycle codes, color codes and hypergraph products: f(n) rises faster and faster, and it says by itself where it begins."""
    strata, lers, ratio = leave_out_counts(often, OTHERS, False, distance)
    assert strata >= 0.9 and lers >= 0.9 and 0.7 < ratio < 1.4, (strata, lers, ratio)


def test_the_curve_depends_on_the_code_and_not_on_the_decoder():
    """Surface codes that are decoded with BP+OSD have the curves of matching. What is usual for the other codes would be wrong for them, and the other way round."""
    for often in (0.003, 0.01, 0.03):
        strata, lers, ratio = leave_out_counts(often, SURFACE, True)
        assert strata >= 0.9 and lers >= 0.9 and 0.8 < ratio < 1.25, (strata, lers, ratio)
    assert leave_out_counts(0.03, SURFACE, False)[2] > 1.5 and leave_out_counts(0.03, OTHERS, True)[2] < 0.75  # too high, too low


def test_an_extrapolation_says_what_it_is():
    truth, n = curve_of(ModelType.ONSET), np.array([10, 11, 13, 16, 20])
    failures = np.round(truth.predict(n) * 1000).astype(int)
    curve = OnsetScurveModel(t=T)
    curve.fit(n, failures / 1000, [1000] * len(n), failures)
    e = extrapolate(curve, 2.0, 1, 10)
    assert e.method == "extrapolation" and "this is an extrapolation: 100 % of it comes from fewer than 10 faults" in e.warnings[0]
    known = extrapolate(curve, 2.0, 3, 10)  # that 1 and 2 faults never fail is proven, not assumed: then the interval is narrower
    assert known.ler == e.ler and known.high < e.high and known.low == e.low
    rate, special = 2.0 * np.exp(-2.0), Stratum(1, 1e-3, 5e-4, 2e-3)  # one fault can fail, but only a special one: then nothing has to be assumed about n = 1
    with_it = extrapolate(curve, 2.0, 1, 10, early=(special, Stratum(T + 1, 1.0, 1.0, 1.0)))
    assert with_it.ler == pytest.approx(e.ler + rate * 1e-3) and with_it.low == pytest.approx(e.low + rate * 5e-4)
    assert with_it.high == pytest.approx(e.high + rate * (2e-3 - curve.interval(1)[1]))
    assert extrapolate(curve, 2.0, 1, T + 1).warnings == ("this comes from a fitted curve, though it was fitted to all numbers of faults that matter",)
    # Special sets that were seen among T faults may need fewer, and nobody looked: then f(1) may be as large as a single fault that always fails makes it.
    unseen = extrapolate(curve, 2.0, 1, 10, early=(Stratum(T, 0.3, 0.2, 0.4), Stratum(T + 1, 1.0, 1.0, 1.0)))
    assert f"Failures of 1 to {T - 1} faults were not looked for" in unseen.warnings[0]
    weights = np.exp(-2.0) * 2.0 ** np.arange(T + 1) / [factorial(i) for i in range(T + 1)]
    assert unseen.ler == pytest.approx(e.ler + weights[T] * 0.3) and unseen.high > e.ler + weights[1:T] @ (0.4 * np.arange(1, T) / T)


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
        errors = [f"error(0.01) {' '.join(f'D{d}' for d in rng.choice(10, k, replace=False))} {'L0' * (rng.random() < 0.15)} {'L1' * (rng.random() < 0.1)}" for k in rng.choice([1, 2, 2, 2, 3], 14)]
        model = stim.DetectorErrorModel("\n".join([*errors, "detector D9", "logical_observable L1"]))
        e = experiment(model)
        if e.sees.all():  # else, a fault can flip fewer detectors for the decoder than for Stim
            assert half_distance(e) == smallest(model)
            found.append(smallest(model))
    assert len(found) > 25 and set(found) == {1, 2, 3, NO_GRAPH}


def test_which_codes_are_like_a_graph():
    """Stim splits all errors of the small color codes, too, but matching does not correct them. If the decoder is matching, the curve is that of matching in any case."""
    for name, decoder, expected in (("surface/surface5", "bposd", True), ("toric/toric3", "bposd", True), ("color/color3", "bposd", False), ("color/color5", "bposd", False), ("color/color5", "pymatching", True)):
        assert is_graphlike(experiment(CODES / name, 1e-3, decoder=decoder)) == expected, (name, decoder)
    assert not is_graphlike(experiment(SIDNoiseModel(1e-3).apply(bicycle_code(3, 3, "1 + x + y", "1 + y + x^2 y").memory(2))))


def test_half_the_distance_of_unusual_circuits():
    unseen = "R 0 1\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    assert half_distance(experiment(unseen)) == 1
    assert half_distance(experiment("R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")) == NO_GRAPH  # every fault is seen, and no two of them cancel
