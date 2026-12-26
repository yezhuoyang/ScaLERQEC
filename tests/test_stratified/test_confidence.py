"""Intervals from bounded observations.

Their coverage is calculated exactly: the probability of all outcomes is added up.
"""

import itertools
import math

import numpy as np
import pytest
from scipy.stats import binom, multinomial

from scalerqec.Stratified import GeneralNoiseProfile, LinearNoiseModel
from scalerqec.Stratified.confidence import (
    ROUNDING,
    bounded_empirical_interval,
    bounded_interval,
    bounded_kl_interval,
)
from scalerqec.Stratified.few_faults import FewFaults


def entropy(a, b):
    """Relative entropy of two coins"""
    return sum(x * math.log(x / y) for x, y in ((a, b), (1 - a, 1 - b)) if x > 0)


@pytest.mark.parametrize("n", [1, 2, 7, 32, 150])
@pytest.mark.parametrize("delta", [0.5, 0.05, 1e-4])
def test_chernoff_interval_of_every_binomial_count(n, delta):
    counts = np.arange(n + 1)
    low, high = bounded_kl_interval(counts / n, n, delta)
    assert (
        (low <= counts / n).all() and (counts / n <= high).all() and low[0] == 0 and high[-1] == 1
    )
    for m in range(n + 1):  # the ends are where the bound exp(-n * entropy) is delta / 2
        for end in (low[m], high[m]):
            if 0 < end < 1:
                assert n * entropy(m / n, end) == pytest.approx(math.log(2 / delta), rel=1e-9)
    # The worst p are just beyond the ends of an interval.
    for p in np.concatenate(
        [np.linspace(0, 1, 41), low * (1 - 1e-9), np.minimum(1, high * (1 + 1e-9))]
    ):
        chance = binom.pmf(counts, n, p)
        assert chance[p < low].sum() <= delta / 2 and chance[p > high].sum() <= delta / 2


def test_chernoff_interval_of_numbers_that_are_not_0_or_1():
    values, delta, n = np.array([0, 0.3, 1.0]), 0.3, 8
    draws = np.array(list(itertools.product(range(3), repeat=n)))
    low, high = bounded_kl_interval(values[draws].mean(axis=1), n, delta)
    for shares in (
        [0.9, 0.05, 0.05],
        [0.2, 0.6, 0.2],
        [0.02, 0.03, 0.95],
        [0.5, 0.0, 0.5],
        [0.3, 0.7, 0],
    ):
        truth, chance = values @ shares, np.array(shares)[draws].prod(axis=1)
        assert chance[(truth < low) | (truth > high)].sum() <= delta


def test_empirical_bernstein_interval_is_theorem_4_of_maurer_and_pontil():
    n, delta = 100, 0.05
    radius = math.sqrt(2 * 0.04 * math.log(4 / delta) / n) + 7 * math.log(4 / delta) / (3 * (n - 1))
    low, high = bounded_empirical_interval(
        np.array([0.5, 0.01, 0.95]), np.array([0.04, 0.04, 0.04]), n, delta
    )
    np.testing.assert_allclose(low, [0.5 - radius, 0, 0.95 - radius], rtol=1e-14)
    np.testing.assert_allclose(high, [0.5 + radius, 0.01 + radius, 1], rtol=1e-14)


@pytest.mark.parametrize("delta", [0.6, 0.1])
def test_coverage_of_both_intervals_with_three_values(delta):
    """All 5,151 ways in which 100 draws fall on the values 0, 0.4 and 1."""
    n, values = 100, np.array([0, 0.4, 1.0])
    counts = np.array([(a, b, n - a - b) for a in range(n + 1) for b in range(n + 1 - a)])
    mean = counts @ values / n
    variance = np.maximum(counts @ values**2 - n * mean**2, 0) / (n - 1)
    both = bounded_interval(mean, variance, n, delta)
    # Each of the two gets half of delta, and the narrower one counts on each side.
    parts = (
        bounded_kl_interval(mean, n, delta / 2),
        bounded_empirical_interval(mean, variance, n, delta / 2),
    )
    np.testing.assert_array_equal(
        both, [np.maximum(parts[0][0], parts[1][0]), np.minimum(parts[0][1], parts[1][1])]
    )
    assert (parts[0][0] > parts[1][0]).any() and (parts[1][0] > parts[0][0]).any()
    for shares in (
        [0.98, 0.01, 0.01],
        [0.01, 0.97, 0.02],
        [0.4, 0.2, 0.4],
        [0.1, 0.9, 0],
        [0.7, 0.3, 0],
    ):
        truth, chance = values @ shares, multinomial.pmf(counts, n, shares)
        for (low, high), limit in ((both, delta), (parts[0], delta / 2), (parts[1], delta / 2)):
            assert chance[(truth < low - 1e-15) | (truth > high + 1e-15)].sum() <= limit


def test_a_single_observation_has_no_variance():
    assert bounded_interval(0.3, 0.0, 1, 0.1) == bounded_kl_interval(0.3, 1, 0.05)


def test_extreme_means():
    n, delta = 10**7, 1e-3
    low, high = bounded_kl_interval(np.array([0.0, 1e-7, 1 - 1e-7, 1.0]), n, delta)
    assert low[0] == 0 and high[3] == 1
    assert high[0] == pytest.approx(-math.expm1(-math.log(2 / delta) / n), rel=1e-12)
    assert low[3] == pytest.approx(math.exp(-math.log(2 / delta) / n), rel=1e-15)
    assert 0 < low[1] < 1e-7 < high[1] < 2e-6 and 1 - 2e-6 < low[2] < 1 - 1e-7 < high[2] < 1


def test_wrong_arguments_are_refused():
    # an integer of NumPy is not wrong
    assert bounded_kl_interval(0.1, np.int64(10), 0.1) == bounded_kl_interval(0.1, 10, 0.1)
    for n in (0, 1.5, True):
        with pytest.raises(ValueError, match="n must be an integer"):
            bounded_kl_interval(0.1, n, 0.1)
    with pytest.raises(ValueError, match="n must be an integer >= 2"):
        bounded_empirical_interval(0.1, 0.0, 1, 0.1)
    for mean, delta in ((-0.1, 0.1), (1.1, 0.1), (math.nan, 0.1), (0.1, 0), (0.1, 1)):
        with pytest.raises(ValueError, match="mean must be in"):
            bounded_kl_interval(mean, 10, delta)
    for variance in (-1, math.nan, math.inf):
        with pytest.raises(ValueError, match="variance"):
            bounded_empirical_interval(0.1, variance, 10, 0.1)


# The interval of a whole profile


def never(det):
    return np.zeros((len(det), 1), bool)


@pytest.mark.parametrize("confidence", [0.2, 0.8, 0.95])
def test_exact_coverage_of_the_interval_of_a_profile(confidence):
    """All samples that `sample_profile` could draw, each with its probability.

    X or a flipped record fails, both together do not.
    """
    model, n = (
        LinearNoiseModel("R 0\nX_ERROR(0.1) 0\nM(0.02) 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1),
        14,
    )
    ps, missed = [0.005, 0.1, 0.4], np.zeros(3)
    # how many of the n histories of weight 0, and of weight 1, have a flipped record
    for quiet, loud in np.ndindex(n + 1, n + 1):
        shots, failures = (
            np.array([n - quiet, quiet, n - loud, loud]),
            np.array([0, quiet, n - loud, 0]),
        )
        keys = np.array([[0, 0, 2, 2], [0, 1, 0, 2], [1, 1, 1, 2], [1, 2, 0, 1]])
        profile = GeneralNoiseProfile(
            model, FewFaults.nothing(), keys[shots > 0], shots[shots > 0], failures[shots > 0]
        )
        for i, p in enumerate(ps):
            bounds = profile.confidence_bounds(p, confidence=confidence)
            truth = p * (1 - 0.2 * p) + (1 - p) * 0.2 * p
            missed[i] += (
                binom.pmf(quiet, n, 0.02)
                * binom.pmf(loud, n, 0.02)
                * (not bounds.lower <= truth <= bounds.upper)
            )
    assert (missed <= 1 - confidence).all()
    assert confidence > 0.5 or (missed > 0).any()  # else the test says nothing


# Qubit 0 decides. A weight-1 history flips it with a chance that depends on p, and a flipped record
# is a fault of weight 0.
DECIDES = "R 0 1\nX_ERROR(0.1) 0\nX_ERROR(0.3) 1\nM(0.02) 0\nM 1\nOBSERVABLE_INCLUDE(0) rec[-2]"


def test_interval_of_a_profile_from_its_parts():
    model, p = LinearNoiseModel(DECIDES, 0.1), 0.05
    profile = model.sample_profile(never, shots_per_weight=50, seed=3, exact_budget=1)
    assert profile.few.most == 0 and profile.sampled_weights.tolist() == [0, 1, 2]
    bounds = profile.confidence_bounds(p, confidence=0.9)
    # by hand: the largest ratio P_p / P_reference among the histories of a stratum bounds its
    # observations
    lower = upper = 0.0
    for w in range(3):
        rows = profile.keys[:, 0] == w
        # X on 0, X on 1, record
        histories = [
            x for x in itertools.product(range(2), repeat=3) if x[0] + x[1] == w and any(x)
        ]
        weight = {
            x: [
                math.prod((q if a else 1 - q) for q, a in zip((s * 0.1, s * 0.3, s * 0.02), x))
                for s in (p / 0.1, 1)
            ]
            for x in histories
        }
        mass, largest = sum(b for _, b in weight.values()), max(a / b for a, b in weight.values())
        ratios = np.exp(model._log_ratio(profile.keys[rows], [p])[:, 0]) / largest
        values = np.repeat(ratios, profile.failures[rows]).tolist() + [0] * int(
            (profile.shots - profile.failures)[rows].sum()
        )
        a, b = bounded_interval(np.mean(values), np.var(values, ddof=1), 50, 0.1 / 3)
        lower += a * mass * largest
        upper += min(b * mass * largest, sum(a for a, _ in weight.values()))
    assert bounds.lower == pytest.approx(lower, rel=1e-9) and bounds.upper == pytest.approx(
        upper, rel=1e-9
    )
    assert (bounds.p, bounds.confidence, bounds.zero_failure_weights) == (p, 0.9, ())


def test_interval_of_a_profile_whose_failures_all_count_the_same():
    """One error on qubit 0 fails, and counts a fifth of what the error on qubit 1 would.

    Here the empirical Bernstein interval is the narrower one, which is written out by hand.
    """
    model, n = (
        LinearNoiseModel(
            "R 0 1\nX_ERROR(0.1)"
            + " 0" * 30
            + "\nX_ERROR(0.45) 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]",
            0.1,
        ),
        4000,
    )
    profile = model.sample_profile(never, shots_per_weight=n, max_weight=1, seed=1, exact_budget=1)
    assert profile.few.most == 0 and profile.sampled_weights.tolist() == [1]
    mass = 30 * 0.1 * 0.9**29 * 0.55 + 0.9**30 * 0.45  # of weight 1 at p = 0.1
    # P_0.2 / P_0.1 with an error on qubit 0, on qubit 1
    ratios = 2 * (0.8 / 0.9) ** 29 * 0.1 / 0.55, 2 * (0.8 / 0.9) ** 30
    y = np.repeat([ratios[0] / ratios[1], 0], [profile.failures.sum(), n - profile.failures.sum()])
    radius = math.sqrt(2 * y.var(ddof=1) * math.log(8 / 0.05) / n) + 7 * math.log(8 / 0.05) / (
        3 * (n - 1)
    )
    more = 1 - 0.8**30 - 30 * 0.2 * 0.8**29 * 0.1  # weights above 1 at p = 0.2
    bounds, (low, high) = profile.confidence_bounds(0.2), bounded_kl_interval(y.mean(), n, 0.025)
    assert low < y.mean() - radius and high > y.mean() + radius
    assert bounds.lower == pytest.approx((y.mean() - radius) * mass * ratios[1], rel=1e-9)
    assert bounds.upper == pytest.approx((y.mean() + radius) * mass * ratios[1] + more, rel=1e-9)


def test_weights_that_were_not_sampled_are_in_the_interval():
    model = LinearNoiseModel("R 0\nX_ERROR(0.1) 0 0 0 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1)
    for budget in (0, 1, 3):  # nothing exact, no fault, up to two faults
        profile = model.sample_profile(
            never, shots_per_weight=2000, max_weight=2, seed=1, exact_budget=budget
        )
        bounds = profile.confidence_bounds(0.2)
        omitted = 4 * 0.2**3 * 0.8 + 0.2**4
        single = 4 * 0.2 * 0.8**3
        assert bounds.upper - omitted == pytest.approx(single, rel=0.02)
        assert bounds.upper - omitted >= single and bounds.lower <= single
        assert bounds.zero_failure_weights == (
            () if budget == 3 else (0, 2) if budget == 0 else (2,)
        )
    # the exact part has no other error
    assert bounds.lower == pytest.approx(single, rel=2 * ROUNDING)


def test_bounds_refuse_wrong_arguments():
    profile = LinearNoiseModel(DECIDES, 0.1).sample_profile(never, shots_per_weight=2, seed=1)
    for confidence in (0, 1, -1, math.nan):
        with pytest.raises(ValueError, match="confidence"):
            profile.confidence_bounds(0.1, confidence=confidence)
    with pytest.raises(ValueError, match="p must be"):
        profile.confidence_bounds(5)
