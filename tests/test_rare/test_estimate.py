"""Intervals, and sums over failure spectra."""

import numpy as np
import pytest
from scipy import stats

from scalerqec.rare import Estimate, Spectrum
from scalerqec.rare.estimate import (
    HEAVY,
    AtScale,
    binomial_interval,
    gamma_interval,
    next_one,
    poisson_tail,
    poisson_top,
    poisson_weights,
    two_digits,
)
from scalerqec.rare.strata import TooFewShots


def test_numbers_in_texts_have_no_needless_exponents():
    """The usual format with two digits makes 1e+02 of 99.8, and 1.2e+04 of 12345."""
    numbers = {99.8: "100", 12345: "12000", 3.14159: "3.1", 0.0345: "0.035", 2.34e7: "2.3e+07"}
    assert [two_digits(x) for x in numbers] == [*numbers.values()]
    text = str(TooFewShots("the ladder", 12345, "`monte_carlo`"))
    assert text == ("the ladder needs about 12000 shots here: give it more or use `monte_carlo`")


@pytest.mark.parametrize("failures, shots", [(0, 50), (1, 50), (7, 1000), (50, 50)])
def test_binomial_interval_is_that_of_clopper_and_pearson(failures, shots):
    assert binomial_interval(failures, shots) == pytest.approx(
        tuple(stats.binomtest(failures, shots).proportion_ci(method="exact"))
    )


@pytest.mark.parametrize("count", [0, 1, 5, 200])
def test_interval_for_equal_weights_is_the_exact_one_of_a_poisson_variable(count):
    weight = 1e-9
    low, high = gamma_interval(count * weight, count * weight**2, weight)
    assert low / weight == pytest.approx(stats.chi2.ppf(0.025, 2 * count) / 2 if count else 0)
    assert high / weight == pytest.approx(stats.chi2.ppf(0.975, 2 * count + 2) / 2)


def test_interval_for_unequal_weights_covers():
    rng = np.random.default_rng(1)
    weights, means = np.array([1.0, 0.1]), np.array([4.0, 60.0])
    truth, covered = weights @ means, 0
    for counts in rng.poisson(means, (2000, 2)):
        low, high = gamma_interval(weights @ counts, weights**2 @ counts, weights[counts > 0].max())
        covered += low <= truth <= high
    assert 0.94 < covered / 2000 < 0.99


def test_interval_covers_if_few_groups_carry_the_sum():
    rng = np.random.default_rng(1)
    groups = 30  # nine of ten are zero, as for a ladder most of whose islands have died
    x = (rng.random((2000, groups)) < 0.1) * rng.exponential(10.0, (2000, groups))
    x = x[x.any(axis=1)]
    mean, variance = x.mean(axis=1), x.var(axis=1, ddof=1) / groups
    intervals = np.array([gamma_interval(m, v, v / m, groups - 1) for m, v in zip(mean, variance)])
    covered = np.mean((intervals[:, 0] <= 1) & (intervals[:, 1] >= 1))
    assert covered > 0.94  # with 29 degrees of freedom it would be 0.88


@pytest.mark.parametrize("groups", [np.inf, 15])
def test_interval_contains_the_estimate(groups):
    """Also if the variance is far larger than the weights that were seen allow."""
    for variance in (0.0, 1e-3, 1.0, 1e3, 1e12):
        for more in (0.0, 1e-6, 1.0, 1e3):
            low, high = gamma_interval(1.0, variance, more, groups)
            assert 0 <= low <= 1 <= high < np.inf and (
                variance == more == 0 or high - low > min(1e-3, more)
            )


@pytest.mark.parametrize("rate", [1e-9, 0.05, 3.0, 4000.0])
@pytest.mark.parametrize("mass", [1e-3, 1e-30])
def test_poisson_top_is_the_smallest_with_so_little_beyond(rate, mass):
    top = poisson_top(rate, mass)
    assert poisson_tail(top, rate) <= mass and (top == 0 or poisson_tail(top - 1, rate) > mass)
    assert poisson_weights(rate, top).sum() == pytest.approx(1, abs=2 * mass + 1e-11)


def test_unknown_strata_raise_the_upper_limit_and_the_error():
    f = np.array([0.0, 0.0, np.nan, 0.2, 0.3])
    known = Spectrum(1.0, np.nan_to_num(f), np.zeros((5, 5)), np.zeros(5))
    unknown = Spectrum(1.0, f, np.zeros((5, 5)), np.zeros(5))
    w = poisson_weights(1.0, 4)
    value, low, high = unknown.interval()
    assert value == low == pytest.approx(w[3:] @ f[3:])
    assert high == pytest.approx(value + w[2] + 1 - w.sum())
    assert known.interval()[2] == pytest.approx(value + 1 - w.sum())
    # the standard error does not hide them
    result = Estimate(value, low, high, "test", spectrum=unknown).at(1.0)
    assert result.ler == value and result.std_err == pytest.approx(high - value)


@pytest.mark.parametrize("count", [0, 3])
def test_exactly_known_strata_do_not_hide_how_few_failures_were_seen(count):
    weight = 1e-3  # f(2) from 1000 shots
    f, cov, more = (
        np.array([0, 0.5, count * weight]),
        np.diag([0, 0, count * weight**2]),
        np.array([0, 0, weight]),
    )
    w = poisson_weights(0.1, 2)
    value, low, high = Spectrum(0.1, f, cov, more).interval()
    assert value == pytest.approx(w @ f)
    assert low - w[1] / 2 == pytest.approx(
        w[2] * weight * stats.chi2.ppf(0.025, 2 * count) / 2 if count else 0, abs=1e-15
    )
    assert high - w[1] / 2 - poisson_tail(2, 0.1) == pytest.approx(
        w[2] * weight * stats.chi2.ppf(0.975, 2 * count + 2) / 2
    )


def test_an_observation_that_counts_for_all_strata():
    """No list had a pair of faults that is dangerous.

    If one more had, all f(n) would follow from it, and it would add their sum to the logical error
    rate. With four faults in a shot, this is five times as much as the largest term.
    """
    n = np.arange(60)
    each = 1e-6 * n * (n - 1)  # the mean of n (n - 1) is 16
    alone, together = (
        Spectrum(4.0, np.zeros(60), np.zeros((60, 60)), each, joint=joint) for joint in (None, each)
    )
    assert together.total()[2] == pytest.approx(1.6e-5) and alone.total()[2] == pytest.approx(
        1.6e-5 * poisson_weights(4.0, 60).max()
    )
    assert together.interval() == pytest.approx(
        (0, 0, 1.6e-5 * stats.chi2.ppf(0.975, 2) / 2)
    ) and together.after(10).total()[2] == pytest.approx(1.6e-6)


@pytest.mark.parametrize("kept", [None, 0.25])
def test_what_nothing_excludes_is_in_the_interval_if_it_is_little(kept):
    """Three faults fail, and one of 2 x 10^7 pairs could do so, too.

    That is little at the noise of the measurement, and much more than the value at a thousandth of
    it. If a quarter of the shots is kept, all numbers are four times as large. The warnings are
    always those for the scale that was asked for.
    """
    f, hidden = np.array([0, 0, 0, 1e-3, 4e-3]), np.array([0, 0, 5e-8, 1.5e-7, 3e-7])
    without = Spectrum(0.01, f, np.diag((0.1 * f) ** 2), np.zeros(5))
    spectrum = Spectrum(0.01, f, np.diag((0.1 * f) ** 2), np.zeros(5), hidden=hidden)
    acceptance = (
        None if kept is None else Spectrum(0.01, np.full(9, kept), np.zeros((9, 9)), np.zeros(9))
    )
    result, plain = (
        Estimate(np.nan, 0, 1, "test", spectrum=s, acceptance=acceptance, warnings=("careful",))
        for s in (spectrum, without)
    )
    for scale in (1.0, 1e-3, 1.0):
        result, before = result.at(scale), plain.at(scale)
        # no such failure was met, so this is the exact one for a Poisson variable
        limit = (
            stats.chi2.ppf(0.975, 2) / 2 * poisson_weights(0.01 * scale, 4) @ hidden / (kept or 1)
        )
        assert result.possible == pytest.approx(limit, rel=1e-9) and (
            result.ler,
            result.low,
            result.std_err,
        ) == (before.ler, before.low, before.std_err)
        if scale == 1:
            assert (
                limit < 0.1 * result.ler
                and result.high
                == pytest.approx(before.high + limit, rel=1e-9 if kept is None else 1e-3)
                and result.warnings == ("careful",)
            )
        else:
            assert (
                limit > result.ler
                and result.high == before.high
                and result.warnings[0] == "careful"
                and len(result.warnings) == 2
            )
            assert (
                f"at noise scale 0.001 they could add up to {limit:.1e}, which is not in the "
                "interval"
                in result.warnings[1]
                and isinstance(result.warnings[1], AtScale)
            )


@pytest.mark.parametrize("kept", [None, 0.25, 1e-5])
def test_numbers_in_warnings_are_for_the_shots_that_are_kept(kept):
    """Strata without a shot can add much, and one more failure would have trebled the result.

    If a quarter of the shots is kept, what the strata can add is four times as much, as the result
    is, but never more than 1. Relative errors stay the same.
    """
    f, w = np.array([0, 0, 1e-3, np.nan]), poisson_weights(0.1, 3)
    acceptance = (
        None if kept is None else Spectrum(0.1, np.full(9, kept), np.zeros((9, 9)), np.zeros(9))
    )
    for more, doubtful in ((2e-3, True), (0.5e-3, False)):
        spectrum = Spectrum(0.1, f, np.diag([0, 0, (0.3e-3) ** 2, 0]), np.array([0, 0, more, 0]))
        result = Estimate(np.nan, 0, 1, "test", spectrum=spectrum, acceptance=acceptance).at(1.0)
        assert (
            result.ler == pytest.approx(w[2] * 1e-3 / (kept or 1), rel=1e-6)
            and len(result.warnings) == 1 + doubtful
        )
        assert (
            "at noise scale 1 the others can add up to "
            f"{min(1, (1 - w[:3].sum()) / (kept or 1)):.1e}, which is in the upper limit"
            in result.warnings[0]
        )
        assert not doubtful or result.warnings[1].endswith(
            "only the upper limit allows for them. If there are none, the relative error is 0.3"
        )


def test_a_result_without_a_failure_says_only_this():
    """No failure in 1000 shots with one fault and with two.

    What else could be missing does not matter then.
    """
    nothing = Spectrum(
        1.0,
        np.array([0, 0, 0, np.nan]),
        np.zeros((4, 4)),
        np.array([0, 1e-3, 1e-3, 0]),
        hidden=np.full(4, 1e-3),
    )
    result = Estimate(np.nan, 0, 1, "test", spectrum=nothing).at(1.0)
    assert result.ler == 0 < result.high and result.warnings == (
        "no failure was seen: only the upper limit means something",
    )
    # there are no faults
    assert (
        Estimate(
            np.nan, 0, 1, "test", spectrum=Spectrum(0.0, np.zeros(1), np.zeros((1, 1)), np.zeros(1))
        )
        .at(1.0)
        .warnings
        == ()
    )


def test_the_error_of_the_acceptance_is_in_the_result():
    """2 % of the shots are kept and fail, exactly.

    Half of all shots are kept, but only up to 4 %.
    """
    spectrum, acceptance = (
        Spectrum(1.0, np.full(60, f), np.full((60, 60), error**2), np.zeros(60))
        for f, error in ((0.02, 0), (0.5, 0.02))
    )
    result = Estimate(0.04, 0, 1, "test", spectrum=spectrum, acceptance=acceptance).at(1.0)
    assert (result.ler, result.std_err) == pytest.approx((0.04, 0.04 * 0.04)) and (
        result.low,
        result.high,
    ) == pytest.approx((0.037, 0.0433), rel=0.003)


def test_other_noise_scales():
    spectrum = Spectrum(2.0, np.array([0, 0, 0.1, 0.2]), np.diag([0, 0, 1e-6, 1e-6]), np.zeros(4))
    full = Estimate(*spectrum.interval(), "test", spectrum=spectrum, max_scale=1.0)
    weak = full.at(0.01)
    assert weak.ler == pytest.approx(0.02**2 / 2 * np.exp(-0.02) * (0.1 + 0.02 / 3 * 0.2))
    assert (
        weak.low < weak.ler < weak.high
        and weak.scale == 0.01
        and weak.rel_err == pytest.approx(0.01, rel=0.02)
    )
    with pytest.raises(ValueError, match="noise scales up to 1"):
        full.at(1.5)
    with pytest.raises(ValueError, match="only at the noise scales that it was asked for"):
        Estimate(0.1, 0, 1, "test").at(0.5)


@pytest.mark.parametrize("scale", [-0.1, np.nan, np.inf, "0.1", None])
def test_impossible_noise_scales(scale):
    spectrum = Spectrum(1.0, np.array([0.0, 0.1]), np.zeros((2, 2)), np.zeros(2))
    for estimate in (
        Estimate(0.1, 0.0, 1.0, "test"),
        Estimate(0.1, 0.0, 1.0, "test", spectrum=spectrum),
    ):
        assert estimate.at(np.float64(1.0)).ler >= 0
        with pytest.raises(
            ValueError, match="scale must be a factor for the noise, such as 0.1, not"
        ):
            estimate.at(scale)


def test_rates_are_plain_numbers():
    """Python shows those of NumPy as np.float64(0.1)."""
    spectrum = Spectrum(2.0, np.full(30, 0.1), np.diag(np.full(30, 1e-4)), np.zeros(30))
    result = Estimate(*spectrum.interval(), "test", spectrum=spectrum).at(np.float64(0.5))
    assert {
        type(x)
        for x in (
            result.ler,
            result.low,
            result.high,
            result.std_err,
            result.scale,
            result.possible,
        )
    } == {float}


def test_rates_are_at_most_one():
    """The methods are unbiased, so they can find a little more than 1 if nearly every shot fails."""
    spectrum = Spectrum(20.0, np.full(90, 1.02), np.diag(np.full(90, 0.01)), np.zeros(90))
    result = Estimate(*spectrum.interval(), "test", spectrum=spectrum).at_most_one()
    assert result.low < result.ler == result.high == result.at(0.5).ler == 1
    one = Estimate(
        1.02, 0.98, 1.07, "test", curve=(Estimate(1.03, 0.98, 1.07, "test"),)
    ).at_most_one()
    assert one.ler == one.high == one.curve[0].ler == 1 and np.isnan(
        Estimate(np.nan, 0, 1, "test").at_most_one().ler
    )


@pytest.mark.parametrize("failures", [0, 9])
def test_errors_of_tiny_rates_do_not_vanish(failures):
    """The square of 1e-160 is 0, but the relative error is what it is for larger rates."""

    def relative(rate: float) -> tuple[float, ...]:
        weight = 1e-3
        f, cov, more = (
            np.array([0, 0, 0, failures * weight]),
            np.diag([0, 0, 0, failures * weight**2]),
            np.array([0, 0, 0, weight]),
        )
        spectrum = Spectrum(rate, f, cov, more)
        e = Estimate(*spectrum.interval(), "test", spectrum=spectrum).at(1.0)
        size = poisson_weights(rate, 3)[3] * weight
        beyond = poisson_tail(3, rate)  # nothing is known about four faults
        return (
            e.ler / size,
            e.low / size,
            (e.high - beyond) / size,
            np.sqrt((e.std_err / size) ** 2 - (beyond / size) ** 2),
        )

    assert relative(1e-60) == pytest.approx(relative(1e-3), rel=1e-6)  # LER = 1e-183 and 1e-12
    assert relative(1e-60)[1:] == pytest.approx(
        (*[(4.115, 17.085), (0, 3.689)][failures == 0], np.sqrt(failures + 1)), abs=2e-3
    )


def test_text_has_enough_digits_to_show_the_width():
    assert "[6.6101e-05, 6.6109e-05]" in str(Estimate(6.6105e-5, 6.6101e-5, 6.6109e-5, "test"))
    assert "LER = 1.500e-05, 95 % interval [1.00e-05, 2.00e-05]" in str(
        Estimate(1.5e-5, 1e-5, 2e-5, "test")
    )
    assert "warning: careful" in str(Estimate(1.0, 1.0, 1.0, "test", warnings=("careful",)))
    # nothing is known about the lower limit
    assert "LER = 1.800e-05, 95 % interval [0, 3.40e-04]" in str(
        Estimate(1.8e-5, 1.1e-49, 3.4e-4, "test")
    )
    assert "LER = 0.000e+00, 95 % interval [0, 1.00e-04]" in str(Estimate(0.0, 0.0, 1e-4, "test"))


def test_a_longer_run():
    """A hundred times the work: a tenth of the error, also of that part which comes from the
    scatter of the groups.
    """
    islands = np.random.default_rng(3).exponential(size=(40, 1)) * 1e-9 / 40
    for groups, more in ((None, 0.0), (islands, 0.0), (islands, 1e-10)):
        spectrum = Spectrum(
            0.0,
            islands.sum(axis=0),
            np.array([[40 * islands.var(ddof=1)]]),
            np.full(1, more),
            38,
            groups,
        )
        value, low, high = spectrum.interval()
        same, closer_low, closer_high = spectrum.after(100).interval()
        assert (
            same == pytest.approx(value, rel=1e-12)
            and (value - closer_low) / (value - low) == pytest.approx(0.1, rel=0.3)
            and (closer_high - value) / (high - value) == pytest.approx(0.1, rel=0.3)
        )


@pytest.mark.parametrize("mean", [0.0, 1.0])
@pytest.mark.parametrize("groups", [np.inf, 15])
def test_the_upper_limit_grows_with_the_variance(mean, groups):
    """Also if nothing was counted, and the variance comes from what might have been seen.

    A gamma distribution with a huge variance is nearly always next to 0.
    """
    for more in (1e-6, 1e-3, 1.0):
        high = np.array(
            [
                gamma_interval(mean, variance, more, groups)[1]
                for variance in np.geomspace(1e-9, 1e9, 60)
            ]
        )
        assert (np.diff(high) >= -1e-9 * high[1:]).all() and high[-1] > 3 * np.sqrt(1e9)


def test_next_to_nothing_is_like_nothing():
    """Only one tiny failure was counted, and the variance comes from what might have been seen.

    The upper limit must not be higher than if there had been no failure at all (it was a million
    times as high where the value was a millionth of the error).
    """
    nothing = gamma_interval(0.0, 1.0)[1]
    for mean in np.geomspace(1e-12, 1.0, 40):
        assert (
            nothing <= gamma_interval(mean, 1.0)[1] * (1 + 1e-9)
            and gamma_interval(mean, 1.0)[1] < nothing + mean
        )
        # one count is worth one degree of freedom, and Student's t is 12.7 / 1.96 times as large
        assert 3.9 * nothing < gamma_interval(mean, 1.0, 0.0, 15)[1] < 6.6 * nothing
    assert nothing == pytest.approx(stats.chi2.ppf(0.975, 1), rel=1e-9)


def test_the_next_value_that_exceeds_all_others():
    """Values with a tail like that of a Pareto distribution, whose shape is known.

    Of its values above x the mean is x / (1 - shape).
    """
    rng = np.random.default_rng(1)
    for shape in (0.2, 0.5, 0.8):
        runs = [np.sort(rng.random(20_000) ** -shape)[-300:] for _ in range(40)]
        largest, found = np.array([next_one(run, 20_000) for run in runs]).T
        assert abs(found.mean() - shape) < 0.03 and found.std() < 0.06
        np.testing.assert_allclose(largest, np.max(runs, axis=1) / (1 - found))
    x = np.ones(300)
    assert next_one(x, 1000)[1] < 0.1 and 1 < next_one(x, 1000)[0] < 1.1  # equal values
    # none, and one that says nothing about the others
    assert next_one(np.zeros(300), 0) == (0.0, 0.5) and next_one(
        np.append(np.zeros(299), 3.0), 1
    ) == (6.0, 0.5)
    # no tail goes on like that for ever
    assert next_one(10.0 ** np.arange(40), 1000)[0] == pytest.approx(1e39 / 0.1)


def test_a_few_tries_that_carry_the_result():
    """The mean of 1000 values with a heavy tail: the upper limit allows for a larger one than all
    that were seen, and a warning says so. For values that are alike neither matters.
    """
    rng, w = np.random.default_rng(2), poisson_weights(2.0, 2)
    for shape in (0.05, 0.9):
        misses, plain, warned = 0, 0, 0
        for _ in range(400):
            x = np.sort((1 - shape) * rng.random(1000) ** -shape)[::-1]  # with the mean 1
            tops = np.zeros((300, 3))
            tops[:, 2] = x[:300] / 1000
            f, cov, more = (
                np.array([0, 0, x.mean()]),
                np.diag([0, 0, x.var(ddof=1) / 1000]),
                np.array([0, 0, x[0] / 1000]),
            )
            with_tail, without = (
                Spectrum(2.0, f * 1e-6, cov * 1e-12, more * 1e-6, tops=t, tries=1000)
                for t in (tops * 1e-6, None)
            )
            result, before = (
                Estimate(np.nan, 0, 1, "test", spectrum=s, max_scale=2.0).at(1.0)
                for s in (with_tail, without)
            )
            beyond = poisson_tail(2, 2.0)
            misses, plain = (
                misses + (result.high - beyond < w[2] * 1e-6),
                plain + (before.high - beyond < w[2] * 1e-6),
            )
            assert (result.ler, result.low) == (
                before.ler,
                before.low,
            ) and result.high >= before.high
            said = [
                text
                for text in result.warnings
                if "a few tries carry the result at noise scale 1," in text
            ]
            assert not before.warnings[1:] and all(isinstance(text, AtScale) for text in said)
            warned += len(said)
        assert (
            (misses / 400 < 0.05 and warned == 0)
            if shape < HEAVY
            else (misses < 0.6 * plain and warned > 200)
        )
    longer = with_tail.after(4)
    np.testing.assert_allclose(longer.tops, tops * 1e-6 / 4)
    assert longer.interval()[2] < with_tail.interval()[2]
