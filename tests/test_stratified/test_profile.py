"""Profiles: f(n) with its errors, the logical error rate at every strength of the noise, and files."""

import json
import math
import warnings

import numpy as np
import pytest
import stim
from scipy.stats import binom

from scalerqec.decoding import Decoder
from scalerqec.QEC import SI1000NoiseModel, SIDNoiseModel
from scalerqec.rare import Estimate, Exact, Experiment, ladder, min_weight, monte_carlo, stratified
from scalerqec.rare.estimate import Z95, Spectrum, Stratum, poisson_weights
from scalerqec.Stratified import LERProfile, Scaler
from scalerqec.Stratified.profile import noise_factor, strength
from scalerqec.Stratified.scurve import ScurveModel
from tests.fair import covers

from ..test_rare.small import repetition, surface
from ..test_rare.test_missed_kinds import ThreeOrPair, bits

# Three bits and a majority vote. DEPOLARIZE1(p) flips a bit with probability q = 2p / 3, so the
# logical error rate is 3 q^2 - 2 q^3.
VOTE = (
    "R 0 1 2\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) "
    "rec[-3]\n"
)


def vote(p):
    q = 2 * np.asarray(p) / 3
    return 3 * q**2 - 2 * q**3


# Profiles of version 1.1: f(w) for w faulty places out of N


def test_exact_repetition_polynomial_over_full_probability_range():
    # of 27 patterns of two errors 12 defeat the vote, of 27 with three errors 20
    profile = LERProfile([0, 0, 12 / 27, 20 / 27])
    p = np.r_[0, np.geomspace(1e-100, 0.9, 40), 1]
    np.testing.assert_allclose(profile.evaluate(p), vote(p), rtol=2e-13, atol=0)
    polynomial = profile.to_polynomial()
    np.testing.assert_allclose(polynomial(p), profile.evaluate(p), rtol=3e-13, atol=0)
    np.testing.assert_allclose(
        [float(c) for c in polynomial.power_coefficients()],
        [0, 0, 4 / 3, -16 / 27],
        rtol=1e-13,
        atol=1e-15,
    )
    assert profile.max_p == 1 and profile.max_scale == np.inf


@pytest.mark.filterwarnings("ignore:at p")
def test_polynomials_remember_which_values_were_modeled():
    profile = LERProfile(
        [0, 0.25, 0.5], modeled_weights=[False, True, True], metadata={"decoder": "fixed"}
    )
    polynomial = profile.to_polynomial()
    assert polynomial.metadata["modeled_weights"] == [1, 2]
    assert polynomial.metadata["profile_metadata"] == {"decoder": "fixed"}
    assert polynomial(0.2) == pytest.approx(profile.evaluate(0.2))
    assert LERProfile([0, 0]).to_polynomial()(0.2) == 0


def test_no_number_of_faults_is_left_out():
    rates = np.zeros(101)
    rates[6:] = 0.5  # five standard deviations above the mean number of faults, 0.1
    assert LERProfile(rates).evaluate(0.001) == pytest.approx(
        0.5 * binom.sf(5, 100, 0.001), rel=1e-12, abs=0
    )


@pytest.mark.parametrize("p", [0, 1, 1e-20, 0.5, 0.999])
def test_the_weights_add_up_to_one(p):
    assert LERProfile(np.full(50_001, 0.3)).evaluate(p, max_working_elements=997) == pytest.approx(
        0.3, rel=1e-11
    )


def test_shapes_and_chunks():
    profile = LERProfile([0.1, 0.4, 0.8])
    p = np.array([[0, 0.1], [0.5, 1]])
    expected = 0.1 * (1 - p) ** 2 + 0.8 * p * (1 - p) + 0.8 * p**2
    assert isinstance(profile.evaluate(0.3), float)
    np.testing.assert_allclose(profile.evaluate(p, max_working_elements=1), expected)
    assert profile.evaluate([]).shape == (0,) and profile.curve(p).low.shape == (2, 2)
    assert LERProfile([0.2]).evaluate(0.7) == pytest.approx(0.2)


def test_measured_and_modeled_parts(tmp_path):
    rates, metadata = np.array([0, 0.2, 0.8]), {"decoder_reference_p": 0.001, "model": {"alpha": 2}}
    profile = LERProfile(
        rates,
        modeled_weights=[False, True, False],
        metadata=metadata,
        sample_counts=[0, 0, 10],
        failure_counts=[0, 0, 8],
    )
    rates[:], metadata["model"]["alpha"] = 1, 4  # the profile has its own copies
    assert profile.metadata["model"]["alpha"] == 2 and profile.conditional_ler.tolist() == [
        0,
        0.2,
        0.8,
    ]
    with pytest.raises(ValueError):
        profile.conditional_ler.setflags(write=True)
    curve = profile.curve([0.1, 0.9])
    np.testing.assert_allclose(curve.modeled_ler, [0.036, 0.036])
    np.testing.assert_allclose(curve.modeled_probability_mass, [0.18, 0.18])
    assert curve.scale is None and curve.p.tolist() == [0.1, 0.9]
    low, high = profile.interval
    # Clopper-Pearson
    assert (
        (low[1], high[1]) == (0, 1)
        and low[2] == pytest.approx(0.4439, abs=1e-4)
        and high[2] == pytest.approx(0.9748, abs=1e-4)
    )
    assert curve.high[0] > 0.18 + 0.008  # of a value from a curve without errors nothing is known


# Profiles of measurements: f(n) for n fault events


def exact_profile(circuit, decoder, p, top=40, **options):
    e = Experiment(circuit, decoder)
    return LERProfile(
        np.clip(Exact(e).f(top), 0, 1), total_rate=e.total_rate, reference_p=p, **options
    )


@pytest.mark.parametrize(
    "text", [VOTE, str(surface(3, 1, 0.01).without_noise())], ids=["vote", "surface code"]
)
def test_a_change_of_p_only_changes_the_number_of_faults(text):
    """f(n), measured at one p, gives the exact logical error rate for every other p, if the decoder
    stays.
    """
    circuit = stim.Circuit(text)
    reference = SIDNoiseModel(0.01).apply(circuit)
    decoder = Decoder(reference)
    profile = exact_profile(reference, decoder, 0.01)
    p = np.array([1e-6, 1e-4, 0.01, 0.05, 0.1])
    exact = [Exact(Experiment(SIDNoiseModel(x).apply(circuit), decoder)).ler(1) for x in p]
    np.testing.assert_allclose(profile.evaluate(p), exact, rtol=1e-10)
    if text is VOTE:
        np.testing.assert_allclose(exact, vote(p), rtol=1e-10)
    curve = profile.curve(p)
    # nothing was sampled, so there is no error
    np.testing.assert_allclose(curve.low, curve.ler, rtol=1e-10)
    np.testing.assert_allclose(curve.high, curve.ler, rtol=1e-9)
    np.testing.assert_allclose(curve.scale, noise_factor(p, 0.01))
    np.testing.assert_allclose(profile.evaluate(scale=curve.scale), exact, rtol=1e-10)
    np.testing.assert_allclose(profile.curve(scale=curve.scale).p, p)
    q = np.array([1e-7, 1e-5, 1e-3, 0.02, 0.08])
    np.testing.assert_allclose(profile.to_polynomial()(q), profile.evaluate(q), rtol=1e-9)


def test_strengths_and_factors():
    p = np.array([0, 1e-5, 0.01, 0.3, 0.74])
    np.testing.assert_allclose(strength(noise_factor(p, 0.01), 0.01), p, rtol=1e-12, atol=1e-300)
    assert (
        noise_factor(1e-5, 1e-3) == pytest.approx(0.01, rel=1e-3) and noise_factor(0.01, 0.01) == 1
    )
    for wrong in (0.75, 1.0):
        with pytest.raises(ValueError, match="3/4"):
            noise_factor(wrong, 0.01)


@pytest.mark.parametrize(
    "method,source",
    [(stratified, "sampled"), (ladder, "ladder"), (min_weight, "chains")],
    ids=["stratified", "ladder", "min_weight"],
)
def test_intervals_are_those_of_the_method_that_measured(method, source):
    """The profile adds nothing to and takes nothing from the errors of the measurement, at every
    scale.
    """
    scales = (1.0, 0.3, 0.1, 3.0)
    e = method(Experiment(repetition(7, 3, 3e-3)), scales=scales, seed=5, shots=40_000)
    # with the ladder their errors are correlated
    assert sum(s.source == source for s in e.strata) >= (2 if method is ladder else 1)
    profile = LERProfile.from_estimate(e, metadata={"seed": 5})
    # there, the squares of the errors are too small for a floating-point number
    asked = (*scales, 1e-60)
    curve, there = profile.curve(scale=asked), [e.at(s) for s in asked]
    np.testing.assert_allclose(curve.ler - curve.modeled_ler, [x.ler for x in there], rtol=1e-12)
    np.testing.assert_allclose(curve.low, [x.low for x in there], rtol=1e-9)
    np.testing.assert_allclose(curve.high, [x.high for x in there], rtol=1e-9)
    wide = (curve.low < curve.ler) & (curve.ler < curve.high)
    # it computes the smallest stratum exactly
    assert (
        curve.p is None
        and wide[:-1].all()
        and 0 < curve.ler[-1] < 1e-170
        and wide[-1] == (method is not min_weight)
    )
    assert profile.sample_counts.tolist() == [
        s.shots if s.source == "sampled" else 0 for s in e.strata
    ] + [0] * (profile.num_noise + 1 - len(e.strata))
    # those of the single f(n)
    np.testing.assert_allclose(
        np.transpose(profile.interval)[: len(e.strata)],
        [(s.low, s.high) for s in e.strata],
        atol=1e-15,
    )
    about = profile.metadata
    assert (
        about["seed"] == 5
        and all(s.n in about["sources"][s.source] for s in e.strata)
        and sum(map(len, about["sources"].values())) == profile.num_noise + 1
    )


def test_correlated_errors():
    covariance, w = np.diag([0, 0, 0, *[1e-6] * 5]), poisson_weights(4.0, 7)
    covariance[1:3, 1:3] = [[1e-4, 9e-5], [9e-5, 1e-4]]
    profile = LERProfile(np.linspace(0, 0.5, 8), covariance=covariance, total_rate=4.0)
    curve, error = profile.curve(scale=1), np.sqrt(w @ covariance @ w)
    assert curve.ler - curve.low == pytest.approx(
        Z95 * error, rel=0.01
    ) and curve.high - curve.ler - (1 - w.sum()) == pytest.approx(Z95 * error, rel=0.03)
    for few in (1, 3, 5):  # numbers in the memory
        assert profile.curve(scale=1, max_working_elements=few).high == pytest.approx(
            curve.high, rel=1e-12
        )


def test_a_group_beyond_the_largest_one():
    """f(n) is a mean over four groups, of which one gives nearly everything.

    Another one could be as large, and was not met.
    """
    groups, w = (
        np.array([[0, 0, 0], [0, 0, 0.1], [0, 0, 0.1], [0, 0.4, 0.2]]),
        poisson_weights(0.01, 2),
    )
    f, added = groups.mean(axis=0), groups @ w
    profile = LERProfile(f, total_rate=0.01, groups=groups)
    curve, spectrum = (
        profile.curve(scale=1),
        Spectrum(0.01, f, np.zeros((3, 3)), np.zeros(3), groups=groups),
    )
    assert (curve.ler, curve.low, curve.high) == pytest.approx(spectrum.interval(), rel=1e-12)
    assert (
        curve.high > curve.ler + 2 * (added.max() - added.mean())
        and LERProfile(f, total_rate=0.01).curve(scale=1).high < 1.001 * curve.ler
    )
    assert profile.curve(scale=1, max_working_elements=1).high == curve.high


@pytest.mark.parametrize("shape", [0.1, 0.9])
def test_a_try_beyond_the_largest_ones(shape, tmp_path):
    """f(n) is a mean over a thousand tries, of which a few are much larger than the others.

    Those that were not met can be still larger. If the tail is heavy the value itself is doubtful.
    A file has to tell this, too.
    """
    # the shares of values above x fall like x^(-1 / shape)
    values = (np.arange(1, 1001) / 1000) ** -shape * 1e-9
    f, tops = (
        np.r_[0, 0, 0, 1, 10, 50, 200, 500] * values.sum(),
        np.outer(values[:300], np.r_[0, 0, 0, 1, 10, 50, 200, 500]),
    )
    options = {"more": f / 1000, "tops": tops, "tries": 5000}
    spectrum = Spectrum(0.05, f, np.diag((tops**2).sum(axis=0)), **options)
    profile = LERProfile.from_estimate(Estimate(*spectrum.interval(), "test", spectrum=spectrum))
    profile.save(tmp_path / "profile.json")
    scales = [1, 0.1, 1e-60]
    for one in (profile, LERProfile.load(tmp_path / "profile.json")):
        curve = one.curve(scale=scales, max_working_elements=3)
        for i, scale in enumerate(scales):
            assert (curve.ler[i], curve.low[i], curve.high[i]) == pytest.approx(
                spectrum.interval(scale), rel=1e-9
            )
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            assert one.evaluate(scale=[scales]).shape == (1, 3)
        assert [str(x.message).split(", for which")[0] for x in said] == [
            "at scale = 1e-60 ... 1, a few tries carry the logical error rate, and larger ones may "
            "have been missed"
        ] * (shape > 0.7)
    without = LERProfile(f, total_rate=0.05, covariance=spectrum.cov, more=f / 1000).curve(
        scale=scales
    )
    assert (without.high < curve.high).all() and (
        (without.high - without.ler < 0.5 * (curve.high - curve.ler)).all() if shape > 0.7 else True
    )


def test_where_a_few_tries_carry_the_result():
    """Shots with six faults decide at the noise of the measurement, and their tries differ very
    much. At a tenth of it, shots with three faults decide.
    """
    values = (np.arange(1, 1001) / 1000) ** -0.9 * 1e-4
    f, tops = np.r_[0, 0, 0, 5e-6, 0, 0, values.sum()], np.outer(values[:300], np.arange(7) == 6)
    with pytest.warns(UserWarning, match="at scale = 1, a few tries carry the logical error rate"):
        LERProfile(f, total_rate=0.2, covariance=np.zeros(7), tops=tops, tries=1000).evaluate(
            scale=[0.1, 1]
        )
    with warnings.catch_warnings():
        # five tries of the same size are few, too, but there the interval tells enough
        warnings.simplefilter("error")
        LERProfile(
            [0, 1e-6], total_rate=1e-8, covariance=np.zeros(2), tops=[[0, 2e-7]] * 5, tries=5
        ).evaluate(scale=1)


@pytest.mark.parametrize("share", [1 / 7, 1e-3])
def test_an_observation_that_counts_for_all_strata(share, tmp_path):
    """It adds a sum to the logical error rate, not only the largest term.

    A file has to tell this, too. The same holds for what is only possible, which is in the interval
    if it is little.
    """
    f, joint = np.linspace(0, 1e-4, 30), 1e-6 * np.arange(30.0) ** 2
    spectrum = Spectrum(4.0, f, np.zeros((30, 30)), joint, joint=joint, hidden=share * joint)
    profile = LERProfile.from_estimate(Estimate(*spectrum.interval(), "test", spectrum=spectrum))
    profile.save(tmp_path / "profile.json")
    for one in (profile, LERProfile.load(tmp_path / "profile.json")):
        curve = one.curve(scale=[1, 0.1], max_working_elements=7)
        for i, scale in enumerate((1, 0.1)):
            assert (curve.ler[i], curve.low[i], curve.high[i]) == pytest.approx(
                spectrum.interval(scale), rel=1e-12
            )
            assert curve.possible[i] == pytest.approx(
                3.689 * share * poisson_weights(4.0 * scale, 29) @ joint, rel=1e-3
            ) and (curve.possible[i] < 0.1 * curve.ler[i]) == (share < 0.1)
    assert (
        curve.high[0]
        > 3 * LERProfile(f, total_rate=4.0, more=joint, covariance=np.zeros(30)).curve(scale=1).high
    )


def test_failures_that_nothing_excludes(tmp_path):
    """One pair of 400 bits is enough for a failure, otherwise it takes three.

    The ladder does not meet the pair, but says that it could exist. A profile did not: with this
    measurement it gave half of the logical error rate at a tenth of the noise, a tenth at a
    hundredth, and errors of 3 %.
    """
    import matplotlib.pyplot as plt

    measured = LERProfile.from_estimate(
        ladder(Experiment(bits(ThreeOrPair.rates), ThreeOrPair()), shots=20_000, seed=0)
    )
    measured.save(tmp_path / "profile.json")
    scales = np.array([1, 0.1, 0.01])
    truth = [
        ThreeOrPair.truth(p, p) for p in -np.expm1(scales * np.log1p(-2 * ThreeOrPair.rates[0])) / 2
    ]
    for profile in (measured, LERProfile.load(tmp_path / "profile.json")):
        with pytest.warns(
            UserWarning,
            match=r"at scale = 0.01 \.\.\. 1, nothing excludes failures with fewer faults than .* times the value.* see `possible` of curve\(scale=...\)",
        ):
            profile.evaluate(scale=scales)
        curve = profile.curve(scale=scales)
        assert (curve.high < truth).all() and (truth < curve.high + curve.possible).all()
        ax = profile.plot(scale=scales)
        assert len(ax.collections) == 2  # the interval, and what may be missing in it
        plt.close(ax.figure)


def test_the_second_band_is_only_where_something_may_be_missing():
    """What is possible is little at the noise of the measurement, and then it is in the interval;
    at a hundredth of it, it is much.
    """
    import matplotlib.pyplot as plt

    profile = LERProfile(
        [0, 0, 0, 1e-3, 1e-2, 0.1, 0.5], total_rate=0.1, hidden=[0, 1e-9, 0, 0, 0, 0, 0]
    )
    curve = profile.curve(scale=[0.01, 1.0])
    assert curve.possible[0] > curve.ler[0] and 0 < curve.possible[1] < 0.1 * curve.ler[1]
    ax = profile.plot(scale=[0.01, 1.0])
    _, second = (band.get_paths()[0].vertices for band in ax.collections)
    for x, high, top in zip(
        (0.01, 1.0), curve.high, (curve.high[0] + curve.possible[0], curve.high[1])
    ):
        assert second[second[:, 0] == x, 1].min() == pytest.approx(high, rel=1e-12) and second[
            second[:, 0] == x, 1
        ].max() == pytest.approx(top, rel=1e-12)
    plt.close(ax.figure)


def test_intervals_cover_the_truth():
    """The mean of z is 0, its spread 1, and 95 % intervals cover at least 90 %, for five circuits
    and three strengths of the noise.
    """
    scales, z, inside = np.array([1.0, 0.2, 2.0]), [], []
    for circuit in (
        repetition(3, 2, 0.02),
        repetition(5, 2, 0.02),
        repetition(3, 4, 0.01),
        surface(3, 1, 0.01),
        SIDNoiseModel(0.03).apply(stim.Circuit(VOTE)),
    ):
        e = Experiment(circuit)
        truth = np.array([Exact(e).ler(s) for s in scales])
        for seed in range(30):
            curve = LERProfile.from_estimate(
                stratified(e, scales=tuple(scales), shots=4000, seed=seed)
            ).curve(scale=scales)
            inside.append((curve.low <= truth) & (truth <= curve.high))
            z.append(np.log(curve.ler / truth) / (np.log(curve.high / curve.low) / 3.92))
    z = np.array(z)
    assert (np.mean(inside, axis=0) >= 0.9).all()
    assert (
        (np.abs(z.mean(axis=0)) < 3 / np.sqrt(len(z))).all()
        and (0.6 < z.std(axis=0)).all()
        and (z.std(axis=0) < 1.25).all()
    )


def curve_through(profile_f, shots=10**6):
    n = np.arange(3, len(profile_f), 4)
    curve = ScurveModel(t=2)
    curve.fit(n, profile_f[n], np.full(len(n), shots), np.round(profile_f[n] * shots).astype(int))
    return curve


def test_values_from_a_curve_are_marked_and_widen_the_interval():
    e = Experiment(repetition(5, 3, 0.01))
    f = Exact(e).f(30)
    known = np.where(np.arange(31) % 2, f, np.nan)
    known[0] = -1e-16  # an exact zero, up to rounding
    measured = stratified(e, shots=1000, seed=1)
    measured.spectrum = Spectrum(e.total_rate, known, np.zeros((31, 31)), np.zeros(31))
    measured.strata = tuple(
        Stratum(n, *[max(x, 0.0)] * 3, source="exact")
        for n, x in enumerate(known)
        if np.isfinite(x)
    )
    curve = curve_through(f)
    with_curve, without = (
        LERProfile.from_estimate(measured, curve=curve),
        LERProfile.from_estimate(measured),
    )
    assert (
        np.flatnonzero(with_curve.modeled_weights).tolist()
        == list(range(2, 31, 2))
        == np.flatnonzero(without.modeled_weights).tolist()
    )
    assert (
        with_curve.metadata["sources"]
        == {"exact": [0, *range(1, 31, 2)], "curve": list(range(2, 31, 2))}
        and "interpolated" in without.metadata["sources"]
    )
    np.testing.assert_allclose(with_curve.conditional_ler[4:], f[4:], rtol=0.15)
    np.testing.assert_allclose(
        without.conditional_ler[2:29:2], (f[1:28:2] + f[3:30:2]) / 2, atol=1e-15
    )
    a, b, truth = with_curve.curve(scale=1), without.curve(scale=1), Exact(e).ler(1)
    # without the curve, those f(n) can be anything up to 1
    assert covers(a, truth) and covers(b, truth) and b.high > 10 * a.high
    w = (
        np.exp(-e.total_rate)
        * e.total_rate ** np.arange(31)
        / [math.factorial(n) for n in range(31)]
    )
    assert a.modeled_probability_mass == pytest.approx(
        w[2:31:2].sum()
    ) and a.modeled_ler == pytest.approx((w * with_curve.conditional_ler)[2:31:2].sum())
    # all values of the curve can be too low or too high together
    for end, of_curve in zip((a.low, a.high), with_curve.interval):
        assert end == pytest.approx(w @ np.where(with_curve.modeled_weights, of_curve, f))
    with pytest.warns(
        UserWarning,
        match=r"at scale = 1, much of the logical error rate comes from numbers of faults that were not measured",
    ):
        with_curve.evaluate(scale=1)


def test_a_profile_does_not_answer_beyond_its_data():
    circuit = SIDNoiseModel(0.01).apply(stim.Circuit(VOTE))
    profile = exact_profile(circuit, None, 0.01, top=3)
    assert 0.2 < profile.max_p < 0.5
    # up to a tenth may be missing
    assert profile.evaluate(0.99 * profile.max_p) == pytest.approx(
        vote(0.99 * profile.max_p), rel=0.11
    )
    curve = profile.curve(1.2 * profile.max_p)
    assert curve.ler < vote(1.2 * profile.max_p) < curve.high  # and the interval allows for it
    with pytest.raises(
        ValueError,
        match=r"^p = 0\.\d+ is too much for this profile: shots with more than 3 faults matter there",
    ):
        profile.evaluate([1e-3, 1.05 * profile.max_p])
    with pytest.raises(ValueError, match="^scale = "):
        profile.evaluate(scale=1.05 * profile.max_scale)


def test_vague_values_come_with_a_warning():
    e = Experiment(repetition(5, 3, 1e-3))
    profile = LERProfile.from_estimate(stratified(e, shots=300, seed=3))
    curve = profile.curve(scale=1)
    assert curve.high > 10 * curve.low
    with pytest.warns(UserWarning, match="hardly more than the order of magnitude"):
        profile.evaluate(scale=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        LERProfile.from_estimate(
            stratified(Experiment(repetition(3, 2, 0.01)), shots=20_000, seed=3)
        ).evaluate(scale=1)


def test_p_means_nothing_for_other_noise():
    """The rates of SI1000 are not proportional to p.

    So its profile refuses p instead of taking it for something else.
    """
    circuit = repetition(3, 2, 0.01).without_noise()
    profile = Scaler(time_budget=0.5, seed=1).profile_from_file(
        circuit, noise=SI1000NoiseModel(0.01)
    )
    with pytest.raises(ValueError, match="give scale="):
        profile.evaluate(0.01)
    with pytest.raises(ValueError, match="polynomial"):
        profile.to_polynomial()
    truth = Exact(Experiment(SI1000NoiseModel(0.01).apply(circuit)))
    assert profile.max_p is None and profile.reference_p is None
    np.testing.assert_allclose(
        profile.evaluate(scale=[1, 0.1]), [truth.ler(1), truth.ler(0.1)], rtol=1e-9
    )
    with pytest.raises(ValueError, match="give p_values"):
        LERProfile([0, 0.5]).evaluate(scale=1)
    for wrong in ({}, {"p_values": 0.1, "scale": 1}):
        with pytest.raises(TypeError, match="either"):
            profile.evaluate(**wrong)


def test_only_methods_that_know_the_strata_give_a_profile():
    e = Experiment(repetition(3, 2, 0.05))
    with pytest.raises(ValueError, match="monte_carlo does not measure f"):
        LERProfile.from_estimate(monte_carlo(e, shots=100))
    with pytest.raises(ValueError, match="post-selection"):
        LERProfile.from_estimate(
            stratified(Experiment(repetition(3, 2, 0.05), postselect=(0,)), shots=1000)
        )


# What is refused


@pytest.mark.parametrize("bad", [-0.1, 1.01, float("nan"), float("inf"), [0.1, -0.1]])
def test_invalid_p(bad):
    with pytest.raises(ValueError):
        LERProfile([0, 1]).evaluate(bad)
    with pytest.raises(ValueError):
        LERProfile([0, 1], total_rate=1.0, reference_p=0.1).evaluate(bad)


@pytest.mark.parametrize("bad", [-0.1, float("nan"), float("inf")])
def test_invalid_scale(bad):
    with pytest.raises(ValueError):
        LERProfile([0, 1], total_rate=1.0).evaluate(scale=bad)


@pytest.mark.parametrize("bad", [0, -1, 2.5, True])
def test_invalid_chunk_size(bad):
    with pytest.raises(ValueError):
        LERProfile([0, 1]).evaluate(0.2, max_working_elements=bad)


@pytest.mark.parametrize(
    "rates,options",
    [
        ([], {}),
        ([[0, 1]], {}),
        ([0, math.nan], {}),
        ([0, 1.1], {}),
        ([0, 1], {"modeled_weights": [0, 1]}),
        ([0, 1], {"modeled_weights": [True]}),
        ([0, 1], {"sample_counts": [0, -1]}),
        ([0, 1], {"sample_counts": [0.0, 1.0]}),
        ([0, 1], {"failure_counts": [0, 1]}),
        ([0, 1], {"metadata": []}),
        ([0, 1], {"total_rate": -1.0}),
        ([0, 1], {"total_rate": math.inf}),
        ([0, 1], {"reference_p": 0.01}),
        ([0, 1], {"total_rate": 1.0, "reference_p": 0.75}),
        ([0, 1], {"low": [0]}),
        ([0, 1], {"high": [0, math.nan]}),
        ([0, 1], {"covariance": [0, -1]}),
        ([0, 1], {"covariance": [[0, 1]]}),
        ([0, 1], {"joint": [0]}),
        ([0, 1], {"hidden": [0]}),
        ([0, 1], {"groups": [0, 1]}),
        ([0, 1], {"groups": [[0, 0, 1]]}),
        ([0, 1], {"groups": [[0, np.nan]]}),
        ([0, 1], {"tops": [0, 1]}),
        ([0, 1], {"tops": [[0, 0, 1]]}),
        ([0, 1], {"tops": [[0, np.nan]]}),
        ([0, 1], {"tops": [[0, -1]]}),
        ([0, 1], {"tries": -1}),
    ],
)
def test_invalid_spectrum(rates, options):
    with pytest.raises(ValueError):
        LERProfile(rates, **options)


# Files


def test_files_keep_everything(tmp_path):
    e, chains = (
        method(Experiment(repetition(9, 3, 0.01)), scales=(1, 0.1, 3), shots=100_000, seed=2)
        for method in (ladder, min_weight)
    )
    # correlated errors
    assert np.isfinite(e.spectrum.df) and (e.spectrum.cov != np.diag(np.diag(e.spectrum.cov))).any()
    assert e.spectrum.groups.any()  # and what every island adds
    assert chains.spectrum.tops.any() and chains.spectrum.tries  # and the largest tries
    for profile in (
        LERProfile.from_estimate(e, metadata={"name": "d = 5"}),
        LERProfile.from_estimate(chains),
        LERProfile([0, 0.2, 0.8], modeled_weights=[False, True, False]),
    ):
        profile.save(tmp_path / "profile.json")
        loaded = LERProfile.load(tmp_path / "profile.json")
        asked = {"scale": [0.1, 1, 2]} if profile.total_rate else {"p_values": [0.1, 0.5]}
        for name in (
            "p",
            "ler",
            "modeled_ler",
            "modeled_probability_mass",
            "low",
            "high",
            "scale",
            "possible",
        ):
            np.testing.assert_array_equal(
                getattr(loaded.curve(**asked), name), getattr(profile.curve(**asked), name)
            )
        for name in ("num_noise", "metadata", "total_rate", "reference_p", "df"):
            assert getattr(loaded, name) == getattr(profile, name)
        for name in ("conditional_ler", "modeled_weights", "sample_counts", "failure_counts"):
            np.testing.assert_array_equal(getattr(loaded, name), getattr(profile, name))


OLD = {  # as version 1.1 wrote it
    "format": "scalerqec.ler-profile",
    "schema_version": 1,
    "num_noise": 3,
    "conditional_ler": [0.0, 0.0, 12 / 27, 20 / 27],
    "modeled_weights": [False, False, True, False],
    "sample_counts": [0, 10, 0, 1000],
    "failure_counts": [0, 0, 0, 740],
    "metadata": {"code_distance": 3},
}


def test_files_of_version_1_1(tmp_path):
    (tmp_path / "old.json").write_text(json.dumps(OLD))
    profile = LERProfile.load(tmp_path / "old.json")
    curve = profile.curve(0.1)
    assert (
        curve.ler == pytest.approx(vote(0.1))
        and profile.metadata == {"code_distance": 3}
        and profile.num_noise == 3
    )
    # At that time nobody said how wrong the values from the curve can be, and "never" meant "not in
    # 10 shots".
    assert (
        curve.modeled_ler == pytest.approx(3 * 0.1**2 * 0.9 * 12 / 27)
        and curve.high > 3 * 0.1**2 * 0.9
    )
    with pytest.warns(UserWarning) as said:
        profile.evaluate(0.1)
    assert (
        "at p = 0.1, much of the logical error rate comes from numbers of faults that were not "
        "measured"
        in str(said[0].message)
        and len(said) == 2
    )


@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", 3),
        ("schema_version", True),
        ("schema_version", "2"),
        ("format", "other"),
        ("num_noise", 100),
        ("extra", 1),
        ("metadata", None),
    ],
)
def test_damaged_files(tmp_path, version, key, value):
    path = tmp_path / "profile.json"
    LERProfile([0, 0.5]).save(path)
    data = json.loads(path.read_text()) if version == 2 else dict(OLD)
    if key == "metadata":
        del data[key]
    else:
        data[key] = value
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        LERProfile.load(path)


@pytest.mark.parametrize("content", [b"{}", b"[]", b"no JSON", b"PK\x03\x04\xff"])
def test_files_that_are_no_profiles(tmp_path, content):
    (tmp_path / "file").write_bytes(content)
    with pytest.raises(ValueError, match="file is not a profile that"):
        LERProfile.load(tmp_path / "file")


# Figures


def test_plot():
    import matplotlib.pyplot as plt

    profile = LERProfile([0, 0.5])
    ax = profile.plot([0.01, 0.1], label="fixed decoder")
    assert (
        ax.get_xscale() == ax.get_yscale() == "log" and ax.get_xlabel() == "physical error rate p"
    )
    np.testing.assert_allclose(ax.lines[0].get_ydata(), [0.005, 0.05])
    plt.close(ax.figure)
    ax = profile.plot([0, 1])
    assert ax.get_xscale() == "linear"
    plt.close(ax.figure)
    for wrong in ([], [[0.1]], 0.1):
        with pytest.raises(ValueError):
            profile.plot(wrong)


def test_plot_shows_what_was_not_measured():
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    profile = LERProfile(
        [0, 0.001, 0.5, 0.5], modeled_weights=[False, True, False, False], total_rate=0.5
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the picture says it
        assert profile.plot(scale=[0.001, 0.01, 0.1, 1.0], ax=ax, color="black") is ax
    solid, dashed = ax.lines
    assert np.isnan(solid.get_ydata()).tolist() == [True, True, False, False]
    assert (solid.get_linestyle(), dashed.get_linestyle(), dashed.get_color()) == (
        "-",
        "--",
        "black",
    )
    # it reaches the first solid point
    assert np.isnan(dashed.get_ydata()).tolist() == [False, False, False, True]
    # the interval
    assert len(ax.collections) == 1 and ax.get_xlabel() == "factor for all fault rates"
    with pytest.raises(ValueError, match="too much"):
        profile.plot(scale=[1, 100], ax=ax)
    plt.close(fig)


# Measuring one


def test_no_profile_before_a_run():
    with pytest.raises(RuntimeError, match="successful fit"):
        Scaler().get_profile()


def test_the_way_from_a_file_to_a_curve(tmp_path, capsys):
    path = tmp_path / "vote.stim"
    path.write_text(VOTE)
    scaler = Scaler(time_budget=1, seed=1)
    profile = scaler.profile_from_file(path, 3, decoder_reference_p=0.01)
    p = np.geomspace(1e-5, 0.2, 20)
    np.testing.assert_allclose(profile.evaluate(p), vote(p), rtol=1e-9)
    assert not profile.modeled_weights.any() and profile.reference_p == 0.01
    about = profile.metadata
    assert (
        about["decoder_policy"],
        about["decoder_reference_p"],
        about["num_noise"],
        about["code_distance"],
        about["decoder"],
    ) == ("fixed", 0.01, 3, 3, "PyMatching")
    assert "p = 0.01: LER = 0.000133" in capsys.readouterr().out
    curve = scaler.calculate_LER_curve_from_file(path, [0.1, 0.2], 3)
    np.testing.assert_allclose(curve.ler, vote([0.1, 0.2]), rtol=1e-9)
    assert scaler.get_profile().evaluate(0.05) == pytest.approx(vote(0.05), rel=1e-9)
    for wrong in (0, 0.75, -1, None):
        with pytest.raises(ValueError):
            scaler.calculate_LER_curve_from_file(path, [0.1], decoder_reference_p=wrong)
