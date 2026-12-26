"""`LERPolynomial`: the same numbers in every form, files, and the ranges of p that the samples
determine.
"""

import base64
import io
import json
import math
from decimal import Decimal, localcontext

import numpy as np
import pytest
import sympy as sp
from scipy.stats import binom

from scalerqec.decoding import Decoder
from scalerqec.Stratified import LERPolynomial, LinearNoiseModel
from scalerqec.Stratified.noise_polynomial import covered_ranges, log_rest, log_sum, log_sums

from . import version_1_files
from .test_general_noise import surface


def never(det):
    return np.zeros((len(det), 1), bool)


@pytest.fixture(scope="module")
def profile():
    """Two qubits with rates 1, 2 and 3: the failure rate is a polynomial of degree 3."""
    model = LinearNoiseModel(
        "R 0 1\nDEPOLARIZE2(.2) 0 1\nX_ERROR(.4) 0\nX_ERROR(.6) 1\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-2]",
        0.2,
    )
    return model.sample_profile(never, shots_per_weight=1000, seed=58, exact_budget=0)


def test_the_polynomial_in_every_form(profile):
    polynomial, ps = profile.to_polynomial(), np.linspace(0, profile.model.max_p, 301)
    direct = np.array([e.ler for e in profile.curve(ps)])
    np.testing.assert_allclose(polynomial(ps, extrapolate=True), direct, rtol=2e-13, atol=1e-15)
    # it counts probabilities, not Paulis
    assert polynomial.degree == 3 and profile.model.max_weight == 4
    coefficients = polynomial.power_coefficients()
    assert len(coefficients) == 4 and all(isinstance(c, Decimal) for c in coefficients)
    with localcontext() as context:
        context.prec = 50
        powers = [
            float(sum(c * Decimal(str(p)) ** i for i, c in enumerate(coefficients) if i or c))
            for p in ps
        ]
    np.testing.assert_allclose(powers, direct, rtol=2e-13, atol=1e-15)
    symbol = sp.Symbol("noise")
    np.testing.assert_allclose(
        sp.lambdify(symbol, polynomial.to_sympy(symbol, expanded=True), "numpy")(ps),
        direct,
        rtol=2e-13,
        atol=1e-15,
    )
    factored = polynomial.to_sympy()
    assert factored.free_symbols == {sp.Symbol("p")}
    assert float(factored.subs("p", 0.01)) == pytest.approx(polynomial(0.01, extrapolate=True))


def test_two_qubit_depolarizing_noise_is_not_biased(tmp_path):
    """L(p) = (38 p - 32 p^2) / 15, exactly, although P(failure | weight) depends on p: it cannot be
    measured once and kept.
    """
    model = LinearNoiseModel(
        "R 0 1\nDEPOLARIZE2(.2) 0 1\nX_ERROR(.4) 0\nX_ERROR(.6) 1\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-2]",
        0.2,
    )
    polynomial = model.sample_until_accuracy(never, [0.001, 0.1, 1 / 3]).to_polynomial()
    assert polynomial(0.001) == pytest.approx(0.0025312, rel=1e-12)
    kept = (
        model.weight_distribution(0.001) @ model.enumerate_histories(never, 0.2)["conditional_ler"]
    )
    assert kept == pytest.approx(0.87 * polynomial(0.001), rel=0.01)  # 13 % too small
    np.testing.assert_allclose(
        [float(c) for c in polynomial.power_coefficients()], [0, 38 / 15, -32 / 15, 0], atol=3e-14
    )


def test_a_saved_polynomial_needs_no_circuit(profile, tmp_path, monkeypatch):
    polynomial = profile.to_polynomial()
    polynomial.save(tmp_path / "polynomial")  # exactly this name
    monkeypatch.setattr(
        LinearNoiseModel, "__init__", lambda *args, **kwargs: pytest.fail("read a circuit")
    )
    loaded, ps = LERPolynomial.load(tmp_path / "polynomial"), np.array([[0, 0.01], [0.1, 0.3]])
    np.testing.assert_array_equal(loaded(ps, extrapolate=True), polynomial(ps, extrapolate=True))
    assert (
        loaded.degree == polynomial.degree
        and loaded.metadata == polynomial.metadata
        and loaded.covered == polynomial.covered is not None
    )
    copy = loaded.metadata
    copy["meaning"] = "changed"
    assert loaded.metadata != copy
    with pytest.raises(ValueError):
        loaded.rates.flags.writeable = True


def test_files_of_version_1():
    polynomial = LERPolynomial.load(io.BytesIO(base64.b64decode(version_1_files.POLYNOMIAL)))
    # nothing is known about it
    assert polynomial.covered is None and polynomial.is_covered([0, 0.7]).all()
    p, ler, *_ = zip(*version_1_files.CURVE)
    assert polynomial(p) == pytest.approx(ler, rel=1e-12)
    assert polynomial.metadata["profile_metadata"] == {"code": "repetition"}


@pytest.mark.filterwarnings("ignore:The circuit contains no noise")
def test_no_noise(tmp_path):
    model = LinearNoiseModel("R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1)
    for budget in (0, None):
        polynomial = model.sample_profile(
            never, shots_per_weight=2, exact_budget=budget
        ).to_polynomial()
        assert polynomial.num_terms == 0 and polynomial.degree == 0 and polynomial.covered is None
        assert polynomial(100) == 0 and polynomial([]).shape == (0,)
        assert polynomial.to_sympy() == 0 and polynomial.power_coefficients() == (Decimal(0),)
        polynomial.save(tmp_path / "zero")
        assert LERPolynomial.load(tmp_path / "zero")(1) == 0


def test_a_tiny_reference_and_the_ends_of_the_domain():
    model = LinearNoiseModel("R 0\nX_ERROR(1e-310) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 1e-310)
    polynomial = model.sample_profile(never, shots_per_weight=2).to_polynomial()
    np.testing.assert_allclose(polynomial([0, 0.01, 0.5, 1]), [0, 0.01, 0.5, 1], rtol=1e-12)
    assert float(polynomial.power_coefficients()[1]) == pytest.approx(1, rel=1e-12)


def test_equal_terms_are_added_and_the_rate_zero_does_not_count():
    polynomial = LERPolynomial(
        0.1, [0, 1], [1, 2, 1], [[99, 1], [99, 0], [99, 1]], np.log([0.02, 0.01, 0.03]), max_p=1
    )
    assert polynomial.num_terms == 2 and polynomial.degree == 2
    assert (
        polynomial(0.1) == pytest.approx(0.06)
        and polynomial(0) == 0
        and polynomial(1) == pytest.approx(0.01 * 100)
    )
    np.testing.assert_allclose(
        [float(c) for c in polynomial.power_coefficients()],
        [0, 0.05 / 0.09, 0.01 / 0.01 - 0.05 / 0.09],
        rtol=1e-12,
        atol=1e-15,
    )


@pytest.mark.parametrize("most", [2, 300, 70_000])  # numbers of one, two and four bytes
def test_equal_terms_are_found_and_sorted(most):
    rng, numbers = (
        np.random.default_rng(2),
        [x for x in (0, 1, 2, 255, 256, 257, most) if x <= most],
    )
    active, misses, logs = (
        rng.choice(numbers, 500),
        rng.choice(numbers, (500, 2)),
        rng.normal(-5, 2, 500),
    )
    terms: dict = {}
    for k, m, log in zip(active.tolist(), misses.tolist(), logs.tolist()):
        terms[(k, *m)] = terms.get((k, *m), 0) + math.exp(log)
    polynomial = LERPolynomial(0.01, [1, 2], active, misses, logs, max_p=0.2)
    assert np.column_stack([polynomial.active, polynomial.misses]).tolist() == [
        list(term) for term in sorted(terms)
    ]
    np.testing.assert_allclose(
        np.exp(polynomial.log_coefficients), [terms[term] for term in sorted(terms)], rtol=1e-12
    )


def test_many_terms_at_many_p_are_added_in_pieces():
    rng = np.random.default_rng(1)
    active, misses = rng.integers(0, 30, 30_000), rng.integers(0, 300, (30_000, 3))
    polynomial = LERPolynomial(
        0.01, [0.3, 1, 5], active, misses, rng.normal(-20, 3, 30_000), max_p=0.2
    )
    ps = np.concatenate([[0], np.geomspace(1e-4, 0.2, 1500)])
    values = polynomial(ps)
    assert values.shape == (1501,) and polynomial(ps[1:].reshape(30, 50)).shape == (30, 50)
    for i in (0, 1, 700, 999, 1000, 1500):
        p = ps[i]
        with np.errstate(divide="ignore"):
            logs = polynomial.log_coefficients + polynomial.active * (
                np.log(p) - np.log(0.01) if p else 0
            )
        logs = np.where((p == 0) & (polynomial.active > 0), -np.inf, logs)
        for c, m in zip(polynomial.rates, polynomial.misses.T):
            logs = (
                logs
                + m.astype(float) * (math.log1p(-min(c * p, 1 - 1e-300)) - math.log1p(-c * 0.01))
                if c * p < 1
                else np.where(m > 0, -np.inf, logs)
            )
        assert values[i] == pytest.approx(math.fsum(np.exp(logs)), rel=1e-11)


def test_sums_of_logarithms():
    logs = np.array(
        [
            [-1e4, -np.inf, 3],
            [-1e4 + 1, -np.inf, -np.inf],
            [-1e4, -np.inf, 4],
            [0, 1, 700],
            [-np.inf, 1, 701],
        ]
    )
    np.testing.assert_allclose(
        log_sum(logs[:3]),
        [-1e4 + math.log(2 + math.e), -np.inf, 4 + math.log1p(math.exp(-1))],
        rtol=1e-15,
    )
    for column in logs[:, [0, 2]].T:
        np.testing.assert_allclose(
            log_sums(column, np.array([0, 3])),
            [log_sum(column[:3]), log_sum(column[3:])],
            rtol=1e-15,
        )
    assert log_rest(np.array([0, 0.5, 1 - 2**-53, 1, 1 + 2e-16])).tolist() == [
        0,
        math.log(0.5),
        -math.inf,
        -math.inf,
        -math.inf,
    ]


# Where the samples determine the value


@pytest.mark.parametrize(
    "truth",
    [
        [(0, 0), (1e-4, 3e-2)],
        [(0, 0.2)],
        [],
        [(1e-5, 1e-4), (1e-3, 2e-3), (0.1, 0.2)],
        [(0, 1e-3)],
        [(0.15, 0.2)],
        [(0, 0), (0.01, 0.014)],
    ],
)
def test_ranges_are_found_and_never_too_large(truth):
    calls = []

    def good(ps):
        calls.append(len(ps))
        return np.any([(ps >= a) & (ps <= b) for a, b in truth] + [np.zeros(len(ps), bool)], axis=0)

    ranges, step = covered_ranges(0.01, 0.2, good), 10 ** (1 / 8 / 16) + 1e-3
    expected = [(max(a, 0.0), b) for a, b in truth]
    if truth and truth[0][0] == 0 < truth[0][1]:  # p = 0 stands for itself
        expected = [(0, 0), (1e-11, truth[0][1]), *truth[1:]]
    assert len(ranges) == len(expected) and sum(calls) < 300
    for (a, b), (low, high) in zip(ranges, expected):
        assert low <= a * (1 + 1e-12) and a <= low * step and high / step <= b <= high * (1 + 1e-12)


def test_a_circuit_without_noise_is_covered_or_not():
    assert covered_ranges(0.1, math.inf, lambda ps: np.ones(len(ps), bool)) is None
    assert covered_ranges(0.1, math.inf, lambda ps: np.zeros(len(ps), bool)) == ()


def test_values_that_the_samples_do_not_determine_are_refused():
    """GN-10.

    Samples for p = 0.005 used to be evaluated at p = 0.05: 0.115 instead of 0.42, without a word.
    """
    circuit = surface(3, 0.005)
    model = LinearNoiseModel(circuit, 0.005)
    polynomial = model.sample_until_accuracy(
        Decoder(circuit), [0.005], seed=1, exact_budget=300
    ).to_polynomial()
    assert polynomial.is_covered([0.005, 0.05]).tolist() == [True, False] and polynomial(0.005) > 0
    with pytest.raises(
        ValueError, match=r"do not determine it at p = 0.05, only for .*extrapolate=True"
    ):
        polynomial([0.005, 0.05])
    assert polynomial(0.05, extrapolate=True) < 0.3  # wrong, as announced


def test_a_gap_between_two_p():
    """It fails if at least 4 of 400 errors happen.

    At p = 0.0002 and 0.1 the rate is known then, and in between it is not.
    """
    errors = " 0" * 400
    model = LinearNoiseModel(
        f"R 0\nM(0.01){errors}\n"
        + "".join(f"DETECTOR rec[-{k}]\n" for k in range(1, 401))
        + "OBSERVABLE_INCLUDE(0) rec[-1]",
        0.01,
    )

    def decoder(det):
        return (det[:, 0] ^ (det.sum(axis=1) > 3))[:, None]

    run = model.sample_until_accuracy(decoder, [2e-4, 0.1], seed=1, relative_error=0.2)
    assert run.converged
    polynomial = run.to_polynomial()
    for p in (2e-4, 0.1):
        assert polynomial(p) == pytest.approx(binom.sf(3, 400, p), rel=0.2)
    assert not polynomial.is_covered(0.03)
    with pytest.raises(ValueError, match=" or "):
        polynomial(0.03)
    for a, b in polynomial.covered:  # and what is said to be covered is right
        for p in np.geomspace(max(a, 1e-9), max(b, 1e-9), 5) if b else []:
            assert polynomial(p) == pytest.approx(binom.sf(3, 400, p), rel=0.8, abs=1e-300)


def test_the_message_names_the_good_ranges():
    def with_ranges(covered):
        return LERPolynomial(0.1, [1], [1], [[0]], [0], max_p=1, covered=covered)

    for covered, words in (
        ([(0, 0)], "at any p > 0. "),
        ([(0.2, 0.2)], "at p = 0.5, only for p = 0.2. "),
        ([(0, 0), (0.01, 0.1), (0.3, 0.3)], "at p = 0.5, only for 0.01 <= p <= 0.1 or p = 0.3. "),
        ([(x / 100, x / 100) for x in range(1, 12)], "or p = 0.09 or .... "),
    ):
        with pytest.raises(ValueError, match="do not determine it") as error:
            with_ranges(covered)(0.5)
        assert words in str(error.value)
    assert with_ranges([(0.1, 0.2)]).is_covered(
        [0.0999, 0.1 * (1 - 1e-13), 0.2 * (1 + 1e-13), 0.2001]
    ).tolist() == [False, True, True, False]
    for wrong in ([(0.2, 0.1)], [(0.1, 1.1)], [(-0.1, 0.1)]):
        with pytest.raises(ValueError, match="covered ranges"):
            with_ranges(wrong)


@pytest.mark.parametrize(
    "requested, p, advice",
    [
        (None, 0.1, "more samples or larger weights, or"),
        (None, 0.06, "more samples or larger weights, or"),
        (None, 0.19, "more samples or larger weights, or"),
        (None, 0.01, "samples for this p, with"),
        (None, 0.5, "samples for this p, with"),
        ([0.001, 0.4], 0.4, "more samples, or"),
        ([0.001, 0.4], 0.1, "samples for this p, with"),
    ],
)
def test_the_advice_fits_the_samples(requested, p, advice):
    """They were drawn at the reference p = 0.1, or for the requested p.

    There only more of them help. Another reference_p was once advised everywhere: also at the
    reference, and where a changed reference_p would change the meaning of p.
    """
    metadata = {"accuracy_control": {"requested_p_values": requested}} if requested else {}
    polynomial = LERPolynomial(
        0.1, [1], [1], [[0]], [0], max_p=1, covered=[(0, 0), (1e-9, 1e-5)], metadata=metadata
    )
    with pytest.raises(ValueError, match=f"only for 1e-09 <= p <= 1e-05. Take {advice} "):
        polynomial(p)


def test_the_advice_of_real_runs():
    model = LinearNoiseModel(surface(3, 0.002), 0.002)
    decoder = Decoder(model.circuit)
    # large weights are missing
    profile = model.sample_profile(
        decoder, shots_per_weight=100, max_weight=2, exact_budget=40_000, seed=1
    )
    run = model.sample_until_accuracy(decoder, [1e-4], seed=1)
    for polynomial, p, advice in (
        (profile.to_polynomial(), 0.002, "more samples or larger weights"),
        (profile.to_polynomial(), 0.02, "samples for this p"),
        (run.to_polynomial(), 0.02, "samples for this p"),
    ):
        assert polynomial.covered[-1][1] > 1e-5
        with pytest.raises(ValueError, match=f"only for .* Take {advice}"):
            polynomial(p)


# Wrong use


@pytest.mark.parametrize("p", [-1, math.nan, math.inf, 0.34])
def test_wrong_p(profile, p):
    with pytest.raises(ValueError, match="p must be"):
        profile.to_polynomial()(p)
    with pytest.raises(ValueError, match="p must be"):
        profile.curve([p])


def test_wrong_expansions(profile, tmp_path):
    polynomial = profile.to_polynomial()
    for options, match in (
        ({"max_degree": 2}, "exceeds max_degree"),
        ({"precision": 3}, "precision"),
        ({"precision": True}, "precision"),
        ({"max_degree": -1}, "max_degree"),
    ):
        with pytest.raises(ValueError, match=match):
            polynomial.power_coefficients(**options)
    with pytest.raises(TypeError, match="symbol"):
        polynomial.to_sympy(3)
    with pytest.raises(ValueError, match="one-dimensional"):
        profile.curve([[0.1]])
    assert profile.curve([]) == []
    for manifest in (
        {"format": "wrong", "version": 1},
        {"format": "scalerqec.ler-polynomial", "version": 2},
    ):
        np.savez(tmp_path / "bad.npz", manifest=np.array(json.dumps(manifest)))
        with pytest.raises(ValueError, match="format"):
            LERPolynomial.load(tmp_path / "bad.npz")
    (tmp_path / "text").write_text("{}")
    with pytest.raises(ValueError, match="Unsupported format: .*text contains no arrays"):
        LERPolynomial.load(tmp_path / "text")


@pytest.mark.parametrize(
    "args, match",
    [
        ((0, [1], [1], [[0]], [0], 1), "reference"),
        ((0.1, [-1], [1], [[0]], [0], 1), "rate"),
        ((0.1, [1], [0.5], [[0]], [0], 1), "active"),
        ((0.1, [1], [1], [[-1]], [0], 1), "misses"),
        ((0.1, [1], [1], [[0]], [math.nan], 1), "nonfinite"),
        ((0.1, [1], [1], [[0, 0]], [0], 1), "shapes"),
        ((0.1, [1], [1], [[0]], [0], 2), "exceeds the channel"),
        ((0.1, [1], [1], [[0]], [0], 0.05), "domain"),
    ],
)
def test_wrong_terms(args, match):
    *terms, max_p = args
    with pytest.raises(ValueError, match=match):
        LERPolynomial(*terms, max_p=max_p)
