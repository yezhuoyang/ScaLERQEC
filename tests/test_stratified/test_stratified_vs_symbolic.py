"""Strata against the exact polynomials of SymbolicLERcalc, on small bundled circuits."""

from math import comb, factorial
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.QEC import SIDNoiseModel
from scalerqec.rare import Exact, Experiment
from scalerqec.Stratified import Scaler, StratifiedLERcalc
from scalerqec.Stratified.profile import strength
from scalerqec.Symbolic import SymbolicLERcalc

SMALL = Path(__file__).parents[2] / "stimprograms" / "small"
NAMES = [
    "simple",
    "1cnot",
    "1cnot1R",
    "1cnoth",
    "2cnot",
    "2cnot2",
    "simpleh",
    "simpleMultiObs",
    "repetition3r2",
    "surface3r1",
]


def test_logical_error_rates_and_strata():
    """At the p of the measurement and, without new samples, at a third and at a tenth of it.

    Then f(n) itself, for every n.
    """
    p, rates, strata = 0.02, [], []
    for seed, name in enumerate(NAMES):
        symbolic, calculator = (
            SymbolicLERcalc(),
            StratifiedLERcalc(p, sampleBudget=20_000, seed=seed),
        )
        truth = symbolic.calculate_LER_from_file(SMALL / name, p)
        calculator.calculate_LER_from_file(SMALL / name)
        for scale in (1.0, 1 / 3, 0.1):
            there, exact = (
                calculator.estimate.at(scale),
                truth if scale == 1 else symbolic.evaluate_LER(float(strength(scale, p))),
            )
            rates.append(there.low * (1 - 1e-9) <= exact <= there.high * (1 + 1e-9))
            assert there.low / 1.5 < exact < 1.5 * there.high, (name, scale)
        f = Exact(Experiment(SIDNoiseModel(p).apply(stim.Circuit.from_file(SMALL / name)))).f(12)
        strata += [
            s.low - 1e-9 <= f[s.n] <= s.high + 1e-9 for s in calculator.estimate.strata if s.n <= 12
        ]
    assert np.mean(rates) >= 0.9 and np.mean(strata) >= 0.93 and len(strata) > 60


@pytest.mark.parametrize("name", NAMES)
def test_events_and_places(name):
    """What n and w have to do with each other.

    Of m fault events in any of the N places, the decoder or an observable notices each with the
    same probability q, and events in one place can cancel. So

        sum over n of P(n of m are noticed) f(n) = sum over w of P(m events leave w faulty places)
        P(failure | w faulty places).
    """
    p, symbolic = 0.01, SymbolicLERcalc()
    symbolic.calculate_LER_from_file(SMALL / name, p)
    places = symbolic.get_totalnoise()
    e = Experiment(SIDNoiseModel(p).apply(stim.Circuit.from_file(SMALL / name)))
    q = e.total_rate / (-0.75 * places * np.log1p(-4 * p / 3))
    f, top = Exact(e).f(6), min(6, places)
    of_places = np.array([float(symbolic.subspace_LER(w)) for w in range(top + 1)])
    # k events in one place leave a fault with probability 3/4 (1 - (-1/3)^k). As a power series in
    # z, with z^k / k! for k events:
    k = np.arange(7)
    fault = 0.75 * (1 - (-1 / 3.0) ** k) / [factorial(i) for i in k]
    none = 1 / np.array([factorial(i) for i in k]) - fault

    def power(series, n):
        return np.convolve(power(series, n - 1), series)[:7] if n else np.eye(1, 7)[0]

    # row w, column m
    faulty = np.array(
        [
            comb(places, w) * np.convolve(power(fault, w), power(none, places - w))[:7]
            for w in range(top + 1)
        ]
    )
    for m in range(7):
        leaves = faulty[:, m] * factorial(m) / places**m
        noticed = [comb(m, n) * q**n * (1 - q) ** (m - n) for n in range(m + 1)]
        assert leaves.sum() == pytest.approx(1) and noticed @ f[: m + 1] == pytest.approx(
            leaves @ of_places, abs=1e-12
        )


@pytest.mark.parametrize("name", ["simple", "2cnot", "repetition3r2", "surface3r1"])
def test_one_measurement_gives_the_exact_polynomial(name):
    """The profile of a small circuit is exact.

    As a polynomial in p it is the one that SymbolicLERcalc finds in another way.
    """
    symbolic, p = SymbolicLERcalc(), np.geomspace(1e-6, 0.1, 11)
    symbolic.calculate_LER_from_file(SMALL / name, 0.01)
    profile = Scaler(time_budget=5, seed=1).profile_from_file(
        SMALL / name, decoder_reference_p=0.01
    )
    exact = [symbolic.evaluate_LER(float(x)) for x in p]
    np.testing.assert_allclose(profile.evaluate(p), exact, rtol=1e-8)
    np.testing.assert_allclose(profile.to_polynomial()(p), exact, rtol=1e-8)
