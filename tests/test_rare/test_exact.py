"""The referee of all other tests, against sums over all outcomes and over all lists of faults."""

from fractions import Fraction
from math import comb

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.rare import Exact, Experiment, exact
from scalerqec.rare.estimate import poisson_weights

from .small import RandomCase, repetition, spectrum, surface


def test_exact_agrees_with_the_law_of_the_outcomes():
    """Exclusive faults, coins, constant flips, post-selection, several observables, any decoder."""
    grouped = 0
    for seed in range(120):
        case = RandomCase(
            seed, coins=seed % 3 == 0, postselect=seed % 2 == 0, conditions=seed % 5 < 2
        )
        experiment = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        grouped += experiment.table.group.any()
        referee = Exact(experiment)
        for scale, law in ((1.0, case.law()), (0.3, case.scaled_law(experiment.table, 0.3))):
            # nan: no shot is kept
            assert (referee.acceptance(scale), referee.ler(scale)) == pytest.approx(
                case.rates(law), abs=1e-13, nan_ok=True
            )
    assert grouped > 40


def test_failure_spectrum_agrees_with_all_lists():
    tested = 0
    for seed in range(200, 240):
        case = RandomCase(seed, coins=seed % 2 == 0, postselect=True, conditions=seed % 3 == 0)
        experiment = Experiment(case.circuit, case.decoder, postselect=case.postselect)
        if len(experiment.rates) <= 7:
            np.testing.assert_allclose(
                Exact(experiment).f(3), spectrum(case, experiment.table, 3), atol=1e-14
            )
            tested += 1
    assert tested > 20


def test_an_exclusive_channel_among_very_many_faults():
    """Binomial coefficients of 1030 events are too large for a float: once f(n) was nan."""
    faults = "E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X1\nREPEAT 2000 {\nX_ERROR(0.1) 0 1 2\n}"
    experiment = Experiment(
        f"R 0 1 2\n{faults}\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] "
        "rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    referee = Exact(experiment)
    assert experiment.table.group.any() and 650 < experiment.total_rate < 700
    assert poisson_weights(experiment.total_rate, 1200) @ referee.f(1200) == pytest.approx(
        referee.ler(), rel=1e-11
    )


@pytest.mark.parametrize("p", [1e-2, 1e-5])
def test_small_rates_keep_their_digits(p):
    """The sum over characters alone has errors of 1e-16.

    Here the answer is a binomial tail, down to 1e-23.
    """
    d = 9
    qubits = " ".join(map(str, range(d)))
    text = [f"R {qubits}", f"X_ERROR({p}) {qubits}", f"M {qubits}"] + [
        f"DETECTOR rec[{i - d}] rec[{i + 1 - d}]" for i in range(d - 1)
    ]
    referee = Exact(Experiment(stim.Circuit("\n".join([*text, "OBSERVABLE_INCLUDE(0) rec[-1]"]))))
    for scale in (1.0, 0.1):
        q = -np.expm1(scale * np.log1p(-2 * p)) / 2
        assert referee.ler(scale) == pytest.approx(
            sum(comb(d, k) * q**k * (1 - q) ** (d - k) for k in range(5, d + 1)), rel=1e-10
        )


@pytest.mark.parametrize("p", [1e-3, 1e-6, 1e-9])
def test_rare_faults_besides_frequent_ones(p):
    """Errors of the data are much rarer than those of the checks.

    The weights of the strata do not help then, and the answer was 15 % too low at 1e-7. The truth
    is calculated with fractions, from the errors that Stim finds.
    """
    d, rounds = 3, 3
    data = " ".join(map(str, range(d)))
    text = [f"R {data}"]
    for r in range(rounds):
        text += [
            f"X_ERROR({p}) {data}",
            f"MPP(0.1) {' '.join(f'Z{i}*Z{i + 1}' for i in range(d - 1))}",
        ]
        text += [
            f"DETECTOR rec[{i + 1 - d}]" + (f" rec[{i + 2 - 2 * d}]" if r else "")
            for i in range(d - 1)
        ]
    text += (
        [f"M {data}"]
        + [f"DETECTOR rec[{i - d}] rec[{i + 1 - d}] rec[{i + 1 - 2 * d}]" for i in range(d - 1)]
        + ["OBSERVABLE_INCLUDE(0) rec[-1]"]
    )
    circuit = stim.Circuit("\n".join(text))
    # of the detectors and the observable
    law = [Fraction(1)] + [Fraction(0)] * (2 ** (circuit.num_detectors + 1) - 1)
    for error in circuit.detector_error_model():
        if error.type == "error":
            flips = sum(
                1 << (t.val if t.is_relative_detector_id() else circuit.num_detectors)
                for t in error.targets_copy()
            )
            q = Fraction(error.args_copy()[0])
            law = [(1 - q) * x + q * law[i ^ flips] for i, x in enumerate(law)]
    syndromes = np.arange(2**circuit.num_detectors)
    predicted = pymatching.Matching(
        circuit.detector_error_model(decompose_errors=True)
    ).decode_batch((syndromes[:, None] >> np.arange(circuit.num_detectors) & 1).astype(np.uint8))[
        :, 0
    ]
    truth = sum(law[s + (1 - int(o)) * len(syndromes)] for s, o in zip(syndromes, predicted))
    assert (
        Exact(Experiment(circuit)).ler() == pytest.approx(float(truth), rel=1e-12)
        and truth < 40 * p**2
    )


@pytest.mark.parametrize("channel", ["DEPOLARIZE1(0.01)", "PAULI_CHANNEL_1(0.02,0.001,0.3)"])
def test_detectors_that_matching_does_not_use_change_nothing(channel):
    """In the second case an invisible Z keeps an X out: they are exclusive."""
    circuit = stim.Circuit(
        str(surface(3, 2, 1e-2).flattened()).replace("DEPOLARIZE1(0.01)", channel)
    )
    reduced, full = Experiment(circuit), Experiment(circuit)
    assert reduced.sees.sum() < circuit.num_detectors
    full.decoder.sees = np.ones(circuit.num_detectors, bool)
    full._compile()
    assert len(full.rates) > len(reduced.rates)
    for scale in (1.0, 0.2):
        assert Exact(reduced).ler(scale) == pytest.approx(Exact(full).ler(scale), rel=1e-12)


def test_what_exact_refuses():
    with pytest.raises(ValueError, match="too many for the exact method"):
        exact(Experiment(surface(5, 5, 1e-3)))
    experiment = Experiment(repetition(3, 1, 1e-2))
    experiment.cancels = False
    with pytest.raises(ValueError, match="sum .XOR. of the contributions"):
        exact(experiment)
