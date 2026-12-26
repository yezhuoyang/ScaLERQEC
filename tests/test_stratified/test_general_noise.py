"""`LinearNoiseModel` and `GeneralNoiseProfile`, against every history of small circuits, formulas,
and Stim's sampler.
"""

import base64
import copy
import io
import itertools
import json
import math
import pickle
import time
import tracemalloc

import numpy as np
import pymatching
import pytest
import stim
from scipy.stats import binom

from benchmark.general_noise_oracles import (
    FAMILIES,
    LookupDecoder,
    circuit_at,
    exact_joint,
    exact_profile_variance,
)
from scalerqec.decoding import Decoder
from scalerqec.QEC.noisemodel import NoiseModel, SI1000NoiseModel
from scalerqec.QEC.surface import RepetitionCode
from scalerqec.Stratified import GeneralNoiseProfile, LinearNoiseModel
from scalerqec.Stratified.few_faults import FewFaults
from scalerqec.Stratified.general_noise import GeneralNoiseEstimate, covered

from . import version_1_files
from .history_referee import problem

ONE = "R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"


def never(det):
    return np.zeros((len(det), 1), bool)


def majority(det):
    # d0 = x0 ^ x1 and d1 = x1 ^ x2: qubit 0 is corrected if only d0 is on
    return (det[:, 0] & ~det[:, 1])[:, None]


def repetition(noise):
    return stim.Circuit(
        f"R 0 1 2\n{noise}\nM 0 1 2\nDETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] "
        "rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )


def surface(d=3, p=0.001):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )


def separate_rates(circuit, seed=0):
    """Every noise location gets its own rate, up to twice the old one."""
    rng, result = np.random.default_rng(seed), stim.Circuit()
    for op in circuit.flattened():
        args = op.gate_args_copy()
        if args and stim.gate_data(op.name).is_noisy_gate:
            size, targets = 2 if op.name == "DEPOLARIZE2" else 1, op.targets_copy()
            for i in range(0, len(targets), size):
                result.append(
                    op.name, targets[i : i + size], [a * (1 + rng.random()) for a in args]
                )
        else:
            result.append(op)
    return result


def agrees_with_stim(model, decoder, p, expected, seed=42, shots=100_000):
    det, obs = (
        model.circuit_at(p)
        .compile_detector_sampler(seed=seed)
        .sample(shots, separate_observables=True)
    )
    failures = np.any(decoder(det) != obs, axis=1).sum()
    return (
        binom.sf(failures - 1, shots, expected) > 1e-6
        and binom.cdf(failures, shots, expected) > 1e-6
    )


# Random circuits with every kind of noise: all histories


@pytest.mark.parametrize("seed", range(40))
def test_histories_against_the_referee(seed):
    p = problem(seed)
    h, model = p.histories, LinearNoiseModel(p.circuit, 0.01)
    # noise locations
    assert len(model._factors) == len(h.locations)
    for factor, location in zip(model._factors, h.locations):
        assert factor.weights.tolist() == location.weights
        for q in (0, 0.004, model.max_p):
            np.testing.assert_allclose(
                factor.probabilities(q),
                np.maximum(location.probabilities(q / 0.01), 0),
                rtol=1e-12,
                atol=4e-16,
            )
    # what the histories do, how probable they are, and which of them the decoder gets wrong
    histories = np.where(h.outcomes > 0, model._first[:-1] + h.outcomes - 1, 0)
    np.testing.assert_array_equal(model._outcomes(histories), h.outcomes)
    np.testing.assert_array_equal(model._unpack(model._flips(histories)), h.flips)
    np.testing.assert_array_equal(model._judge(p.decoder, model._flips(histories)), p.failed)
    keys, ps = model._keys(histories), [0, 1e-9, 0.003, 0.02, model.max_p * 0.9, model.max_p]
    np.testing.assert_array_equal(keys[:, :2], np.column_stack([h.weight, h.faults]))
    chances = np.array([h.probabilities(q) for q in ps]).T
    np.testing.assert_allclose(
        np.exp(model._log_ratio(keys, ps)) * h.probabilities(0.01)[:, None],
        chances,
        rtol=1e-11,
        atol=2e-16,
    )
    np.testing.assert_allclose(
        np.exp(model._log_quiet + model._log_odds[histories].sum(axis=1)),
        h.probabilities(0.01),
        rtol=1e-12,
    )
    # the same, by weight and by number of faults
    heaviest, most = int(h.weight.max()), int(h.faults.max())
    for limit, top in (
        (None, 0),
        (None, 2),
        (None, most + 1),
        (0, 0),
        (1, 1),
        (heaviest, 0),
        (heaviest, most + 1),
        (2, 3),
    ):
        w = np.zeros(len(h.weight), int) if limit is None else np.minimum(h.weight, limit + 1)
        k, shape = np.minimum(h.faults, top), (1 if limit is None else limit + 2, top + 1)
        law, peak = np.zeros((len(ps), *shape)), np.full((len(ps), *shape), -np.inf)
        with np.errstate(divide="ignore"):
            for i in range(len(ps)):
                np.add.at(law[i], (w, k), chances[:, i])
                np.maximum.at(peak[i], (w, k), np.log(chances[:, i] / h.probabilities(0.01)))
            np.testing.assert_allclose(model._law(ps, limit, top), law, rtol=1e-11, atol=1e-15)
            np.testing.assert_allclose(
                np.exp(model._law(ps, limit, top, log=True)), law, rtol=1e-11, atol=1e-15
            )
        np.testing.assert_allclose(
            np.exp(model._largest_ratio(ps, 0.01, limit, top)), np.exp(peak), rtol=1e-11, atol=1e-13
        )
    # and the enumeration that is offered to users
    for i, q in enumerate(ps):
        exact = model.enumerate_histories(p.decoder, q)
        mass, lost = (
            np.bincount(h.weight, chances[:, i] * x, minlength=model.max_weight + 1)
            for x in (1, p.failed)
        )
        np.testing.assert_allclose(exact["weight_mass"], mass, rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(exact["failure_mass"], lost, rtol=1e-11, atol=1e-15)
        np.testing.assert_allclose(
            exact["conditional_ler"],
            np.divide(exact["failure_mass"], mass, out=np.zeros(len(mass)), where=mass > 0),
            atol=1e-9,
        )
        np.testing.assert_allclose(model.weight_distribution(q), mass, rtol=1e-11, atol=1e-15)
        assert exact["ler"] == pytest.approx(p.rate(q), rel=1e-11, abs=1e-15)
    slow = LinearNoiseModel(p.circuit, 0.01, compile_responses=False)
    slow.compile_responses(method="forced")
    possible = np.isfinite(model._log_odds)
    np.testing.assert_array_equal(slow._signatures[possible], model._signatures[possible])


def test_largest_ratio_leaves_out_what_cannot_happen_at_the_reference():
    model = LinearNoiseModel(repetition("X_ERROR(0.2) 0\nX_ERROR(0.1) 1 2"), 0.1)
    # at p = 0.5 qubit 0 flips for certain
    at_most = model._largest_ratio([0.1, 0.5], 0.5, None, 3)[0, 0]
    assert np.exp(at_most[:2]) == pytest.approx([0, 0.2 * 0.9**2 / 0.5**2])


# Circuits, one by one


def test_rates_that_are_not_alike():
    """The conditional failure rate of a Pauli weight depends on p here, so it cannot be measured at
    one p and used at another.
    """
    model = LinearNoiseModel(
        "R 0 1\nX_ERROR(.1) 0\nX_ERROR(.2) 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]", 0.1
    )
    for p in (0, 0.01, 0.2, 0.5):
        exact = model.enumerate_histories(never, p)
        assert exact["ler"] == pytest.approx(p)
        assert not p or exact["conditional_ler"][1] == pytest.approx((1 - 2 * p) / (3 - 4 * p))
    profile = model.sample_profile(never, shots_per_weight=12_000, seed=9, exact_budget=0)
    for p in (0, 1e-6, 0.01, 0.1, 0.2, 0.5):
        e = profile.evaluate(p)
        assert abs(e.ler - p) <= 5 * e.standard_error + 1e-14 and e.missing_probability_mass < 1e-14


def test_two_qubit_noise():
    """An XX counts two in the Pauli weight; the failure rate is a formula."""
    model = LinearNoiseModel(repetition("DEPOLARIZE2(.08) 0 1\nDEPOLARIZE1(.02) 2"), 0.1)
    assert model.max_weight == 3 and np.bincount(model._factors[0].weights).tolist() == [1, 6, 9]
    profile = model.sample_profile(majority, shots_per_weight=8000, seed=22, exact_budget=0)
    for p in (0, 1e-6, 0.03, 0.1, 0.4, 1.25):
        a, b = 0.8 * p, 0.2 * p
        truth = 4 * a / 15 + 8 * a / 15 * (2 * b / 3)  # both flip, or one of them and qubit 2
        exact = model.enumerate_histories(majority, p)
        assert exact["ler"] == pytest.approx(truth, abs=1e-15)
        np.testing.assert_allclose(
            exact["weight_mass"], np.convolve([1 - a, 0.4 * a, 0.6 * a], [1 - b, b]), atol=1e-14
        )
        assert 0 <= abs(profile.evaluate(p).ler - truth) <= 5 * profile.evaluate(p).standard_error
        assert agrees_with_stim(model, majority, p, truth)


@pytest.mark.parametrize(
    "noise",
    [
        "X_ERROR(.03) 0\nY_ERROR(.05) 1\nZ_ERROR(.07) 2",
        "PAULI_CHANNEL_1(.02,.03,.04) 0 1 2",
        "DEPOLARIZE2(.1) 0 1\nDEPOLARIZE2(.06) 1 2",
        "PAULI_CHANNEL_2(.01,.02,.03,.04,.05,.06,.07,.02,.01,.01,.02,.03,.01,.02,.03) 0 1",
        "E(.1) X0 X1\nELSE_CORRELATED_ERROR(.2) Y1 Y2\nELSE_CORRELATED_ERROR(.3) Z0",
        "HERALDED_ERASE(.15) 0 1",
        "HERALDED_PAULI_CHANNEL_1(.03,.04,.05,.06) 0",
        "E(.1) X0 X1\nELSE_CORRELATED_ERROR(.2) X1 X2\nE(.3) X0 X2\nX_ERROR(.1) "
        "1\nELSE_CORRELATED_ERROR(.4) Z0",
    ],
)
def test_channels_against_the_sampler_of_stim(noise):
    model = LinearNoiseModel(repetition(noise), 0.1)
    profile = model.sample_profile(majority, shots_per_weight=5000, seed=40, exact_budget=0)
    for p in (0.03, 0.12):
        truth = model.enumerate_histories(majority, p)["ler"]
        assert agrees_with_stim(model, majority, p, truth)
        assert (
            abs(profile.evaluate(p).ler - truth) <= 5 * profile.evaluate(p).standard_error + 1e-14
        )


@pytest.mark.parametrize(
    "prepare, measure",
    [
        ("R 0 1", "M(.1) !0 1"),
        ("RX 0 1", "MX(.1) 0 1"),
        ("RY 0 1", "MY(.1) 0 1"),
        ("R 0 1", "MR(.1) 0 1"),
        ("RX 0 1", "MRX(.1) 0 1"),
        ("RY 0 1", "MRY(.1) 0 1"),
        ("RX 0 1", "MXX(.1) 0 1"),
        ("RY 0 1", "MYY(.1) 0 1"),
        ("R 0 1", "MZZ(.1) 0 1"),
        ("R 0 1", "MPP(.1) Z0*Z1 Z0"),
        ("R 0", "MPAD(.1) 0"),
        ("R 0", "HERALDED_PAULI_CHANNEL_1(.1,0,0,0) 0"),
    ],
)
def test_flipped_records_have_no_pauli_weight(prepare, measure):
    model = LinearNoiseModel(f"{prepare}\n{measure}\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1)
    exact = model.enumerate_histories(never, 0.2)
    assert exact["ler"] == pytest.approx(0.2) and exact["weight_mass"][0] == pytest.approx(1)
    assert agrees_with_stim(model, never, 0.2, 0.2)
    profile = model.sample_profile(never, shots_per_weight=4000, seed=1, exact_budget=0)
    assert (
        profile.sampled_weights.tolist() == [0]
        and abs(profile.evaluate(0.2).ler - 0.2) < 5 * profile.evaluate(0.2).standard_error
    )


@pytest.mark.parametrize(
    "circuit, p, truth",
    [
        ("R 0\nHERALDED_ERASE(0.1) 0\nOBSERVABLE_INCLUDE(0) Z0", 0.1, 0.05),
        ("R 0\nX_ERROR(0.1) 0\nMPAD(0.2) 0\nOBSERVABLE_INCLUDE(0) Z0", 0.1, 0.1),
        (
            "R 0\nX_ERROR(0.1) 0\nMPAD(0.2) 0\nOBSERVABLE_INCLUDE(0) Z0 rec[-1]",
            0.1,
            0.1 * 0.8 + 0.9 * 0.2,
        ),
        ("R 0\nX_ERROR(0.1) 0\nOBSERVABLE_INCLUDE(0) Z0\nX_ERROR(0.3) 0", 0.1, 0.1),
    ],
)
def test_observables_made_of_paulis(circuit, p, truth):
    """GN-1: these observables have no record that could be flipped."""
    model = LinearNoiseModel(circuit, 0.1)
    for method in ("auto", "forced"):
        model.compile_responses(method=method)
        assert model.enumerate_histories(never, p)["ler"] == pytest.approx(truth, rel=1e-13)
    assert model.sample_until_accuracy(never, [p]).estimates[0].ler == pytest.approx(
        truth, rel=1e-11
    )
    assert agrees_with_stim(model, never, p, truth)


def test_repeated_paulis_multiply():
    """X0 X0 is nothing, and X0 Z0 is a Y: these products have the weights 1 and 1, not 2 and 3."""
    model = LinearNoiseModel(
        "R 0 1\nE(.1) X0 X0 X1\nELSE_CORRELATED_ERROR(.2) X0 Z0 X0\nM 0 1\nOBSERVABLE_INCLUDE(0) "
        "rec[-1] rec[-2]",
        0.1,
    )
    assert model._factors[0].weights.tolist() == [0, 1, 1]
    assert model.enumerate_histories(never, 0.1)["ler"] == pytest.approx(0.1)


def test_feedback_repetition_coordinates_and_two_observables():
    circuit = stim.Circuit(
        "QUBIT_COORDS(1,2) 0\nR 0 1\nREPEAT 2 {\nX_ERROR(.1) 0\nM 0\nCX rec[-1] 1\nR "
        "0\nSHIFT_COORDS(0,1)\n}\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]"
    )

    def decoder(det):
        return np.zeros((len(det), 2), bool)

    model = LinearNoiseModel(circuit, 0.1)
    assert model.enumerate_histories(decoder, 0.2)["ler"] == pytest.approx(1 - 0.8**2)
    assert agrees_with_stim(model, decoder, 0.2, 1 - 0.8**2)


def test_more_observables_than_a_byte_has_bits():
    qubits = " ".join(map(str, range(10)))
    circuit = f"R {qubits}\nX_ERROR(0.1) {qubits}\nM {qubits}\n" + "\n".join(
        f"OBSERVABLE_INCLUDE({i}) rec[-{10 - i}]" for i in range(10)
    )
    model = LinearNoiseModel(circuit, 0.1)
    # one wrong prediction is enough
    for last, truth in ((False, 1 - 0.9**10), (True, 1 - 0.1 * 0.9**9)):

        def decoder(det, last=last):
            return np.tile(np.arange(10) == 9, (len(det), 1)) & last

        assert model.enumerate_histories(decoder, 0.1)["ler"] == pytest.approx(truth, rel=1e-13)
        assert model.sample_until_accuracy(decoder, [0.1]).estimates[0].ler == pytest.approx(
            truth, rel=1e-11
        )


UNITARY = [name for name, gate in stim.gate_data().items() if gate.is_unitary]


def test_every_unitary_gate_of_stim():
    assert len(UNITARY) > 40
    rng = np.random.default_rng(55)
    for name in UNITARY:
        targets = (
            "X0*Y1"
            if name in {"SPP", "SPP_DAG"}
            else "0 1"
            if stim.gate_data(name).is_two_qubit_gate
            else "0"
        )
        gate = stim.Circuit(f"{name} {targets}")
        circuit = (
            stim.Circuit("R 0 1\nDEPOLARIZE1(.1) 0 1")
            + gate
            + stim.Circuit("DEPOLARIZE2(.1) 0 1")
            + gate.inverse()
        )
        model = LinearNoiseModel(
            circuit + stim.Circuit("M 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"), 0.1
        )
        for _ in range(6):  # several faults at the same time
            history = {j: int(rng.integers(len(f.weights))) for j, f in enumerate(model._factors)}
            expected = np.logical_xor.reduce([model._responses[j][a] for j, a in history.items()])
            samples = (
                model._forced_circuit(history)
                .compile_detector_sampler()
                .sample(2, append_observables=True)
            )
            np.testing.assert_array_equal(samples, np.tile(expected, (2, 1)), err_msg=name)


def test_circuits_of_stabir():
    code = RepetitionCode(distance=3, rounds=2)
    with pytest.raises(ValueError, match="no noise model"):  # and not a rate of zero
        LinearNoiseModel.from_stabcode(code, 0.01)
    code.noisemodel = SI1000NoiseModel(0.01)
    model = LinearNoiseModel.from_stabcode(code, 0.01)
    assert model.circuit == model.circuit_at(0.01) == code.stimcirc.flattened()
    assert any(op.name == "DEPOLARIZE2" for op in model.circuit)
    assert LinearNoiseModel.from_stabcode(code).reference_p == 0.01
    with pytest.raises(TypeError, match="needs a StabCode, not Circuit"):
        LinearNoiseModel.from_stabcode(code.stimcirc, 0.01)
    with pytest.raises(ValueError, match="made for p = 0.01"):  # every rate would be that of p / 10
        LinearNoiseModel.from_stabcode(code, 0.1)
    code.noisemodel = NoiseModel(0, p_meas=0.02)  # this one does not say what p is
    assert LinearNoiseModel.from_stabcode(code, 0.02).rates.tolist() == [1]


def test_ways_to_give_a_circuit(tmp_path):
    """The same as in the rest of the package."""
    path = tmp_path / "one.stim"
    path.write_text(ONE)
    for circuit in (ONE, stim.Circuit(ONE), path, str(path)):
        assert LinearNoiseModel(circuit, 0.1).circuit == stim.Circuit(ONE)
    with pytest.raises(FileNotFoundError, match="no such file"):
        LinearNoiseModel(str(tmp_path / "two.stim"), 0.1)
    with pytest.raises(TypeError, match="not bytes"):
        LinearNoiseModel(ONE.encode(), 0.1)


def test_a_herald_does_not_make_the_compiler_slow(monkeypatch):
    """GN-7: a single herald sent the whole circuit through a simulation for every fault."""
    monkeypatch.setattr(
        LinearNoiseModel,
        "_forced_effects",
        lambda self: pytest.fail("one simulation for every fault"),
    )
    plain, erased = surface(), surface()
    erased.append("HERALDED_ERASE", [1], 0.001)
    a, b = LinearNoiseModel(plain, 0.001)._signatures, LinearNoiseModel(erased, 0.001)._signatures
    np.testing.assert_array_equal(a, b[: len(a)])


# Numbers in and out


def test_nothing_is_rounded_on_the_way(tmp_path):
    """GN-9: text with six digits was read back, so that L(p) belonged to another circuit."""
    for q in (0.0012345678901, 0.00044668359215096305, 0.00707945784384138):
        circuit = stim.Circuit("R 0")
        circuit.append("X_ERROR", [0], q)
        circuit.append("PAULI_CHANNEL_1", [0], [q / 3, q / 3, q / 3])
        circuit.append("X_ERROR", [0], q * (1 + 1e-7))
        circuit += stim.Circuit("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
        model = LinearNoiseModel(circuit, q)
        assert model.circuit == circuit == model.circuit_at(q)
        # 3 (q / 3) / q and 1 are the same rate, 1 + 1e-7 is not
        assert model.rates == pytest.approx([1, 1 + 1e-7], rel=1e-15)
        profile = model.sample_profile(never, shots_per_weight=50, seed=1, exact_budget=0)
        profile.save(tmp_path / "x")
        loaded = GeneralNoiseProfile.load(tmp_path / "x")
        assert loaded.model.circuit == circuit
        assert loaded.curve([0, 1e-5, q, 0.9]) == profile.curve([0, 1e-5, q, 0.9])
        a, b, c = q, 2 * q / 3, q * (1 + 1e-7)
        truth = (1 - (1 - 2 * a) * (1 - 2 * b) * (1 - 2 * c)) / 2
        assert model.enumerate_histories(never, q)["ler"] == pytest.approx(truth, rel=1e-13)
    # two rates that the six digits of a printed circuit do not tell apart, given as text
    model = LinearNoiseModel(
        "R 0\nX_ERROR(0.0100000001) 0\nX_ERROR(0.01) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.01
    )
    assert len(model.rates) == 2


def test_the_circuit_at_other_p():
    rng = np.random.default_rng(3)
    for _ in range(100):  # not even the last bit changes at the reference
        p, q = rng.random(2) / 10
        circuit = stim.Circuit("R 0")
        circuit.append("X_ERROR", [0], q)
        circuit += stim.Circuit(
            "M(0.03) 0\nI_ERROR(0.1) 0\nMPAD(0.2) 0\nOBSERVABLE_INCLUDE(0) rec[-2]"
        )
        model = LinearNoiseModel(circuit, p)
        assert model.circuit_at(p) == circuit
        assert [
            op.gate_args_copy()
            for op in model.circuit_at(p / 4)
            if op.gate_args_copy() and op.name != "OBSERVABLE_INCLUDE"
        ] == [pytest.approx([x / 4]) for x in (q, 0.03, 0.1, 0.2)]
    # at the largest p a channel is certain, and rounding must not make it more
    for p in np.linspace(0.05, 0.1, 20):
        a = rng.dirichlet(np.ones(15)) * p
        circuit = stim.Circuit("R 0 1")
        circuit.append("PAULI_CHANNEL_2", [0, 1], a)
        circuit += stim.Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
        model = LinearNoiseModel(circuit, 0.1)
        assert math.fsum(model.circuit_at(model.max_p)[1].gate_args_copy()) == pytest.approx(1)
        assert model.enumerate_histories(never, model.max_p)["weight_mass"][0] == 0


@pytest.mark.filterwarnings("ignore:The circuit contains no noise")
def test_identity_noise_limits_p():
    model = LinearNoiseModel(
        "R 0\nI_ERROR(.2) 0\nII_ERROR(.1) 0 1\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1
    )
    profile = model.sample_profile(never, shots_per_weight=2)
    assert profile.evaluate(0.2).ler == 0 and profile.evaluate(0.2).reliable and model.max_p == 0.5
    # their sum is a probability
    model = LinearNoiseModel(
        "II_ERROR(.02, .03) 0 1\nI_ERROR(0.03, 0.05) 0\nOBSERVABLE_INCLUDE(0) Z0", 0.01
    )
    assert model.max_p == pytest.approx(0.125) and model.circuit_at(
        model.max_p
    ).compile_sampler().sample(1).shape == (1, 0)


@pytest.mark.parametrize("budget", [0, 10])
def test_a_circuit_without_noise(budget):
    # the answer 0 is right, and hardly what was wanted
    with pytest.warns(UserWarning, match="Is a noise model missing"):
        model = LinearNoiseModel("R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.01)
    for wrong in (False, True):
        profile = model.sample_profile(
            lambda det, wrong=wrong: det ^ wrong, shots_per_weight=50, exact_budget=budget
        )
        assert [
            (e.p, e.ler, e.standard_error, e.reliable) for e in profile.curve([0.1, 0.2, 30])
        ] == [(p, wrong, 0, True) for p in (0.1, 0.2, 30)]
        assert profile.few.complete == (budget > 0) and profile.to_polynomial()(
            [0.5, 1e6]
        ).tolist() == [wrong, wrong]


def test_a_tiny_reference():
    """P_p / P_reference is too large for a floating-point number, but its product with the mass of
    the weight is just p.
    """
    model = LinearNoiseModel(
        "R 0\nX_ERROR(1e-310) 0\nZ_ERROR(0) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 1e-310
    )
    for budget in (0, 10):
        profile = model.sample_profile(never, shots_per_weight=100, seed=1, exact_budget=budget)
        for p in (0.0, 0.1, 0.5, 1.0):
            e, bounds = profile.evaluate(p), profile.confidence_bounds(p)
            assert (
                e.ler == pytest.approx(p, rel=1e-11)
                and e.standard_error == 0
                and bounds.lower <= p <= bounds.upper
            )


def test_many_places_at_a_tiny_p():
    """That one of them is quiet hardly matters then, but that all of them are does."""
    n, p = 10_000, 1e-9
    model = LinearNoiseModel(
        f"REPEAT 100 {{\nX_ERROR(1e-8){' 0' * 100}\n}}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        1e-8,
        compile_responses=False,
    )
    expected = math.log(p / 1e-8) + (n - 1) * (math.log1p(-p) - math.log1p(-1e-8))
    assert model._log_ratio(np.array([[1, 1, 0]]), [p])[0, 0] == pytest.approx(expected, rel=1e-12)


def test_standard_errors_of_tiny_rates():
    """They are in proportion to p.

    Their squares, 1e-400, are no floating-point numbers, and the errors were 0.
    """
    noise = "".join(f"M({c}) {q}\nDETECTOR rec[-1]\n" for q, c in enumerate((0.1, 0.2, 0.3)))
    model = LinearNoiseModel(f"R 0 1 2\n{noise}OBSERVABLE_INCLUDE(0) rec[-1]", 0.1)

    def decoder(det):  # wrong if the first or the second record is flipped
        return (det[:, 2] ^ det[:, 0] ^ det[:, 1])[:, None]

    profile = model.sample_profile(decoder, shots_per_weight=1000, exact_budget=0, seed=1)
    run = model.sample_until_accuracy(
        decoder, [0.1], max_shots=1000, relative_error=0.01, exact_budget=0, seed=1
    )
    for judged in (profile, run):
        small, tiny = judged.curve([1e-30, 1e-200])
        assert (
            0.02 * small.ler < small.standard_error < 0.2 * small.ler
            and small.ler == pytest.approx(3e-30, rel=0.3)
        )
        assert (tiny.ler * 1e170, tiny.standard_error * 1e170) == pytest.approx(
            (small.ler, small.standard_error), rel=1e-9, abs=0
        )


# What a profile says


@pytest.mark.parametrize("family", FAMILIES)
def test_estimates_are_unbiased_and_their_standard_errors_right(family):
    """150 small profiles against the exact rate, and against the exact variance of the estimate
    (Pauli algebra).
    """
    name, p0, n, ps = "repetition_3", 0.05, 40, [0.02, 0.15]
    decoder = LookupDecoder(exact_joint(name, family, p0))
    model = LinearNoiseModel(circuit_at(name, family, p0), p0)
    runs = [
        model.sample_profile(decoder, shots_per_weight=n, seed=seed, exact_budget=0).curve(ps)
        for seed in range(150)
    ]
    for i, p in enumerate(ps):
        truth = decoder.failure_mass(exact_joint(name, family, p)).sum()
        variance = exact_profile_variance(name, family, p, p0, n)
        values, claimed = (
            np.array([e[i].ler for e in runs]),
            np.array([e[i].standard_error ** 2 for e in runs]),
        )
        assert abs(values.mean() - truth) < 4.5 * math.sqrt(variance / len(runs))
        # the mean of the squared errors, and of the variances that are claimed
        for estimate in ((values - truth) ** 2, claimed):
            assert abs(estimate.mean() - variance) < 4.5 * estimate.std() / math.sqrt(len(runs))


def test_numbers_of_a_profile_from_the_single_shots(monkeypatch):
    """The records are grouped.

    Here everything is calculated from the shots one by one, with the referee's probabilities.
    """
    from scalerqec.Stratified import general_noise

    shots, always = [], 0
    add = general_noise.Records.add
    monkeypatch.setattr(
        general_noise.Records,
        "add",
        lambda self, keys, failed: shots.append((keys, failed)) or add(self, keys, failed),
    )
    for seed, budget in itertools.product(range(12), (0, 30)):
        p, n = problem(seed), 60
        h, model = p.histories, LinearNoiseModel(p.circuit, 0.01)
        limit = max(1, int(h.weight.max()) - 1)  # one weight is left out
        shots.clear()
        profile = model.sample_profile(
            p.decoder,
            shots_per_weight=n,
            max_weight=limit,
            seed=seed,
            exact_budget=budget,
            batch_size=25,
        )
        assert (shots == []) == (not profile.counts.sum())
        assert profile.curve(0.01) == [profile.evaluate(0.01)]
        live = h.faults > profile.few.most
        reference = h.probabilities(0.01)
        for q in (0, 1e-4, 0.02, model.max_p):
            chance, e = h.probabilities(q), profile.evaluate(q)
            exact, ler, variance, unseen, ess = (
                chance[~live & p.failed].sum(),
                0.0,
                0.0,
                0.0,
                math.inf,
            )
            weights = np.concatenate([k[:, 0] for k, _ in shots]) if shots else np.zeros(0)
            for w in range(limit + 1):
                here = live & (h.weight == w)
                assert (w in profile.sampled_weights) == here.any()
                if not here.any():
                    continue
                keys = [k[k[:, 0] == w] for k, _ in shots]
                failed = np.concatenate([f[k[:, 0] == w] for k, f in shots])
                assert len(failed) == n == (weights == w).sum()
                ratio = np.concatenate(
                    [np.exp(model._log_ratio(k, q)[:, 0]) for k in keys if len(k)]
                )
                z, faults = reference[here].sum(), np.concatenate([k[:, 1] for k in keys])
                ler += z * (ratio * failed).mean()
                variance += z**2 * (ratio * failed).var(ddof=1) / n
                if chance[here].sum() > 0:
                    ess = min(ess, ratio.sum() ** 2 / (ratio @ ratio) if ratio.any() else 0)
                seen, hidden = max(int(k[:, 1].max()) for k, _ in shots), 0.0
                # classes in which no failure was seen, or only such that count little at q
                for k in range(seen + 2):
                    of_k = live & ((h.faults == k) if k <= seen else (h.faults > seen))
                    if (here & of_k).any() and not (k == 0 and (faults == 0).any()):
                        largest, found = (
                            (chance[of_k] / reference[of_k]).max(),
                            ratio[failed & (faults == k)],
                        )
                        if not len(found) or found.mean() < 0.3333333 * largest:
                            mass = min(
                                1,
                                reference[here & of_k].sum() * largest,
                                chance[of_k].sum() if k > seen else 1,
                            )
                            hidden += min(mass, 3 / n * z * largest)
                if failed.all():  # 3 / n of the histories may not fail
                    hidden, always = hidden + 3 / n * z * ratio.mean(), always + 1
                unseen += min(hidden, chance[here].sum())
            missing = chance[live & (h.weight > limit)].sum()
            assert (e.ler, e.standard_error, e.minimum_ess) == pytest.approx(
                (exact + ler, math.sqrt(variance), ess), rel=1e-9, abs=1e-14
            )
            assert (e.missing_probability_mass, e.unseen_failure_bound) == pytest.approx(
                (missing, unseen), rel=1e-9, abs=1e-14
            )
            assert e.reliable == (unseen + missing <= 0.1 * e.ler) and e.observed_failures == sum(
                f.sum() for _, f in shots
            )
    assert always


def test_failures_that_were_not_seen():
    """GN-2.

    The circuit fails if the errors on qubits 0 and 1 happen, two of a hundred: p^2. That this pair
    was in no sample used to go unnoticed: the estimate was wrong by many standard errors, and
    called good.
    """
    circuit = (
        "R"
        + "".join(f" {q}" for q in range(100))
        + "\nX_ERROR(0.02)"
        + "".join(f" {q}" for q in range(100))
        + "\nM 0 1\n"
    )
    circuit += "DETECTOR rec[-2]\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    model, doubtful = LinearNoiseModel(circuit, 0.02), 0

    def decoder(det):  # wrong if both are on
        return (det[:, 1] & ~det[:, 0])[:, None]

    for seed in range(12):
        profile = model.sample_profile(
            decoder, shots_per_weight=1500, max_weight=12, seed=seed, exact_budget=0
        )
        for e in profile.curve([1e-4, 1e-3, 1e-2]):
            wrong = abs(e.ler - e.p**2) > 4 * e.standard_error
            doubtful += wrong
            assert not (wrong and e.reliable)
            assert (
                abs(e.ler - e.p**2)
                <= 5 * e.standard_error + e.unseen_failure_bound + e.missing_probability_mass
            )
            bounds = profile.confidence_bounds(e.p, confidence=0.99)
            assert bounds.lower <= e.p**2 <= bounds.upper
    assert doubtful  # so it does happen, and the profile says so
    # By default the pairs are not left to chance.
    profile = model.sample_profile(decoder, shots_per_weight=1500, max_weight=12, seed=1)
    assert profile.few.most >= 2
    assert (
        profile.evaluate(1e-4).ler == pytest.approx(1e-8, rel=1e-3)
        and profile.evaluate(1e-4).reliable
    )


def test_rare_failures_are_not_certified_by_many_effective_samples():
    decoder = LookupDecoder(exact_joint("repetition_7", "nonuniform_single", 0.05))
    model = LinearNoiseModel(circuit_at("repetition_7", "nonuniform_single", 0.05), 0.05)
    profile = model.sample_profile(decoder, shots_per_weight=5000, seed=130927, exact_budget=0)
    truth, e = (
        float(decoder.failure_mass(exact_joint("repetition_7", "nonuniform_single", 0.001)).sum()),
        profile.evaluate(0.001),
    )
    assert e.minimum_ess > 4000 and abs(e.ler - truth) > 10 * e.standard_error and not e.reliable
    bounds = profile.confidence_bounds(0.001)
    assert 3 in bounds.zero_failure_weights and bounds.lower <= truth <= bounds.upper


def two_groups(need, n=40, p=0.001):
    """a of n errors of probability p happen, and b of n errors of probability 5 p; the decoder is
    wrong if 3 a + b >= need.
    """
    qubits = [" ".join(map(str, range(i * n, i * n + n))) for i in range(2)]
    text = (
        f"R {qubits[0]} {qubits[1]}\nX_ERROR({p}) {qubits[0]}\nX_ERROR({5 * p}) {qubits[1]}\nM "
        f"{qubits[0]} {qubits[1]}\n"
    )
    text += (
        "\n".join(f"DETECTOR rec[-{2 * n - i}]" for i in range(2 * n))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )

    def decoder(det):
        return (det[:, -1] ^ (3 * det[:, :n].sum(axis=1) + det[:, n:].sum(axis=1) >= need))[:, None]

    def rate(p):
        a, b = np.meshgrid(np.arange(n + 1), np.arange(n + 1), indexing="ij")
        return float((binom.pmf(a, n, p) * binom.pmf(b, n, min(1, 5 * p)))[3 * a + b >= need].sum())

    return LinearNoiseModel(text, p), decoder, rate


def test_a_few_shots_with_large_weights_determine_nothing():
    """Near the largest p, 0.2, nearly all of the 5 p errors happen.

    Hardly any of the shots taken at 0.001 look like this. If a few of them make up the whole
    estimate, its standard error means nothing: at p = 0.15 a rate of 0.88 comes out as 0.64 +-
    0.05, and this was called good.
    """
    grid = np.append(np.geomspace(1e-5, 0.2, 20), [0.15, 0.17, 0.18, 0.19, 0.195])
    for need, seeds in ((5, 2), (40, 1)):
        model, decoder, rate = two_groups(need)
        truth = np.array([rate(p) for p in grid])
        for seed in range(seeds):
            profile = model.sample_profile(
                decoder, shots_per_weight=200, seed=seed, exact_budget=5000
            )
            covered, estimates = profile.to_polynomial().is_covered(grid), profile.curve(grid)
            assert covered.any() == (need == 5) and not covered[grid > 0.17].any()
            for e, t, c in zip(estimates, truth, covered):
                assert not c or abs(e.ler - t) < 0.5 * t
                assert (
                    abs(e.ler - t)
                    <= 6 * e.standard_error
                    + 2 * e.unseen_failure_bound
                    + e.missing_probability_mass
                )


def test_covered_means_reliable_with_a_small_standard_error():
    def curve(ps):
        return [
            GeneralNoiseEstimate(p, 1.0, 0.24 if p < 0.1 else 0.26, 0.0, 9.0, 9, 0.0, p > 0.01)
            for p in ps
        ]

    ((a, b),) = covered(
        LinearNoiseModel("X_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1), curve
    )
    assert 0.01 < a < 0.0102 and 0.098 < b < 0.1


def test_weights_in_which_all_shots_fail():
    """With two shots for every weight it happens that both fail, although only every second history
    of this weight does. Then the standard error is 0, and the estimate up to twice the truth.
    """
    qubits, misleading = " ".join(map(str, range(24))), 0
    text = (
        f"R {qubits}\nX_ERROR(0.05) {qubits}\nM {qubits}\n"
        + "".join(f"DETECTOR rec[-{24 - i}]\n" for i in range(24))
        + "OBSERVABLE_INCLUDE(0) rec[-1]"
    )

    def decoder(det):  # wrong if there are more errors on the first 12 qubits than on the others
        return (det[:, -1] ^ (det[:, :12].sum(axis=1) > det[:, 12:].sum(axis=1)))[:, None]

    model, chances = LinearNoiseModel(text, 0.05), binom.pmf(np.arange(13), 12, 0.02)
    truth = sum(chances[a] * chances[:a].sum() for a in range(13))
    for seed in range(40):
        e = model.sample_profile(decoder, shots_per_weight=2, seed=seed, exact_budget=0).evaluate(
            0.02
        )
        if e.standard_error <= e.ler / 4 and e.ler > 1.5 * truth:
            misleading += 1
            assert not e.reliable
    assert misleading


def test_a_decoder_that_is_always_wrong():
    """One of 50 shots has a fault.

    If none has one, the estimate at p = 0 is 2 % too large, and its standard error is 0.
    """
    model = LinearNoiseModel(
        "R 0\nM(0.02) 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.02
    )
    for seed in range(10):
        e = model.sample_profile(
            lambda det: ~det, shots_per_weight=50, seed=seed, exact_budget=0
        ).evaluate(0)
        assert abs(e.ler - 1) <= 4 * e.standard_error + e.unseen_failure_bound


@pytest.mark.parametrize("budget", [0, 1, 12, 40, None])
def test_weights_that_were_left_out(budget):
    """Also if the exact part has all the weights that were asked for, and nothing at all is
    sampled.
    """
    model = LinearNoiseModel(repetition("DEPOLARIZE1(.1) 0 1 2"), 0.1)
    profile = model.sample_profile(
        majority, shots_per_weight=1000, max_weight=1, seed=1, exact_budget=budget
    )
    for p in (0.2, 1e-10):
        e, most = profile.evaluate(p), max(1, profile.few.most)
        assert e.missing_probability_mass == pytest.approx(
            sum(math.comb(3, k) * p**k * (1 - p) ** (3 - k) for k in range(most + 1, 4)),
            rel=1e-12,
            abs=0,
        )
        assert e.reliable == (most == 3)
        bounds, truth = profile.confidence_bounds(p), model.enumerate_histories(majority, p)["ler"]
        assert bounds.lower <= truth <= bounds.upper


def test_weights_whose_probability_floating_point_numbers_cannot_hold():
    n, p = 3000, 0.001  # at the reference a history with one error has the probability 1e-903
    model = LinearNoiseModel(
        f"R 0\nREPEAT {n} {{\nX_ERROR(0.5) 0\n}}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.5
    )
    for budget in (0, None):
        profile = model.sample_profile(
            never, shots_per_weight=4, max_weight=1, seed=3, exact_budget=budget
        )
        assert profile.evaluate(p).ler == pytest.approx(n * p * (1 - p) ** (n - 1), rel=1e-9)
        assert profile.to_polynomial()(p, extrapolate=True) == pytest.approx(
            n * p * (1 - p) ** (n - 1), rel=1e-9
        )


def test_more_faults_than_numpy_has_dimensions():
    model = LinearNoiseModel(surface(3, 0.02), 0.02)
    decoder, ps = Decoder(surface(3, 0.02)), [0.02, 0.15]
    profile = model.sample_profile(
        decoder, shots_per_weight=100, max_weight=100, seed=1, exact_budget=300
    )
    assert profile.keys.shape[1] > 66
    run = model.sample_until_accuracy(decoder, ps, seed=1, exact_budget=300, absolute_error=0.02)
    for e, p in zip(run.estimates, ps):
        assert run.converged and agrees_within(model, decoder, p, e.lower, e.upper)
        assert (
            abs(profile.evaluate(p).ler - e.ler)
            < 5 * profile.evaluate(p).standard_error
            + e.error_bound
            + profile.evaluate(p).missing_probability_mass
        )


def test_a_profile_with_nothing_but_the_number_of_shots():
    """All weights up to 100 and more, most of them with probabilities far below 1e-308 at the
    reference.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=1,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.001,
    )
    model, decoder = LinearNoiseModel(circuit, 0.001), Decoder(circuit)
    profile = model.sample_profile(decoder, shots_per_weight=100, seed=1)
    assert profile.sampled_weights.max() == model.max_weight > 60
    for p in (0.001, 0.3):
        e, bounds = profile.evaluate(p), profile.confidence_bounds(p, confidence=0.999)
        assert e.missing_probability_mass == 0 and agrees_within(
            model, decoder, p, bounds.lower, bounds.upper
        )
    assert profile.evaluate(0.001).reliable


@pytest.mark.parametrize("reference", [0.06, 0.001])
def test_the_default_weights_are_those_that_matter(reference):
    """1000 errors. To sample every weight up to 1000 would take 10 times as many shots."""
    model = LinearNoiseModel(
        f"R 0\nREPEAT 1000 {{\nX_ERROR({reference}) 0\n}}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        reference,
    )
    profile = model.sample_profile(never, shots_per_weight=4, seed=1, exact_budget=0)
    assert profile.sampled_weights.tolist() == list(
        range(1 + max(100, int(binom.isf(1e-12, 1000, reference))))
    )
    assert profile.evaluate(reference).missing_probability_mass <= 1e-12
    e = profile.evaluate(0.3)  # the larger weights are not forgotten
    assert e.missing_probability_mass > 0.99 and not e.reliable


def test_the_exact_part_of_a_profile_takes_no_more_calls_than_the_shots():
    """Eight errors, so nine weights.

    No error, one and two are 1 + 8 + 28 = 37 calls of the decoder.
    """
    qubits = " 0 1 2 3 4 5 6 7"
    model = LinearNoiseModel(
        f"R{qubits}\nX_ERROR(0.1){qubits}\nM{qubits}\n"
        + "\n".join(f"DETECTOR rec[-{8 - i}]" for i in range(8))
        + "\nOBSERVABLE_INCLUDE(0) rec[-1]",
        0.1,
    )
    for shots, most in ((4, 1), (5, 2)):
        assert model.sample_profile(never, shots_per_weight=shots, seed=1).few.most == most


def test_a_profile_answers_quickly():
    """Every error bound needs the largest likelihood ratio of any history.

    Calculated weight by weight, it made the curves and polynomials of large codes take minutes:
    here ten times as long as to read the circuit and to sample.
    """
    start = time.process_time()
    model = LinearNoiseModel(
        SI1000NoiseModel(0.001).apply(
            stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=5)
        ),
        0.001,
    )
    profile = model.sample_profile(
        never, shots_per_weight=30, max_weight=40, seed=1, exact_budget=0
    )
    ready = time.process_time()
    profile.curve(np.geomspace(1e-5, 1e-3, 60))
    profile.to_polynomial()
    assert time.process_time() - ready < 2 * (ready - start)


def agrees_within(model, decoder, p, lower, upper, shots=50_000):
    det, obs = (
        model.circuit_at(p)
        .compile_detector_sampler(seed=9)
        .sample(shots, separate_observables=True, bit_packed=True)
    )
    rate = decoder.failures(det, obs).mean()
    margin = 5 * math.sqrt(rate * (1 - rate) / shots)
    return lower - margin <= rate <= upper + margin


def test_different_rates_do_not_fill_the_memory():
    """GN-8: one column for every rate, and one row for every shot, took 2.3 GB here."""
    circuit = separate_rates(surface())
    model = LinearNoiseModel(circuit, 0.001)
    assert len(model.rates) > 150
    tracemalloc.start()
    profile = model.sample_profile(
        Decoder(circuit), shots_per_weight=20_000, max_weight=10, seed=1, exact_budget=300
    )
    e = profile.evaluate(0.001)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert profile.counts.sum() >= 180_000 and peak < 150e6
    assert e.standard_error < 0.05 * e.ler


def test_faults_and_detectors_do_not_multiply():
    """20,000 qubits with an error and a detector each.

    One bit for every fault and detector would be 50 MB.
    """
    n = 20_000
    qubits = "".join(f" {q}" for q in range(n))
    text = (
        f"R{qubits}\nX_ERROR(0.01){qubits}\nM{qubits}\n"
        + "".join(f"DETECTOR rec[-{n - q}]\n" for q in range(n))
        + "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    model = LinearNoiseModel(text, 0.01, compile_responses=False)
    tracemalloc.start()
    flips = model._unpack(model._flips(np.array([[1, 7, 0], [n, 0, 0], [5, 5, 0]])))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert [np.flatnonzero(row).tolist() for row in flips] == [
        [0, 6],
        [n - 1, n],
        [],
    ] and peak < 25e6


@pytest.mark.parametrize(
    "text",
    [
        "REPEAT 1000000000 {\nX_ERROR(0.1) 0\n}",
        "E(1e-5) X0" + "\nELSE_CORRELATED_ERROR(1e-5) X0" * 8000,
    ],
    ids=["rounds", "chain"],
)
def test_circuits_that_are_too_large(text):
    """They are refused at once, with a reason, and not after the memory is full."""
    with pytest.raises(ValueError, match="too large"):
        LinearNoiseModel(f"R 0\n{text}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1)


def test_equal_chains_share_their_table(monkeypatch):
    """Chains are not refused because there are many of them: a table per fault would have 151 rows
    here, and not 4.
    """
    monkeypatch.setattr("scalerqec.Stratified.general_noise.MOST_REMOVED", 4 * 3)
    chain = "E(0.01) X0\nELSE_CORRELATED_ERROR(0.02) Z0\nELSE_CORRELATED_ERROR(0.03) Y0\n"
    model = LinearNoiseModel(f"R 0\n{chain * 50}M 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1)
    flips = 0.01 + 0.99 * 0.98 * 0.03  # of one chain
    result = model.sample_until_accuracy(lambda det: np.zeros((len(det), 1), bool), 0.1, seed=1)
    assert (
        result.converged
        and result.estimates[0].lower
        <= (1 - (1 - 2 * flips) ** 50) / 2
        <= result.estimates[0].upper
    )
    with pytest.raises(ValueError, match="4 different faults, with chains of up to 4 correlated"):
        LinearNoiseModel(
            "R 0\nE(0.01) X0\n"
            + "ELSE_CORRELATED_ERROR(0) X0\n" * 3
            + "M 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
            0.1,
        )


# Files


def test_a_saved_profile_is_complete(tmp_path, monkeypatch):
    model = LinearNoiseModel(
        repetition("DEPOLARIZE1(.1) 0 1 2\nE(0.02) X0 X1\nELSE_CORRELATED_ERROR(0.03) X2"), 0.1
    )
    profile = model.sample_profile(
        majority,
        shots_per_weight=50,
        max_weight=3,
        seed=1,
        exact_budget=15,
        metadata={"code": "repetition", "n": [1, 2]},
    )
    assert profile.few.most == 1 and len(profile.keys)
    profile.save(tmp_path / "profile")
    monkeypatch.setattr(
        LinearNoiseModel, "compile_responses", lambda *_: pytest.fail("compiled a saved profile")
    )
    loaded, ps = GeneralNoiseProfile.load(tmp_path / "profile"), [0, 1e-4, 0.1, 0.3]
    assert loaded.curve(ps) == profile.curve(ps) and loaded.metadata == profile.metadata == {
        "code": "repetition",
        "n": [1, 2],
    }
    assert loaded.confidence_bounds(0.1) == profile.confidence_bounds(0.1)
    assert loaded.model._responses is None and loaded.model.circuit == model.circuit
    for name in ("most", "complete", "histories", "decoded"):
        assert getattr(loaded.few, name) == getattr(profile.few, name)
    np.testing.assert_array_equal(
        loaded.to_polynomial()(ps, extrapolate=True), profile.to_polynomial()(ps, extrapolate=True)
    )


def test_models_and_results_can_be_pickled(monkeypatch):
    """For multiprocessing.

    Every digit of the arguments survives (a pickled stim.Circuit has only six), and what the faults
    do is not calculated again.
    """
    circuit = stim.Circuit("R 0 1 2")
    circuit.append("X_ERROR", [0, 1], 0.0123456789012345, tag="a (b)")
    circuit += stim.Circuit(
        "REPEAT 2 {\nE(0.02) X0 X1\nELSE_CORRELATED_ERROR(0.03) X2\n}\nHERALDED_ERASE(0.01) "
        "1\nM(0.01) 0 1 2\n"
    )
    circuit += stim.Circuit(
        "DETECTOR rec[-3] rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
    )
    model, ps = LinearNoiseModel(circuit, 0.01), [0.001, 0.01, 0.05]
    profile = model.sample_profile(majority, shots_per_weight=50, seed=1, exact_budget=10)
    run = model.sample_until_accuracy(majority, ps, relative_error=0.5, exact_budget=10, seed=1)
    assert profile.counts.sum() and run.shots
    monkeypatch.setattr(
        LinearNoiseModel, "compile_responses", lambda *_: pytest.fail("compiled again")
    )
    for again in (lambda x: pickle.loads(pickle.dumps(x)), copy.deepcopy, copy.copy):
        twin = again(model)
        assert twin.circuit == model.circuit and twin.reference_p == model.reference_p
        np.testing.assert_array_equal(twin._signatures, model._signatures)
        assert (
            twin.sample_until_accuracy(
                majority, ps, relative_error=0.5, exact_budget=10, seed=1
            ).estimates
            == run.estimates
        )
        for result in (profile, run):
            twin = again(result)
            assert twin.curve(ps) == result.curve(ps)
            assert (
                twin.to_polynomial()(ps, extrapolate=True)
                == result.to_polynomial()(ps, extrapolate=True)
            ).all()


@pytest.mark.filterwarnings("ignore:The circuit contains no noise")
def test_files_of_version_1():
    old = io.BytesIO(base64.b64decode(version_1_files.PROFILE))
    profile = GeneralNoiseProfile.load(old)
    assert (
        profile.metadata == {"code": "repetition"}
        and profile.counts.tolist() == [25] * 4
        and profile.few.most == -1
    )
    # seven columns in the file
    assert profile.model.rates == pytest.approx([0.2, 0.4, 0.5, 1, 1.2])
    for p, ler, error, missing, ess in version_1_files.CURVE:
        e = profile.evaluate(p)
        assert (
            e.ler,
            e.standard_error,
            e.missing_probability_mass,
            e.minimum_ess,
        ) == pytest.approx((ler, error, missing, ess), rel=1e-12)
        assert e.observed_failures == 20
        assert profile.to_polynomial()(p, extrapolate=True) == pytest.approx(ler, rel=1e-12)
    # without any noise the old file has no columns that count
    data = {"weights": [0, 0], "failures": [1, 1], "active": [0, 0], "misses": [[1], [1]]}
    circuit = "R 0\nX 0\nX_ERROR(0) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    assert (
        GeneralNoiseProfile.load(
            written(data, version=1, circuit=circuit, reference_p=0.1, metadata={})
        )
        .evaluate(5)
        .ler
        == 1
    )


def written(arrays, **manifest):
    file = io.BytesIO()
    np.savez(
        file,
        manifest=np.array(json.dumps({"format": "scalerqec.general-noise-profile", **manifest})),
        **{k: np.array(v) for k, v in arrays.items()},
    )
    file.seek(0)
    return file


def test_metadata_that_cannot_be_saved():
    # and it is noticed before any decoding
    for value, error in ((np.int64(5), TypeError), (math.nan, ValueError)):
        with pytest.raises(error, match="JSON"):
            LinearNoiseModel(ONE, 0.1).sample_profile(
                None, shots_per_weight=2, metadata={"n": value}
            )


def test_wrong_files(tmp_path):
    (tmp_path / "profile").write_text("{}")  # NumPy's own error recommends to allow pickled objects
    with pytest.raises(ValueError, match="Unsupported format: .*profile contains no arrays"):
        GeneralNoiseProfile.load(tmp_path / "profile")
    circuit = "R 0\nX_ERROR(0.1) 0\nX_ERROR(0.2) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    parts = {"circuit": circuit, "reference_p": 0.1, "metadata": {}}
    old = {"weights": [0, 0], "failures": [0, 0], "active": [0, 0], "misses": [[1, 1], [1, 1]]}
    assert GeneralNoiseProfile.load(written(old, version=1, **parts)).evaluate(0.1).ler == 0
    for change in ({"misses": [[1], [1]]}, {"misses": [[1, 1]]}, {"misses": [[1, 2], [1, 2]]}):
        with pytest.raises(ValueError, match="does not fit"):
            GeneralNoiseProfile.load(written(old | change, version=1, **parts))
    for manifest in ({"version": 3}, {"version": 1, "format": "something else"}, {}):
        with pytest.raises(ValueError, match="format"):
            GeneralNoiseProfile.load(written(old, **parts, **manifest))
    new = {
        "rates": [1.0, 2.0],
        "keys": [[0, 0]],
        "shots": [2],
        "failures": [0],
        "exact_keys": np.zeros((0, 2), int),
        "exact_logs": [],
    }
    exact = {"most": -1, "complete": False, "histories": 0, "decoded": 0}
    assert (
        GeneralNoiseProfile.load(written(new, version=2, exact=exact, **parts)).evaluate(0).ler == 0
    )
    for rates in ([1.0], [1.0, 2.1]):
        with pytest.raises(ValueError, match="does not fit"):
            GeneralNoiseProfile.load(
                written(new | {"rates": rates}, version=2, exact=exact, **parts)
            )


# Wrong use


@pytest.mark.parametrize(
    "change, match",
    [
        ({"keys": [[0.5, 0, 1], [1, 1, 0]]}, "integers"),
        ({"failures": [-1, 0]}, "integers"),
        ({"shots": [2]}, "shapes"),
        ({"keys": [[0], [1]]}, "shapes"),
        ({"failures": [3, 0]}, "more failures"),
        ({"keys": [[0, 0, 1], [2, 1, 0]]}, "statistics"),
        ({"keys": [[0, 0, 1], [1, 2, 0]]}, "statistics"),
        ({"keys": [[0, 0, 1], [1, 1, 2]]}, "statistics"),
        ({"keys": [[0, 0, 1, 1], [1, 1, 0, 0]]}, "cannot have"),
        ({"keys": [[1, 1, 0], [0, 0, 1]]}, "sorted"),
        ({"shots": [2, 1], "failures": [0, 1]}, "two shots"),
        ({"keys": [[0, 0, 1], [0, 1, 0]]}, None),
    ],
)
def test_records_that_do_not_fit(change, match):
    """One qubit, one error."""
    model, parts = (
        LinearNoiseModel(ONE, 0.1),
        {"keys": [[0, 0, 1], [1, 1, 0]], "shots": [2, 2], "failures": [0, 2]},
    )
    good = GeneralNoiseProfile(model, FewFaults.nothing(), **parts)
    assert good.evaluate(0.3).ler == pytest.approx(0.3) and good.num_likelihood_records == 2
    if match:
        with pytest.raises(ValueError, match=match):
            GeneralNoiseProfile(model, FewFaults.nothing(), **(parts | change))


def test_impossible_weights():
    model = LinearNoiseModel(
        "R 0\nPAULI_CHANNEL_1(0,0.1,0) 0\nX_ERROR(0) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1
    )
    with pytest.raises(ValueError, match="impossible weight"):
        GeneralNoiseProfile(model, FewFaults.nothing(), [[2, 1, 0]], [2], [0])
    with pytest.raises(ValueError, match="cannot have"):  # the exact part has these already
        GeneralNoiseProfile(
            model,
            FewFaults(1, False, 2, 2, np.zeros((0, 2), int), np.zeros(0)),
            [[1, 1, 0]],
            [2],
            [0],
        )


@pytest.mark.parametrize(
    "circuit, reference, error, match",
    [
        (ONE, 0, ValueError, "reference_p"),
        (ONE, -0.1, ValueError, "reference_p"),
        (ONE, math.nan, ValueError, "reference_p"),
        (ONE, math.inf, ValueError, "reference_p"),
        (ONE.replace("0.1", "1"), 1, ValueError, r"below 1 at reference_p.*X_ERROR\(1\) 0"),
        (ONE.replace("0.1", str(1 - 2**-53)), 0.1, ValueError, "below 1"),
        ("R 0\nE(1) X0\nM 0", 0.1, ValueError, r"E\(1\) X0"),
        ("RX 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", 0.1, ValueError, "non-deterministic"),
        ("RX 0\nM 0\nDETECTOR rec[-1]", 0.1, ValueError, "non-deterministic"),
        ("R 0\nELSE_CORRELATED_ERROR(0.1) X0\nM 0", 0.1, ValueError, "no preceding E"),
    ],
)
@pytest.mark.filterwarnings("ignore:The circuit contains no noise")
def test_circuits_that_are_refused(circuit, reference, error, match):
    with pytest.raises(error, match=match):
        LinearNoiseModel(circuit, reference)


@pytest.mark.parametrize("p", [math.nan, math.inf, -0.1, 1.01])
def test_wrong_p(p):
    model = LinearNoiseModel(ONE, 0.1)
    profile = model.sample_profile(never, shots_per_weight=2)
    for call in (
        model.weight_distribution,
        model.circuit_at,
        profile.evaluate,
        profile.confidence_bounds,
        lambda p: profile.curve([p]),
        profile.to_polynomial(),
    ):
        with pytest.raises(ValueError, match="p must be"):
            call(p)


@pytest.mark.parametrize(
    "name, value",
    [("shots_per_weight", x) for x in (0, 1, -1, 2.5, True)]
    + [("batch_size", 0), ("max_weight", -1), ("exact_budget", 0.5)],
)
def test_wrong_options(name, value):
    with pytest.raises(ValueError, match=f"{name} must be an integer"):
        LinearNoiseModel(ONE, 0.1).sample_profile(
            never, **({"shots_per_weight": 2} | {name: value})
        )


def test_wrong_decoders():
    model = LinearNoiseModel(repetition("DEPOLARIZE1(.1) 0 1 2"), 0.1)
    for bad in (np.full((1, 1), 2), np.zeros((1, 2)), np.full((1, 1), 0.5), np.zeros((1, 1, 1))):
        with pytest.raises(ValueError, match="Decoder must return one binary prediction"):
            model.sample_profile(
                lambda det, bad=bad: np.repeat(bad, len(det), axis=0), shots_per_weight=2
            )
    for answer in (
        lambda det: (np.zeros((len(det), 1)), np.zeros(len(det))),
        lambda det: [[0]] * (len(det) - 1) + [[0, 1]],
        lambda det: None,
    ):
        with pytest.raises(ValueError, match="Decoder must return one binary prediction"):
            model.sample_profile(answer, shots_per_weight=20, exact_budget=0)
    for bad in ("pymatching", None, pymatching.Matching):
        with pytest.raises(
            TypeError, match=r"Decoder must be a function or an object \(not a class\)"
        ):
            model.sample_profile(bad, shots_per_weight=2)
    # As many detectors as fit into the same byte, but not the same
    other = stim.Circuit(
        "R 0 1 2 3\nX_ERROR(.1) 0 1 2 3\nM 0 1 2 3\nDETECTOR rec[-4] rec[-3]\nDETECTOR rec[-3] "
        "rec[-2]\nDETECTOR rec[-2] rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-4]"
    )
    with pytest.raises(ValueError, match="Decoder was built for a circuit with other detectors"):
        model.sample_until_accuracy(Decoder(other), [0.1])
    with pytest.raises(ValueError, match="no observable"):
        LinearNoiseModel("R 0\nX_ERROR(.1) 0\nM 0\nDETECTOR rec[-1]", 0.1).sample_until_accuracy(
            lambda det: np.zeros((len(det), 0), bool), [0.1]
        )
    with pytest.raises(ValueError, match="Enumeration needs 64 histories"):
        model.enumerate_histories(majority, 0.1, max_histories=63)


def test_ways_to_give_a_decoder():
    """A function, an object with decode_batch, a prediction without the axis for the observables,
    and the package's own.
    """

    class Object:
        def decode_batch(self, det):
            return majority(det).astype(np.uint8)

    model = LinearNoiseModel(repetition("X_ERROR(.1) 0 1 2"), 0.1)
    truth = 3 * 0.1**2 * 0.9 + 0.1**3
    for decoder in (
        majority,
        Object(),
        lambda det: majority(det)[:, 0],
        lambda det: majority(det).astype(float),
        Decoder(model.circuit),
    ):
        assert model.sample_until_accuracy(decoder, [0.1]).estimates[0].ler == pytest.approx(
            truth, rel=1e-11
        )
        assert model.enumerate_histories(decoder, 0.1)["ler"] == pytest.approx(truth, rel=1e-13)


def test_seeds():
    model = LinearNoiseModel(repetition("DEPOLARIZE1(.1) 0 1 2"), 0.1)
    a, b, c = (
        model.sample_profile(majority, shots_per_weight=500, seed=s, exact_budget=0)
        .evaluate(0.1)
        .ler
        for s in (1, 1, 2)
    )
    assert a == b != c
