"""Fault by fault against the Pauli algebra of `benchmark/general_noise_oracles.py`, for small codes
and seven kinds of noise.
"""

import math
import re

import numpy as np
import pytest

from benchmark import general_noise_validation
from benchmark.general_noise_oracles import (
    FAMILIES,
    SPECS,
    LookupDecoder,
    channels,
    circuit_at,
    code_spec,
    exact_joint,
    exact_profile_variance,
    output_distribution,
    signature,
)
from scalerqec.decoding import Decoder
from scalerqec.QEC.noisemodel import SD6NoiseModel, SI1000NoiseModel
from scalerqec.Stratified import LinearNoiseModel


@pytest.mark.parametrize("name", [*SPECS, "repetition_3", "repetition_5", "repetition_7"])
@pytest.mark.parametrize("family", FAMILIES)
def test_what_every_fault_flips_and_the_distribution_of_the_weights(name, family):
    model = LinearNoiseModel(circuit_at(name, family, 0.05), 0.05)
    stabilizers, logical = code_spec(name)
    checks = stabilizers + [logical]
    effects = [[0, 1 << j] for j in range(len(checks))] if family == "readout" else []
    weights = [[0, 0]] * len(effects)
    for channel in channels(len(logical), family):
        effects.append([0])
        weights.append([0] + [sum(a != "I" for a in pauli) for pauli in channel.paulis])
        for pauli in channel.paulis:
            full = ["I"] * len(logical)
            for q, a in zip(channel.qubits, pauli):
                full[q] = a
            effects[-1].append(signature(full, checks))
    assert len(model._factors) == len(effects)
    for response, factor, effect, weight in zip(model._responses, model._factors, effects, weights):
        assert (
            response @ (1 << np.arange(len(checks)))
        ).tolist() == effect and factor.weights.tolist() == weight
    for p in (0, 0.001, 0.05, 0.15):
        joint = exact_joint(name, family, p)
        assert joint.sum() == pytest.approx(1, abs=2e-14)
        np.testing.assert_allclose(
            model.weight_distribution(p), joint.sum(axis=1), atol=1e-15, rtol=3e-13
        )


@pytest.mark.parametrize("family", FAMILIES)
def test_intervals_of_profiles_and_of_runs(family):
    """The five-qubit code; the oracle decodes and knows the logical error rate exactly."""
    decoder = LookupDecoder(exact_joint("five_qubit", family, 0.05))
    model = LinearNoiseModel(circuit_at("five_qubit", family, 0.05), 0.05)
    truth = {
        p: float(decoder.failure_mass(exact_joint("five_qubit", family, p)).sum())
        for p in (0.0, 0.01, 0.05, 0.5)
    }
    for budget in (0, 100):
        profile = model.sample_profile(
            decoder, shots_per_weight=100, max_weight=2, seed=12, exact_budget=budget
        )
        run = model.sample_until_accuracy(
            decoder, truth, seed=12, exact_budget=budget, max_shots=20_000
        )
        for (p, ler), e in zip(truth.items(), run.estimates):
            bounds, wide = (
                profile.confidence_bounds(p),
                profile.confidence_bounds(p, confidence=0.999),
            )
            assert (
                0 <= wide.lower <= bounds.lower <= ler * (1 + 1e-10)
                and ler <= bounds.upper * (1 + 1e-10)
                and bounds.upper <= wide.upper <= 1
            )
            assert e.lower <= ler <= e.upper
    exact = model.sample_until_accuracy(decoder, truth, relative_error=1e-9)
    assert exact.converged and [e.ler for e in exact.estimates] == pytest.approx(
        list(truth.values()), rel=1e-10, abs=1e-15
    )


@pytest.mark.parametrize("noise", [SD6NoiseModel, SI1000NoiseModel])
def test_circuit_noise_against_the_exact_distribution_of_the_detectors(noise):
    """A repetition code with 8 detectors: the referee transforms Stim's error model instead of
    looking at histories.
    """
    from scalerqec.QEC.surface import RepetitionCode

    def circuit(p):
        code = RepetitionCode(distance=3, rounds=3)
        code.noisemodel = noise(p)
        code.construct_circuit()
        return code.stimcirc

    model = LinearNoiseModel(circuit(0.004), 0.004)
    decoder, n = Decoder(circuit(0.004)), model.num_detectors
    assert n <= 12
    patterns = (np.arange(1 << n)[:, None] >> np.arange(n) & 1).astype(np.uint8)
    predicted = decoder(np.packbits(patterns, axis=1, bitorder="little"))[:, 0]
    ps = [0.001, 0.004, 0.02]
    truth = [
        output_distribution(circuit(p)).reshape(2, -1)[1 - predicted, np.arange(1 << n)].sum()
        for p in ps
    ]
    run = model.sample_until_accuracy(decoder, ps, relative_error=0.02, seed=1, max_seconds=None)
    assert run.converged
    for e, ler in zip(run.estimates, truth):
        assert e.lower <= ler <= e.upper and abs(e.ler - ler) <= 0.02 * ler
    profile = model.sample_profile(
        decoder, shots_per_weight=20_000, max_weight=12, seed=3, exact_budget=300
    )
    for e, ler in zip(profile.curve(ps), truth):
        assert (
            e.reliable
            and abs(e.ler - ler)
            < 4 * e.standard_error + e.unseen_failure_bound + e.missing_probability_mass
        )


def test_the_oracle_of_the_variance_is_binomial_at_the_reference():
    p, n = 0.05, 1000  # only flipped records, so there is only the weight 0
    decoder = LookupDecoder(exact_joint("five_qubit", "readout", p))
    truth = float(decoder.failure_mass(exact_joint("five_qubit", "readout", p)).sum())
    assert exact_profile_variance("five_qubit", "readout", p, p, n) == pytest.approx(
        truth * (1 - truth) / n
    )
    assert math.isclose(exact_joint("five_qubit", "readout", p, second_moment_reference=p).sum(), 1)


def test_the_validation_script(capsys):
    """All of its parts in small; three of them compare with exact rates, which must all lie inside
    the intervals.
    """
    general_noise_validation.main(["--quick"])
    parts = dict(part.split("\n", 1) for part in capsys.readouterr().out.split("\n## ")[1:])
    assert list(parts) == list(general_noise_validation.PARTS)
    for part, rows in ("families", len(FAMILIES)), ("circuits", 2), ("stored", 4):
        inside = re.findall(r"\| (\d+) of (\d+) \|", parts[part])
        assert len(inside) == rows and all(found == wanted for found, wanted in inside), part
    for part in "larger", "rare":  # against estimates: z is not large
        z = re.findall(r"\| ([+-]\d+\.\d\d) \|", parts[part])
        assert z and all(abs(float(x)) < 4 for x in z), part
