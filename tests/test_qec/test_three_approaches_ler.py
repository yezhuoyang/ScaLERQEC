"""Three ways to a noisy circuit, and two samplers, must give the same logical error rate.

The ways: attach a noise model to a StabCode; apply it to a noiseless circuit; read the text
of a noisy circuit. The samplers: ours, and the one of Stim. Rates are compared by counting
failures with fixed seeds. The tests allow 5 standard deviations, which is far less than the
factor of 2 that the old version of this file accepted (audit TB-10).
"""

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Monte.monteLER import MonteLERcalc, count_logical_errors
from scalerqec.QEC.noisemodel import (
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
)
from scalerqec.QEC.surface import SurfaceCode

NOISE = {
    "SID": SIDNoiseModel,
    "SD6": SD6NoiseModel,
    "SI1000": SI1000NoiseModel,
    "own rates": lambda p: NoiseModel(p, p_1q=0.0, p_meas=3 * p, p_idle=p / 5),
}
SHOTS = 50_000


def surface_code(d, noise=None, basis="Z"):
    code = SurfaceCode(d)
    code.basis, code.noisemodel = basis, noise
    code.construct_circuit()
    return code


def stim_failures(circuit, shots, seed):
    """Failures with Stim's sampler and PyMatching, without any code of this package."""
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    sampler = circuit.compile_detector_sampler(seed=seed)
    detectors, observables = sampler.sample(shots, separate_observables=True)
    return int(np.any(matching.decode_batch(detectors) != observables, axis=1).sum())


def deviation(failures, shots, other_failures, other_shots):
    """Difference of two rates in standard deviations."""
    pooled = (failures + other_failures) / (shots + other_shots)
    variance = pooled * (1 - pooled) * (1 / shots + 1 / other_shots)
    return (failures / shots - other_failures / other_shots) / variance**0.5


@pytest.mark.parametrize("basis", ["Z", "X"])
@pytest.mark.parametrize("d", [2, 3, 5])
@pytest.mark.parametrize("make", NOISE.values(), ids=NOISE)
def test_three_ways_to_the_same_circuit(make, d, basis):
    noise = make(0.005)
    attached = surface_code(d, noise, basis).stimcirc
    applied = noise.apply(surface_code(d, basis=basis).stimcirc)
    read = CliffordCircuit(2)
    read.compile_from_noisy_stim_circuit_str(str(attached))
    assert attached == applied == read.stimcircuit
    assert attached.without_noise() == surface_code(d, basis=basis).stimcirc


@pytest.mark.parametrize("d", [3, 5])
@pytest.mark.parametrize("make", NOISE.values(), ids=NOISE)
def test_two_samplers_agree(make, d):
    circuit = surface_code(d, make(0.005)).stimcirc
    ours = count_logical_errors(circuit, SHOTS, seed=1)
    theirs = stim_failures(circuit, SHOTS, seed=2)
    assert min(ours, theirs) > 200
    assert abs(deviation(ours, SHOTS, theirs, SHOTS)) < 5
    # This test must see an error of a factor of 2, and does by a wide margin.
    assert abs(deviation(2 * ours, SHOTS, theirs, SHOTS)) > 8


@pytest.mark.parametrize(
    "make, d, failures",
    [
        (SD6NoiseModel, 3, 18353),
        (SD6NoiseModel, 5, 12186),
        (SI1000NoiseModel, 3, 20353),
        (SI1000NoiseModel, 5, 13214),
    ],
)
def test_reference_rates(make, d, failures):
    """Failures in a million shots at p = 0.003, on Stim's rotated surface code, d rounds.

    They come from a separate implementation of tables 1 and 2 of arXiv:2108.10457, written
    by the auditor of this package, with Stim's sampler and PyMatching. Before the audit our
    rates were too small by factors of 4.5 and 7.3 (SD6) and 1.7 and 2.3 (SI1000).
    """
    ideal = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=d, rounds=d
    )
    ours = count_logical_errors(make(0.003).apply(ideal), 2 * SHOTS, seed=3)
    assert abs(deviation(ours, 2 * SHOTS, failures, 1_000_000)) < 5
    # Our own surface code is the same code with the same schedule.
    ours = count_logical_errors(
        make(0.003).apply(surface_code(d).stimcirc), 2 * SHOTS, seed=4
    )
    assert ours < 1.5 * failures * (2 * SHOTS / 1_000_000)


def test_the_monte_carlo_class_takes_a_code_and_a_text(tmp_path, capsys):
    code, noise = surface_code(3), SIDNoiseModel(0.005)
    noisy = noise.apply(code.stimcirc)
    failures = stim_failures(noisy, SHOTS, seed=5)
    file = tmp_path / "ideal.stim"
    file.write_text(str(code.stimcirc))
    for sample in (
        lambda calc: calc.calculate_LER_from_StabCode(surface_code(3), noise),
        lambda calc: calc.calculate_LER_from_StabCode(surface_code(3, noise)),
        lambda calc: calc.calculate_LER_from_stim_circuit(str(noisy)),
        lambda calc: calc.calculate_LER_from_file(None, str(file), 0.005),
    ):
        calc = MonteLERcalc(samplebudget=SHOTS, MIN_NUM_LE_EVENT=10**6, seed=6)
        rate = sample(calc)
        assert calc.get_sample_used() == SHOTS
        assert abs(deviation(round(rate * SHOTS), SHOTS, failures, SHOTS)) < 5
    capsys.readouterr()
