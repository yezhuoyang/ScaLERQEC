"""Stratified sampling against plain Monte Carlo with Stim and PyMatching, which share no code with
it, on all small bundled circuits.
"""

from pathlib import Path

import numpy as np
import pytest
import stim
from pymatching import Matching

from scalerqec.QEC import SIDNoiseModel
from scalerqec.rare.cross_check import _distance
from scalerqec.rare.estimate import Estimate, binomial_interval
from scalerqec.Stratified import StratifiedLERcalc

SMALL = sorted((Path(__file__).parents[2] / "stimprograms" / "small").iterdir())


def monte_carlo(circuit, shots, seed):
    detectors, observables = circuit.compile_detector_sampler(seed=seed).sample(
        shots, separate_observables=True
    )
    matching = Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    failures = int((matching.decode_batch(detectors) != observables).any(axis=1).sum())
    return Estimate(failures / shots, *binomial_interval(failures, shots), "stim")


@pytest.mark.parametrize("p", [0.01, 0.002])
def test_all_small_circuits(p):
    distance = {}
    for seed, path in enumerate(SMALL):
        calculator = StratifiedLERcalc(p, sampleBudget=20_000, decoder="pymatching", seed=seed)
        ler = calculator.calculate_LER_from_file(path)
        plain = monte_carlo(SIDNoiseModel(p).apply(stim.Circuit.from_file(path)), 100_000, seed)
        assert (ler == 0) == (plain.ler == 0) or min(ler, plain.ler) < 1e-4, path.name
        distance[path.name] = _distance(calculator.estimate, plain)  # in standard errors
    assert (
        len(distance) > 20
        and max(map(abs, distance.values())) < 4
        and np.mean(np.square(list(distance.values()))) < 1.8
    ), distance
