"""The four theorems about the surface code of 2108.10457 with SI1000 and nine rounds."""

import sys
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
pytest.importorskip("numba")
pymatching = pytest.importorskip("pymatching")
sys.path.insert(0, str(FOLDER))

import bounds  # noqa: E402
import theorems  # noqa: E402
from p2108_10457 import THEOREMS  # noqa: E402

from .lightest import heavier  # noqa: E402


def test_the_published_rates_are_between_the_ends():
    """The paper gives the rate for three rounds, and so do the theorems. The ends are at most 3.3 apart."""
    found = []
    for number in bounds.numbers("2108.10457"):
        if said := theorems.said("2108.10457", number.item.name, number.known):
            low, high = float(said.low), float(said.high)
            assert low < number.point["value"] < high < 3.3 * low
            assert [low, high] == pytest.approx([number.convert(float(x)) for x in said.shot])
            found.append(tuple(number.known[x] for x in ("noise", "d", "basis", "p")))
    assert {*found} == {*THEOREMS} and len(found) == 4


@pytest.mark.parametrize("labels", THEOREMS)
def test_pymatching_is_close_to_a_lightest_set_for_samples_of_patterns(labels):
    """Some of the patterns have every detector with 1/2, the others only few. No edge connects these detectors with those of the other kind."""
    of = THEOREMS[labels]
    whole = of.trial.circuit(noise=of.noise).detector_error_model(decompose_errors=True)
    model = of.noised.detector_error_model(decompose_errors=True)
    assert whole.num_detectors == 72 and model.num_detectors == len(of.bits[0]) == 40
    matching, chance = pymatching.Matching(model), np.random.default_rng(1).random
    patterns = np.concatenate([chance((10, 40)) < 1 / 2, chance((100, 40)) < 1 / 10])
    assert -1e-6 < heavier(of, matching, patterns) <= of.delta


def test_the_other_detectors_do_not_change_the_answer_of_pymatching():
    """The same shots, once with all detectors and once with those that count for L"""
    of = THEOREMS["SI1000", 3, "Z", 0.002]
    circuit = of.trial.circuit(noise=of.noise)
    syndromes = circuit.compile_detector_sampler(seed=3).sample(20_000)
    every = pymatching.Matching(circuit.detector_error_model(decompose_errors=True))
    some = pymatching.Matching(of.noised.detector_error_model(decompose_errors=True))
    # of a memory of Z̄, the detectors that count are those of the last four checks, first alone and then two rounds at a time
    place = [i for i in range(72) if i < 4 or (i - 4) % 8 >= 4 and i < 68 or i >= 68]
    assert len(place) == 40
    assert np.array_equal(every.decode_batch(syndromes), some.decode_batch(syndromes[:, place]))
