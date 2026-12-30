"""The programs of 2407.13826 are the circuits of its script, and PyMatching is close to a lightest set for samples of patterns."""

import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
pytest.importorskip("numba")
pymatching = pytest.importorskip("pymatching")
sys.path.insert(0, str(FOLDER))

import s2407_13826 as script  # noqa: E402
from p2407_13826 import SI1000, THEOREMS, Memory, Stability, biased  # noqa: E402

from .lightest import heavier  # noqa: E402


def _errors(circuit):
    """How many errors flip so many detectors, and L or not, with this probability"""
    found = Counter()
    for error in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
        if error.type == "error":
            targets = error.targets_copy()
            many = sum(x.is_relative_detector_id() for x in targets)
            flips = any(x.is_logical_observable_id() for x in targets)
            found[many, flips, round(error.args_copy()[0], 14)] += 1
    return found


@pytest.mark.parametrize("ancillas", [1, 2])
@pytest.mark.parametrize("experiment, size", [("stability", 4), ("memory", 3), ("memory", 5)])
def test_the_program_has_the_errors_of_the_script(experiment, size, ancillas):
    p = Fraction("0.0014")
    program = (Stability if experiment == "stability" else Memory)(size, size, ancillas)
    mine = program.trial(observables=["L"], unproved=True)
    theirs = script.two_readouts(experiment, ancillas, size)
    for a, b in ((SI1000(p=p), script.superconducting(p)), (biased(p, 5), script.biased(p, 5))):
        assert _errors(mine.circuit(noise=a)) == _errors(theirs.circuit(noise=b))


@pytest.mark.parametrize("labels", THEOREMS)
def test_pymatching_is_close_to_a_lightest_set_for_samples_of_patterns(labels):
    """Some of the patterns have every detector with 1/2, the others only few. PyMatching gets the checks of the other kind, too, as in the paper."""
    of = THEOREMS[labels]
    trial = of.trial.program.trial(observables=["L"], unproved=True)
    circuit = trial.circuit(noise=of.noise)
    model = circuit.detector_error_model(decompose_errors=True)
    matching, chance = pymatching.Matching(model), np.random.default_rng(1).random
    n = circuit.num_detectors
    patterns = np.concatenate([chance((10, n)) < 1 / 2, chance((100, n)) < 4 / n])
    assert -1e-6 < heavier(of, matching, patterns) <= of.delta
