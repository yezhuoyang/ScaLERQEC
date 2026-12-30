"""The programs of 2408.00758 are the circuits of its script, and PyMatching is close to a lightest set for samples of patterns."""

import sys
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

import s2408_00758 as script  # noqa: E402
from p2408_00758 import ABOUT, THEOREMS, Memory, Stability, durations  # noqa: E402

from .lightest import heavier  # noqa: E402


def _errors(circuit, names):
    """How likely each kind of error is: {what it flips: the probability}"""
    found = {}
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    for error in model.flattened():
        if error.type == "error":
            targets = error.targets_copy()
            flips = frozenset(names[x.val] for x in targets if x.is_relative_detector_id())
            of = flips, any(x.is_logical_observable_id() for x in targets)
            found[of] = found.get(of, 0) + error.args_copy()[0]
    return found


@pytest.mark.parametrize("rounds, reset", [(3, True), (5, True), (4, False), (7, False)])
def test_the_program_has_the_errors_of_the_script(rounds, reset):
    p = Fraction("0.001")
    program = Stability(rounds, 1 if reset else 2).trial(observables=["L"], unproved=True)
    mine, theirs = program.circuit(noise=durations(p)), script.stability(rounds, float(p), reset)
    # first the Z checks of each round, where L is, and then the X checks
    names = [(1, t, i) for t in range(1, rounds) for i in range(12)]
    names += [(0, t, i) for t in range(rounds + 1) for i in range(5)]
    _the_same(mine, theirs, names)


@pytest.mark.parametrize("basis", "ZX")
@pytest.mark.parametrize("d, reset", [(3, True), (3, False), (5, True), (5, False)])
def test_the_memory_has_the_errors_of_the_script(d, reset, basis):
    p, kind = Fraction("0.001"), "XZ".index(basis)
    program = Memory(d, d, 1 if reset else 2, 1 - kind).trial(observables=["L"], unproved=True)
    checks = range((d**2 - 1) // 2)
    names = [(kind, t, i) for t in range(d + 1) for i in checks]
    names += [(1 - kind, t, i) for t in range(1, d) for i in checks]
    _the_same(
        program.circuit(noise=durations(p)), script.one_memory(basis, d, float(p), reset), names
    )


def _the_same(mine, theirs, names):
    at = theirs.get_detector_coordinates()
    a = _errors(mine, names)
    b = _errors(theirs, {d: (int(z), int(t), int(i)) for d, (i, t, z) in at.items()})
    assert {*a} == {*b}
    assert max(abs(a[x] - b[x]) for x in a) < 1e-14


def test_an_error_flips_no_x_check_and_l_alone():
    """L is only connected with the Z checks. So the decoder of the theorem gets no X checks."""
    circuit = Stability(5, 1).trial(observables=["L"], unproved=True)
    model = circuit.circuit(noise=durations(Fraction("0.001"))).detector_error_model(
        decompose_errors=True
    )
    for error in model.flattened():
        if error.type != "error":
            continue
        parts = [[]]
        for target in error.targets_copy():
            if target.is_separator():
                parts.append([])
            else:
                parts[-1].append(target)
        for part in parts:
            kinds = {x.val < 48 for x in part if x.is_relative_detector_id()}
            assert len(kinds) == 1
            assert kinds == {True} or not any(x.is_logical_observable_id() for x in part)


@pytest.mark.parametrize("labels", THEOREMS)
def test_pymatching_is_close_to_a_lightest_set_for_samples_of_patterns(labels):
    """Some of the patterns have every detector with 1/2, the others only few. PyMatching gets the X checks, too, as in the paper."""
    of = THEOREMS[labels]
    trial = of.trial.program.trial(observables=["L"], unproved=True)
    circuit = trial.circuit(noise=of.noise)
    matching = pymatching.Matching(circuit.detector_error_model(decompose_errors=True))
    chance = np.random.default_rng(1).random
    n = circuit.num_detectors
    patterns = np.concatenate([chance((10, n)) < 1 / 2, chance((100, n)) < 4 / n])
    assert -1e-6 < heavier(of, matching, patterns) <= of.delta


def test_a_memory_needs_both_theorems():
    """P = 1 − (1 − P_X)·(1 − P_Z), and the published rate is between both ends."""
    for p, reset, rate in ((0.001, True, "0.001371"), (0.001259, False, "0.002025")):
        said = ABOUT.said("Quantum memory", {"d": 5, "p": p, "reset": reset})
        x, z = (THEOREMS[p, 5, reset, b] for b in "XZ")
        assert (said.by.of, said.also[0].of) == (x, z)
        assert said.low == 1 - (1 - x.low) * (1 - z.low)
        assert said.high == 1 - (1 - x.high) * (1 - z.high)
        assert said.low < Fraction(rate) < said.high < 4 * said.low
    assert ABOUT.said("Quantum memory", {"d": 9, "p": 0.001585, "reset": True}) is None
    assert ABOUT.said("Stability experiment", {"rounds": 5, "p": 0.001, "reset": True}) is None


def test_the_statement():
    assert (
        THEOREMS[0.001, 5, True].spec
        == """\
theorem Stability5_0_001 (p : ℝ)
p = 1/1000
{ any state }
{ 3.445·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 7.708·10⁻⁴ }
L, d, e ← Stability(5, 1)()
Durations(p)
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
  an edge with the probability P under Durations(p) weighs ln((1 − P)/P)"""
    )
