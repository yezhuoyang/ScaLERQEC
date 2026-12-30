"""The edges below the noise of a circuit, and how heavy the sets of edges are that a decoder takes."""

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.claims.edges import edges_of
from scalerqec.logicalq import noise

pymatching = pytest.importorskip("pymatching")
FOLDER = Path(__file__).parents[1] / "reproductions"


Little = noise("""
    noise Little (p : ℝ) ⊨ p ≤ 1/4, independent, local ≔
      gate₁ ↦ {X : p} after ; gate₂, reset ↦ nothing ; measure ↦ flip_result(2·p)
""")


def test_an_edge_flips_if_an_odd_number_of_its_errors_happen():
    circuit = stim.Circuit("""
        R 0 1
        TICK
        H 0
        TICK
        H 0
        TICK
        M 0 1
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)
    found = edges_of(Little(p=Fraction(1, 10)).on(circuit))
    assert found.ends == (((0,), 1), ((1,), 0))
    # X after the second H or a flipped result; X after the first H changes nothing
    assert found.chances == ((1 - Fraction(8, 10) * Fraction(6, 10)) / 2, Fraction(2, 10))
    assert found.weights(64) == (round(64 * math.log(74 / 26)), round(64 * math.log(4)))
    second = found.model()[1]  # as a text it has more digits on some machines
    assert second.args_copy() == [0.2] and [str(x) for x in second.targets_copy()] == ["D1"]


def test_an_error_that_no_detector_sees():
    """A flipped result of qubit 0 changes only L, one of qubit 1 only the detector, and X on qubit 1 before the CNOT both."""
    circuit = stim.Circuit("""
        R 0 1
        TICK
        H 1
        TICK
        H 1
        TICK
        CX 1 0
        TICK
        M 0 1
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-2]
    """)
    found = edges_of(Little(p=Fraction(1, 10)).on(circuit))
    assert dict(zip(found.ends, found.chances, strict=True)) == {
        ((), 1): Fraction(2, 10),
        ((0,), 0): Fraction(2, 10),
        ((0,), 1): Fraction(1, 10),
    }


def test_a_circuit_that_has_no_table():
    with pytest.raises(ValueError):
        edges_of(Little(p=Fraction(1, 10)).on(stim.Circuit("H 0\nCX rec[-1] 0")))


@pytest.fixture(scope="module")
def paper():
    if not FOLDER.exists():
        pytest.skip("the folder reproductions is not part of the package")
    sys.path.insert(0, str(FOLDER))
    import s2307_10147

    return s2307_10147


@pytest.mark.parametrize("basis", ["X", "Z"])
def test_pymatching_takes_a_set_that_is_close_to_a_lightest_one(paper, basis):
    """All syndromes of the two patches 3 x 3 of arXiv:2307.10147, with the exact weights ln((1 − P)/P). The theorem about these
    patches is for every decoder whose set is at most 1/100 heavier than a lightest one."""
    circuit = paper.noise(Fraction(1, 1000)).on(paper.default(basis, 3, 3).circuit())
    found = edges_of(circuit)
    weights = [math.log((1 - p) / p) for p in found.chances]
    count = 1 << found.detectors
    lightest, all_of_them = np.full(count, np.inf), np.arange(count)
    lightest[0] = 0
    for (ends, _), weight in zip(found.ends, weights, strict=True):
        flips = sum(1 << d for d in ends)
        lightest = np.minimum(lightest, lightest[all_of_them ^ flips] + weight)
    by_ends = {ends: w for (ends, _), w in zip(found.ends, weights, strict=True)}
    assert len(by_ends) == len(weights)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.circuit.detector_error_model(decompose_errors=True)
    )
    fired = (all_of_them[:, None] >> np.arange(found.detectors) & 1).astype(np.uint8)
    heavier = 0.0
    for syndrome, least in zip(fired, lightest, strict=True):
        taken = matching.decode_to_edges_array(syndrome)
        weight = sum(by_ends[tuple(sorted(d for d in pair if d >= 0))] for pair in taken.tolist())
        heavier = max(heavier, weight - least)
    assert heavier < 1 / 100
