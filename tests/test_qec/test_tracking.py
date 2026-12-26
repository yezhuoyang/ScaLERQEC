"""What a `Program` knows about its checks when blocks are measured (QEC/tracking.py).

Stim, which shares no code with it, counts the certain sums of outcomes.
"""

import numpy as np
import pytest

from scalerqec import Program, SIDNoiseModel, codes
from scalerqec.QEC.tracking import Span, relations

from .outcomes import BLOCKS, FOUR, lost, sums


def test_elimination_against_all_sums():
    """The rank, and the relations between vectors, of small random sets of them."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        vectors = rng.integers(0, 32, size=rng.integers(0, 8)).tolist()
        sums = [0]  # of every set, by its number
        for v in vectors:
            sums += [s ^ v for s in sums]
        span, found = Span(vectors), relations(vectors)
        assert 2**span.rank == len({*sums})
        assert all(span.reduce(s)[0] == 0 for s in sums)
        assert 2 ** len(found) == sums.count(0) and all(sums[which] == 0 for which in found)
        assert Span(found).rank == len(found)  # a basis: independent, and as many as needed


def half(p, block, state):
    """A block in the state 0 takes over the Z errors of another one, or one in the state + its X
    errors.
    """
    help = p.block(block.code, state)
    p.idle(1, help)
    p.cx(*((help, block) if state == "0" else (block, help)))
    p.measure(help, "X" if state == "0" else "Z")


@pytest.mark.parametrize("code", [codes.surface_code(3), codes.color_code(3), FOUR])
@pytest.mark.parametrize("state", [None, "0", "+"])
def test_products_of_checks_that_become_known_one_after_the_other(code, state):
    """After a CNOT gate only the product of a check of both blocks is known.

    Two measurements tell its factors, and the last one completes a detector.
    """
    p = Program()
    a, b = p.block(code, state), p.block(code, "0")
    p.cx(a, b)
    for block in a, b:
        half(p, block, "0")
        half(p, block, "+")
    p.idle(1)
    assert lost(p.circuit()) == 0


@pytest.mark.parametrize("letters", ["ZZYX", "XXXX", "XYZZ"])
def test_a_product_state_is_measured_before_its_checks(letters):
    """What is known about single qubits then is no product of checks."""
    p = Program()
    a = p.block(FOUR, letters)
    half(p, a, "0")
    half(p, a, "+")
    p.idle(2)
    assert lost(p.circuit()) == 0


@pytest.mark.parametrize(
    "code, known", [(codes.color_code(3), 3), (codes.planar_code(2), 1), (FOUR, 1)]
)
def test_only_products_of_new_checks_are_known(code, known):
    """If all data qubits begin in the state +i, no check has a value, but the product of an X and a
    Z check on the same qubits has one.
    """
    p = Program()
    p.block(code, "Y" * code.n)
    p.idle(2)
    circuit = p.circuit()
    checks = len(code.hx) + len(code.hz)
    # and those of the second round and of the perfect end
    assert lost(circuit) == 0 and circuit.num_detectors == known + 2 * checks


def reach(circuit):
    """The largest number of outcomes in a detector, and the largest number of detectors that one
    error changes.
    """
    model = SIDNoiseModel(0.001).apply(circuit).detector_error_model().flattened()
    return max(d.bit_count() for d in sums(circuit)[0]), max(
        sum(t.is_relative_detector_id() for t in e.targets_copy())
        for e in model
        if e.type == "error"
    )


@pytest.mark.parametrize("name", BLOCKS)
@pytest.mark.parametrize("code", [codes.surface_code(3), codes.color_code(3), FOUR])
def test_detectors_stay_small_in_long_circuits(code, name):
    """The outcomes of a teleportation tell a check of the new block in several ways.

    If the wrong one is kept, it contains all rounds before.
    """
    assert reach(code.memory(3, scheme=BLOCKS[name])) == reach(code.memory(6, scheme=BLOCKS[name]))


def test_detectors_compare_with_the_newest_outcomes():
    """A check is known from the first round, and again from a block that was measured after it.

    The next detector does not reach back behind this.
    """
    p = Program()
    a = p.block(codes.surface_code(3), "0")
    p.idle(1)
    for _ in range(4):
        half(p, a, "0")
        half(p, a, "+")
    p.idle(1)
    detectors, _ = sums(p.circuit())
    assert lost(p.circuit()) == 0
    # each of these helps has so many outcomes
    assert max(d.bit_length() - (d & -d).bit_length() for d in detectors) < 4 * (8 + 9)
