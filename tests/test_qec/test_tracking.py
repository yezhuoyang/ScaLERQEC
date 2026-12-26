"""What a `Program` knows about its checks when blocks are measured (QEC/tracking.py). Stim, which shares no code with it, counts the certain sums of outcomes."""

import numpy as np
import pytest
import stim

from scalerqec import Program, codes


def sums(circuit):
    """Detectors and observables as sets of outcomes, one bit for each."""
    detectors, observables, before = [], {}, 0
    for op in circuit.flattened():
        records = sum(1 << before + t.value for t in op.targets_copy() if t.is_measurement_record_target)
        if op.name == "DETECTOR":
            detectors.append(records)
        elif op.name == "OBSERVABLE_INCLUDE":
            number = int(op.gate_args_copy()[0])
            observables[number] = observables.get(number, 0) ^ records
        before += op.num_measurements
    return detectors, list(observables.values())


def rank(vectors):
    pivots = {}
    for v in vectors:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    return len(pivots)


def lost(circuit):
    """How many independent certain sums are neither detectors nor observables. Input qubits, whose first instruction is a perfect measurement, are entangled with others."""
    detectors, observables = sums(circuit)
    assert rank(detectors + observables) == len(detectors) + len(observables)
    first = {}
    for op in circuit.flattened():
        for target in op.targets_copy() if op.name != "QUBIT_COORDS" else ():
            if target.value is not None and not target.is_measurement_record_target and not target.is_combiner:
                first.setdefault(target.value, op.name)
    inputs, size = [q for q, name in first.items() if name == "MPP"], circuit.num_qubits
    bell = stim.Circuit("\n".join(f"H {size + i}\nCX {size + i} {q}" for i, q in enumerate(inputs)))
    return (bell + circuit).count_determined_measurements() - len(detectors) - len(observables)


FOUR = codes.CheckMatrices(np.ones((1, 4), int), np.ones((1, 4), int))


def half(p, block, state):
    """A block in the state 0 takes over the Z errors of another one, or one in the state + its X errors."""
    help = p.block(block.code, state)
    p.idle(1, help)
    p.cx(*((help, block) if state == "0" else (block, help)))
    p.measure(help, "X" if state == "0" else "Z")


@pytest.mark.parametrize("code", [codes.surface_code(3), codes.color_code(3), FOUR])
@pytest.mark.parametrize("state", [None, "0", "+"])
def test_products_of_checks_that_become_known_one_after_the_other(code, state):
    """After a CNOT gate only the product of a check of both blocks is known. Two measurements tell its factors, and the last one completes a detector."""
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


def test_detectors_compare_with_the_newest_outcomes():
    """A check is known from the first round, and again from a block that was measured after it. The next detector does not reach back behind this."""
    p = Program()
    a = p.block(codes.surface_code(3), "0")
    p.idle(1)
    for _ in range(4):
        half(p, a, "0")
        half(p, a, "+")
    p.idle(1)
    detectors, _ = sums(p.circuit())
    assert lost(p.circuit()) == 0
    assert max(d.bit_length() - (d & -d).bit_length() for d in detectors) < 4 * (8 + 9)  # each of these helps has so many outcomes
