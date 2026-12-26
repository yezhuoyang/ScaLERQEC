"""Detectors that a circuit could have and does not declare.

Some sums of measurement outcomes are certain as long as there is no noise. A detector is such a sum
that the circuit declares. If a DETECTOR line was forgotten, everything still runs, but the decoder
does not see a part of the errors, and the circuit looks worse than it is. The gates alone tell
which sums are certain, so what is missing can be found::

    from scalerqec.missing import missing_detectors

    for records in missing_detectors(circuit):
        circuit.append("DETECTOR", [stim.target_rec(r) for r in records])
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Iterator
from functools import reduce
from operator import xor

import stim

from .QEC.tracking import Span

__all__ = ["missing_detectors"]

# a reset, and an instruction that makes its outcome random
RESETS = {"R": "RX", "RX": "R", "RY": "R"}
READ_AND_RESET = {"MR": ("M", "R"), "MRX": ("MX", "RX"), "MRY": ("MY", "RY")}
MEASURED = {"R": "M", "RX": "MX", "RY": "MY"}


def missing_detectors(circuit: stim.Circuit) -> list[list[int]]:
    """Sums of outcomes that are certain without noise, and that no detector or observable tells.

    None of them is a sum of the others and of the detectors and observables that the circuit has.
    Each spans as few steps as possible and has few outcomes. There can also be a logical operator
    among them that is no observable of the circuit, and products of checks that depend on each
    other, as on a torus.

    Args:
        circuit: With or without noise. At the beginning all qubits are in the state 0.

    Returns:
        A list for every missing detector: the numbers of its outcomes as in ``rec[-3]`` at the end
        of the circuit, so all of them are negative.
    """
    ideal = circuit.without_noise().flattened()
    declared = _declared(ideal)
    known = Span(declared)
    if ideal.count_determined_measurements() <= len(known.pivots):
        return []
    longer, places = _with_resets(ideal)
    number = {place: m for m, place in enumerate(places)}

    def outcomes(vector: int) -> int:
        """The part of a sum that the circuit itself measures."""
        return sum(1 << number[b] for b in _bits(vector) if b in number)

    certain = [
        sum(1 << m for m in flow.measurements_copy())
        for flow in longer.flow_generators()
        if not flow.input_copy().weight and not flow.output_copy().weight
    ]
    # every sum of outcomes that is certain belongs to one with resets
    own = Span(map(outcomes, certain))
    near: dict[int, set[int]] = defaultdict(set)

    def remember(vector: int) -> None:
        for b in _bits(vector):
            near[b].add(vector)

    for vector in declared:
        rest, used = own.reduce(vector)
        if not rest:
            remember(reduce(xor, (certain[i] for i in _bits(used)), 0))
    found = []
    for vector in _short(certain):
        if known.add(outcomes(vector)):
            # a product with a detector that is there says the same: the one with the fewest parts
            while others := {x for b in _bits(vector) for x in near[b]}:
                other = min(others, key=lambda x: ((vector ^ x).bit_count(), x))
                if (vector ^ other).bit_count() >= vector.bit_count():
                    break
                vector ^= other
            remember(vector)
            found.append([m - len(places) for m in _bits(outcomes(vector))])
    return found


def _declared(ideal: stim.Circuit) -> list[int]:
    """The outcomes of every detector and observable, one bit for each.

    An observable that is a Pauli operator is left out, because it is no sum of outcomes.
    """
    detectors: list[int] = []
    observables: dict[int, int] = defaultdict(int)
    done = 0
    operators = set()
    for op in ideal:
        if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            records = [t.value for t in op.targets_copy() if t.is_measurement_record_target]
            vector = reduce(xor, (1 << (done + r) for r in records), 0)
            if op.name == "DETECTOR":
                detectors.append(vector)
                continue
            k = int(op.gate_args_copy()[0])
            observables[k] ^= vector
            if len(records) < len(op.targets_copy()):
                operators.add(k)
        else:
            done += op.num_measurements
    return [*detectors, *(x for k, x in observables.items() if k not in operators)]


def _with_resets(ideal: stim.Circuit) -> tuple[stim.Circuit, list[int]]:
    """The circuit in which every reset prepares a random state and tells which one, and the places
    of the outcomes of the original circuit among those of this one.

    So a sum that is certain contains the resets on which it rests. Otherwise the outcome of a check
    would be certain alone if the state at the beginning tells it, although one should compare it
    with the outcome before.
    """
    longer, done = stim.Circuit(), 0
    places: list[int] = []

    def reset(name: str, qubits: Iterable[stim.GateTarget]) -> None:
        nonlocal done
        qubits = [t.value for t in qubits]
        longer.append(RESETS[name], qubits)
        longer.append(MEASURED[name], qubits)
        done += len(qubits)

    reset("R", map(stim.GateTarget, range(ideal.num_qubits)))
    for op in ideal:
        name, targets = op.name, op.targets_copy()
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            continue
        if name in RESETS:
            reset(name, targets)
            continue
        targets = [
            stim.target_rec(places[len(places) + t.value] - done)
            if t.is_measurement_record_target
            else t
            for t in targets
        ]
        read, after = READ_AND_RESET.get(name, (name, ""))
        if name == "MPP":
            # with several products in one instruction, `flow_generators` of Stim 1.15 takes their
            # outcomes in the reversed order, and only a TICK keeps instructions apart
            for product in op.target_groups():
                longer.append("MPP", stim.target_combined_paulis(product))
                longer.append("TICK")
        else:
            longer.append(read, targets, op.gate_args_copy())
        places += range(done, done + op.num_measurements)
        done += op.num_measurements
        if after:
            reset(after, targets)
    return longer, places


def _short(vectors: Iterable[int]) -> list[int]:
    """Vectors with the same sums, those with the shortest way from the first to the last bit first.

    No two of them begin at the same bit, and no two end at the same one. Then none can be made
    shorter by the others.
    """
    begins: dict[int, int] = {}
    # their last bits are all different, and adding one that ends before does not change this
    for vector in sorted(Span(vectors).basis()):
        while (first := vector & -vector) in begins:
            vector ^= begins[first]
        begins[first] = vector
    return sorted(begins.values(), key=lambda v: v.bit_length() - (v & -v).bit_length())


def _bits(vector: int) -> Iterator[int]:
    """The numbers of the bits that are set."""
    while vector:
        first = vector & -vector
        yield first.bit_length() - 1
        vector ^= first
