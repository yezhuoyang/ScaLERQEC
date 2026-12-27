"""Makes a random observable certain, to ask a decoder about it in the middle of a program."""

from __future__ import annotations

from collections.abc import Sequence

import stim

from .program import FEEDBACK, numbers


def anchored(circuit: stim.Circuit, number: int, s: int) -> stim.Circuit:
    """The circuit with parts of an observable in it, with which the random sum `s` is certain.

    Going back in time from its results, the observable is a Pauli operator, and the faults that do
    not commute with it flip its value. It is random where it does not commute with a reset or a
    measurement. The factor that is to blame becomes a part of the observable there, and the rest
    goes on. So the value is compared with what it was when it became random.

    This is a little too strict. If data qubits begin in ``|+>``, an X error on one of them before the
    first round of checks changes nothing, but counts as one that flips a logical Z. No decoder can
    see it, and none is worse for it, because the program goes on in the same way with either value.
    Only the diagnosis, which says how often the decoder was wrong, says so a little too often.
    """
    pauli = stim.PauliString(circuit.num_qubits)
    wanted, count = set(numbers(s & ~1)), circuit.num_measurements
    out: list[stim.CircuitInstruction] = []

    def commutes(q: int, basis: str) -> None:
        """What comes before this has to commute with a Pauli on qubit q."""
        if pauli[q] and "IXYZ"[pauli[q]] != basis:
            target = stim.target_pauli(q, "IXYZ"[pauli[q]])
            out.append(stim.CircuitInstruction("OBSERVABLE_INCLUDE", [target], [number]))
            pauli[q] = 0

    for op in reversed(list(circuit)):
        kind = stim.gate_data(op.name)
        if kind.is_noisy_gate and not kind.produces_measurements:
            out.append(op)
            continue
        if not (kind.produces_measurements or kind.is_reset):
            for group in reversed(op.target_groups()):
                records = [t.value for t in group if t.is_measurement_record_target]
                if records:
                    p = stim.PauliString(circuit.num_qubits)
                    p[next(t.value for t in group if t.is_qubit_target)] = FEEDBACK[op.name]
                    if not p.commutes(pauli):
                        wanted ^= {count + records[0] + 1}
                elif kind.is_unitary:
                    pauli = pauli.before(single(op, group))
            out.append(op)
            continue
        for group in reversed(op.target_groups()):
            one, what = single(op, group), measured(op.name, group)
            if kind.is_reset:
                for q, basis in what:
                    commutes(q, basis)
                    pauli[q] = 0
            if kind.produces_measurements:
                p = stim.PauliString(circuit.num_qubits)
                for q, basis in what:
                    p[q] = basis
                for q, basis in what:
                    if not p.commutes(pauli) and "IXYZ"[pauli[q]] not in ("I", basis):
                        commutes(q, basis)
                if count in wanted:
                    pauli = pauli * p
                count -= 1
            out.append(one)
    for q in range(len(pauli)):
        commutes(q, "Z")
    anchored = stim.Circuit()
    for op in reversed(out):
        anchored.append(op)
    return anchored


def single(op: stim.CircuitInstruction, group: list[stim.GateTarget]) -> stim.CircuitInstruction:
    """An operation with one group of its targets."""
    if op.name in ("MPP", "SPP", "SPP_DAG"):
        group = [t for one in group for t in (one, stim.target_combiner())][:-1]
    return stim.CircuitInstruction(op.name, group, op.gate_args_copy(), tag=op.tag)


def measured(name: str, group: Sequence[stim.GateTarget]) -> list[tuple[int, str]]:
    """The Pauli operator that a measurement or a reset is about."""
    if name.startswith(("MPAD", "HERALDED")):
        return []
    if name == "MPP":
        return [(t.value, t.pauli_type) for t in group]
    basis = name[-1] if name[-1] in "XYZ" else "Z"
    return [(t.value, basis) for t in group]
