"""The same circuit with CZ and H gates, for hardware and noise models that have no CNOT gate.

::

    circuit = with_cz(codes.surface_code(5).memory(5, common_readout=True))
    noisy = SI1000NoiseModel(0.002).apply(circuit)

A CNOT gate is a CZ gate between two H gates on its target. A preparation or measurement of X is one
of Z and an H gate. Of the H gates that meet on a qubit, two cancel. The rest form time steps of
their own, each directly before the step that needs them: a round of the surface code has four steps
of CZ gates and at most five steps of H gates.

The measurement records keep their order, so detectors and observables stay valid. The new circuit
does the same as the old one, except that a qubit that is measured in X and then never used again
stays in the state 0 or 1.
"""

from __future__ import annotations

from collections.abc import Iterable

import stim

from ..logicalq._walk import KINDS as _CLASS
from ..logicalq._walk import MEASURE, NOISE, NOTE, whole_steps

__all__ = ["with_cz"]

# The operation in the Z basis, and whether H gates belong before and behind it.
_BASIS = {"RX": ("R", False, True), "MX": ("M", True, True), "MRX": ("MR", True, True)}
_PLAIN = {"R", "M", "MR"}
_FORGETS = {"R", "RX", "RY"}  # what was before does not matter


class _Frames:
    """Which qubits still need an H gate, and whether it comes from an operation without noise."""

    def __init__(self) -> None:
        self.open: dict[int, bool] = {}

    def turn(self, qubit: int, ideal: bool) -> None:
        if self.open.pop(qubit, None) is None:
            self.open[qubit] = ideal


def with_cz(circuit: stim.Circuit) -> stim.Circuit:
    """Write a circuit with the gates CZ and H and with preparations and measurements in the Z
    basis.

    Other gates on one qubit, and preparations and measurements of Y, stay as they are.

    Args:
        circuit: A circuit without noise. Its time steps are divided by TICK.

    Raises:
        ValueError: If the circuit has noise, or another gate on two qubits than CX, XCZ and CZ.
    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError(f"with_cz expects a stim.Circuit, not {type(circuit).__name__}")
    frames = _Frames()
    used = _last_uses(circuit)
    out = _translate(whole_steps(circuit)[0], frames)
    left = [q for q in sorted(frames.open) if used.get(q) != MEASURE]
    if left:
        out += _hadamards({q: frames.open[q] for q in left})
    return out


def _last_uses(circuit: stim.Circuit) -> dict[int, str]:
    """The class of the last operation of every qubit."""
    found: dict[int, str] = {}
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            found.update(_last_uses(op.body_copy()))
        elif _CLASS.get(op.name) not in (NOTE, NOISE, None):
            found.update({t.value: _CLASS[op.name] for t in op.targets_copy() if t.is_qubit_target})
    return found


def _translate(circuit: stim.Circuit, frames: _Frames) -> stim.Circuit:
    out, step = stim.Circuit(), stim.Circuit()
    before: dict[int, bool] = {}  # H gates in front of this step
    busy: set[int] = set()  # qubits with an operation in this step

    def finish(ticks: bool) -> None:
        nonlocal step
        if before:
            out.__iadd__(_hadamards(before))
            out.append("TICK")
        out.__iadd__(step)
        if ticks:
            out.append("TICK")
        step = stim.Circuit()
        before.clear()
        busy.clear()

    def need(qubits: Iterable[int], turned: bool, ideal: bool) -> None:
        """Bring the qubits into the Z frame, or into the X frame if `turned`."""
        late: dict[int, bool] = {}
        for q in qubits:
            if turned:
                frames.turn(q, ideal)
            if q in frames.open:
                (late if q in busy else before)[q] = frames.open.pop(q)
        if late:  # a second operation in the same step
            step.__iadd__(_hadamards(late))

    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            if step or before:
                finish(False)
            out += _loop(op, frames)
            continue
        kind = _CLASS.get(op.name)
        if op.name == "TICK":
            finish(True)
            continue
        if kind == NOTE:
            step.append(op)
            continue
        if kind == NOISE or op.gate_args_copy():
            raise ValueError(
                f"with_cz expects a circuit without noise, not {op}. Apply the noise model "
                "afterwards."
            )
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in op.targets_copy()):
            raise ValueError(
                f"with_cz cannot translate an operation that a measurement controls: {op}"
            )
        ideal = "ideal" in op.tag.split()
        for group in op.target_groups():
            qubits = [t.value for t in group if t.is_qubit_target or t.pauli_type != "I"]
            if op.name in ("CX", "XCZ"):
                target = qubits[op.name == "CX"]
                need([q for q in qubits if q != target], False, ideal)
                need([target], True, ideal)
                step.append("CZ", qubits, tag=op.tag)
                frames.turn(target, ideal)
            elif op.name in _BASIS or op.name in _PLAIN:
                name, turned, turns = _BASIS.get(op.name, (op.name, False, False))
                if op.name in _FORGETS:
                    frames.open.pop(qubits[0], None)
                need(qubits, turned, ideal)
                step.append(name, group, tag=op.tag)
                if turns:
                    frames.turn(qubits[0], ideal)
            elif op.name == "H":
                frames.turn(qubits[0], ideal)
            elif len(qubits) == 1 or op.name == "CZ":
                if op.name in _FORGETS:
                    frames.open.pop(qubits[0], None)
                need(qubits, False, ideal)
                step.append(op.name, group, tag=op.tag)
            else:
                raise ValueError(f"with_cz has no translation for {op.name}")
            busy.update(qubits)
    if step or before:
        finish(False)
    return out


def _loop(loop: stim.CircuitRepeatBlock, frames: _Frames) -> stim.Circuit:
    """The H gates that a round leaves open meet those of the next one.

    So the first rounds can differ from all others.
    """
    out, body = stim.Circuit(), loop.body_copy()
    for done in range(loop.repeat_count):
        start = dict(frames.open)
        once = _translate(body, frames)
        if frames.open == start:
            out.append(stim.CircuitRepeatBlock(loop.repeat_count - done, once, tag=loop.tag))
            break
        out += once
    return out


def _hadamards(qubits: dict[int, bool]) -> stim.Circuit:
    circuit = stim.Circuit()
    for tag, ideal in ("", False), ("ideal", True):
        mine = sorted(q for q, x in qubits.items() if x == ideal)
        if mine:
            circuit.append("H", mine, tag=tag)
    return circuit
