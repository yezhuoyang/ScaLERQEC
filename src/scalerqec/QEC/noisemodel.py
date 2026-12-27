"""Circuit-level noise models for Stim circuits.

A model is a table "class of operation -> channel". :meth:`NoiseModel.apply` walks once
over a circuit and writes the channels next to the operations:

==================  ==========================  =======================================
class               operations                  channel
==================  ==========================  =======================================
one-qubit gate      H, S, C_XYZ, ...            DEPOLARIZE1(p_1q) after it
two-qubit gate      CX, CZ, ISWAP, ...          DEPOLARIZE2(p_2q) after it
reset               R, RX, RY                   flip(p_reset) after it
measurement         M, MX, MY                   flip(p_meas) before it
measure-reset       MR, MRX, MRY                flip(p_meas) before, flip(p_reset) after
parity measurement  MPP, MXX, MYY, MZZ          result reported wrongly with p_meas
idle qubit          none in this time step      DEPOLARIZE1(p_idle)
waiting qubit       not measured or reset in a  DEPOLARIZE1(p_resonator_idle), on top
                    step in which others are    of the idle noise
==================  ==========================  =======================================

``flip`` is the Pauli that the operation notices: Z in the X basis, X in the Z and Y
bases. A *time step* is what lies between two TICKs of the executed circuit.

Published models: :class:`SD6NoiseModel`, :class:`SI1000NoiseModel` and
:class:`EM3NoiseModel` (arXiv:2108.10457, tables 1 and 2). :class:`SIDNoiseModel` is
uniform depolarizing noise. :class:`CustomNoiseModel` takes any channels, for example biased
ones. ``docs/noise_models.md`` has the exact rules and examples.

An instruction with the tag "ideal", such as ``R[ideal] 0 1``, gets no noise from any model. A tag
can have several words. Its qubits are not idle, and a time step with nothing else has no idle
noise. A qubit with nothing but such instructions is a perfect reference: it never has idle noise.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Collection, Iterable
from functools import lru_cache
from itertools import product
from numbers import Real
from typing import NamedTuple

import stim

from ..Clifford.clifford import CliffordCircuit
from ..sampling import closed

GATE1, GATE2, ROTATION = "one-qubit gate", "two-qubit gate", "many-qubit rotation"
RESET, MEASURE, MEASURE_RESET = "reset", "measurement", "measure-reset"
PARITY, FEEDBACK = "parity measurement", "feedback"
NOTE, NOISE = "note", "noise"

# The class of every Stim instruction. Gates come from Stim's own list, so that none is
# forgotten; an instruction that a later Stim adds has no class here and is refused.
_CLASS = {
    name: GATE2 if gate.is_two_qubit_gate else GATE1
    for name, gate in stim.gate_data().items()
    if gate.is_unitary
}
for _kind, _names in {
    ROTATION: "SPP SPP_DAG",
    RESET: "R RX RY",
    MEASURE: "M MX MY",
    MEASURE_RESET: "MR MRX MRY",
    PARITY: "MPP MXX MYY MZZ",
    # Notes and noise are copied: they take no time and use no qubit.
    NOTE: "TICK DETECTOR OBSERVABLE_INCLUDE QUBIT_COORDS SHIFT_COORDS MPAD",
    NOISE: "X_ERROR Y_ERROR Z_ERROR I_ERROR II_ERROR DEPOLARIZE1 DEPOLARIZE2 "
    "PAULI_CHANNEL_1 PAULI_CHANNEL_2 E ELSE_CORRELATED_ERROR HERALDED_ERASE "
    "HERALDED_PAULI_CHANNEL_1",
}.items():
    _CLASS.update(dict.fromkeys(_names.split(), _kind))

# The kinds that a rule for a class of operations applies to. A measure-reset is both.
_CLASSES = {
    **{kind: (kind,) for kind in (GATE1, GATE2, ROTATION, RESET, MEASURE, PARITY)},
    MEASURE_RESET: (MEASURE, RESET),
    FEEDBACK: (),
}
# What disable_error accepts besides MEASUREMENT and RESET, and the gates it stands for.
_GATES = {"CNOT": ["CX"], "CZ": ["CZ"], "H": ["H"], "P": ["S", "S_DAG"]}
_GATES.update({pauli: [pauli] for pauli in "XYZ"})


def _is_operation(op):
    if op.name not in _CLASS:
        raise ValueError(f"No noise rule for the Stim instruction {op.name}.")
    return _CLASS[op.name] not in (NOTE, NOISE)


class _Piece(NamedTuple):
    """A part of an instruction whose target groups act on different qubits."""

    kind: str  # its class
    size: int  # qubits per group
    targets: list[stim.GateTarget]
    qubits: list[int]


@lru_cache(maxsize=1000)
def _pieces(text: str) -> list[_Piece]:
    """Cut an instruction into pieces, so that the noise of each can be written behind it.

    ``CX 0 1 1 2`` is two gates in a row and gives two pieces. The argument is text, for the
    cache: circuits have the same instructions in every round.
    """
    (op,) = stim.Circuit(text)
    pieces: list[_Piece] = []
    busy: set[int] = set()
    for group in op.target_groups():
        kind, qubits = _CLASS[op.name], list(dict.fromkeys(t.value for t in group))
        if any(t.is_measurement_record_target or t.is_sweep_bit_target for t in group):
            # A Pauli controlled by a classical bit only changes the Pauli frame, in
            # software. It has no noise and takes no time, and its qubit still idles.
            kind, qubits = FEEDBACK, []
        elif kind == ROTATION and len(qubits) <= 2:
            kind = GATE1 if len(qubits) == 1 else GATE2
        if op.name in ("MPP", "SPP", "SPP_DAG"):
            group = [x for t in group for x in (stim.target_combiner(), t)][1:]
        last = pieces[-1] if pieces else None
        if last and last[:2] == (kind, len(qubits)) and busy.isdisjoint(qubits):
            last.targets.extend(group)
            last.qubits.extend(qubits)
        else:
            pieces.append(_Piece(kind, len(qubits), list(group), qubits))
            busy = set()
        busy.update(qubits)
    return pieces


def _is_ideal(op):
    return "ideal" in op.tag.split()


def _operands(circuit):
    """All qubits with at least one operation that is not ideal. These are the qubits that can idle:
    one that has nothing but ideal operations is a perfect reference.
    """
    found = set()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            found |= _operands(op.body_copy())
        elif _is_operation(op) and not _is_ideal(op):
            found.update(q for *_, qubits in _pieces(str(op)) for q in qubits)
    return found


def _write(circuit, channel, p, qubits):
    """The same as ``circuit.append(channel, qubits, p)``, but 100 times faster for 100 qubits."""
    qubits = " ".join(map(str, qubits))
    circuit.append_from_stim_program_text(f"{channel}({p}) {qubits}")


def _append(circuit, op):
    """The same as ``circuit.append(op)``, but 30 times faster for most instructions."""
    # As text, arguments have six digits.
    if not isinstance(op, stim.CircuitRepeatBlock) and all(
        float(f"{arg:.6g}") == arg for arg in op.gate_args_copy()
    ):
        circuit.append_from_stim_program_text(str(op))
    else:
        circuit.append(op)


def _circuit(items):
    circuit = stim.Circuit()
    for item in items:
        _append(circuit, item)
    return circuit


def _first_step(items):
    """Cut a list of instructions behind its first TICK; unroll a loop once if needed."""
    for i, op in enumerate(items):
        if op.name == "TICK":
            return items[: i + 1], items[i + 1 :]
        if isinstance(op, stim.CircuitRepeatBlock) and op.body_copy().num_ticks:
            head, tail = _first_step(list(op.body_copy()))
            if op.repeat_count > 1:
                tail.append(
                    stim.CircuitRepeatBlock(op.repeat_count - 1, op.body_copy(), tag=op.tag)
                )
            return items[:i] + head, tail + items[i + 1 :]


def _whole_steps(circuit):
    """Regroup the loops so that no time step crosses the border of a loop body.

    ``P  REPEAT n {A TICK B}`` becomes ``P A TICK  REPEAT n-1 {B A TICK}  B``. The executed
    instructions and their order stay the same, so rec[-k] and SHIFT_COORDS keep their
    meaning. A loop without TICK is part of one time step and stays as it is, and so does a
    loop that already consists of whole steps.

    Returns the circuit and whether operations follow its last TICK.
    """
    out, is_open = [], False
    for op in circuit:
        if not isinstance(op, stim.CircuitRepeatBlock):
            out.append(op)
            is_open = op.name != "TICK" and (is_open or _is_operation(op))
            continue
        body, ends_open = _whole_steps(op.body_copy())
        if not body.num_ticks:
            out.append(op)
            is_open |= ends_open
        elif not (is_open or ends_open):
            out.append(stim.CircuitRepeatBlock(op.repeat_count, body, tag=op.tag))
        else:
            head, tail = _first_step(list(body))
            out += head
            if op.repeat_count > 1:
                body = _circuit(tail + head)
                out.append(stim.CircuitRepeatBlock(op.repeat_count - 1, body, tag=op.tag))
            out += tail
            is_open = ends_open
    return _circuit(out), is_open


class _Model:
    """Walks over a circuit and writes noise; the subclasses say which."""

    __slots__ = ("__weakref__", "_spare")

    def _rules(self):
        """The functions ``around(noisy, gate, kind, size, qubits)``, which writes an
        operation with its noise, and ``rest(noisy, qubits, step)`` for the end of a time
        step, or None if idle qubits have no noise.
        """
        raise NotImplementedError

    def apply(
        self,
        circuit: stim.Circuit,
        *,
        idle_qubits: Iterable[int] | None = None,
        waiting: Collection[int] = (),
    ) -> stim.Circuit:
        """Return a noisy copy of a Stim circuit; the input is not changed.

        Noise that is already in the circuit is kept and is not counted as an operation, so
        apply a model once, to a circuit without noise. Loops stay loops.

        Args:
            circuit: The circuit without noise.
            idle_qubits: The qubits that have idle noise in the time steps in which they
                wait. By default all that the circuit uses. Leave out reference qubits, or
                all but the data qubits if a paper lets only these wait with noise.
            waiting: If this is only a part of a circuit: the qubits of the other parts. They
                have idle noise too.

        Raises:
            ValueError: If the model has no rule for an operation of the circuit.
        """
        if not isinstance(circuit, stim.Circuit):
            raise TypeError("NoiseModel.apply expects a stim.Circuit.")
        around, rest = self._rules()
        self._spare, qubits = max([circuit.num_qubits, *(q + 1 for q in waiting)]), []
        if rest:
            used = _operands(circuit).union(waiting)
            qubits = sorted(used if idle_qubits is None else used.intersection(idle_qubits))
            circuit, _ = _whole_steps(circuit)
        now = _Step()
        reused: set[int] = set()  # for the warning

        def walk(part):
            noisy = stim.Circuit()
            for op in part:
                if isinstance(op, stim.CircuitRepeatBlock):
                    before, body = set(now.timed), op.body_copy()
                    inner = stim.CircuitRepeatBlock(op.repeat_count, walk(body), tag=op.tag)
                    noisy.append(inner)
                    if op.repeat_count > 1 and not body.num_ticks:
                        reused.update(now.timed - before)
                    continue
                if op.name == "TICK":
                    if rest and (now.names or not now.busy):
                        rest(noisy, qubits, now)
                    now.clear()
                if not _is_operation(op):
                    _append(noisy, op)
                    continue
                pieces, ideal = _pieces(str(op)), _is_ideal(op)
                for kind, size, targets, used in pieces:
                    gate = op
                    if len(pieces) > 1:
                        args = op.gate_args_copy()
                        gate = stim.CircuitInstruction(op.name, targets, args, tag=op.tag)
                    if not ideal and self._splits(kind, op.name):
                        # There is no published channel for a rotation of three or more
                        # qubits. Charge the gates that Stim replaces it by.
                        noisy += walk(_circuit([gate]).decomposed())
                        continue
                    if not ideal:  # an ideal operation takes no time
                        reused.update(now.timed.intersection(used))
                        now.timed.update(used)
                    now.busy.update(used)
                    if ideal or kind == FEEDBACK:
                        _append(noisy, gate)
                        continue
                    now.names.update((op.name, *_CLASSES[kind]))
                    if kind in (RESET, MEASURE, MEASURE_RESET, PARITY):
                        now.measured.update(used)
                    around(noisy, gate, kind, size, used)
            return noisy

        noisy = walk(circuit)
        if reused and qubits:
            warnings.warn(
                f"{len(reused)} qubits (for example {min(reused)}) have several operations "
                "between two TICKs. Idle noise treats this as one time step, so there is too "
                "little of it. Put a TICK after every layer of simultaneous operations.",
                stacklevel=2,
            )
        return noisy

    def _splits(self, kind, name):
        """Whether rotations of three or more qubits are replaced by gates."""
        return kind == ROTATION


class _Step:
    """What happened since the last TICK."""

    def __init__(self):
        self.busy, self.timed, self.measured, self.names = set(), set(), set(), set()

    def clear(self):
        for found in self.busy, self.timed, self.measured, self.names:
            found.clear()


class NoiseModel(_Model):
    """Noise model with one rate for every class of operation.

    Args:
        error_rate: Error rate *p*. A rate that is not given comes from the table of the
            model. In this class ``p_1q = p_2q = p_meas = p_reset = p`` and there is no
            idle noise.
        p_1q: Depolarization after a one-qubit gate.
        p_2q: Depolarization after a two-qubit gate.
        p_meas: Flip before a measurement. For a parity measurement: probability that its
            result is reported wrongly.
        p_reset: Flip after a reset.
        p_idle: Depolarization of a qubit without an operation in a time step.
        p_resonator_idle: Depolarization of a qubit that is not measured or reset in a time
            step in which another qubit is. It comes on top of ``p_idle``.
        p_after_meas: Switches to the measurement of arXiv:2302.02192: the result is
            reported wrongly with ``p_meas``, and the measured qubits are depolarized with
            ``p_after_meas`` afterwards. Without it (arXiv:2108.10457) the qubit is flipped
            just before it is measured. The difference matters only if a measured qubit is
            used again without a reset.

    Idle noise needs TICKs. It is written in front of the TICK that ends the time step. The
    last step of a circuit gets none, because nothing is measured after it. If a qubit has
    two operations in one time step, its idle time is not defined, and you get a warning.
    You also get one if ``p_resonator_idle`` is larger than ``p_idle`` and some qubits have
    gates while others are measured or reset.
    """

    # so that `noise.p_meas = 0.1` is refused: only `error_rate` can be changed
    __slots__ = ("_disabled", "_disturbed", "_error_rate", "_overrides")

    def __init__(
        self,
        error_rate: float,
        *,
        p_1q: float | None = None,
        p_2q: float | None = None,
        p_meas: float | None = None,
        p_reset: float | None = None,
        p_idle: float | None = None,
        p_resonator_idle: float | None = None,
        p_after_meas: float | None = None,
    ) -> None:
        given = {
            "p_1q": p_1q,
            "p_2q": p_2q,
            "p_meas": p_meas,
            "p_reset": p_reset,
            "p_idle": p_idle,
            "p_resonator_idle": p_resonator_idle,
            "p_after_meas": p_after_meas,
        }
        self._overrides = {k: float(v) for k, v in given.items() if v is not None}
        self._disabled: set[str] = set()
        self.error_rate = error_rate

    @staticmethod
    def _table(p: float) -> dict[str, float]:
        """The rates of the model at error rate *p*."""
        return dict(p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=0, p_resonator_idle=0)

    @property
    def error_rate(self) -> float:
        """The error rate *p*. Setting it changes every rate that was not given by hand."""
        return self._error_rate

    @error_rate.setter
    def error_rate(self, value: float) -> None:
        p = float(value)
        for name, rate in {
            "error_rate": p,
            **self._table(p),
            **self._overrides,
        }.items():
            if not (math.isfinite(rate) and 0 <= rate <= 1):
                raise ValueError(f"{name} must be a finite probability in [0, 1], not {rate}.")
        self._error_rate = p

    @property
    def rates(self) -> dict[str, float]:
        """The rates in use, by parameter name."""
        rates = {**self._table(self._error_rate), **self._overrides}
        off = []
        if "MEASUREMENT" in self._disabled:
            off += ["p_meas", "p_after_meas", "p_parity"]
        if "RESET" in self._disabled:
            off += ["p_reset"]
        return {name: 0 if name in off else rate for name, rate in rates.items()}

    def disable_error(self, error_type: str) -> None:
        """Switch off the noise of one kind of operation.

        Args:
            error_type: ``"MEASUREMENT"``, ``"RESET"``, ``"CNOT"``, ``"CZ"``, ``"H"``,
                ``"P"`` (S and S_DAG), ``"X"``, ``"Y"`` or ``"Z"``.
        """
        if error_type not in ("MEASUREMENT", "RESET", *_GATES):
            raise ValueError(f"Unknown error type: {error_type}")
        self._disabled.add(error_type)

    def _channels(self, rate):
        """Class -> (channel before, probability of a wrong result, channel after)."""
        none = ("", 0)
        table = {
            GATE1: (none, 0, ("DEPOLARIZE1", rate["p_1q"])),
            GATE2: (none, 0, ("DEPOLARIZE2", rate["p_2q"])),
            RESET: (none, 0, ("FLIP", rate["p_reset"])),
            MEASURE: (("FLIP", rate["p_meas"]), 0, none),
            MEASURE_RESET: (("FLIP", rate["p_meas"]), 0, ("FLIP", rate["p_reset"])),
            PARITY: (none, rate["p_meas"], none),
        }
        if "p_after_meas" in rate:
            after = ("DEPOLARIZE", rate["p_after_meas"])
            table[MEASURE] = table[PARITY] = (none, rate["p_meas"], after)
        return table

    def _rules(self):
        rate = self.rates
        table = self._channels(rate)
        silent = {gate for name in self._disabled for gate in _GATES.get(name, ())}
        idle, waiting = rate["p_idle"], rate["p_resonator_idle"]

        def around(noisy, gate, kind, size, used):
            if gate.name in silent:
                _append(noisy, gate)
            elif kind in table:
                self._emit(noisy, gate, size, used, table[kind], self._spare)
            elif kind == ROTATION:
                _append(noisy, gate)
            else:
                raise ValueError(
                    f"{type(self).__name__} has no {kind} ({gate.name}): the published "
                    "gate set does not contain it. Use NoiseModel to choose a rate."
                )

        def rest(noisy, qubits, step):
            resting = [q for q in qubits if q not in step.busy]
            if idle and resting:
                _write(noisy, "DEPOLARIZE1", idle, resting)
            resting = [q for q in qubits if q not in step.measured]
            if waiting and step.measured and resting:
                _write(noisy, "DEPOLARIZE1", waiting, resting)
                disturbed.update(step.timed - step.measured)  # an ideal operation takes no time

        disturbed = self._disturbed = set()
        return around, rest if idle or waiting else None

    def _splits(self, kind, name):
        rate = self.rates
        noisy = rate["p_1q"] + rate["p_2q"]
        return kind == ROTATION and kind not in self._channels(rate) and noisy > 0

    def apply(
        self,
        circuit: stim.Circuit,
        *,
        idle_qubits: Iterable[int] | None = None,
        waiting: Collection[int] = (),
    ) -> stim.Circuit:
        """Return a noisy copy of a Stim circuit; the input is not changed.

        Noise that is already in the circuit is kept, so apply a model once, to a circuit
        without noise. A warning tells you if gates happen while others are measured, and
        `p_resonator_idle` hits them.

        Args:
            circuit: The circuit without noise.
            idle_qubits: The qubits that have idle noise in the time steps in which they
                wait. By default all that the circuit uses.
            waiting: If this is only a part of a circuit: the qubits of the other parts. They
                have idle noise too.

        Raises:
            ValueError: If the model has no rule for an operation of the circuit.
        """
        noisy = super().apply(circuit, idle_qubits=idle_qubits, waiting=waiting)
        rate = self.rates
        if self._disturbed and rate["p_resonator_idle"] > rate["p_idle"]:
            warnings.warn(
                f"Qubits have gates (for example qubit {min(self._disturbed)}) while others "
                f"are measured or reset, and p_resonator_idle = "
                f"{rate['p_resonator_idle']:g} hits them each time. "
                "A circuit that measures and resets in time steps of their own has less of "
                "this noise: memory(..., common_readout=True), Program(common_readout=True) or, "
                "on the command line, --common-readout writes such a one.",
                stacklevel=2,
            )
        return noisy

    def inject_noise(self, circuit: stim.Circuit) -> stim.Circuit:
        """Older name of :meth:`apply`."""
        return self.apply(circuit)

    def _emit(self, noisy, gate, size, qubits, channels, spare):
        """Write one piece of an instruction with its channels."""
        (before, p_before), p_wrong, (after, p_after) = channels
        names = {
            "FLIP": "Z_ERROR" if gate.name.endswith("X") else "X_ERROR",
            "DEPOLARIZE": f"DEPOLARIZE{size}",
        }
        if p_before:
            _write(noisy, names.get(before, before), p_before, qubits)
        if p_wrong:
            if any(gate.gate_args_copy()):
                raise ValueError(
                    f"'{gate}' already has a readout error. Combining two of them is not "
                    "linear in p. Apply the noise model to a noiseless measurement."
                )
            targets = gate.targets_copy()
            gate = stim.CircuitInstruction(gate.name, targets, [p_wrong], tag=gate.tag)
        _append(noisy, gate)
        if p_after:
            if size > 2:
                raise ValueError(
                    f"p_after_meas has no meaning for '{gate}': only one- and "
                    "two-qubit measurements are defined."
                )
            _write(noisy, names.get(after, after), p_after, qubits)

    def reconstruct_clifford_circuit(self, clifford_circuit: CliffordCircuit) -> CliffordCircuit:
        """Apply the model to a CliffordCircuit (deprecated; use :meth:`apply`)."""
        noisy = self.apply(clifford_circuit.stimcircuit)
        result = CliffordCircuit(noisy.num_qubits)
        result.compile_from_noisy_stim_circuit_str(str(noisy))
        return result


class SD6NoiseModel(NoiseModel):
    """Standard depolarizing noise, SD6 (arXiv:2108.10457, table 2).

    Everything fails with the same rate: CX(p), AnyClifford1(p), InitZ(p), MZ(p), Idle(p).
    The 6 is the length of the honeycomb code's cycle in time steps, not a number of noise
    locations. The paper has no parity measurement in this gate set, so one is refused.

    Args:
        p: Error rate.
    """

    __slots__ = ()

    def __init__(self, p: float) -> None:
        super().__init__(p)

    @staticmethod
    def _table(p):
        return dict(p_1q=p, p_2q=p, p_meas=p, p_reset=p, p_idle=p, p_resonator_idle=0)

    def _channels(self, rate):
        table = super()._channels(rate)
        del table[PARITY]
        return table


class SI1000NoiseModel(NoiseModel):
    """Superconducting-inspired noise with a cycle of about 1000 ns, SI1000.

    Table 2 of arXiv:2108.10457: CZ(p), AnyClifford1(p/10), InitZ(2p), MZ(5p), Idle(p/10),
    ResonatorIdle(2p). Every two-qubit gate gets the noise of a CZ; the circuit is not
    recompiled to CZ gates. With ``p_after_meas=p`` this is the version of arXiv:2302.02192
    (table D.2), which also has parity measurements: MZ(p, 5p), MZZ(p, 5p).

    Args:
        p: Error rate of a two-qubit gate.
        p_reset: Flip after a reset. Default ``2p``.
        p_meas: Flip before a measurement. Default ``5p``.
        p_1q: Depolarization after a one-qubit gate. Default ``p/10``.
        p_2q: Depolarization after a two-qubit gate. Default ``p``.
        p_idle: Depolarization of a qubit without an operation. Default ``p/10``.
        p_resonator_idle: Depolarization of a qubit that waits while others are measured or
            reset. Default ``2p``.
        p_after_meas: See :class:`NoiseModel`.
    """

    __slots__ = ()

    def __init__(
        self,
        p: float,
        p_reset: float | None = None,
        p_meas: float | None = None,
        p_1q: float | None = None,
        p_2q: float | None = None,
        p_idle: float | None = None,
        p_resonator_idle: float | None = None,
        p_after_meas: float | None = None,
    ) -> None:
        super().__init__(
            p,
            p_1q=p_1q,
            p_2q=p_2q,
            p_meas=p_meas,
            p_reset=p_reset,
            p_idle=p_idle,
            p_resonator_idle=p_resonator_idle,
            p_after_meas=p_after_meas,
        )

    @staticmethod
    def _table(p):
        return dict(
            p_1q=p / 10,
            p_2q=p,
            p_meas=5 * p,
            p_reset=2 * p,
            p_idle=p / 10,
            p_resonator_idle=2 * p,
        )

    def _channels(self, rate):
        table = super()._channels(rate)
        if "p_after_meas" not in rate:
            del table[PARITY]
        return table


class EM3NoiseModel(NoiseModel):
    """Entangling measurements, EM3 (arXiv:2108.10457, table 2).

    MPP(p), AnyClifford1(p), InitZ(p), MZ(p), Idle(p). A parity measurement of a pair fails
    with probability p; then one of the 32 errors {I,X,Y,Z}^2 x {right, wrong result},
    all equally likely, happens. A one-qubit MPP target has the 8 errors {I,X,Y,Z} x
    {right, wrong} (arXiv:2202.11845). Two-qubit gates are not in this gate set.

    Stim has no channel that correlates a Pauli error with a wrong result. The noisy circuit
    therefore measures ``P1*P2*Z_a`` with one extra noiseless qubit ``a``, freshly reset to
    0: an X on ``a`` makes the result wrong. The 31 nontrivial errors are written as
    independent ones with the probability (1 - (1-p)^(1/16)) / 2 each, which gives exactly
    the distribution above (appendix B of the paper). The extra qubit has the first index
    that the circuit does not use, so apply the model to the complete circuit.

    Args:
        p: Error rate.
        p_reset: Flip after a reset. Default ``p``; arXiv:2202.11845 uses ``p/2``.
        p_meas: Flip before a one-qubit measurement. Default ``p``; arXiv:2202.11845
            uses ``p/2``.
    """

    __slots__ = ()

    def __init__(
        self, p: float, *, p_reset: float | None = None, p_meas: float | None = None
    ) -> None:
        super().__init__(p, p_reset=p_reset, p_meas=p_meas)

    @staticmethod
    def _table(p):
        return dict(
            p_1q=p,
            p_2q=0,
            p_parity=p,
            p_meas=p,
            p_reset=p,
            p_idle=p,
            p_resonator_idle=0,
        )

    def _channels(self, rate):
        table = super()._channels(rate)
        del table[GATE2]
        table[PARITY] = (("", 0), 0, ("PAIR", rate["p_parity"]))
        return table

    def _emit(self, noisy, gate, size, qubits, channels, spare):
        channel, p = channels[2]
        if channel != "PAIR" or not p:
            super()._emit(noisy, gate, size, qubits, channels, spare)
            return
        if size > 2:
            raise ValueError(f"EM3 has no rule for '{gate}': it measures one or two qubits.")
        p_each = (1 - (1 - p) ** (1 / 4**size)) / 2
        for group in gate.target_groups():
            pair = list(dict.fromkeys(t.value for t in group))
            lines = [f"R {spare}"]
            for paulis in product("IXYZ", repeat=size):
                error = "".join(f" {x}{q}" for q, x in zip(pair, paulis) if x != "I")
                for wrong_result in "", f" X{spare}":
                    if error + wrong_result:
                        lines.append(f"E({p_each}){error}{wrong_result}")
            noisy.append_from_stim_program_text("\n".join(lines))
            if gate.name != "MPP":
                group = [
                    stim.target_pauli(t.value, gate.name[1], t.is_inverted_result_target)
                    for t in group
                ]
            targets = [stim.target_z(spare)]
            for t in group:
                targets += [stim.target_combiner(), t]
            args = gate.gate_args_copy()
            noisy.append(stim.CircuitInstruction("MPP", targets, args, tag=gate.tag))


class SIDNoiseModel(NoiseModel):
    """Single-qubit independent depolarizing noise, the same everywhere.

    ``DEPOLARIZE1(p)`` on every qubit of a gate or measurement, before the operation. Resets
    get none: an error in front of them would change nothing. Neither do qubits without an
    operation. This is less noise than in the usual circuit-level models, so do not compare
    its numbers with theirs.

    Args:
        p: Error rate.
    """

    __slots__ = ()

    def __init__(self, p: float) -> None:
        super().__init__(p)

    @staticmethod
    def _table(p):
        return dict(p_1q=p, p_2q=p, p_meas=p, p_reset=0, p_idle=0, p_resonator_idle=0)

    def _channels(self, rate):
        rates = {
            GATE1: rate["p_1q"],
            GATE2: rate["p_2q"],
            ROTATION: rate["p_1q"],
            RESET: rate["p_reset"],
            MEASURE: rate["p_meas"],
            MEASURE_RESET: rate["p_meas"],
            PARITY: rate["p_meas"],
        }
        return {kind: (("DEPOLARIZE1", p), 0, ("", 0)) for kind, p in rates.items()}


class CustomNoiseModel(_Model):
    """Any noise that Stim can write, chosen for every kind of operation.

    ::

        def biased(p, eta=100):     # any error with p, and eta = p_Z / (p_X + p_Y)
            z, other = p * eta / (1 + eta), p / (2 * (1 + eta))
            pairs = "IX IY IZ XI XX XY XZ YI YX YY YZ ZI ZX ZY ZZ".split()
            two = [z / 3 if pair in ("IZ", "ZI", "ZZ") else other / 6 for pair in pairs]
            return CustomNoiseModel(
                after={
                    "two-qubit gate": f"PAULI_CHANNEL_2{tuple(two)}",
                    "one-qubit gate": "",       # no noise, on purpose
                    "R": f"X_ERROR({2 * other})",
                    "RX": f"Z_ERROR({z + other})",
                },
                before={"M": f"X_ERROR({2 * other})", "MX": f"Z_ERROR({z + other})"},
                idle=f"PAULI_CHANNEL_1({other}, {other}, {z})",
            )

        noisy = biased(0.001).apply(circuit)

    The keys are names of Stim's gates, such as "CX" or "MR", or the classes "one-qubit
    gate", "two-qubit gate", "reset", "measurement" and "parity measurement" (MPP, MXX, MYY,
    MZZ). A name goes before its class. A measure-reset such as MR is a measurement and a
    reset: it has the rules ``before`` and ``wrong`` of the first and ``after`` of the
    second, and needs a rule for both, or one for its name. An operation of the circuit
    without any rule is an error, so that none is forgotten: write "" if it has no noise.

    A channel is the text of a Stim instruction without targets, or a list of several. One
    for a single qubit hits every qubit of the operation. One for two qubits, such as
    DEPOLARIZE2, needs an operation on two. "FLIP(p)" is the Pauli that a reset or
    measurement notices: Z_ERROR(p) in the X basis, else X_ERROR(p). Heralded errors add
    results to the circuit, so they cannot be here.

    Args:
        after: Channels after the operations.
        before: Channels before them.
        wrong: The probability that a measurement reports the wrong result.
        idle: The channel for qubits without an operation in a time step, as for
            :class:`NoiseModel`. It may depend on what others do in this step, because
            operations take different times: with ``{"measurement": "DEPOLARIZE1(0.02)",
            "any": "DEPOLARIZE1(0.001)"}`` the first key counts that fits.

    Raises:
        ValueError: If a key is no operation, a channel cannot be read, or a probability is
            none. From `apply`, if an operation has no rule.
        TypeError: If the rules are no dictionaries.
    """

    __slots__ = ("_after", "_before", "_idle", "_wrong")

    def __init__(
        self,
        after: dict[str, str | list[str]] | None = None,
        *,
        before: dict[str, str | list[str]] | None = None,
        wrong: dict[str, float] | None = None,
        idle: str | list[str] | dict[str, str | list[str]] = "",
    ) -> None:
        known = {*_CLASS, GATE1, GATE2, RESET, MEASURE, PARITY}
        for name, rules in ("after", after), ("before", before), ("wrong", wrong):
            if rules is not None and not isinstance(rules, dict):
                raise TypeError(
                    f'{name} must be a dictionary such as {{"M": ...}}, with a rule for each kind of '
                    f"operation, not {rules!r}"
                )
        self._after, self._before = (
            {key: self._read(channels) for key, channels in (rules or {}).items()}
            for rules in (after, before)
        )
        self._wrong = dict(wrong or {})
        idle = idle if isinstance(idle, dict) else {"any": idle}
        self._idle = {key: self._read(channels) for key, channels in idle.items()}
        for key in [*self._after, *self._before, *self._wrong, *({*self._idle} - {"any"})]:
            if key not in known:
                raise ValueError(
                    f"{key!r} is no gate of Stim, and none of the classes "
                    f'"{GATE1}", "{GATE2}", "{RESET}", "{MEASURE}" and "{PARITY}"'
                )
        for key, p in self._wrong.items():
            if not isinstance(p, Real) or not 0 <= p <= 1:
                raise ValueError(f"wrong[{key!r}] must be a probability, not {p!r}")
        for channels in self._idle.values():
            for channel, size in channels:
                if size != 1 or channel.startswith("FLIP"):
                    raise ValueError(f"{channel} is no channel for an idle qubit")

    @staticmethod
    def _read(channels):
        """Pairs of a text and the number of qubits that the channel takes, 1 or 2."""
        result = []
        channels = [channels] if isinstance(channels, str) else channels
        if not isinstance(channels, (list, tuple)) or not all(isinstance(x, str) for x in channels):
            raise ValueError(
                'a channel is a text such as "DEPOLARIZE1(0.001)", or a list of several, not '
                f"{channels!r}"
            )
        for text in channels:
            text = text.strip()
            if not text:
                continue
            for size in 1, 2:
                try:
                    (op,) = stim.Circuit(
                        closed(text.replace("FLIP", "X_ERROR", 1) + " 0 1"[: 2 * size])
                    )
                except (ValueError, TypeError):
                    continue
                if stim.gate_data(op.name).produces_measurements:
                    raise ValueError(
                        f"{op.name} adds results of its own, and then the detectors of the circuit "
                        "would point to other measurements. Write such noise into the circuit, as "
                        "for the erasures in docs/noise_models.md"
                    )
                if _CLASS.get(op.name) == NOISE and len(op.targets_copy()) == size:
                    result.append((text, size))
                    break
            else:
                raise ValueError(
                    f"{text!r} is no channel: write a noise instruction of Stim without "
                    'its targets, such as "DEPOLARIZE1(0.001)"'
                )
        return result

    @staticmethod
    def _rule(rules, names):
        return next((rules[name] for name in names if name in rules), None)

    def _rules(self):
        def around(noisy, gate, kind, size, used):
            names = {
                MEASURE_RESET: ((MEASURE,), (RESET,)),
                ROTATION: ((GATE2,), (GATE2,)),
            }.get(kind, ((kind,), (kind,)))
            before = self._rule(self._before, (gate.name, *names[0]))
            wrong = self._rule(self._wrong, (gate.name, *names[0]))
            after = self._rule(self._after, (gate.name, *names[1]))
            if before is None and wrong is None and after is None:
                raise ValueError(
                    f"there is no rule for {gate.name}, which is a {kind}. If it has no "
                    f'noise, say so: after={{"{gate.name}": ""}}'
                )
            if kind == MEASURE_RESET:
                self._both_halves(gate.name)
            self._channels(noisy, gate, size, used, before)
            if wrong:
                if any(gate.gate_args_copy()):
                    raise ValueError(f"'{gate}' already has a readout error")
                gate = stim.CircuitInstruction(
                    gate.name, gate.targets_copy(), [float(wrong)], tag=gate.tag
                )
            _append(noisy, gate)
            self._channels(noisy, gate, size, used, after)

        def rest(noisy, qubits, step):
            resting = [q for q in qubits if q not in step.busy]
            channels = self._rule(self._idle, [*(k for k in self._idle if k in step.names), "any"])
            if resting and channels:
                targets = " ".join(map(str, resting))
                for channel, _ in channels:
                    noisy.append_from_stim_program_text(f"{channel} {targets}")

        return around, rest if any(self._idle.values()) else None

    def _splits(self, kind, name):
        """A rule for the rotation itself goes before those for the gates that replace it."""
        return kind == ROTATION and not any(name in rules for rules in (self._before, self._after))

    def _both_halves(self, name):
        """Refuse a measure-reset if only its measurement or only its reset has a rule."""
        rules = {*self._before, *self._wrong, *self._after}
        for half, where in (MEASURE, "before"), (RESET, "after"):
            if name not in rules and half not in rules:
                raise ValueError(
                    f"{name} is a measurement and a reset, and there is no rule for the {half}. If "
                    f'it has no noise, say so: {where}={{"{half}": ""}}'
                )

    @staticmethod
    def _channels(noisy, gate, size, used, channels):
        targets = " ".join(map(str, used))
        flip = "Z_ERROR" if gate.name.endswith("X") else "X_ERROR"
        notices = _CLASS[gate.name] in (RESET, MEASURE, MEASURE_RESET, PARITY)
        for channel, needs in channels or ():
            if channel.startswith("FLIP") and (not notices or gate.name == "MPP"):
                raise ValueError(
                    f"{channel} is the Pauli that a reset or a measurement in one basis notices, "
                    f"and {gate.name} is none: name the Pauli, such as Z_ERROR(0.01)"
                )
            if needs == 2 and size != 2:
                raise ValueError(f"{channel} needs an operation on two qubits, not '{gate}'")
            noisy.append_from_stim_program_text(f"{channel.replace('FLIP', flip, 1)} {targets}")
