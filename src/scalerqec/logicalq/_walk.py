"""A walk over a circuit of Stim that writes noise next to the operations.

A time step is what lies between two TICKs of the circuit that runs. `apply` finds the operations, and the qubits that
are idle or wait in each step. What happens there is asked from the rules of a noise model
(`scalerqec.logicalq._noise_rules`). There is no other place in ScaLERQEC that puts noise into circuits.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from itertools import product
from typing import TYPE_CHECKING, NamedTuple, TypeAlias

import stim

from ._noise_records import ADDED, HERALD, counted

if TYPE_CHECKING:
    from ._noise_rules import Put, Rules

GATE1, GATE2, ROTATION = "one-qubit gate", "two-qubit gate", "many-qubit rotation"
RESET, MEASURE, MEASURE_RESET = "reset", "measurement", "measure-reset"
PARITY, FEEDBACK = "parity measurement", "feedback"
NOTE, NOISE = "note", "noise"
SPARE = -1
"""In a chain of operators, the number of one more qubit. It is measured behind the chain: that is the report."""
Item: TypeAlias = stim.CircuitInstruction | stim.CircuitRepeatBlock

# The class of every Stim instruction. Gates come from Stim's own list, so that none is
# forgotten; an instruction that a later Stim adds has no class here and is refused.
KINDS = {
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
    KINDS.update(dict.fromkeys(_names.split(), _kind))


# The words of the language for these classes. A measure-reset is two operations.
CLASSES: dict[str, tuple[str, ...]] = {
    GATE1: ("gate₁",),
    GATE2: ("gate₂",),
    ROTATION: (),
    RESET: ("reset",),
    MEASURE: ("measure",),
    MEASURE_RESET: ("measure", "reset"),
    PARITY: ("joint",),
    FEEDBACK: (),
}


def is_operation(op: stim.CircuitInstruction) -> bool:
    """Whether it takes time: a gate, a reset or a measurement."""
    if op.name not in KINDS:
        raise ValueError(f"No noise rule for the Stim instruction {op.name}.")
    return KINDS[op.name] not in (NOTE, NOISE)


class Piece(NamedTuple):
    """A part of an instruction whose target groups act on different qubits."""

    kind: str  # its class
    size: int  # qubits per group
    targets: list[stim.GateTarget]
    qubits: list[int]


@lru_cache(maxsize=1000)
def pieces_of(text: str) -> list[Piece]:
    """Cut an instruction into pieces, so that the noise of each can be written behind it.

    ``CX 0 1 1 2`` is two gates in a row and gives two pieces. The argument is text, for the
    cache: circuits have the same instructions in every round.
    """
    (op,) = stim.Circuit(text)
    pieces: list[Piece] = []
    busy: set[int] = set()
    for group in op.target_groups():
        kind, qubits = KINDS[op.name], list(dict.fromkeys(t.value for t in group))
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
            pieces.append(Piece(kind, len(qubits), list(group), qubits))
            busy = set()
        busy.update(qubits)
    return pieces


def is_ideal(op: stim.CircuitInstruction) -> bool:
    """Whether it has the tag "ideal", and so no noise."""
    return "ideal" in op.tag.split()


def operands(circuit: stim.Circuit) -> set[int]:
    """All qubits with at least one operation that is not ideal. These are the qubits that can idle:
    one that has nothing but ideal operations is a perfect reference.
    """
    found: set[int] = set()
    for op in circuit:
        if isinstance(op, stim.CircuitRepeatBlock):
            found |= operands(op.body_copy())
        elif is_operation(op) and not is_ideal(op):
            found.update(q for *_, qubits in pieces_of(str(op)) for q in qubits)
    return found


def append(circuit: stim.Circuit, op: Item) -> None:
    """The same as ``circuit.append(op)``, but 30 times faster for most instructions."""
    # As text, arguments have six digits.
    if not isinstance(op, stim.CircuitRepeatBlock) and all(
        float(f"{arg:.6g}") == arg for arg in op.gate_args_copy()
    ):
        circuit.append_from_stim_program_text(str(op))
    else:
        circuit.append(op)


def joined(items: Iterable[Item]) -> stim.Circuit:
    """A circuit of these instructions."""
    circuit = stim.Circuit()
    for item in items:
        append(circuit, item)
    return circuit


def first_step(items: list[Item]) -> tuple[list[Item], list[Item]]:
    """Cut a list of instructions behind its first TICK, which it has; unroll a loop once if needed."""
    for i, op in enumerate(items):
        if op.name == "TICK":
            return items[: i + 1], items[i + 1 :]
        if isinstance(op, stim.CircuitRepeatBlock) and op.body_copy().num_ticks:
            head, tail = first_step(list(op.body_copy()))
            if op.repeat_count > 1:
                tail.append(
                    stim.CircuitRepeatBlock(op.repeat_count - 1, op.body_copy(), tag=op.tag)
                )
            return items[:i] + head, tail + items[i + 1 :]
    raise ValueError("there is no TICK")


def whole_steps(circuit: stim.Circuit) -> tuple[stim.Circuit, bool]:
    """Regroup the loops so that no time step crosses the border of a loop body.

    ``P  REPEAT n {A TICK B}`` becomes ``P A TICK  REPEAT n-1 {B A TICK}  B``. The executed
    instructions and their order stay the same, so rec[-k] and SHIFT_COORDS keep their
    meaning. A loop without TICK is part of one time step and stays as it is, and so does a
    loop that already consists of whole steps.

    Returns the circuit and whether operations follow its last TICK.
    """
    out: list[Item] = []
    is_open = False
    for op in circuit:
        if not isinstance(op, stim.CircuitRepeatBlock):
            out.append(op)
            is_open = op.name != "TICK" and (is_open or is_operation(op))
            continue
        body, ends_open = whole_steps(op.body_copy())
        if not body.num_ticks:
            out.append(op)
            is_open |= ends_open
        elif not (is_open or ends_open):
            out.append(stim.CircuitRepeatBlock(op.repeat_count, body, tag=op.tag))
        else:
            head, tail = first_step(list(body))
            out += head
            if op.repeat_count > 1:
                body = joined(tail + head)
                out.append(stim.CircuitRepeatBlock(op.repeat_count - 1, body, tag=op.tag))
            out += tail
            is_open = ends_open
    return joined(out), is_open


class Step:
    """What happened since the last TICK."""

    def __init__(self) -> None:
        self.busy: set[int] = set()
        """Qubits with an operation, also an ideal one."""
        self.timed: set[int] = set()
        """Qubits with an operation that is not ideal."""
        self.measured: set[int] = set()
        """Qubits that are measured or reset."""
        self.read: set[int] = set()
        """Qubits that are measured and have no other operation so far."""
        self.names: set[str] = set()
        """The operations, by name and by class."""
        self.operations: list[tuple[str, tuple[int, ...]]] = []
        """The operations with their qubits, if there are rules for two of them."""

    def clear(self) -> None:
        """A new step begins."""
        for found in self.busy, self.timed, self.measured, self.read, self.names, self.operations:
            found.clear()


class Walked(NamedTuple):
    """The noisy circuit, and what can be odd about it."""

    circuit: stim.Circuit
    reused: set[int]
    """Qubits with several operations in one time step, if they can have noise while they are idle."""
    disturbed: set[int]
    """Qubits that wait for the measurement of others and have a gate in the same step."""


def written(puts: Iterable[Put], qubits: Sequence[int], size: int, spare: int) -> str:
    """The lines for channels at groups of `size` qubits. A report needs the `spare` qubit, and is one more result.

    `counted` has to see the whole circuit then.
    """
    lines = []
    for text, tag, chain, reports in puts:
        if text:
            lines.append(f"{text} {' '.join(map(str, qubits))}")
            if reports:
                lines += (_herald(k) for k in range(len(qubits), 0, -1))
        for i in range(0, len(qubits) if chain else 0, size):
            here = {SPARE: spare, **dict(enumerate(qubits[i : i + size]))}
            if reports:
                lines.append(f"R {spare}")
            for k, (p, letters) in enumerate(chain):
                name = "ELSE_CORRELATED_ERROR" if k else "E"
                lines.append(f"{name}{tag}({p}) {' '.join(f'{x}{here[j]}' for x, j in letters)}")
            if reports:
                lines += [f"M[{ADDED}] {spare}", _herald(1)]
    return "".join(f"{line}\n" for line in lines)


def _herald(k: int) -> str:
    return f"DETECTOR[{ADDED}{HERALD}] rec[-{k}]"


def _part(op: stim.CircuitInstruction, first: int, last: int) -> stim.CircuitInstruction:
    """The same operation on some of its target groups."""
    groups = op.target_groups()[first:last]
    if op.name in ("MPP", "SPP", "SPP_DAG"):
        groups = [[x for t in group for x in (stim.target_combiner(), t)][1:] for group in groups]
    targets = [t for group in groups for t in group]
    return stim.CircuitInstruction(op.name, targets, op.gate_args_copy(), tag=op.tag)


def _wrong(op: stim.CircuitInstruction, p: float) -> stim.CircuitInstruction:
    """The measurement, with this probability of a wrong result."""
    return stim.CircuitInstruction(op.name, op.targets_copy(), [p], tag=op.tag) if p else op


def _halves(op: stim.CircuitInstruction) -> list[stim.CircuitInstruction]:
    """MR as M and R."""
    targets, args = op.targets_copy(), op.gate_args_copy()
    qubits = [t.value for t in targets]
    return [
        stim.CircuitInstruction("M" + op.name[2:], targets, args, tag=op.tag),
        stim.CircuitInstruction(op.name[1:], qubits, tag=op.tag),
    ]


def write_uniform(
    noisy: stim.Circuit, op: stim.CircuitInstruction, each: Callable[[int], float], spare: int
) -> None:
    """Joint measurements after which every pair of a Pauli operator and "right" or "wrong" is equally likely.

    Stim has no channel for that. So P1·P2·Z(a) is measured, with one more qubit a that was reset to 0: an X on a
    makes the result wrong. All errors but the trivial one are independent, with the probability `each` of the
    number of qubits. This gives exactly the distribution (appendix B of arXiv:2108.10457).
    """
    for group in op.target_groups():
        pair = list(dict.fromkeys(t.value for t in group))
        p, lines = each(len(pair)), [f"R {spare}"]
        for letters in product("IXYZ", repeat=len(pair)):
            error = "".join(f" {x}{q}" for q, x in zip(pair, letters) if x != "I")
            for wrong in "", f" X{spare}":
                if error + wrong:
                    lines.append(f"E({p}){error}{wrong}")
        noisy.append_from_stim_program_text("\n".join(lines))
        if op.name != "MPP":
            group = [
                stim.target_pauli(t.value, op.name[1], t.is_inverted_result_target) for t in group
            ]
        targets = [stim.target_z(spare)]
        for t in group:
            targets += [stim.target_combiner(), t]
        noisy.append(stim.CircuitInstruction("MPP", targets, op.gate_args_copy(), tag=op.tag))


_ON_PURPOSE = ContextVar("a measurement and a reset in one time step", default=False)


@contextmanager
def steps_on_purpose() -> Iterator[None]:
    """Inside, a measurement and a reset after it in one time step are no reason for a warning, as with MR.

    This is for programs of LogicalQ, which say with ``tick`` what a time step is. In other circuits a TICK may have been
    forgotten there, and then the qubits have too little idle noise.
    """
    before = _ON_PURPOSE.set(True)
    try:
        yield
    finally:
        _ON_PURPOSE.reset(before)


def walk(
    circuit: stim.Circuit,
    rules: Rules,
    idle_qubits: Iterable[int] | None = None,
    others: Collection[int] = (),
) -> Walked:
    """Writes the noise of these rules into a circuit. Loops stay loops.

    A report of an erasure is one more result, with a detector that has the tag "herald". Then all numbers such as
    ``rec[-3]`` are changed, so that they are about the same results as before. If the first rounds of a loop need other
    numbers than the later ones, they stand before the loop.

    Noise that is there is kept, and is no operation. An instruction with the tag "ideal" has no noise. Its qubits
    are not idle, and a time step with nothing else has no noise of idle qubits.

    Args:
        circuit: The circuit without noise.
        rules: What happens at each place.
        idle_qubits: The qubits that have noise while they are idle or wait. By default all with an operation that
            is not ideal.
        others: If this is only a part of a circuit: the qubits of the other parts. They are idle here.

    Raises:
        ValueError: If there is no rule for an operation. If there are reports, and this circuit needs results from
            before its beginning.
    """
    spare, resting = max([circuit.num_qubits, *(q + 1 for q in others)]), list[int]()
    if rules.timed:
        used = operands(circuit).union(others)
        resting = sorted(used if idle_qubits is None else used.intersection(idle_qubits))
    if rules.crosstalk and not circuit.num_ticks:
        raise ValueError("'with' is about one time step, and this circuit has none: it has no TICK")
    if rules.timed or rules.crosstalk:
        circuit, _ = whole_steps(circuit)
    now, reused, disturbed = Step(), set[int](), set[int]()

    def around(noisy: stim.Circuit, op: stim.CircuitInstruction, piece: Piece) -> None:
        kind, size, _, qubits = piece
        for start, end, plan in rules.plans(op.name, kind, size, qubits):
            whole = end - start == len(qubits)
            part = op if whole else _part(op, start // size, end // size)
            here = qubits[start:end]
            noisy.append_from_stim_program_text(written(plan.before, here, size, spare))
            if (plan.wrong or plan.uniform) and any(part.gate_args_copy()):
                raise ValueError(
                    f"'{part}' already has a readout error. Combining two of them is not linear in p. "
                    "Apply the noise model to a noiseless measurement."
                )
            if plan.uniform:
                write_uniform(noisy, part, plan.uniform, spare)
            elif plan.between:
                measure, reset = _halves(part)
                append(noisy, _wrong(measure, plan.wrong))
                noisy.append_from_stim_program_text(written(plan.between, here, size, spare))
                append(noisy, reset)
            else:
                append(noisy, _wrong(part, plan.wrong))
            noisy.append_from_stim_program_text(written(plan.after, here, size, spare))

    def crosstalk(noisy: stim.Circuit) -> None:
        for puts, qubits in rules.both(now.operations):
            noisy.append_from_stim_program_text(written(puts, qubits, len(qubits), spare))

    def ends(noisy: stim.Circuit) -> None:
        """The noise of a time step that is over."""
        crosstalk(noisy)
        if now.names or not now.busy:
            for puts, qubits in rules.idle(now.names, [q for q in resting if q not in now.busy]):
                noisy.append_from_stim_program_text(written(puts, qubits, 1, spare))
            if now.measured:
                waiting = [q for q in resting if q not in now.measured]
                for puts, qubits in rules.wait(waiting):
                    noisy.append_from_stim_program_text(written(puts, qubits, 1, spare))
                    disturbed.update(now.timed - now.measured)
        now.clear()

    def through(part: stim.Circuit) -> stim.Circuit:
        noisy = stim.Circuit()
        for op in part:
            if isinstance(op, stim.CircuitRepeatBlock):
                before, body = set(now.timed), op.body_copy()
                noisy.append(stim.CircuitRepeatBlock(op.repeat_count, through(body), tag=op.tag))
                if op.repeat_count > 1 and not body.num_ticks:
                    reused.update(now.timed - before)
                    if rules.crosstalk and now.timed - before:
                        raise ValueError(
                            "'with' is about one time step, and there is a loop without a TICK"
                        )
                continue
            if op.name == "TICK":
                ends(noisy)
            if not is_operation(op):
                puts = rules.mark(op) if op.tag and op.name in ("I_ERROR", "II_ERROR") else None
                if puts is None:
                    append(noisy, op)
                for made, qubits in puts or ():
                    size = 1 + (op.name == "II_ERROR")
                    noisy.append_from_stim_program_text(written(made, qubits, size, spare))
                continue
            pieces, ideal = pieces_of(str(op)), is_ideal(op)
            for piece in pieces:
                kind, size, targets, qubits = piece
                gate = op
                if len(pieces) > 1:
                    args = op.gate_args_copy()
                    gate = stim.CircuitInstruction(op.name, targets, args, tag=op.tag)
                if not ideal and kind == ROTATION and not rules.names(op.name):
                    # There is no published channel for a rotation of three or more qubits.
                    # It has the noise of the gates that Stim replaces it by.
                    noisy += through(joined([gate]).decomposed())
                    continue
                if not ideal:  # an ideal operation takes no time
                    again = now.timed.intersection(qubits)
                    if kind == RESET and _ON_PURPOSE.get():
                        again -= now.read
                    reused.update(again)
                    now.read.difference_update(qubits)
                    if kind == MEASURE:
                        now.read.update(q for q in qubits if q not in now.timed)
                    now.timed.update(qubits)
                now.busy.update(qubits)
                if ideal or kind == FEEDBACK:
                    append(noisy, gate)
                    continue
                now.names.update(rules.words(op.name, size))
                if kind in (RESET, MEASURE, MEASURE_RESET, PARITY):
                    now.measured.update(qubits)
                if rules.crosstalk:
                    groups = (tuple(qubits[i : i + size]) for i in range(0, len(qubits), size))
                    now.operations.extend((op.name, group) for group in groups)
                around(noisy, gate, piece)
        return noisy

    noisy = through(circuit)
    crosstalk(noisy)
    if rules.reports:
        noisy = counted(noisy)
    return Walked(noisy, {q for q in reused if resting and rules.rests(q)}, disturbed)


def marked(circuit: stim.Circuit, data: Iterable[int], mark: str = "round") -> stim.Circuit:
    """The same circuit with ``I_ERROR[round]`` on the data qubits, once in every round. It does nothing in Stim.

    A round begins in the time step that resets the first ancilla. That is the first qubit that is reset and is not
    one of the data qubits. The mark stands at the end of this step, before its TICK.

    Raises:
        ValueError: If no other qubit is reset, or there is no TICK after its reset.
    """
    data = list(data)
    targets = " ".join(map(str, data))
    circuit, _ = whole_steps(circuit)
    first: int | None = None
    open_, found = False, 0

    def through(part: stim.Circuit) -> stim.Circuit:
        nonlocal first, open_, found
        out = stim.Circuit()
        for op in part:
            if isinstance(op, stim.CircuitRepeatBlock):
                out.append(
                    stim.CircuitRepeatBlock(op.repeat_count, through(op.body_copy()), tag=op.tag)
                )
                continue
            if op.name == "TICK" and open_:
                out.append_from_stim_program_text(f"I_ERROR[{mark}] {targets}")
                open_, found = False, found + 1
            elif KINDS.get(op.name) in (RESET, MEASURE_RESET):
                others = [t.value for t in op.targets_copy() if t.value not in data]
                first = first if first is not None or not others else others[0]
                open_ = open_ or first in others
            append(out, op)
        return out

    made = through(circuit)
    if not found:
        raise ValueError(
            "there is no round: no qubit except the data qubits is reset in a time step with a TICK"
        )
    return made
