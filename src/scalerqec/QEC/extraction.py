"""From the memory IR of a :class:`StabCode` to a Stim circuit.

One round of the Standard, Flag and Shor schemes has the same shape. All checks run in
parallel, every line is one time step and ends with a TICK, and no qubit is used twice in a
time step::

    prepare the ancillas     H and CX gates among the ancillas of a check
    couple                   the layers of ``code._cx_schedule``
    undo the preparation     the first part, backwards
    measure and reset        MR on all ancillas, then the detectors. With
                             ``code.separate_reset``: M, and R at the start of the next round

=========  =============================  =====================================
scheme     ancillas of a check            couple
=========  =============================  =====================================
Standard   root                           all qubits of the check with the root
Flag       root, flag                     the same; the flag sees root faults
Shor       root and weight - 1 others,    every qubit with its own ancilla
           in a cat state
=========  =============================  =====================================

After the preparation is undone, the root holds the outcome of the check. The other
ancillas must be 0 and are detectors of their own. Nothing is post-selected.

Knill's scheme measures no check of the data. In every round it makes n Bell pairs, encodes
them by measuring all checks on one half, as the Standard scheme does, and teleports the
block through them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any

import stim

from .schedule import is_z_check, support
from .tracking import Span

if TYPE_CHECKING:
    from .qeccircuit import StabCode

Gate = tuple[Any, ...]  # a name and qubits


def layers(ops: Iterable[Gate]) -> list[list[Gate]]:
    """Put gates into layers, as early as possible, with one use per qubit and layer.

    Args:
        ops: Gates ``(name, qubit, ...)`` in the order of a serial circuit.
    """
    result: list[list[Gate]] = []
    free: dict[int, int] = {}  # the first layer in which a qubit has nothing to do
    for op in ops:
        t = max(free.get(q, 0) for q in op[1:])
        if t == len(result):
            result.append([])
        result[t].append(op)
        free.update(dict.fromkeys(op[1:], t + 1))
    return result


def append_layers(circuit: stim.Circuit, layered: Iterable[Iterable[Gate]]) -> None:
    """Append layers of gates ``(name, qubit, ...)`` to a circuit, with a TICK after each."""
    for layer in layered:
        targets: dict[str, list[int]] = {}
        for name, *qubits in layer:
            targets.setdefault(name, []).extend(qubits)
        for name, qubits in targets.items():
            circuit.append(name, qubits)
        circuit.append("TICK")


def append_records(circuit: stim.Circuit, name: str, records: Iterable[int], *args: int) -> None:
    """Append a DETECTOR or OBSERVABLE_INCLUDE on absolute measurement indices."""
    count = circuit.num_measurements
    circuit.append(name, [stim.target_rec(i - count) for i in records], *args)


def _spread(first: int, last: int) -> list[tuple[int, int]]:
    """CX gates that copy ancilla ``first`` to all others, by halves, in log depth.

    An X fault in between reaches a run of neighbours, as a fault on a bare ancilla does.
    """
    if last - first < 2:
        return []
    middle = (first + last + 1) // 2
    return [(first, middle), *_spread(first, middle), *_spread(middle, last)]


def ancilla_blocks(code: StabCode) -> list[list[int]]:
    """The ancillas of every check, root first."""
    scheme, fresh = code.scheme.name, code.n + len(code.stabilizers)
    blocks: list[list[int]] = []
    for s, stab in enumerate(code.stabilizers):
        weight = len(stab) - stab.count("I")
        extra = {"FLAG": 1, "SHOR": weight - 1}.get(scheme, 0)
        blocks.append([code.n + s, *range(fresh, fresh + extra)])
        fresh += extra
    return blocks


def _readout(code: StabCode) -> str:
    return "M" if code.separate_reset else "MR"


def _next_round(circuit: stim.Circuit, code: StabCode, ancillas: list[int]) -> None:
    """After a round without reset, the next one starts with it."""
    if code.separate_reset:
        circuit.append("TICK")
        circuit.append("R", ancillas)


def syndrome_round(code: StabCode) -> stim.Circuit:
    """One round of all checks, from the TICK in front of it to its flag detectors."""
    stabs, blocks = code.stabilizers, ancilla_blocks(code)
    prepared: list[Gate] = []
    couple: list[list[Gate]] = []
    met = [0] * len(stabs)
    for stab, block in zip(stabs, blocks):
        pairs = [(block[i], block[j]) for i, j in _spread(0, len(block))]
        if is_z_check(stab):
            # The mirror image under H: the data qubits control, the root starts in |0>.
            prepare = [("H", a) for a in block[1:]] + [("CX", b, a) for a, b in pairs]
        else:
            prepare = [("H", block[0])] + [("CX", *pair) for pair in pairs]
        prepared += reversed(prepare)
    undo = layers(prepared)
    assert code._cx_schedule is not None  # StabCode plans it before this
    for layer in code._cx_schedule:
        gates: list[Gate] = []
        for pair in layer:
            q, s = min(pair), max(pair) - code.n
            # Shor: neighbours in the cat state are neighbours in the order of the gates.
            ancilla = blocks[s][met[s] if code.scheme.name == "SHOR" else 0]
            met[s] += 1
            if pair[0] == q:
                gates.append(("CX", q, ancilla))
            else:
                gates.append(("C" + stabs[s][q], ancilla, q))
        couple.append(gates)
    circuit = stim.Circuit("TICK")
    append_layers(circuit, undo[::-1] + couple + undo)
    roots, extra = [b[0] for b in blocks], [a for b in blocks for a in b[1:]]
    circuit.append(_readout(code), roots + extra)
    for i in range(len(extra)):
        circuit.append("DETECTOR", [stim.target_rec(i - len(extra))])
    return circuit


def compile_memory(code: StabCode) -> stim.Circuit:
    """Lower the memory IR with the Standard, Flag or Shor scheme."""
    from .qeccircuit import (
        DataMeasureInstruction,
        DetectorInstruction,
        ObservableInstruction,
        StabPropInstruction,
    )

    data, one_round = range(code.n), syndrome_round(code)
    ancillas = sorted(a for block in ancilla_blocks(code) for a in block)
    circuit = stim.Circuit()
    for q, xy in code._qubit_coords.items():
        circuit.append("QUBIT_COORDS", [q], xy)
    if code.basis == "X":
        circuit.append("RX", data)
        circuit.append("R", ancillas)
    else:
        circuit.append("R", [*data, *ancillas])
    records = {}
    for instruction in code._IRList:
        if isinstance(instruction, StabPropInstruction):
            if instruction.get_stabindex() == 0:
                if instruction.round:
                    _next_round(circuit, code, ancillas)
                first = circuit.num_measurements
                circuit += one_round
            records[instruction.dest] = first + instruction.get_stabindex()
        elif isinstance(instruction, DataMeasureInstruction):
            # In the same time step as the last measurement of the ancillas.
            first = circuit.num_measurements
            circuit.append("MX" if instruction.basis == "X" else "M", data)
            records.update({f"m{q}": first + q for q in data})
        elif isinstance(instruction, DetectorInstruction):
            append_records(circuit, "DETECTOR", [records[a] for a in instruction.args])
        elif isinstance(instruction, ObservableInstruction):
            append_records(
                circuit,
                "OBSERVABLE_INCLUDE",
                [records[a] for a in instruction.args],
                int(instruction.dest[1:]),
            )
        else:
            raise TypeError(f"Not an instruction of the memory IR: {instruction}")
    return circuit


def independent(paulis: Iterable[str]) -> list[str]:
    """The Pauli strings that are not, up to a sign, a product of those before them."""
    span = Span()

    def bits(pauli: str) -> int:
        xs, zs = stim.PauliString(pauli).to_numpy()
        return sum(int(b) << i for i, b in enumerate([*xs, *zs]))

    return [s for s in paulis if span.add(bits(s))]


def code_tableau(
    stabilizers: Sequence[str], logicals: Sequence[str], n: int
) -> tuple[stim.Tableau, int]:
    """Check that stabilizers and k commuting logicals define a code of n qubits.

    Returns a tableau and the rank r of the stabilizers. ``z_output(i)``, i < r, are
    independent checks, and ``z_output(r + j)`` is logical operator j. Its partner
    ``x_output(r + j)`` commutes with everything else.
    """
    # The strings have no signs, and a redundant check can be minus the product of others:
    # XX ZZ = -YY. All checks of pure X or Z type are +1 together, as the memory experiment
    # needs it. The signs of the others follow if they are redundant.
    pure = [s for s in stabilizers if set(s) <= {"I", "X"} or set(s) <= {"I", "Z"}]
    checks = independent([*pure, *stabilizers])
    rank = len(checks)
    if rank != n - len(logicals):
        raise ValueError(
            f"The stabilizers have rank {rank}, but n - k is {n - len(logicals)}. "
            "Redundant checks are allowed, missing ones are not."
        )
    generators = [*checks, *logicals]
    if len(independent(generators)) < n:
        raise ValueError("Logical operators must be independent modulo the stabilizers.")
    return stim.Tableau.from_stabilizers(map(stim.PauliString, generators)), rank


def on_qubits(circuit: stim.Circuit, qubits: Sequence[int]) -> stim.Circuit:
    """A copy of a circuit of gates and measurements with ``qubits[i]`` in place of qubit i."""
    copy = stim.Circuit()
    for op in circuit:
        copy.append(op.name, [qubits[t.value] for t in op.targets_copy()])
    return copy


def bell_record_parity(pauli: str, x_records: Sequence[int], z_records: Sequence[int]) -> list[int]:
    """The records whose parity is P(data) P*(resource) in a Bell measurement."""
    return [x_records[i] for i, p in enumerate(pauli) if p in "XY"] + [
        z_records[i] for i, p in enumerate(pauli) if p in "ZY"
    ]


def compile_knill(code: StabCode) -> stim.Circuit:
    """Teleport the block into a fresh one in every round.

    There are three blocks of n qubits, the data and the two halves of n Bell pairs, and an
    ancilla per check. For every Pauli operator P, P* on one half times P on the other is 1. So
    the checks need to be measured on one half only, to encode the pairs. The outcomes are
    random. Each of them is compared with the Bell measurements of its own round and of the
    next one, and so a wrong one is noticed like any wrong check. The logical Pauli frame is
    tracked in the observables; no correction is applied.
    """
    logicals, checks = code._logicals(), code.stabilizers
    n, suffix = code.n, "X" if code.basis == "X" else ""
    data, a, b = (list(range(j * n, (j + 1) * n)) for j in range(3))
    ancillas = list(range(3 * n, 3 * n + len(checks)))
    measure_checks = syndrome_round(code)[1:]  # without the TICK in front of it
    visible = code._visible()
    frames: list[list[int]] = [[] for _ in logicals]
    known = range(0)  # the outcomes of the checks in the last round
    circuit = stim.Circuit()
    circuit.append("R" + suffix, data)
    circuit.append("R", a + b + ancillas)
    for r in range(code.rounds):
        if r:
            _next_round(circuit, code, a + b + ancillas)
        circuit.append("TICK")
        append_layers(circuit, [[("H", q) for q in a]])
        append_layers(circuit, [[("CX", *pair) for pair in zip(a, b)]])
        outcomes = range(circuit.num_measurements, circuit.num_measurements + len(checks))
        circuit += on_qubits(measure_checks, b + ancillas)
        circuit.append("TICK")
        append_layers(circuit, [[("CX", *pair) for pair in zip(data, a)]])
        append_layers(circuit, [[("H", q) for q in data]])
        first = circuit.num_measurements
        circuit.append(_readout(code), data + a)
        records = range(first, first + n), range(first + n, first + 2 * n)
        for s, check in enumerate(checks):
            # The check of the data, which is known since the last round, or from the start.
            if r or s in visible:
                parity = [*bell_record_parity(check, *records), outcomes[s]]
                append_records(circuit, "DETECTOR", parity + ([known[s]] if r else []))
        for frame, logical in zip(frames, logicals):
            frame += bell_record_parity(logical, *records)
        data, a, b, known = b, data, a, outcomes
    first = circuit.num_measurements
    circuit.append("M" + suffix, data)
    for s in visible:
        parity = [first + q for q in support(checks[s])]
        append_records(circuit, "DETECTOR", [*parity, known[s]])
    for j, (frame, logical) in enumerate(zip(frames, logicals)):
        outcome = frame + [first + q for q in support(logical)]
        append_records(circuit, "OBSERVABLE_INCLUDE", outcome, j)
    return circuit
