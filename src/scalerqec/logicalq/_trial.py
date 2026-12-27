"""A circuit that tests a specification: its detectors and observables are the lines of the specification.

The program runs between perfect measurements. Before it, all checks of the blocks that go in are measured, and every
logical qubit is entangled with a reference qubit that has no noise. After it, all checks of the blocks that come out are
measured. A line of the specification says that two values are equal. So without noise, their sum never changes:

* a line about something that is known, such as ``S[i](q) ↦ (−1)^s[i]`` or ``1 ↦ (−1)^(s ⊕ t)``, is a detector;
* a line about a logical operator, such as ``X̄(a) ↦ X̄(b)``, is an observable.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from functools import reduce
from itertools import groupby
from typing import Any, TypeAlias

import stim

from ._algebra import TRUE, Assertion, Group, Is, Word, plain
from ._meaning import (
    Block,
    Command,
    Gate,
    Meaning,
    Measure,
    Pauli,
    Plus,
    Prepare,
    Qubits,
    Tick,
    Value,
    commands,
    placed,
)
from ._proof import Derivation, Tree

Records: TypeAlias = frozenset[int]
"""The numbers of some measurements of the circuit. Their sum is meant."""
NONE: Records = frozenset()


class Writer:
    """Writes a circuit, and counts its measurements."""

    def __init__(self, count: int = 0) -> None:
        self.circuit, self.count = stim.Circuit(), count

    def measure(self, p: Word) -> Records:
        """The measurement of an operator, and its number."""
        targets: list[stim.GateTarget] = []
        for q in range(p.qubits.bit_length()):
            if p.qubits >> q & 1:
                first = _minus(p) and not targets
                targets += [stim.target_pauli(q, p.letter(q), first), stim.target_combiner()]
        if len(targets) == 2:
            name = {"X": "MX", "Y": "MY", "Z": "M"}[targets[0].pauli_type]
            q = targets[0].value
            self.circuit.append(name, [stim.target_inv(q) if _minus(p) else q])
        elif targets:
            self.circuit.append("MPP", targets[:-1])
        else:
            return NONE
        self.count += 1
        return frozenset([self.count - 1])

    def mark(self, name: str, of: Records, at: Sequence[int] | int) -> None:
        """A detector or an observable."""
        self.circuit.append(name, [stim.target_rec(i - self.count) for i in sorted(of)], at)

    def run(self, body: Iterable[Command]) -> dict[int, Records]:
        """The commands of a program. For every result the number of its measurement."""
        at, found = 0, dict[int, Records]()
        for c in body:
            if isinstance(c, Tick):
                self.circuit.append("TICK")
            elif isinstance(c, Gate):
                self.circuit.append(c.name, c.qubits)
            elif isinstance(c, (Prepare, Plus)):
                self.circuit.append("R" if isinstance(c, Prepare) else "RX", [c.qubit])
            elif isinstance(c, Measure):
                found[at] = self.measure(c.word)
            elif isinstance(c, Pauli) and c.condition == TRUE:
                for q in range(c.word.qubits.bit_length()):
                    if c.word.qubits >> q & 1:
                        self.circuit.append(c.word.letter(q), [q])
            else:
                raise ValueError("the program does something only for some results")
            at += c.size
        return found


def _minus(p: Word) -> bool:
    return (p.a - (p.x & p.z).bit_count()) % 4 == 2


def _sum(parts: Iterable[Records]) -> Records:
    return reduce(frozenset.symmetric_difference, parts, NONE)


def _told(results: Mapping[int, Records], sign: int) -> Records:
    """The sum of the results whose bits are set."""
    return _sum(records for i, records in results.items() if sign >> i & 1)


def checks(side: Mapping[str, Value]) -> list[Word]:
    """All checks of the blocks on one side, also those that are products of others."""
    blocks = [v for v in side.values() if isinstance(v, Block)]
    return [placed(p, block) for block in blocks for p in block.code.checks]


def _logical(side: Mapping[str, Value]) -> list[tuple[Word, Word]]:
    """X̄ and Z̄ of every logical qubit. A qubit that is in no block is one, too."""
    found: list[tuple[Word, Word]] = []
    for v in side.values():
        if isinstance(v, Block):
            found += [(placed(x, v), placed(z, v)) for x, z in zip(v.code.X, v.code.Z)]
        elif isinstance(v, Qubits):
            found += [(Word(x=1 << q), Word(z=1 << q)) for q in v]
    return found


class Known:
    """The values of some operators: which measurements tell them."""

    def __init__(self, n: int, values: Mapping[Word, Records]) -> None:
        self.values = {(w.x, w.z): r for w, r in values.items()}
        self.group = Group(n, values)

    def __contains__(self, p: Word) -> bool:
        return self.group.parts(p) is not None

    def of(self, p: Word) -> Records:
        """The value of a product of these operators, up to a sign."""
        if (own := self.values.get((p.x, p.z))) is not None:
            return own
        used = self.group.parts(p)
        if used is None:
            raise ValueError("the value of an operator is not known")
        return _sum(self.values[w.x, w.z] for i, w in enumerate(self.group.words) if used >> i & 1)


def trial(
    made: Meaning,
    flows: Sequence[tuple[Word, Assertion]],
    trees: Sequence[Tree],
    ends: Sequence[Tree],
    noise: Any,
    repeat: int,
    observables: Sequence[int] | None,
) -> stim.Circuit:
    """The circuit.

    Args:
        made: The program.
        flows: The lines of its specification.
        trees: The derivation of each line.
        ends: The derivation of 1 ↦ S for every check S of the blocks that come out.
        noise: What has `apply`, or None.
        repeat: How often the program runs, one after the other.
        observables: Which lines about logical operators count, by their number among these. None is for all.
    """
    if any(not isinstance(t, Derivation) or t.wrong for t in (*trees, *ends)):
        raise ValueError("a line of the specification has no proof, or one that needs cases")
    used = [made.group.product(t.used) for t in (*trees, *ends) if isinstance(t, Derivation)]
    lines = [(a, b, p) for (a, b), p in zip(flows, used) if isinstance(b, Is)]
    if len(lines) < len(flows):
        raise ValueError("the sign of a line depends on more than a sum of results")
    n, before, after = len(made.qubits), checks(made.inputs), checks(made.outputs)
    known = Known(n, dict.fromkeys(before, NONE))
    logical = [line for line in lines if line[0] not in known]
    if observables is not None:
        logical = [logical[i] for i in observables]
    certain = [line for line in lines if line[0] in known]
    if repeat > 1 and (before != after or any(b.word not in (a, -a) for a, b, _ in logical)):
        raise ValueError("only a program that gives back what it gets can run more than once")

    # Every logical qubit has a reference qubit with the same number after all others.
    def partner(p: Word) -> Word:
        found = Word()
        for i, (x, z) in enumerate(_logical(made.inputs)):
            twin = 1 << n + i
            found *= Word(x=0 if p.commutes(z) else twin) * Word(z=0 if p.commutes(x) else twin)
        return Word((found.x & found.z).bit_count(), found.x, found.z)

    head = Writer()
    sums = [head.measure(a * partner(a)) for a, _, _ in logical]
    known = Known(n, {p: head.measure(p) for p in before})

    rounds, count, later = list[stim.Circuit](), head.count, dict[Word, Records]()
    for _ in range(repeat):
        w, later = Writer(count), {}
        results = w.run(commands(made.timed))

        measured, number = dict[Word, Records](), 0
        for a, b, p in certain:
            value = _told(results, b.sign)
            if b.word.qubits:
                later[b.word] = value ^ known.of(a * p)
                continue
            w.mark("DETECTOR", value ^ known.of(a * p), (number, 0))
            number, measured[plain(a * p)] = number + 1, value
        sums = [s ^ _told(results, b.sign) ^ known.of(p) for s, (_, b, p) in zip(sums, logical)]
        known = Known(
            n,
            {
                c: measured[plain(p)] if plain(p) in measured else known.of(p)
                for c, p in zip(after, used[len(flows) :])
            },
        )
        w.circuit.append("SHIFT_COORDS", [], (0, 1))
        w.circuit.append("TICK")
        rounds.append(w.circuit)
        count = w.count
    body = stim.Circuit()
    for _, same in groupby(rounds, key=str):
        first, *others = same
        body += first * (1 + len(others))

    tail = Writer(count)
    for number, (value, word) in enumerate([(known.of(c), tail.measure(c)) for c in after]):
        tail.mark("DETECTOR", value ^ word, (number, 0))
    for number, (p, value) in enumerate(later.items(), len(after)):
        tail.mark("DETECTOR", value ^ tail.measure(p), (number, 0))
    for i, (total, (a, b, _)) in enumerate(zip(sums, logical)):
        end = b.word if repeat % 2 else a  # b is a or −a if there is more than one round
        tail.mark("OBSERVABLE_INCLUDE", total ^ tail.measure(end * partner(a)), i)
    return head.circuit + (body if noise is None else noise.apply(body)) + tail.circuit
