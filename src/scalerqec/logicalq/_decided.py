"""The experiment for a program that decides something by its results: a program of `scalerqec.dynamic`.

It is the experiment of `_trial`, but its circuit depends on the results, so it is a text with ``IF``. Its input is given: the
checks of the blocks that go in have the values that their types say, because what the program does can depend on them. Every
logical qubit that goes in is entangled with a reference qubit that has no noise.

On each way through the program, the sign of a line is a sum of results. So the same line is one detector on every way, and the
decoder knows the way.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from itertools import count

import stim

from ..language import clifford
from ._algebra import FALSE, TRUE, Both, Condition, Not, Sum, Word, both, negated, plain, xor
from ._compiled import Writer, names, results
from ._meaning import (
    Bits,
    Block,
    Command,
    Count,
    Decide,
    Meaning,
    Measure,
    Value,
    bits,
    commands,
    placed,
    size,
)

Line = tuple[Word, Word, Condition]
"""A line of a specification: what is measured before, and what has then the same value afterwards, with a sign."""
Facts = Mapping[Condition, bool]
"""Conditions, and whether they hold."""


def decides(made: Meaning) -> bool:
    """Whether the circuit depends on results. Bits that go in are known, so they do not count."""
    free = ~((1 << made.known) - 1)
    return any(
        results(c.condition) & free
        for c in commands(made.timed)
        if hasattr(c, "condition") and c.condition != TRUE
    )


def settled(of: Condition, facts: Facts) -> Condition:
    """The condition where these facts are known."""
    if of in facts:
        return TRUE if facts[of] else FALSE
    if isinstance(of, Sum):
        return of
    if isinstance(of, Not):
        return negated(settled(of.of, facts))
    left, right = settled(of.left, facts), settled(of.right, facts)
    return xor(left, right) if of.sign == "⊕" else both(of.sign, left, right)


def _inside(small: Condition, of: Condition) -> bool:
    """Whether a condition is a part of another one."""
    if small == of or isinstance(of, Sum):
        return small == of
    parts = (of.of,) if isinstance(of, Not) else (of.left, of.right)
    return any(_inside(small, p) for p in parts)


def _sum(of: Condition) -> tuple[int, bool] | None:
    """The results whose sum it is, and whether the sum is turned around. None if it is no sum."""
    if isinstance(of, Sum):
        return of.of, False
    if isinstance(of, Not) and isinstance(of.of, Sum):
        return of.of.of, True
    return None


class _Ways(Writer):
    """Writes a program with a name for each decision, so that what comes after it can ask for the way again."""

    def __init__(self, made: Meaning) -> None:
        super().__init__(names(made))
        self.taken = set(self.names.values())
        self.asked: list[tuple[Condition, str]] = []  # in the order of the program

    def name(self, start: str) -> str:
        """A new name."""
        found = next(n for i in count() if (n := f"{start}{i}") not in self.taken)
        self.taken.add(found)
        return found

    def line(self, c: Command, first: int) -> Iterator[clifford.Line]:
        if not isinstance(c, Decide):
            yield from super().line(c, first)
            return
        case = self.name("case")
        self.asked.append((c.condition, case))
        yield clifford.Let(case, self.condition(c.condition))
        branches, mine = list[list[clifford.Line]](), list[list[str]]()
        for body in (c.yes, c.no):
            before = len(self.asked)
            lines = [*self.lines(body, first), *self.zeros(first + size(body), first + c.size)]
            branches.append(lines)
            mine.append([name for _, name in self.asked[before:]])
        for lines, other in zip(branches, reversed(mine)):  # decisions of the other branch
            lines += [clifford.Let(name, clifford.Bit(0)) for name in other]
        yield clifford.If(
            ((clifford.Variable(case), tuple(branches[0])),), tuple(branches[1]) or None
        )

    def by_way(
        self, sign: Condition, write: Callable[[int], clifford.Line | None], facts: Facts
    ) -> Iterator[clifford.Line]:
        """One line on each way, for the results whose sum the sign is there."""
        now = settled(sign, facts)
        if (found := _sum(now)) is not None:
            line = write(found[0])
            yield from () if line is None else (line,)
            return
        for condition, name in self.asked:
            if condition not in facts and _inside(settled(condition, facts), now):
                yes, no = (
                    tuple(self.by_way(sign, write, {**facts, condition: value}))
                    for value in (True, False)
                )
                if yes or no:
                    yield clifford.If(((clifford.Variable(name), yes),), no or None)
                return
        raise ValueError("the sign of a line depends on more than a sum of results")

    def told(self, sign: int) -> list[clifford.Variable]:
        """The names of the results in a sum."""
        return [clifford.Variable(self.names[i]) for i in bits(sign)]


def _pauli(p: Word) -> dict[int, str]:
    return {q: p.letter(q) for q in bits(p.qubits)}


def _begin(stabilizers: Sequence[Word]) -> Iterator[clifford.Line]:
    """Prepares a state in which these operators are 1, without noise."""
    qubits = sorted({q for p in stabilizers for q in bits(p.qubits)})
    place = {q: i for i, q in enumerate(qubits)}
    made = []
    for p in stabilizers:
        one = stim.PauliString(len(qubits))
        for q, letter in _pauli(p).items():
            one[place[q]] = letter
        made.append(-one if (p.a - (p.x & p.z).bit_count()) % 4 == 2 else one)
    if not made:
        return
    state = stim.Tableau.from_stabilizers(made, allow_redundant=True, allow_underconstrained=True)
    for op in state.to_circuit():
        targets = tuple(clifford.Qubit(qubits[t.value]) for t in op.targets_copy())
        yield clifford.Operation(op.name, targets, tag="ideal")


def experiment(
    made: Meaning,
    observables: Sequence[Line],
    certain: Sequence[Line],
    logical: Sequence[tuple[Word, Word]],
    seen: Callable[[Word], bool],
    returned: Mapping[str, Value],
) -> clifford.Program:
    """The program with its input and with perfect measurements after it, for `scalerqec.dynamic`.

    Args:
        made: The program.
        observables: The lines that can fail.
        certain: The lines about something that is known. They are the detectors.
        logical: X̄ and Z̄ of every logical qubit that goes in.
        seen: Whether the decoder sees a check.
        returned: What the program returns. The mean of a counter such as `rounds` has its name. If a line says of a bit there that
            it is known, such as whether another round was needed, then it is counted how often it is 1, under the name of its register.
    """
    n, writer = len(made.qubits), _Ways(made)

    def twin(p: Word) -> Word:
        """What an operator that goes in is on the reference qubits."""
        found = Word()
        for i, (x, z) in enumerate(logical):
            one = 1 << n + i
            found *= Word(x=0 if p.commutes(z) else one) * Word(z=0 if p.commutes(x) else one)
        return Word((found.x & found.z).bit_count(), found.x, found.z)

    def perfect(p: Word) -> Iterator[clifford.Line]:
        """Measures an operator without noise. The name of the result is the last one in `known`."""
        known.append(writer.name("end"))
        for line in writer.measurement(Measure(p), 0):
            assert isinstance(line, clifford.Operation)
            yield replace(line, tag="ideal", results=(known[-1],))

    known: list[str] = []
    inputs = [p for p, _ in _checks(made.inputs)]
    pairs = [p * twin(p) for x_and_z in logical for p in x_and_z]
    lines = [*_begin([*inputs, *pairs])]
    starts = []
    for a, _, _ in observables:
        lines += perfect(a * twin(a))
        starts.append(known[-1])
    lines += [clifford.Let(writer.names[i], clifford.Bit(0)) for i in range(made.known)]
    lines += writer.lines(commands(made.timed), made.known)

    def mark(kind: str, at: tuple[int, ...], *others: str) -> Callable[[int], clifford.Line | None]:
        def write(sign: int) -> clifford.Line | None:
            targets = (*writer.told(sign), *map(clifford.Variable, others))
            return clifford.Operation(kind, targets, at) if targets else None

        return write

    measured = dict[Word, Condition]()
    for number, (a, b, sign) in enumerate(certain):
        if b.qubits:
            if seen(b):
                lines += perfect(b)
                lines += writer.by_way(sign, mark("DETECTOR", (number, 1), known[-1]), {})
            continue
        measured[plain(a)] = sign
        if seen(a):
            lines += writer.by_way(sign, mark("DETECTOR", (number, 0)), {})
    for number, (c, own) in enumerate(_checks(made.outputs)):
        if seen(c):
            # The sum with the value that the program has found is a detector with fewer faults than each of the two.
            sign = measured.get(plain(c), FALSE) if own == FALSE else own
            lines += perfect(c)
            lines += writer.by_way(sign, mark("DETECTOR", (number, 1), known[-1]), {})
    for number, ((a, b, sign), start) in enumerate(zip(observables, starts)):
        lines += perfect(b * twin(a))
        lines += writer.by_way(sign, mark("OBSERVABLE_INCLUDE", (number,), known[-1], start), {})
    told = {sign for a, b, sign in certain if not a.qubits and not b.qubits}
    for name, value in returned.items():
        if isinstance(value, Count):
            once = (clifford.Count(name),)
            lines += once * value.always
            lines += [clifford.If(((writer.condition(c), once * k),), None) for c, k in value.more]
            continue
        for bit in value if isinstance(value, Bits) else [value]:
            if bit in told and isinstance(bit, (Not, Both)):
                count = clifford.Count(name)
                lines.append(clifford.If(((writer.condition(bit), (count,)),), None))
    return clifford.Program(tuple(lines))


def _checks(side: Mapping[str, Value]) -> list[tuple[Word, Condition]]:
    """The checks whose values the types tell, each with its sign."""
    return [
        (placed(p, v), sign)
        for v in side.values()
        if isinstance(v, Block) and v.known
        for p, sign in zip(v.code.checks, v.bits or [FALSE] * len(v.code.checks), strict=True)
    ]
