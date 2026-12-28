"""All lines of a specification at once, without their derivations.

A derivation goes backwards through the program with one operator. This does the same with all operators together: a bit of a
number stands for each line. So it takes about as long as one derivation. It only says that the derivations are right, and
those are made when somebody reads them or when Lean checks them.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from functools import lru_cache

from ._algebra import Assertion, Condition, Is, Not, Sum, Word
from ._meaning import (
    GATES,
    Fork,
    Gate,
    Meaning,
    Measure,
    Pauli,
    Prepare,
    Z,
    at,
    bits,
    commands,
    size,
)


class _Open(Exception):
    """The program has something that needs a derivation of its own."""


class _Operators:
    """An operator for each line, on all qubits, and the results that are its sign."""

    def __init__(self, qubits: int, lines: Sequence[tuple[Word, Assertion]]) -> None:
        self.x, self.z = [0] * qubits, [0] * qubits  # which operators have X, or Z, on a qubit
        self.a = [0, 0]  # the two bits of the power of i
        self.signs = dict[int, int]()  # which operators have this result in their sign
        self.lost = 0  # which ones have no derivation of this kind
        for i, (_, after) in enumerate(lines):
            own = 1 << i
            if not isinstance(after, Is):
                self.lost |= own
                continue
            for q in bits(after.word.x):
                self.x[q] |= own
            for q in bits(after.word.z):
                self.z[q] |= own
            self.a[0] |= own * (after.word.a & 1)
            self.a[1] |= own * (after.word.a >> 1 & 1)
            self.turn(own, Sum(after.sign))

    def against(self, p: _Parts) -> int:
        """Which ones do not commute with `p`."""
        found = 0
        for q in p.x:
            found ^= self.z[q]
        for q in p.z:
            found ^= self.x[q]
        return found

    def times(self, p: _Parts, some: int, turns: int = 0) -> None:
        """Some of them become ``i^turns · p`` times themselves."""
        odd = 0
        for q in p.z:
            odd ^= self.x[q]
        self.a[1] ^= odd & some
        power = (p.a + turns) % 4
        if power & 1:
            self.a[1] ^= self.a[0] & some
            self.a[0] ^= some
        if power & 2:
            self.a[1] ^= some
        for q in p.x:
            self.x[q] ^= some
        for q in p.z:
            self.z[q] ^= some

    def turn(self, some: int, condition: Condition) -> None:
        """Some of them have the other sign if the condition holds."""
        while isinstance(condition, Not):
            condition = condition.of
            self.a[1] ^= some
        if not isinstance(condition, Sum):
            raise _Open
        for r in bits(condition.of):
            self.signs[r] = self.signs.get(r, 0) ^ some

    def measured(self, p: _Parts, result: int) -> None:
        self.lost |= self.against(p)
        if some := self.signs.pop(result, 0):
            self.times(p, some)

    def words(self, number: int) -> list[Word]:
        x, z = [0] * number, [0] * number
        for found, columns in ((x, self.x), (z, self.z)):
            for q, column in enumerate(columns):
                for i in bits(column):
                    found[i] |= 1 << q
        low, high = self.a
        return [Word((low >> i & 1) + 2 * (high >> i & 1), x[i], z[i]) for i in range(number)]


class _Parts:
    """An operator, with lists of the qubits with X and with Z."""

    def __init__(self, p: Word) -> None:
        self.a, self.x, self.z = p.a, tuple(bits(p.x)), tuple(bits(p.z))


@lru_cache(maxsize=1 << 16)
def _turns(name: str, qubits: tuple[int, ...]) -> tuple[_Parts, ...]:
    """The rotations of a gate, the last one first."""
    return tuple(map(_Parts, reversed(GATES[name](*qubits))))


def used(made: Meaning, lines: Iterable[tuple[Word, Assertion]]) -> list[int | None]:
    """For each line ``before ↦ after``: which checks of the input its derivation uses, as in `Derivation.used`. None if
    the line has to have a derivation of its own, or if it is wrong.
    """
    lines = list(lines)
    if any(isinstance(row, Fork) for row in made.rows):
        return [None] * len(lines)
    body = commands(made.rows)
    try:
        every = _Operators(len(made.qubits), lines)
        last = made.free + size(body)
        for c in reversed(body):
            last -= c.size
            if isinstance(c, Gate):
                for p in _turns(c.name, c.qubits):
                    if some := every.against(p):
                        every.times(p, some, 1)
            elif isinstance(c, Measure):
                every.measured(_Parts(c.word), last)
            elif isinstance(c, Prepare):
                every.turn(every.z[c.qubit], Sum(1 << last))  # X if the result is 1
                every.measured(_Parts(at(Z, c.qubit)), last)
            elif isinstance(c, Pauli):
                every.turn(every.against(_Parts(c.word)), c.condition)
            else:
                raise _Open
    except _Open:
        return [None] * len(lines)
    for some in every.signs.values():  # a sign that is there before the program begins
        every.lost |= some
    firsts = every.words(len(lines))
    return [
        None if every.lost >> i & 1 else made.group.find(before * first)
        for i, ((before, _), first) in enumerate(zip(lines, firsts))
    ]
