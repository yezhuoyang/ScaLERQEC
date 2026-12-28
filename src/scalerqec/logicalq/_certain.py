"""Finds sums of results that always have the same value.

This goes forward through a program and keeps operators whose value is known. A wrong answer does no harm: every sum
that is found here is proved afterwards, like a flow.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from . import _algebra as algebra
from ._algebra import Condition, Group, Is, Not, Sum, Word
from ._meaning import GATES, Abort, Command, Decide, Gate, Measure, Pauli, Prepare, at


class _Known:
    """Commuting operators. `Is(p, m)` says that p has the value of the sum m of results."""

    def __init__(self, qubits: int, given: Iterable[Word]) -> None:
        self.qubits, self.rows = qubits, [Is(p) for p in given]
        self.certain: list[tuple[int, bool]] = []

    def lose(self, some: Sequence[Is]) -> None:
        """Nobody knows any more whether these have changed, only that all of them did, or none."""
        if some:
            first = some[0]
            self.rows = [
                Is(r.word * first.word, r.sign ^ first.sign) if r in some else r
                for r in self.rows
                if r != first
            ]

    def pauli(self, word: Word, condition: Condition) -> None:
        turned = [r for r in self.rows if not r.word.commutes(word)]
        minus = isinstance(condition, Not)
        of = condition.of if isinstance(condition, Not) else condition
        if not isinstance(of, Sum):
            self.lose(turned)
            return
        self.rows = [
            Is(-r.word if minus else r.word, r.sign ^ of.of) if r in turned else r
            for r in self.rows
        ]

    def measure(self, word: Word, result: int) -> None:
        self.lose([r for r in self.rows if not r.word.commutes(word)])
        group = Group(self.qubits, [r.word for r in self.rows])
        used = group.add(word)
        if used is None:
            self.rows.append(Is(word, 1 << result))
            return
        sum_ = 1 << result
        for i, r in enumerate(self.rows):
            sum_ ^= r.sign if used >> i & 1 else 0
        self.certain.append((sum_, group.product(used) != word))

    def prepare(self, qubit: int) -> None:
        z = at(Word(z=1), qubit)
        self.lose([r for r in self.rows if not r.word.commutes(z)])
        self.lose([r for r in self.rows if r.word.z >> qubit & 1])
        self.rows.append(Is(z))

    def run(self, body: Iterable[Command], first: int, condition: Condition = algebra.TRUE) -> None:
        for c in body:
            if isinstance(c, Pauli):
                self.pauli(c.word, algebra.both("∧", condition, c.condition))
            elif isinstance(c, Decide):
                yes = algebra.both("∧", condition, c.condition)
                no = algebra.both("∧", condition, algebra.negated(c.condition))
                self.run(c.yes, first, yes)
                self.run(c.no, first, no)
            elif isinstance(c, Abort):
                pass
            elif condition != algebra.TRUE:
                self.rows = []  # a gate or a measurement that is not always there
            elif isinstance(c, Gate):
                for p in GATES[c.name](*c.qubits):
                    self.rows = [_turned(p, r) for r in self.rows]
            elif isinstance(c, Measure):
                self.measure(c.word, first)
            elif isinstance(c, Prepare):
                self.prepare(c.qubit)
            else:
                self.rows = []
            first += c.size


def _turned(p: Word, r: Is) -> Is:
    """After the gate (1 − i p)/√2."""
    found = algebra.rotated(-p, r)
    assert isinstance(found, Is)
    return found


def certain(
    qubits: int, given: Iterable[Word], body: Iterable[Command], first: int = 0
) -> list[tuple[int, bool]]:
    """Sums of results, as the bits of a number, and the value of each one. `first` is the number of the first result."""
    known = _Known(qubits, given)
    known.run(body, first)
    return known.certain
