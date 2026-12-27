"""Looks for a course of a program in which its specification is not true.

A course is one sequence of results, and of the bits that go in. The program runs forwards, for one course after the other, and it is written down
what the operators of the specification become. So people do not only read that no proof was found, but also
``for x = 1, z = 0: X(a) becomes −X(b)``.

Nothing here has to be trusted. A program is proved by its derivation, and never because this search finds nothing.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from itertools import combinations

from . import _algebra as algebra
from ._algebra import Assertion, Condition, Crossings, Group, Is, Not, Sum, Word, bits
from ._meaning import (
    GATES,
    Abort,
    Command,
    Decide,
    Fork,
    Gate,
    Meaning,
    Measure,
    Pauli,
    Prepare,
    Row,
    at,
    commands,
    operators,
    size,
)

MOST_COURSES = 1024
"""If there are more, only some of them are tried."""
MOST_WORK = 300_000
"""Commands times qubits, in all courses together."""
FEW = 4
"""So many results are written out. If there are more, only those with the value 1."""


def holds(condition: Condition, results: int) -> bool:
    """Whether a condition holds, if these are the results, as the bits of a number."""
    if isinstance(condition, Sum):
        return (condition.of & results).bit_count() % 2 == 1
    if isinstance(condition, Not):
        return not holds(condition.of, results)
    left, right = holds(condition.left, results), holds(condition.right, results)
    return {"∧": left and right, "∨": left or right, "⊕": left != right}[condition.sign]


def said(after: Assertion, results: int) -> Word:
    """The operator in an assertion for these results."""
    while isinstance(after, algebra.Cases):
        after = after.yes if holds(Sum(after.of), results) else after.no
    assert isinstance(after, Is)
    return -after.word if holds(Sum(after.sign), results) else after.word


class Discarded(Exception):
    """The course ends with ``abort``."""


class Course:
    """What happens to an operator in one course.

    Attributes:
        now: What the operator has become, or None if its value is lost.
        lost: The line where it was lost.
        fixed: Independent operators that have the value 1.
        others: For each of them an operator that anticommutes with this one, and with no other one of them.
        results: The bits that go in and the results, as the bits of a number.
        there: The numbers of these bits, and of the results that were really measured.
    """

    def __init__(self, made: Meaning, before: Word, wish: int) -> None:
        """Runs the program. `wish` are the results. If one of them cannot happen, the other one is taken."""
        self.now: Word | None = before
        self.lost, self.wish, self.results = "", wish, wish & (1 << made.free) - 1
        self.fixed, self.others = list[Word](), list[Word]()
        self._fixed, self._others = Crossings(), Crossings()
        self.there = list(range(made.free))
        for p in made.group.words:
            self._measure(p, False)
        self._rows(made.rows)

    def _rows(self, rows: Iterable[Row]) -> None:
        for row in rows:
            if isinstance(row, Fork):
                self._rows(row.yes if holds(row.condition, self.results) else row.no)
                continue
            had = self.now
            self._run(row.commands, row.first)
            if had is not None and self.now is None:
                self.lost = row.text

    def _run(self, body: Iterable[Command], first: int) -> None:
        for c in body:
            if isinstance(c, Gate):
                for p in GATES[c.name](*c.qubits):
                    self._turn(p, p.times(3))
            elif isinstance(c, Pauli):
                if holds(c.condition, self.results):
                    self._turn(c.word, Word(2))
            elif isinstance(c, Measure):
                self._result(c.word, first)
            elif isinstance(c, Prepare):
                if self._result(at(Word(z=1), c.qubit), first):
                    self._turn(at(Word(x=1), c.qubit), Word(2))
            elif isinstance(c, Decide):
                self._run(c.yes if holds(c.condition, self.results) else c.no, first)
            elif isinstance(c, Abort):
                raise Discarded
            else:
                raise TypeError("a recursion needs a number")
            first += c.size

    def _turn(self, p: Word, factor: Word) -> None:
        """Multiplies every operator that anticommutes with `p` by a factor."""
        if self.now is not None and not self.now.commutes(p):
            self.now = factor * self.now
        for words, crossings in ((self.fixed, self._fixed), (self.others, self._others)):
            changed = crossings.of(p)
            for i in bits(changed):
                words[i] = factor * words[i]
            crossings.times(changed, factor)

    def _result(self, p: Word, result: int) -> bool:
        self.there.append(result)
        value = self._measure(p, bool(self.wish >> result & 1))
        self.results |= value << result
        return value

    def _measure(self, p: Word, value: bool) -> bool:
        """Measures `p`. Takes this value if it can happen, and returns the value."""
        k = next(bits(self._fixed.of(p)), None)
        if k is not None:  # both values can happen, and `fixed[k]` is not fixed any more
            s = self.fixed[k]
            self._turn(p, s)
            self._put(k, -p if value else p, s)
            return value
        rest = self._short(p)
        if not rest.qubits:
            return rest != Word()
        if self.now is not None and not self.now.commutes(p):
            self.now = None
        q = rest.qubits.bit_length() - 1
        other = at(Word(x=1) if rest.z >> q & 1 else Word(z=1), q)
        for i in bits(self._fixed.of(other)):
            other *= self.others[i]
        self.fixed.append(Word())
        self.others.append(Word())
        self._put(-1, -rest if value else rest, other)
        return value

    def _put(self, i: int, fixed: Word, other: Word) -> None:
        """The fixed operator with this number, and the one that anticommutes with it."""
        which = 1 << i % len(self.fixed)
        self._fixed.times(which, self.fixed[i] * fixed)
        self._others.times(which, self.others[i] * other)
        self.fixed[i], self.others[i] = fixed, other

    def _short(self, p: Word) -> Word:
        """`p` without those of the fixed operators that it contains."""
        for i in bits(self._others.of(p)):
            p = self.fixed[i] * p
        return p

    def right(self, wanted: Word) -> bool:
        """Whether the operator has become this one."""
        return self.now is not None and self.same(self.now, wanted)

    def same(self, p: Word, q: Word) -> bool:
        """Whether both have the same value now."""
        return self._short(p * q) == Word()


@dataclass(frozen=True)
class Counterexample:
    """A course in which a flow is not true: the results, and what happens then."""

    course: str
    what: str

    def __str__(self) -> str:
        return f"for {self.course}: {self.what}" if self.course else self.what


def search(
    made: Meaning, before: Word, after: Assertion, names: tuple[str, str] = ("", "")
) -> Counterexample | int:
    """A course in which ``before ↦ after`` is not true. If there is none, how many there are, or 0 if some were not tried.

    Args:
        names: Both operators as they stand in the text.
    """
    begin = [c.word for c in commands(made.rows[: made.begin]) if isinstance(c, Measure)]
    if not all(before.commutes(p) for p in (*(p for _, p in made.given), *begin)):
        return 0

    def wrong(wish: int) -> Course | None:
        try:
            course = Course(made, before, wish)
        except Discarded:
            return None
        return None if course.right(said(after, course.results)) else course

    body = commands(made.rows)
    total = made.free + size(body)
    most = min(MOST_COURSES, max(8, MOST_WORK // (1 + _length(body) * len(made.qubits))))
    every = total < 64 and 1 << total <= most
    for wish in _few_ones(total) if every else _some(total, most):
        if course := wrong(wish):
            for i in reversed(range(total)):  # a course with few ones is easier to read
                if course.results >> i & 1:
                    simple = wrong(course.results ^ 1 << i)
                    if simple and simple.results.bit_count() < course.results.bit_count():
                        course = simple
            return Counterexample(_results(made, course), _what(made, course, after, names))
    return 1 << total if every else 0


def _length(body: Iterable[Command]) -> int:
    return sum(1 + (_length((*c.yes, *c.no)) if isinstance(c, Decide) else 0) for c in body)


def _few_ones(total: int) -> Iterator[int]:
    """All numbers with so many bits, first those with few ones."""
    for ones in range(total + 1):
        for some in combinations(range(total), ones):
            yield sum(1 << i for i in some)


def _some(total: int, most: int) -> Iterator[int]:
    """The first ones of them, and then others by chance, which are always the same."""
    chance = random.Random(0)
    for i, wish in zip(range(most), _few_ones(total)):
        yield wish if i <= most // 2 else chance.getrandbits(total)


def _results(made: Meaning, course: Course) -> str:
    """Such as ``x = 1, z = 0``."""
    ones = [i for i in course.there if course.results >> i & 1]
    named = [i for i in course.there if made.results[i]]
    if len(named) <= FEW:
        shown = [i for i in course.there if i in ones or i in named]
        return ", ".join(f"{made.sum(1 << i)} = {int(i in ones)}" for i in shown)
    if not ones:
        return "all results 0"
    return ", ".join(f"{made.sum(1 << i)} = 1" for i in ones) + ", all others 0"


def _what(made: Meaning, course: Course, after: Assertion, names: tuple[str, str]) -> str:
    """What becomes of the operator in this course."""
    before, text = names
    wanted = said(after, course.results)
    if course.now is None:
        return f"the value of {before} is lost in the line '{course.lost}'"
    minus = course.right(-wanted)
    if before == "1":
        return f"{text} is −1" if minus else f"{text} is not certain, it can be 1 or −1"
    if isinstance(after, Is) and not after.sign:  # the text says the same for all results
        if minus:
            return f"{before} becomes {text[1:] if text.startswith('−') else f'−{text}'}"
    else:
        text = _words(made, course, wanted)
    return f"{before} becomes {_words(made, course, course.now)}, not {text}"


def _words(made: Meaning, course: Course, p: Word) -> str:
    """An operator at the end, if possible by the names that the program returns."""
    group, own = Group(len(made.qubits), course.fixed), operators(made, made.outputs)
    numbers = [-1 if group.add(w) is not None else len(group.words) - 1 for _, w in own]
    used = group.add(p)
    if used is None:
        return made.words(algebra.lighter(p, course.fixed))
    there = [k >= 0 and used >> k & 1 for k in numbers]
    parts, product = [], Word()
    for (name, x), (other, z), has_x, has_z in zip(own[::2], own[1::2], there[::2], there[1::2]):
        if has_x or has_z:
            parts.append(
                (name.replace("X̄", "Ȳ").replace("X", "Y") if has_z else name) if has_x else other
            )
            product *= ((x * z).times(1) if has_z else x) if has_x else z
    return "−" * (not course.same(p, product)) + ("·".join(parts) or "1")
