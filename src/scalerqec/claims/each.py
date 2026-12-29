"""``∀ i ∈ {0..11}, …`` and ``∃ i ∈ {0..11}, …`` in a theorem, and the same written out.

A theorem that says the same about all numbers of a range has one form, whatever its text was: `folded` finds the ranges, and `plain` writes them
out again. A range has two numbers or more.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Quantified,
    Range,
    Unary,
)
from ..language.source import LanguageError, Node
from .syntax import fraction, names

SIGNS = {"∧": "∀", "∨": "∃"}
LETTERS = "ijklmn"
"""The names for the number, the first one that nothing else has."""
MANY = 1000
"""So many numbers a range has at most."""


def instance(of: Expression, name: str, number: int) -> Expression:
    """The same for one number, as in ``Z̄[3](q)``."""

    def at(e: Expression) -> Expression:
        if isinstance(e, Name):
            return Number(number, place=e.place) if e.text == name else e
        if isinstance(e, Index):
            then = _number(at(e.then)) if e.then else None
            return replace(e, at=_number(at(e.at)), then=then)
        if isinstance(e, Apply):
            head = at(e.head) if isinstance(e.head, Index) else e.head
            assert isinstance(head, (Name, Index))
            return replace(e, head=head, arguments=tuple(map(at, e.arguments)))
        if isinstance(e, (Unary, Quantified)):
            return replace(e, of=at(e.of))
        return replace(e, parts=tuple(map(at, e.parts))) if isinstance(e, Binary) else e

    return at(of)


def _number(of: Expression) -> Expression:
    """``i + 1`` is a number, if i is one."""
    if not isinstance(of, (Unary, Binary)) or any(names(of)):
        return of
    value = fraction(of)
    if value.denominator > 1 or value < 0:
        raise LanguageError(f"{of} is no number of a qubit or of a bit", of.place)
    return Number(int(value), place=of.place)


def numbers(over: Range) -> range:
    """The numbers of a range.

    Raises:
        LanguageError: If its ends are no numbers, or if there are none or too many between them.
    """
    first, last = (fraction(x) for x in (over.first, over.last))
    if first.denominator > 1 or last.denominator > 1 or not 0 <= first <= last < first + MANY:
        raise LanguageError(
            f"write the first and the last number, and at most {MANY} of them, as in {over.name} ∈ {{0..11}}",
            over.place,
        )
    return range(int(first), int(last) + 1)


def ranges(of: Expression) -> Iterator[Range]:
    """All ranges in an event."""
    if isinstance(of, Quantified):
        yield of.over
    if isinstance(of, (Quantified, Unary, Binary)):
        for part in of.parts if isinstance(of, Binary) else (of.of,):
            yield from ranges(part)


def _each(of: Quantified) -> list[Expression]:
    return [plain(instance(of.of, of.over.name, k)) for k in numbers(of.over)]


def plain(of: Expression) -> Expression:
    """An event where all ranges are written out: ``… ∨ …`` for ∃, and ``… ∧ …`` for ∀."""
    if isinstance(of, Unary):
        return replace(of, of=plain(of.of))
    if isinstance(of, Quantified):
        parts = _each(of)
        sign = next(sign for sign, each in SIGNS.items() if each == of.sign)
        return Binary(sign, tuple(parts), place=of.place) if len(parts) > 1 else parts[0]
    if isinstance(of, Binary) and of.sign in SIGNS:
        return replace(of, parts=tuple(all_plain(of.parts, SIGNS[of.sign])))
    return of


def all_plain(parts: Sequence[Expression], sign: str = "∀") -> Iterator[Expression]:
    """Several parts, where a range with this sign is written out as more parts."""
    for part in parts:
        yield from (
            _each(part) if isinstance(part, Quantified) and part.sign == sign else (plain(part),)
        )


def folded(of: Expression, letter: str) -> Expression:
    """An event where parts that say the same about the numbers of a range are one part."""
    if isinstance(of, Unary):
        return replace(of, of=folded(of.of, letter))
    if not (isinstance(of, Binary) and of.sign in SIGNS):
        return of
    parts = all_folded([folded(p, letter) for p in of.parts], letter, SIGNS[of.sign])
    return parts[0] if len(parts) == 1 else replace(of, parts=tuple(parts))


def all_folded(parts: Sequence[Expression], letter: str, sign: str = "∀") -> list[Expression]:
    """Several parts, where those next to each other that say the same about the numbers of a range are one."""
    found: list[Expression] = []
    left = [*parts]
    while left:
        first, *left = left
        if not (left and (same := _same(first, left[0], letter))):
            found.append(first)
            continue
        number, of = same
        last = number + 1
        del left[0]
        while left and left[0] == instance(of, letter, last + 1):
            last += 1
            del left[0]
        over = Range(letter, Number(number), Number(last), place=first.place)
        found.append(Quantified(sign, over, of, place=first.place))
    return found


@dataclass(frozen=True)
class Members(Node):
    """A set of qubits: ``{q[0], q[2]}``, or ``{q[i] | i ∈ {0..35}}``.

    Attributes:
        parts: The qubits, or one for each number of the range.
        over: The range, if there is one.
    """

    parts: tuple[Expression, ...]
    over: Range | None = None

    def __str__(self) -> str:
        return f"{{{', '.join(map(str, self.parts))}{f' | {self.over}' if self.over else ''}}}"

    @property
    def plain(self) -> Members:
        """The same with each qubit written out."""
        if self.over is None:
            return self
        name = self.over.name
        found = [instance(x, name, k) for k in numbers(self.over) for x in self.parts]
        return replace(self, parts=tuple(found), over=None)

    def folded(self, letter: str) -> Members:
        """The same with a range, if the qubits have the numbers k, k + 1, … of one register."""
        found = all_folded(self.plain.parts, letter)
        if len(found) == 1 and isinstance(one := found[0], Quantified):
            return replace(self, parts=(one.of,), over=one.over)
        return self.plain


def _same(a: Expression, b: Expression, letter: str) -> tuple[int, Expression] | None:
    """If `b` says for a number k + 1 what `a` says for k: k, and the same for `letter`."""
    at = set[int]()

    def both(a: Expression, b: Expression) -> Expression | None:
        if a == b:
            return a
        if isinstance(a, Index) and isinstance(b, Index):
            if not (a.of == b.of and a.then is b.then is None and isinstance(a.at, Number)):
                return None
            at.add(int(a.at.value))
            here = Name(letter, place=a.at.place)
            return replace(a, at=here) if b.at == Number(a.at.value + 1) else None
        if isinstance(a, Apply) and isinstance(b, Apply):
            head, arguments = both(a.head, b.head), all_of(a.arguments, b.arguments)
            if arguments is None or not isinstance(head, (Name, Index)):
                return None
            return replace(a, head=head, arguments=arguments)
        if isinstance(a, Unary) and isinstance(b, Unary) and a.sign == b.sign:
            of = both(a.of, b.of)
            return replace(a, of=of) if of else None
        if isinstance(a, Binary) and isinstance(b, Binary) and a.sign == b.sign:
            parts = all_of(a.parts, b.parts)
            return replace(a, parts=parts) if parts else None
        return None

    def all_of(a: Sequence[Expression], b: Sequence[Expression]) -> tuple[Expression, ...] | None:
        parts = [both(x, y) for x, y in zip(a, b)] if len(a) == len(b) else [None]
        return tuple(x for x in parts if x) if all(parts) else None

    of = both(a, b)
    return (at.pop(), of) if of and len(at) == 1 else None


__all__ = ["LETTERS", "Members", "all_folded", "all_plain", "folded", "numbers", "plain", "ranges"]
