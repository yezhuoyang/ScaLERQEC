"""Both ends of a logical error rate, from promises and without a run of a decoder.

This is for noise that is the same at every place: at each of ``n`` places one of ``m`` errors happens, each with the
probability ``p/L``, or nothing. `Places` finds this in the table of a circuit. Then there are two rules:

- H-promise, an upper end: a decoder with the promise ``corrects(t)`` fails only if there are errors at more than ``t``
  places;
- H-twins, a lower end for every decoder: two errors with the same syndrome that differ in a logical operator. The decoder
  is wrong for one of them, whatever it answers. So it fails at least as often as the less likely one happens.

Everything here is exact: numbers are fractions, and a rate is a polynomial in ``p``. ``Twins.lean`` proves the rules.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from math import comb
from operator import xor
from typing import TypeAlias

from ..language.expressions import Binary, Expression, Name, Number, Unary
from ..language.source import LanguageError

Polynomial: TypeAlias = tuple[Fraction, ...]
"""The coefficients of 1, p, p², …"""

CASES = 100_000
"""So many cases are looked at one by one, at most."""
DEGREE = 24
"""How far `nonnegative` goes."""


def plus(a: Polynomial, b: Polynomial, times: int | Fraction = 1) -> Polynomial:
    """``a + times·b``."""
    size = max(len(a), len(b))
    left, right = ((*x, *[Fraction(0)] * (size - len(x))) for x in (a, b))
    return _short(tuple(x + times * y for x, y in zip(left, right, strict=True)))


def times(a: Polynomial, b: Polynomial) -> Polynomial:
    """``a·b``."""
    found = [Fraction(0)] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            found[i + j] += x * y
    return _short(tuple(found))


def _short(a: Polynomial) -> Polynomial:
    size = len(a)
    while size > 1 and not a[size - 1]:
        size -= 1
    return a[:size]


def power(a: Polynomial, n: int) -> Polynomial:
    """``a^n``."""
    return reduce(times, [a] * n, (Fraction(1),))


def at(a: Polynomial, x: Fraction) -> Fraction:
    """The value for this ``p``."""
    return reduce(lambda found, c: found * x + c, reversed(a), Fraction(0))


def polynomial(of: Expression, name: str) -> Polynomial:
    """An expression as a polynomial in the parameter with this name.

    Raises:
        LanguageError: If it is none.
    """
    if isinstance(of, Number):
        return (Fraction(of.value),)
    if isinstance(of, Name) and of.text == name:
        return (Fraction(0), Fraction(1))
    if isinstance(of, Unary) and of.sign == "−":
        return plus((Fraction(0),), polynomial(of.of, name), -1)
    if isinstance(of, Binary):
        first, *rest = of.parts
        found = polynomial(first, name)
        for part in rest:
            other = polynomial(part, name)
            if of.sign in ("+", "−"):
                found = plus(found, other, 1 if of.sign == "+" else -1)
            elif of.sign == "·":
                found = times(found, other)
            elif of.sign == "/" and len(other) == 1 and other[0]:
                found = times(found, (1 / other[0],))
            elif of.sign == "^" and len(other) == 1 and other[0].denominator == 1:
                n = int(other[0])
                if n < 0 and (len(found) > 1 or not found[0]) or abs(n) > 1000:
                    break
                found = power(found, n) if n >= 0 else (found[0] ** n,)
            else:
                break
        else:
            return found
    raise LanguageError(f"{of} is no polynomial in {name}", of.place)


def nonnegative(a: Polynomial, most: Fraction) -> list[Fraction] | None:
    """Numbers ``b ≥ 0`` with ``a(p) = Σ b[i]·pⁱ·(most − p)ⁿ⁻ⁱ``: a proof that ``a(p) ≥ 0`` for ``0 ≤ p ≤ most``. None if
    none is found, and for each polynomial that is negative somewhere.
    """
    size = len(a) - 1
    for n in range(size, max(size, DEGREE) + 1):
        # pʲ = Σ C(n − j, i − j)·pⁱ·(most − p)ⁿ⁻ⁱ / mostⁿ⁻ʲ
        found = [
            sum(
                (a[j] * comb(n - j, i - j) / most ** (n - j) for j in range(min(i, size) + 1)),
                Fraction(0),
            )
            for i in range(n + 1)
        ]
        if min(found) >= 0:
            return found
    return None


@dataclass(frozen=True)
class Twins:
    """Errors with the same syndrome. One case with errors at `few` places flips the observables `logical`, and `number` cases
    with errors at `more` places flip others.
    """

    syndrome: int
    logical: int
    few: int
    more: int
    number: int


@dataclass(frozen=True)
class Places:
    """Noise that is the same at every place.

    Attributes:
        flips: For every place, what each of its errors flips: the bits 0, 1, … are the detectors, and those behind them
            the observables.
        parts: The probability of each error is ``p/parts``.
        detectors, observables: How many there are.
    """

    flips: tuple[tuple[int, ...], ...]
    parts: int
    detectors: int
    observables: int

    @property
    def count(self) -> int:
        """The number of places."""
        return len(self.flips)

    @property
    def errors(self) -> int:
        """How many errors there are at each place."""
        return len(self.flips[0])

    @property
    def one(self) -> Polynomial:
        """The probability of an error at one place."""
        return (Fraction(0), Fraction(self.errors, self.parts))

    @property
    def none(self) -> Polynomial:
        """The probability that nothing happens at one place."""
        return plus((Fraction(1),), self.one, -1)

    def likely(self, k: int, number: int | None = None) -> Polynomial:
        """The probability of errors at just `k` places. With `number`, that of so many of these cases."""
        each = self.one if number is None else (Fraction(0), Fraction(1, self.parts))
        many = Fraction(comb(self.count, k) if number is None else number)
        return times((many,), times(power(each, k), power(self.none, self.count - k)))

    def more_than(self, k: int) -> Polynomial:
        """The probability of errors at more than `k` places: the upper end for a decoder that corrects `k`."""
        every = (self.likely(i) for i in range(k + 1, self.count + 1))
        return reduce(plus, every, (Fraction(0),))

    @cached_property
    def logical(self) -> int:
        """The observables that errors at all places flip together, if there is one error at each and no detector is
        flipped. Otherwise 0.
        """
        together = reduce(xor, (x for (x, *_) in self.flips), 0)
        alone = self.errors == 1 and not together % (1 << self.detectors)
        return together >> self.detectors if alone else 0

    @cached_property
    def cases(self) -> dict[int, dict[int, Counter[int]]] | None:
        """For every syndrome and every set of observables: how many cases have errors at 0, 1, 2, … places. None if there
        are too many cases.
        """
        if (self.errors + 1) ** self.count > CASES:
            return None
        found: dict[int, dict[int, Counter[int]]] = {}
        for k, v in self._cases():
            syndrome, logical = v % (1 << self.detectors), v >> self.detectors
            found.setdefault(syndrome, {}).setdefault(logical, Counter())[k] += 1
        return found

    def _cases(self) -> Iterator[tuple[int, int]]:
        """Every case: at how many places there is an error, and what they flip together."""
        found = [(0, 0)]
        for some in self.flips:
            found += [(k + 1, v ^ x) for x in some for k, v in found]
        yield from found

    @cached_property
    def twins(self) -> tuple[Twins, ...]:
        """For the syndromes at which this says most: the lightest case, and the lightest ones with another logical effect."""
        found = []
        for syndrome, classes in sorted((self.cases or {}).items()):
            few, logical = min((min(count), logical) for logical, count in classes.items())
            others = [count for other, count in classes.items() if other != logical]
            if others:
                more = min(map(min, others))
                found.append(Twins(syndrome, logical, few, more, sum(c[more] for c in others)))
        most = min((t.more for t in found), default=0)
        return tuple(t for t in found if t.more == most)

    @property
    def paired(self) -> Polynomial:
        """The lower end from `twins`, if each group is less likely than its lightest case."""
        every = (self.likely(t.more, t.number) for t in self.twins)
        return reduce(plus, every, (Fraction(0),))

    def fair(self, most: Fraction) -> bool:
        """Whether this is so for all ``p`` up to `most`."""
        return all(
            nonnegative(plus(self.likely(t.few, 1), self.likely(t.more, t.number), -1), most)
            is not None
            for t in self.twins
        )


def places(
    rows: Sequence[Sequence[tuple[int, Expression, int]]],
    name: str,
    detectors: int,
    observables: int,
) -> Places | str:
    """The noise of a table, or why it is not the same at every place.

    Args:
        rows: For each source of errors, the sets of outputs that it flips. Each has a probability, which is an expression
            divided by a number.
        name: The parameter.
        detectors, observables: How many outputs of each kind there are.
    """
    rates = {(polynomial(of, name), parts) for row in rows for _, of, parts in row}
    sizes = {len(row) for row in rows}
    if not rates:
        return "the noise does nothing"
    if len(sizes) > 1 or len(rates) > 1:
        return "the noise is not the same at every place"
    ((of, parts),) = rates
    if of != (Fraction(0), Fraction(1)):
        return f"the rate at each place is not {name}"
    return Places(tuple(tuple(v for v, _, _ in row) for row in rows), parts, detectors, observables)


__all__ = [
    "Places",
    "Polynomial",
    "Twins",
    "at",
    "nonnegative",
    "places",
    "plus",
    "polynomial",
    "power",
    "times",
]
