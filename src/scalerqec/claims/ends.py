"""Rates as polynomials with fractions, and noise that is the same at every place, or that has one error at each place.

At each of ``n`` places one of ``m`` errors happens, each with the probability ``p/L``, or nothing. `places` finds this in the table of a
circuit. Everything here is exact.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property, reduce
from itertools import count
from math import comb, lcm
from operator import xor
from typing import TypeAlias

from ..language.expressions import Binary, Expression, Name, Number, Unary
from ..language.reader import RAISED
from ..language.source import LanguageError

Polynomial: TypeAlias = tuple[Fraction, ...]
"""The coefficients of 1, p, p², …"""

DEGREE = 24
"""How far `nonnegative` goes."""


def decimal(of: Expression) -> Expression:
    """``4.12·10⁻⁸`` and ``10⁻⁴`` as one number, and everything else as it is."""
    front: Expression = Number(1)
    back = of
    if isinstance(of, Binary) and of.sign == "·" and len(of.parts) == 2:
        front, back = of.parts
    if isinstance(back, Binary) and back.sign == "^" and back.parts[0] == Number(10):
        below = back.parts[1]
        if isinstance(front, Number) and isinstance(below, Number) and -400 < below.value < 0:
            return Number(front.value * Fraction(1, 10 ** int(-below.value)), place=of.place)
    return of


def ended(of: Expression) -> str:
    """How an end of ``ℙ[ … ]`` is printed: a decimal below 1/1000 is ``4.12·10⁻⁸``."""
    if not isinstance(of, Number) or not 0 < of.value < Fraction(1, 1000):
        return str(of)
    below = next(k for k in count(4) if of.value * 10**k >= 1)
    front, ten = of.value * 10**below, f"10⁻{str(below).translate(RAISED)}"
    return ten if front == 1 else f"{int(front) if front == int(front) else Number(front)}·{ten}"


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


def lowest(a: Sequence[int], low: int, high: int, whole: int) -> int:
    """A lower end for ``a₀ + a₁·u + a₂·u² + …`` times a power of `whole`, if ``low ≤ whole·u ≤ high``: `lowest` in LogicalQ/Polys.lean."""
    found, power_ = 0, 1
    for x in reversed(a):
        power_ *= whole
        found = x * power_ + (low if found >= 0 else high) * found
    return found


def cuts(a: Sequence[int], low: int, high: int, whole: int) -> list[int]:
    """Where to cut the range from `low` to `high`, so that `lowest` shows for each part that the polynomial is not negative."""
    if lowest(a, low, high, whole) >= 0:
        return [low, high]
    if high - low < 2:
        raise ValueError(f"the polynomial is negative at {low}/{whole}, or almost")
    middle = (low + high) // 2
    return cuts(a, low, middle, whole)[:-1] + cuts(a, middle, high, whole)


def both(a: Sequence[int], b: Sequence[int], most: Fraction) -> tuple[int, list[int], list[int]]:
    """``D, cuts, more``: up to some point `a` is not negative, and from there on to `most` it is `b`."""
    whole = most.denominator << 24
    high = int(most * whole)
    first, last = 0, high
    while last - first > 1:  # from where on is `b` not negative?
        middle = (first + last) // 2
        if lowest(b, middle, middle, whole) >= 0:
            last = middle
        else:
            first = middle
    rest = cuts(b, last, high, whole) if last < high else [high]
    return whole, cuts(a, 0, last, whole), rest


@dataclass(frozen=True)
class Places:
    """Noise that is the same at every place, or that has one error at each place with a probability of its own.

    Attributes:
        flips: For every place, what each of its errors flips: the bits 0, 1, … are the detectors, and those behind them
            the observables.
        parts: The probability of each error is ``p/parts``.
        detectors, observables: How many there are.
        shares: For noise that is not the same everywhere: the probability of the error at place ``i`` is ``shares[i]·p/parts``.
    """

    flips: tuple[tuple[int, ...], ...]
    parts: int
    detectors: int
    observables: int
    shares: tuple[int, ...] = ()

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

    @cached_property
    def logical(self) -> int:
        """The observables that errors at all places flip together, if there is one error at each and no detector is
        flipped. Otherwise 0.
        """
        together = reduce(xor, (x for (x, *_) in self.flips), 0)
        alone = self.errors == 1 and not together % (1 << self.detectors)
        return together >> self.detectors if alone else 0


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


def merged(
    rows: Sequence[Sequence[tuple[int, Expression, int]]],
    name: str,
    detectors: int,
    observables: int,
    several: bool = False,
) -> Places | str:
    """The same, if each place has a probability of its own: outcomes with the same effect are one error, with the sum of their
    probabilities. A place whose outcomes flip nothing is left out.

    Args:
        rows, name, detectors, observables: As for `places`.
        several: A place can have several errors, if they have the same probability, as after a gate on two qubits. They
            are in the order in which Lean finds them: from the last outcome to the first.
    """
    table: list[list[tuple[int, Fraction]]] = []
    for row in rows:
        table.append([])
        for v, of, n in row:
            constant, *rest = polynomial(of, name)
            if constant or len(rest) != 1:
                return f"the rate at each place is no part of {name}"
            table[-1].append((v, rest[0] / n))
    parts, flips, shares = lcm(*(x.denominator for row in table for _, x in row)), [], []
    for every in table:
        found: dict[int, Fraction] = {}
        for v, x in reversed(every):
            if v:
                found[v] = found.get(v, Fraction(0)) + x
        if len(found) > 1 and not several:
            return "the noise is not the same at every place"
        if len({*found.values()}) > 1:
            return "the errors at one place do not have the same probability"
        if found:
            flips.append((*found,))
            shares.append(int(next(iter(found.values())) * parts))
    if not flips:
        return "the noise does nothing"
    return Places(tuple(flips), parts, detectors, observables, tuple(shares))


__all__ = [
    "Places",
    "Polynomial",
    "at",
    "both",
    "merged",
    "nonnegative",
    "places",
    "plus",
    "polynomial",
    "power",
    "times",
]
