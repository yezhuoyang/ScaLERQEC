"""How likely it is that no detector fires, for every p: both ends as polynomials.

If a place has an error with the probability ρ·x, the probability is

    ℙ = P₀·(N₀ + N₁·x + N₂·x² + …),    P₀ = Π (1 − ρ·x),

and every Nₖ is a natural number (``LogicalQ.Curve``). So the first of them are a lower end for every x, and one upper end at
the largest x gives a last number that is an upper end for all others together.

The sum of ``_spectrum`` with x = −2^b, modulo a power of 2, has the first numbers as its digits. This module finds the digits with
the same steps, and the kernel does them again (``LogicalQ.SpectrumDigits``). Nothing of it is trusted.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction

from . import _spectrum
from ._kept import Table
from ._model import Unsupported

NUMBERS = 7
"""So many numbers Nₖ are found. With 7, all others together are less than 10⁻⁴ of the sum for the circuits here."""
TOGETHER = 2
"""At most so many places are in one step: the factor of a step needs room in every entry."""

POWER = 1 << 24
"""The kernel has a quick way for 2^e up to this e."""

Decimal = tuple[int, int]
"""``(n, d)`` is n/10^d."""


@dataclass(frozen=True)
class Curve:
    """The steps, the digits and both ends.

    Attributes:
        unit: x is p/unit.
        largest: The ends are for p ≤ 1/largest.
        parts: The steps, in parts.
        deals: How the places of the circuit are sorted for the steps.
        slots: So many sets of detectors are open at a time.
        digit: A digit has so many bits.
        modulus: The digits are found modulo 2^modulus.
        width: An entry of the table has so many bits.
        units: For each kind of places its rate ρ, in units of x, and how many there are.
        numbers: The first numbers N.
        last: The last number, for all others together.
        top: An upper end at the largest p.
        low: The numbers of the lower end, for powers of p.
        high: Those of the upper end.
    """

    unit: int
    largest: int
    parts: tuple[tuple[_spectrum.Step, ...], ...]
    deals: tuple[int, ...]
    slots: int
    digit: int
    modulus: int
    width: int
    units: tuple[tuple[int, int], ...]
    numbers: tuple[int, ...]
    last: int
    top: Decimal
    low: tuple[Decimal, ...]
    high: tuple[Decimal, ...]

    @property
    def kinds(self) -> list[tuple[int, int, int]]:
        """For each kind of places its rate a·p/b as (a, b), and how many there are."""
        rates = [(Fraction(rate, self.unit), many) for rate, many in self.units]
        return [(r.numerator, r.denominator, many) for r, many in rates]

    @property
    def wide(self) -> bool:
        """Whether a half of a table that is cut has more bits than `POWER`. Lean needs `LogicalQ.SpectrumWide` then."""
        slots = most = 0
        for step in (step for part in self.parts for step in part):
            slots += {"grow": 1, "drop": -1, "cut": -1}.get(step[0], 0)
            if step[0] == "cut":
                most = max(most, slots)
        return self.width << most > POWER

    def at(self, p: Fraction, numbers: tuple[Decimal, ...]) -> Fraction:
        """One end at this p."""
        none = math.prod((1 - Fraction(rate, self.unit) * p) ** many for rate, many in self.units)
        return none * sum(
            (Fraction(n, 10**d) * p**k for k, (n, d) in enumerate(numbers)), Fraction()
        )

    def ends(self, p: Fraction, digits: int) -> tuple[Fraction, Fraction]:
        """Both ends at this p, rounded outward to so many digits after the point."""
        ten = 10**digits
        low, high = self.at(p, self.low), self.at(p, self.high)
        return Fraction(math.floor(low * ten), ten), Fraction(math.ceil(high * ten), ten)


@dataclass(frozen=True)
class Top:
    """An upper end for one p alone: the steps with their sorting as in `Curve`, and the number."""

    parts: tuple[tuple[_spectrum.Step, ...], ...]
    deals: tuple[int, ...]
    slots: int
    top: Decimal


def _factors(step: _spectrum.Step) -> list[int]:
    """Twice the share of the errors that flip an odd number, for each place: with x, the factor is 1 − this·x."""
    return [2 * _spectrum._hits(place, 1) for place in step[3]]


def _repeated(width: int, value: int, size: int) -> int:
    """This value in each of 2^size entries."""
    for i in range(size):
        value |= value << (width << i)
    return value


def _odd(width: int, size: int, bit: int) -> int:
    """All bits of the entries whose number has this bit."""
    ones = ((1 << (width << bit)) - 1) << (width << bit)
    return _repeated(width << (bit + 1), ones, size - bit - 1)


def _coefficients(
    steps: list[_spectrum.Step], count: int, start: Sequence[int] = (1,)
) -> list[int]:
    """The first coefficients of the sum as a polynomial in x. One number holds the polynomials of all entries. `start` is the table before the first step."""
    halves = sum(step[0] in ("drop", "next") for step in steps)
    factors = [_factors(step) for step in steps if step[0] == "times"]
    all_ = sum(map(sum, factors))
    largest = max(map(abs, start))
    # a digit can be negative
    digit = max((largest * all_**k // math.factorial(k)).bit_length() for k in range(count)) + 1
    kept = digit * count + halves
    base = 1 << digit
    products = [math.prod(1 + f * base for f in some) for some in factors]
    width = kept + max(x.bit_length() for x in products) + 1
    ones = [_repeated(width, (1 << kept) - 1, size) for size in range(1)]

    def cut(table: int, size: int) -> int:
        while len(ones) <= size:
            ones.append(_repeated(width, (1 << kept) - 1, len(ones)))
        return table & ones[size]

    size, at = len(start).bit_length() - 1, iter(products)
    table = sum((x % (1 << kept)) << (width * u) for u, x in enumerate(start))
    for step in steps:
        if step[0] == "grow":
            table, size = table + (table << (width << size)), size + 1
        elif step[0] == "cut":
            size -= 1
            table &= (1 << (width << size)) - 1
        elif step[0] == "drop":
            size -= 1
            table = cut(table + (table >> (width << size)), size)
        elif step[0] == "next":
            far = width << step[1]
            up = _odd(width, size, step[1])
            table = cut(table + ((table & up) >> far) + ((table & (up >> far)) << far), size)
        else:
            some = 0
            for gen in step[2]:
                one = 0
                for bit in gen:
                    one ^= _odd(width, size, bit)
                some |= one
            part = table & some
            table = (table ^ part) + cut(part * next(at), size)
    if size or table % (1 << halves):
        raise AssertionError("the steps do not end in one entry")
    table >>= halves
    out = []
    for k in range(count):
        x = (table + base // 2) % base - base // 2
        out.append((-1) ** k * x)
        table = (table - x) >> digit
    return out


def _units(table: Table, exact: bool = False) -> tuple[tuple[int, int], ...]:
    """The kinds of places: each place has the smallest whole rate that is enough for its errors that flip a detector, or just the rate of these errors."""
    seen = [row for row in table.rows if any(flips for flips, _ in row)]
    rates = [sum(share for flips, share in row if flips) for row in seen]
    if exact:
        return tuple(sorted(Counter(rates).items()))
    whole = sorted({sum(share for _, share in row) for row in seen})
    return tuple(sorted(Counter(next(k for k in whole if k >= r) for r in rates).items()))


def _rounded(value: Fraction, digits: int, up: bool) -> Decimal:
    """So many digits of a number, rounded down or up."""
    if not value:
        return 0, 0
    after = digits - 1 - math.floor(math.log10(value))
    ten = Fraction(10) ** after
    number = math.ceil(value * ten) if up else math.floor(value * ten)
    while after > 0 and number % 10 == 0:
        number, after = number // 10, after - 1
    return (number, after) if after >= 0 else (number * 10**-after, 0)


def _sorted(table: Table) -> tuple[list[_spectrum.Step], int, list[int]]:
    """The steps for this table, how many sets are open at a time, and the order of the places."""
    plan = _spectrum._steps(table, TOGETHER)
    if plan.slots > _spectrum.MOST:
        raise Unsupported(
            f"{plan.slots} sets of detectors are open at a time, and at most {_spectrum.MOST} are practical"
        )
    return plan.steps, plan.slots, plan.order


def _top(steps: list[_spectrum.Step]) -> Decimal:
    """An upper end for the value at the largest p."""
    lost = Fraction(2 * len(steps) + 2, 1 << _spectrum.BITS) + Fraction(1, 10**13)
    top = math.ceil((Fraction(_spectrum._sum(steps)) + lost) * 10**11), 11
    while top[0] % 10 == 0:
        top = top[0] // 10, top[1] - 1
    return top


def kept_top(table: Table) -> Top:
    """An upper end of ℙ[ no detector fires ] for this table alone."""
    steps, slots, order = _sorted(_spectrum.only_detectors(table))
    parts = _spectrum._parts(steps, _spectrum.WIDTH)
    return Top(tuple(parts), _spectrum._deals(order), slots, _top(steps))


def kept_curve(
    table: Table, unit: int, count: int = NUMBERS, digits: int = 6, exact: bool = False
) -> Curve:
    """The steps and both ends of ℙ[ no detector fires ] for every p up to unit/denominator.

    Args:
        table: The places of errors, with their shares of 1/denominator at the largest p.
        unit: The shares are parts of p/unit.
        count: So many numbers N are found.
        digits: The numbers of both ends have so many digits.
        exact: P₀ is the probability that no error flips a detector. Otherwise it can be a little less, with fewer kinds of places.
    """
    if table.denominator % unit:
        raise ValueError("the largest p has to be 1/n")
    table = _spectrum.only_detectors(table)
    steps, slots, order = _sorted(table)
    units, X = _units(table, exact), table.denominator
    # ℙ / P₀
    numbers = _coefficients(steps, count)
    for rate, many in units:
        for _ in range(many):
            for k in range(1, count):
                numbers[k] += rate * numbers[k - 1]
    if min(numbers) < 0:
        raise AssertionError("a number is negative")
    # the value at the largest p, and what is left there for the last number
    top = _top(steps)
    digit, last, low, high = _ends(numbers, units, top, unit, X, digits)
    modulus, width = _sizes(steps, digit, count)
    return Curve(
        unit,
        X // unit,
        tuple(_spectrum._parts(steps, width)),
        _spectrum._deals(order),
        slots,
        digit,
        modulus,
        width,
        units,
        tuple(numbers),
        last,
        top,
        low,
        high,
    )


def _sizes(steps: list[_spectrum.Step], digit: int, count: int) -> tuple[int, int]:
    """How many bits of an entry count, and how many it has."""
    modulus = sum(step[0] in ("drop", "next") for step in steps) + digit * count
    room = max(
        math.prod(1 + f * (1 << digit) for f in _factors(step)).bit_length()
        for step in steps
        if step[0] == "times"
    )
    return modulus, modulus + room + 1


def with_units(of: Curve, units: tuple[tuple[int, int], ...], digits: int = 6) -> Curve:
    """The same probability with another P₀, where each place has a rate that is not smaller."""
    numbers = [*of.numbers]
    for places, more in ((of.units, False), (units, True)):
        for rate, many in places:
            for _ in range(many):
                # divided by 1 − rate·x, or times it
                for k in range(1, len(numbers)) if more else range(len(numbers) - 1, 0, -1):
                    numbers[k] += (rate if more else -rate) * numbers[k - 1]
    if min(numbers) < 0:
        raise AssertionError("a number is negative")
    digit, last, low, high = _ends(numbers, units, of.top, of.unit, of.unit * of.largest, digits)
    return replace(
        of, units=units, numbers=tuple(numbers), digit=digit, last=last, low=low, high=high
    )


def _digit(numbers: list[int], units: tuple[tuple[int, int], ...]) -> int:
    """So many bits are enough for each of these numbers."""
    all_ = sum(rate * many for rate, many in units) + 1
    return max((all_ ** (len(numbers) - 1)).bit_length(), max(numbers).bit_length()) + 1


def _ends(
    numbers: list[int],
    units: tuple[tuple[int, int], ...],
    top: Decimal,
    unit: int,
    X: int,
    digits: int,
) -> tuple[int, int, tuple[Decimal, ...], tuple[Decimal, ...]]:
    """How many bits a digit needs, the last number, and the numbers of both ends."""
    count, digit = len(numbers), _digit(numbers, units)
    none = math.prod((1 - Fraction(rate, X)) ** many for rate, many in units)
    known = sum(Fraction(n, X**k) for k, n in enumerate(numbers))
    last = math.ceil((Fraction(top[0], 10 ** top[1]) / none - known) * X**count)
    scaled = [Fraction(n, unit**k) for k, n in enumerate([*numbers, last])]
    low = tuple(_rounded(x, digits, False) for x in scaled[:-1])
    return digit, last, low, tuple(_rounded(x, digits, True) for x in scaled)
