"""How likely it is that the first detectors do not fire and the others show one of some patterns, for every p.

The probability is the mean of the same products as in ``_spectrum``, with one more factor: for each set of detectors the number of these
patterns that have an even number of detectors in it, less that of the others. This is only another table at the start
(``LogicalQ.SpectrumEvents``). The digits of the sum are the first numbers Nₖ, as in ``_spectrum_curve``. Nothing of it is trusted.
"""

from __future__ import annotations

import functools
import operator
from dataclasses import dataclass

from . import _spectrum, _spectrum_curve
from ._kept import Table, _odd
from ._model import Unsupported


@dataclass(frozen=True)
class Event:
    """The steps and the numbers.

    Attributes:
        first: So many detectors do not fire.
        patterns: The patterns of the others: bit `w` says whether `w` is one.
        names: The slots at the start: each has the detectors that it stands for, as bits.
        back: For each of the last detectors, the slots that have it together.
        renamed: The patterns in the numbers of the slots.
        start: The table at the start.
        parts: The steps, in parts.
        deals: How the places of the circuit are sorted for the steps.
        digit: A digit has so many bits.
        modulus: The digits are found modulo 2^modulus.
        width: An entry of the table has so many bits.
        units: For each kind of places its rate ρ, in units of x, and how many there are.
        numbers: The first numbers N.
    """

    first: int
    patterns: int
    names: tuple[int, ...]
    back: tuple[int, ...]
    renamed: int
    start: int
    parts: tuple[tuple[_spectrum.Step, ...], ...]
    deals: tuple[int, ...]
    digit: int
    modulus: int
    width: int
    units: tuple[tuple[int, int], ...]
    numbers: tuple[int, ...]


def event_curve(
    table: Table, first: int, patterns: int, count: int = _spectrum_curve.NUMBERS
) -> Event:
    """The numbers of ℙ[ the first detectors do not fire, and the others show one of the patterns ].

    Args:
        table: The places of errors, with their shares. All detectors count, also one that stands for the observable.
        first: So many detectors do not fire.
        patterns: The patterns of the others: bit `w` says whether `w` is one.
        count: So many numbers are found.
    """
    last = range(first, table.detectors)
    plan = _spectrum._steps(table, _spectrum_curve.TOGETHER, last)
    if plan.slots > _spectrum.MOST:
        raise Unsupported(
            f"{plan.slots} sets of detectors are open at a time, and at most {_spectrum.MOST} are practical"
        )
    size = 1 << len(last)
    mixed = [_mix(plan.names, u) >> first for u in range(size)]
    renamed = sum(1 << u for u, w in enumerate(mixed) if patterns >> w & 1)
    some = [u for u in range(size) if renamed >> u & 1]
    signs = [sum(1 - 2 * _odd(u, w) for w in some) for u in range(size)]
    units = _spectrum_curve._units(table, True)
    numbers = _spectrum_curve._coefficients(plan.steps, count, signs)
    for rate, many in units:
        for _ in range(many):
            for k in range(1, count):
                numbers[k] += rate * numbers[k - 1]
    if min(numbers) < 0:
        raise AssertionError("a number is negative")
    digit = _spectrum_curve._digit(numbers, units)
    modulus, width = _spectrum_curve._sizes(plan.steps, digit, count)
    return Event(
        first,
        patterns,
        tuple(plan.names),
        tuple(plan.back),
        renamed,
        sum((x % (1 << modulus)) << (width * u) for u, x in enumerate(signs)),
        tuple(_spectrum._parts(plan.steps, width, len(last))),
        _spectrum._deals(plan.order),
        digit,
        modulus,
        width,
        units,
        tuple(numbers),
    )


def _mix(names: list[int], u: int) -> int:
    return functools.reduce(operator.xor, (a for i, a in enumerate(names) if u >> i & 1), 0)
