"""A lower end for every decoder of a circuit that is too large for the sum over all patterns, from regions of its detectors.

A region is a set of detectors, for example those of a few checks in a few rounds. If the decoder is told every error that is not inside of a region, it can only
do better. The regions are independent then, and for each of them the best decoder is known: for a pattern of the detectors it takes the likelier value of the
observable. So the kernel adds up the smaller one of two probabilities over all patterns of one region at a time.

The rule for this is `Circuit.every_regions` in Lean. Python finds the numbers, and Lean checks all of them.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

import numpy as np

from ._model import Program, Unsupported
from ._syndromes import Flips, _shorter

MOST = 20
"""So many detectors in one region are practical. Each one more doubles the memory of Lean."""
_FINE = 28
"""The probabilities of the errors are whole numbers over ``2 ** 28``."""
_CLOSE = 1e-3
"""The end for Lean is lower by this part of it."""


@dataclass(frozen=True)
class Region:
    """Some detectors, and what every decoder loses with them.

    Attributes:
        detectors: Their numbers. Bit ``j + 1`` of an error is the detector ``detectors[j]``, and bit 0 is the observable.
        flips: The errors inside: the probability over ``2 ** 28``, and the bits that it flips.
    """

    detectors: tuple[int, ...]
    flips: tuple[tuple[int, int], ...]

    @cached_property
    def loses(self) -> float:
        """What every decoder loses here: the smaller one of both probabilities, added up over all patterns."""
        chance = np.zeros(2 << len(self.detectors))
        chance[0] = 1
        values = np.arange(len(chance))
        for q, e in self.flips:
            p = math.ldexp(q, -_FINE)
            chance = (1 - p) * chance + p * chance[values ^ e]
        return float(np.minimum(chance[::2], chance[1::2]).sum())

    @property
    def end(self) -> tuple[int, int]:
        """The number for Lean, and its unit."""
        if self.loses <= 0:
            return 0, 1
        unit = 10 ** (6 - math.floor(math.log10(self.loses)))
        return math.floor(self.loses * (1 - _CLOSE / 2) * unit), unit

    @property
    def sizes(self) -> tuple[int, int, int, int, int, int]:
        """The widths of the table in Lean. An entry loses at most one unit in the last place with each error."""
        n, entries = len(self.detectors), 2 << len(self.detectors)
        s = math.ceil(math.log2(max(len(self.flips), 1) * entries / (_CLOSE * self.loses / 10)))
        return n + 1, max(43, s + _FINE + 2), s, _FINE, 1, 1 << _FINE


@dataclass(frozen=True)
class Regions:
    """A lower end for every decoder, from regions without a common detector.

    Attributes:
        parts: The regions.
        flips: All errors, as independent flips.
        order: The numbers of all detectors: those of the first region first, and those of no region last.
    """

    parts: tuple[Region, ...]
    flips: Flips
    order: tuple[int, ...]

    @classmethod
    def of(
        cls, program: Program, den: int, regions: Iterable[Iterable[int]], table: bool = False
    ) -> Regions:
        """The end from these regions, for a circuit whose probabilities have the denominator `den`. Those where nothing is lost are left out.

        Lean goes through the errors of a circuit in the order of what they flip, and with `table` in the order of the circuit. See `last`. Each step is rounded, so
        the last digits of the flips depend on this.

        Raises:
            Unsupported: If a region has too many detectors, or if the circuit does not have one observable.
        """
        sets = [tuple(x) for x in regions]
        used = [d for x in sets for d in x]
        if len({*used}) < len(used):
            raise ValueError("two regions have a common detector")
        if max(map(len, sets), default=0) > MOST:
            raise Unsupported(f"a region can have {MOST} detectors at most")
        if len(program.observables) != 1:
            raise Unsupported("the regions are for one observable")
        order = (*used, *sorted({*range(len(program.detectors))} - {*used}))
        names = [0] * len(order) + [1]
        for j, d in enumerate(order):
            names[d] = 2 << j
        flips = _shorter(program, names, den, _FINE, exactly=not table)
        parts, first = [], 0
        for i, x in enumerate(sets):
            own = 1 | ((2 << len(x)) - 2) << first
            inside = sorted(e for e in flips.flips if e & own == e and (e > 1 or i == 0))
            parts.append(
                Region(x, tuple((flips.flips[e], e & 1 | (e >> first + 1) << 1) for e in inside))
            )
            first += len(x)
        if len(some := [x.detectors for x in parts if x.loses > 0]) < len(parts):
            return cls.of(program, den, some, table)
        return cls(tuple(parts), flips, order)

    @classmethod
    def search(cls, program: Program, den: int, most: int = MOST, table: bool = False) -> Regions:
        """Regions with at most `most` detectors that begin as single detectors and are joined where an error of two detectors is likely, the likeliest first.

        They are often good, but not the best ones. The detectors that are not connected with the observable are in no region.
        """
        n = len(program.detectors)
        flips = _shorter(program, [2 << d for d in range(n)] + [1], den, _FINE).flips
        ends = {e: [d for d in range(n) if e >> d + 1 & 1] for e in flips}
        side = {d for e, at in ends.items() if e & 1 for d in at}
        while more := {d for at in ends.values() if side & {*at} for d in at} - side:
            side |= more
        at = {d: {d} for d in side}
        for e in sorted(flips, key=lambda e: (-flips[e], e)):
            if len(ends[e]) == 2 and {*ends[e]} <= side:
                one, two = (at[d] for d in ends[e])
                if one is not two and len(one) + len(two) <= most:
                    one |= two
                    at.update(dict.fromkeys(two, one))
        found = {min(x): sorted(x) for x in at.values()}
        return cls.of(program, den, [found[d] for d in sorted(found)], table)

    @cached_property
    def bound(self) -> Fraction:
        """The lower end: what the regions lose together, with four digits."""
        kept = Fraction(1)
        for x in self.parts:
            kept *= 1 - 2 * Fraction(*x.end)
        exactly = (1 - Fraction(self.flips.loss, 1 << _FINE)) * (1 - kept) / 2
        if exactly <= 0:
            return Fraction(0)
        unit = Fraction(10) ** (3 - math.floor(math.log10(exactly)))
        return Fraction(math.floor(exactly * unit)) / unit

    def lean(self, circuit: str = "circuit", name: str = "lower") -> list[str]:
        """The theorem ``name``, about a circuit with this name, and what it needs. The file imports ``LerProof.Regions``."""
        return [*self.tables(), *self.last(circuit, name)]

    def tables(self) -> list[str]:
        """One theorem for each region. This is where the time and the memory go."""
        rows = []
        for i, x in enumerate(self.parts, 1):
            low, unit = x.end
            rows += [
                f"/-- The errors that flip only the detectors {_text(x.detectors)}, and their probabilities times 2 ^ {_FINE} -/",
                f"def flips{i} : LerProof.Syndromes.Kind := [{', '.join(f'({q}, {e})' for q, e in x.flips)}]",
                f"/-- Every decoder loses at least {low / unit:.4g} there. -/",
                f"theorem region{i} : LerProof.Syndromes.lost ⟨{', '.join(map(str, x.sizes))}⟩ {len(x.detectors)} flips{i} {low} {unit} = true := by decide +kernel",
            ]
        return rows

    def last(
        self, circuit: str = "circuit", name: str = "lower", space: str = "", table: str = ""
    ) -> list[str]:
        """The regions are in the circuit, and what they lose together. `space` stands before the names of `tables`, if these are in another namespace. If the
        circuit is `asCircuit` of a table, `table` has its unit, how many detectors there are, and its name. Then Lean needs less memory.
        """
        rows, first, proof = [], 0, "(.none _)"
        for i, x in enumerate(self.parts, 1):
            rows.append(f"⟨{first}, {space}flips{i}⟩")
            first += len(x.detectors)
        for i in range(len(self.parts), 0, -1):
            proof = f"(.more {space}region{i} {proof})"
        low = f"({self.bound.numerator} / {self.bound.denominator} : Rat)"
        holds, rule = (
            (f"Circuit.holdsTable {1 << _FINE} {table}", "regions_table")
            if table
            else (f"Syndromes.holds {1 << _FINE} {circuit}", "every_regions")
        )
        return [
            "/-- These errors are among those of the circuit. -/",
            f"theorem regions : LerProof.{holds} {self.flips.hints} {[*self.order]} [{', '.join(rows)}] {self.flips.loss} = true := by decide +kernel",
            "/-- How often every decoder gives another value than L(T), at least -/",
            f"theorem {name} (D : Nat → Option Nat) : {low} ≤ {circuit}.expect fun s l => LerProof.ind (D s ≠ some l) :=",
            f"  LerProof.Circuit.{rule} regions {proof} (by decide +kernel) D",
        ]


def _text(numbers: Sequence[int]) -> str:
    """``0 to 5, 9``"""
    runs: list[list[int]] = []
    for d in sorted(numbers):
        if runs and d == runs[-1][-1] + 1:
            runs[-1].append(d)
        else:
            runs.append([d])
    return ", ".join(f"{x[0]} to {x[-1]}" if len(x) > 1 else str(x[0]) for x in runs)
