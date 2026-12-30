"""The form `Curved` for noise with several rates, such as SI1000: 5·p before a measurement, 2·p after a reset, p/10 for an idle qubit.

Both ends have the probability of no error as a factor, with each rate in its place:

    ℙ[ c ≠ L ] = (1 − p/15)⁸⁴·(1 − 4·p/5)⁴⁸·(1 − 5·p)²¹·…·(N₂·p² + N₃·p³ + …),    all Nₖ ≥ 0

The kernel counts as for `Curved`, with the largest rate as the unit at each place: it finds the first numbers C of Σ Cₖ·xᵏ·(1 − m·x)ⁿ⁻ᵏ. The numbers N follow from
them, and one equation with large numbers shows it (``LogicalQ.RangeKinds``). So a rate that is only here and there larger than p costs nothing.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property

from ...certify import _spectrum_curve
from .curved import Curved
from .share import none_text, sum_text

ENOUGH = Fraction(5, 4)
"""If both ends are so close to each other at the largest p, no more terms are counted."""


@dataclass(frozen=True)
class CurvedKinds(Curved):
    """The assertion of `Curved`, if the places have several rates."""

    @property
    def needs(self) -> Sequence[str]:
        """The rule for these ends is in a module of its own."""
        return ("LogicalQ.RangeKinds", *super().needs)

    def shorter(self) -> CurvedKinds:
        """The same with as few terms as are enough. The kernel then needs less time and less memory."""
        for terms in range(2, self.terms):
            of = replace(self, terms=terms)
            of.__dict__["counts"] = tuple(x[: terms + 1] for x in self.counts)
            low, high = (of.at(end, self.top) for end in of.series)
            if 0 < high <= ENOUGH * low:
                return of
        return self

    # The probability of no error

    @cached_property
    def units(self) -> tuple[tuple[int, int], ...]:
        """For each rate of a place, in units of p/one, how many places have it. Only what counts for L is looked at."""
        return tuple(sorted(Counter(sum(flips.values()) for _, flips in self.rows).items()))

    @property
    def kinds(self) -> list[tuple[int, int, int]]:
        """The same as (a, b, how many), for the rate a·p/b."""
        some = ((Fraction(rate, self.one), many) for rate, many in self.units)
        return [(x.numerator, x.denominator, many) for x, many in some]

    # The numbers

    @cached_property
    def numbers(self) -> tuple[list[int], list[int]]:
        """N₀, N₁, … in units of (p/one)ᵏ, for the lower end and for the upper one."""
        n = len(self.rows)
        out = []
        for counts in self.counts:
            found = [
                sum(
                    c * math.comb(n - k, i - k) * (-self.full) ** (i - k)
                    for k, c in enumerate(counts[: i + 1])
                )
                for i in range(len(counts))
            ]
            for rate, many in self.units:
                for _ in range(many):
                    for i in range(1, len(found)):
                        found[i] += rate * found[i - 1]
            if min(found) < 0:
                raise AssertionError("a number is negative")
            out.append(found)
        return out[0], out[1]

    @cached_property
    def last(self) -> tuple[int, int]:
        """P and K: the last number of the upper end stands for all others. It is large enough for ℙ ≤ 1 at p = 1/P."""
        upper, found = self.numbers[1], []
        for P in range(self.full // self.one + 1, int(1 / self.top) + 1):
            X = self.one * P
            none = math.prod(Fraction(X - rate, X) ** many for rate, many in self.units)
            rest = 1 / none - sum(Fraction(x, X**k) for k, x in enumerate(upper))
            found.append((max(0, math.ceil(rest * X ** len(upper))), P))
        if not found:
            raise ValueError(
                f"up to p = {self.top} an error can be sure at some place: take a smaller `up_to`"
            )
        K, P = min(found)
        return P, K

    @cached_property
    def series(self) -> tuple[list[tuple[int, int]], list[tuple[int, int]]]:
        """The numbers of both ends for p⁰, p¹, …, as (n, d) for n/10^d."""
        low, high = self.numbers
        every = [Fraction(x, self.one**k) for k, x in enumerate([*high, self.last[1]])]
        return (
            [
                _spectrum_curve._rounded(Fraction(x, self.one**k), 6, False)
                for k, x in enumerate(low)
            ],
            [_spectrum_curve._rounded(x, 6, True) for x in every],
        )

    def at(self, end: list[tuple[int, int]], p: Fraction) -> Fraction:
        """The value of an end."""
        out = sum((Fraction(n, 10**d) * p**k for k, (n, d) in enumerate(end)), Fraction(0))
        for rate, many in self.units:
            out *= (1 - Fraction(rate, self.one) * p) ** many
        return out

    # The text

    def _formula(self, end: list[tuple[int, int]]) -> str:
        return f"{none_text(self.kinds)}·({sum_text(end)})"

    @property
    def _first_of_all(self) -> list[str]:
        low, high = self.series
        return [
            "/-- How many places have an error with the probability a·p/b that counts for L: `(a, b, how many)` -/",
            f"abbrev kinds : List (ℕ × ℕ × ℕ) := {self.kinds}",
            "/-- The numbers of both ends. `(n, d)` is n/10ᵈ. -/",
            f"abbrev lower : List (ℕ × ℕ) := {low}",
            f"abbrev upper : List (ℕ × ℕ) := {high}",
        ]

    def _series(self, which: int) -> str:
        return f'.curve "p" kinds {("lower", "upper")[which]}'

    # The proof

    @property
    def _weight(self) -> int:
        return self.full

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        first, facts, proofs = super()._sum
        n, (low, high), (P, K) = len(self.rows), self.numbers, self.last
        digit = max(_spectrum_curve._digit(x, self.units) for x in self.numbers)
        kernel = "by decide +kernel"
        looked = f"Noise.Spectrum.seen (Digits.looked {self.side} {self.graph.detectors} shares)"
        return (
            first,
            [
                *facts,
                f"/-- The same rates in the unit p/{self.one} -/",
                f"def units : List (ℕ × ℕ) := {[*self.units]}",
                "/-- The first numbers Nₖ of ℙ = P₀(p)·Σ Nₖ·pᵏ, for the lower end and for the upper one -/",
                f"def least : List ℕ := {low}",
                f"def most : List ℕ := {high}",
            ],
            [
                *proofs,
                f"theorem tallied : Noise.Spectrum.tally units (({looked}).map (Noise.Spectrum.kindOf (units.map (·.1)))) = true := {kernel}",
                f"theorem series_every : Digits.seriesOf {digit} {self.full} {n} units every least = true := {kernel}",
                f"theorem series_some : Digits.seriesOf {digit} {self.full} {n} units some most = true := {kernel}",
                f"theorem closed : Digits.closes {self.one} {P} 1 {self.top.denominator} kinds units least most {K} lower upper = true := {kernel}",
            ],
        )

    @property
    def _both(self) -> list[str]:
        return [
            f"  S.counted_kinds {len(self.rows)} counted rfl rfl fitted_most ranged rfl small (by decide) (by decide) (by decide) (fun _ _ => by norm_num [S, Rate.at])",
            "    (fun V' made => ⟨here V' made.2.1, made.2.2 \"p\" (by decide)⟩) (here V h) tallied series_every series_some closed",
        ]

    @property
    def _point(self) -> str:
        kernel = "(by decide +kernel)"
        return f".point_kinds (L := {self.one}) units rfl rfl {kernel} {kernel} {kernel}"


__all__: Sequence[str] = ["CurvedKinds"]
