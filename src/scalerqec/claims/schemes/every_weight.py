"""The theorem of `memory_curve` for many weights at once: what an edge weighs is only known to be in a range.

PyMatching takes the logarithms of the rates of the edges as weights, and rounds them to whole numbers. So its weights are others for each p.
`MemoryCurve.covers` calculates for one circuit whether they are all in the ranges of this theorem.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import NamedTuple

from ...certify._curves import RateCurve, surface_memory
from .every_round import EveryRound, _between


class Ranges(NamedTuple):
    """What the edges of the graph weigh, all times one factor, and with what Lean counts for them.

    Attributes:
        across, level, time, side: The least and the largest weight of an edge that leads from a check to one of another level, to another check of its
            level, to the same check of the next round, and to a side.
        main, flat: What a way through the graph weighs at least: see `Weights` in Lean.
        shrink: For each unit of weight, the ways with more errors count so many times less.
        spare: So much is left of the weight of the other errors in each set of the lower end: `j` in `Meets` in Lean.
    """

    across: tuple[int, int]
    level: tuple[int, int]
    time: tuple[int, int]
    side: tuple[int, int]
    main: tuple[tuple[int, int], ...]
    flat: tuple[tuple[int, int], ...]
    shrink: tuple[int, int]
    spare: int

    def __str__(self) -> str:
        across, level, time, side = (f"{a} to {b}" for a, b in self[:4])
        return f"{across} from a level to the next one, {level} in a level, {time} in time, and {side} if it flips one bit alone"


_KNOWN: dict[int, tuple[Ranges, dict[str, object]]] = {
    3: (
        Ranges(
            *((11, 15), (11, 16), (10, 12), (9, 13)),
            main=((-11, 0), (0, -11), (1, -11), (1, 0), (-10, 11), (-11, 11)),
            flat=((-11, 0), (0, -11), (11, -11)),
            shrink=(52, 60),
            spare=10,
        ),
        {
            "limit": Fraction(1, 1000),
            "coefficients": (Fraction(1_688), Fraction(455_100)),
            "leaving": (Fraction(2_035), Fraction(789_300), Fraction(202_600_000)),
            "sets": (Fraction("235.1"), Fraction("328.2")),
            "reach": (12, 12, 13),
        },
    ),
    5: (
        Ranges(
            *((14, 17), (14, 19), (13, 15), (12, 16)),
            main=((-14, 0), (0, -14), (1, -14), (1, 0), (-13, 14), (-14, 14)),
            flat=((-14, 0), (0, -14), (14, -14)),
            shrink=(54, 60),
            spare=9,
        ),
        {
            "limit": Fraction(1, 10000),
            "coefficients": (Fraction(260_200), Fraction(176_200_000)),
            "leaving": (Fraction(462_100), Fraction(412_300_000), Fraction(255_400_000_000)),
            "sets": (Fraction(17_630), Fraction(33_910)),
            "reach": (12, 12, 12),
        },
    ),
}
"""The ranges and the numbers of both ends for each distance. They were found by a search, and Lean checks them."""


def near(distance: int) -> RateCurve:
    """The numbers of both ends for this distance. The lower end for every decoder is that of `surface_memory`."""
    if distance not in _KNOWN:
        known = " and ".join(map(str, _KNOWN))
        raise KeyError(f"there are no such numbers for distance {distance}, only for {known}")
    return replace(surface_memory(distance), weights="near", others=(), **_KNOWN[distance][1])  # type: ignore[arg-type]


class EveryWeight(EveryRound):
    """Both ends of ℙ[ c ≠ L ] as formulas of n and p, for all weights in some ranges."""

    _said, _by = "saidNear low slack", ("holds_weights", "edges_odd counts.odd")
    _needs = ("BridgeNearCounts",)
    _counts_need = ("LerProof.EveryCertain", "LogicalQ.NearCurve")
    _what = "CountsNear low slack"

    @property
    def _slack(self) -> int:
        """How far the weights at a side are from the middle one."""
        return (self.ranges.side[1] - self.ranges.side[0]) // 2

    @property
    def _odd(self) -> list[str]:
        return ["by decide +kernel"] * 5

    @property
    def ranges(self) -> Ranges:
        """What the edges weigh."""
        return _KNOWN[self.distance][0]

    @property
    def _weigh(self) -> str:
        return (
            f"its weights can be any numbers in these ranges, all times one factor: {self.ranges}"
        )

    def covers(self, weights: Iterable[tuple[str, int]]) -> bool:
        """Whether the theorem is about a decoder with these weights. Each edge has its kind, one of ``across``, ``side``, ``level`` and ``time``."""
        return _between(weights, lambda kind: getattr(self.ranges, kind))

    @property
    def _weights(self) -> list[str]:
        return [
            "  its weights can be any numbers in these ranges, all times one factor:",
            f"  {self.ranges}",
        ]

    @property
    def _table(self) -> str:  # type: ignore[override]
        """The largest weights, and the middle one of an edge that leads to a side."""
        of = self.ranges
        mid = [of.across[1]] * 4 + [of.time[1], of.level[1]]
        return (
            f"{{ mid := {mid}, side := {sum(of.side) // 2}, level := {of.across[0]}, time := {of.time[0]}, "
            f"main := {[*of.main]}, flat := {[*of.flat]} }}"
        )

    def _holds(self, at: str = "") -> str:
        return f"{at}every.HoldsForWeights {at}low {at}slack k"

    @property
    def _data(self) -> list[str]:
        of, lines = self.ranges, super()._data
        at = next(i for i, x in enumerate(lines) if x.startswith("-- This is the theorem"))
        low = [of.across[0]] * 4 + [of.time[0], of.level[0]]
        return [
            *lines[:at],
            "/-- The least weights, and how far the weights at a side are from the middle one -/",
            f"def low : List ℕ := {low}",
            f"def slack : ℕ := {self._slack}",
            *lines[at:],
        ]

    @property
    def _reached(self) -> tuple[str, int]:
        (num, den), (errors, turns, layers) = self.ranges.shrink, self.curve.reach
        reach = f"{{ num := {num}, den := {den}, errors := {errors}, turns := {turns}, layers := {layers} }}"
        return reach, self.ranges.spare

    @property
    def _names(self) -> tuple[str, str, str]:  # type: ignore[override]
        return "CountedNear", "FewerNear", f" {2 * self._slack}"


__all__: Sequence[str] = ["EveryWeight", "Ranges", "near"]
