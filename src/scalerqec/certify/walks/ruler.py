"""The price of single rivals: one comparison of large numbers for all edges of the strip at once.

A fault on the edge ``a`` beats an own fault ``e`` between two gaps if the sideways edges that ``a``
needs more than ``e`` on both sides, 8 for each level that it misses, are at most a limit that
depends on ``a`` and ``e``. All terms are stored with one lane for each edge and direction. The Lean
structure is ``Ruler``.
"""

from __future__ import annotations

from .grid import Arc, Grid
from .numbers import fill, pack, remembered, up_div
from .reach import UP

Gap = tuple[int, int, int, int]
"""The places before and behind the start of a gap, then those behind and before its stop. A gap
between two up faults has twice the same place; a sideways fault can be used from both of its ends."""


class Ruler:
    """The distances from each place to each edge, and the prices of the edges.

    Args:
        grid: The strip.
        fine: The prices are multiples of ``2 ** -fine``, rounded up.
        wide: The bits of a lane.
    """

    def __init__(self, grid: Grid, fine: int, wide: int = 32) -> None:
        self.grid, self.fine, self.wide = grid, fine, wide
        self.full, m = (1 << wide) - 1, grid.m
        back = [(e, b, a) for e, (a, b) in enumerate(grid.ends[: grid.flats])]
        self.arcs: list[Arc] = [(e, *ends) for e, ends in enumerate(grid.ends)] + back
        self.size = len(self.arcs)
        self.ones = fill(wide, 1, self.size)
        self.top = self.ones << wide - 1

        def lanes(values: list[int]) -> int:
            return pack(wide, values)

        tails = [(0, 0, 0) if a[1] == grid.near else grid.places[a[1]] for a in self.arcs]
        heads = [(grid.top, 0, 0) if a[2] == grid.far else grid.places[a[2]] for a in self.arcs]
        unit = 1 << grid.bits - fine
        self.lifts = lanes([int(grid.flats <= i < m) for i in range(self.size)])
        self.keys = lanes([grid.key[a[0]] for a in self.arcs])
        self.cost = lanes([up_div(grid.price[a[0]], unit) for a in self.arcs])
        self.tails = [lanes([p[c] for p in tails]) for c in range(3)]
        self.heads = [lanes([p[c] for p in heads]) for c in range(3)]
        self.froms = [self._from(p) for p in grid.places] + [UP * self.ones, 0]
        self.tos = [self._to(p) for p in grid.places] + [0, UP * self.ones]

    def _at_most(self, x: int, y: int) -> int:
        """1 in each lane where ``x`` is at most ``y``."""
        return ((y | self.top) - x & self.top) >> self.wide - 1

    def _over(self, x: int, y: int) -> int:
        """``x - y`` in each lane, or 0 where this is negative."""
        mask = self.full * self._at_most(y, x)
        return (x & mask) - (y & mask)

    def least(self, first: int, *more: int) -> int:
        """The smallest number in each lane."""
        for x in more:
            less = self._at_most(first, x)
            first = (first & self.full * less) + (x & self.full * (self.ones - less))
        return first

    def _from(self, place: tuple[int, int, int]) -> int:
        """The sideways edges from a place to the tail of each edge; 8 for each level too low."""
        level, *at = (v * self.ones for v in place)
        total = UP * self._over(level, self.tails[0])
        for v, t in zip(at, self.tails[1:]):
            total += self._over(v, t) + self._over(t + level, self.tails[0] + v)
        return self.least(UP * self.ones, total)

    def _to(self, place: tuple[int, int, int]) -> int:
        """The sideways edges from the head of each edge to a place."""
        level, *at = (v * self.ones for v in place)
        total = UP * self._over(self.heads[0], level)
        for v, t in zip(at, self.heads[1:]):
            total += self._over(t, v) + self._over(v + self.heads[0], t + level)
        return self.least(UP * self.ones, total)

    @remembered
    def _from_either(self, x: int, y: int) -> int:
        return self.least(self.froms[x], self.froms[y])

    @remembered
    def _to_either(self, x: int, y: int) -> int:
        return self.least(self.tos[x], self.tos[y])

    def _inside(self, gap: Gap) -> int:
        """1 for each edge that fits into the gap and would spoil it."""
        most = self.grid.need(gap[0], gap[2]) * self.ones + self.lifts
        return self._at_most(self._from_either(*gap[:2]) + self._to_either(*gap[2:]), most)

    def early(self, gap: Gap) -> int:
        """What each edge needs from the start of the gap in front of an own fault."""
        spare = max(2 - self.grid.need(gap[0], gap[2]), 0)
        return self._from_either(*gap[:2]) + spare * self.ones + UP * self._inside(gap)

    def late(self, gap: Gap) -> int:
        """What each edge needs to the stop of the gap behind an own fault."""
        spare = max(1 - self.grid.need(gap[0], gap[2]), 0)
        return self._to_either(*gap[2:]) + spare * self.ones + UP * self._inside(gap)

    @remembered
    def limit(self, arc: Arc) -> int:
        """Up to which sum each edge beats the own fault. An up edge beats another one with the same
        needs only if its key is at least as large.
        """
        grid, (e, x, y) = self.grid, arc
        near = self._at_most(self.froms[x] + self.tos[y], grid.need(x, y) * self.ones + self.lifts)
        if grid.rises(arc):
            later = self._at_most(grid.key[e] * self.ones, self.keys)
            most = (2 * self.ones + later) & self.full * self.lifts
        else:
            most = 3 * self.ones + self.lifts
        return most & self.full * (self.ones - near)

    def _priced(self, flags: int) -> int:
        """The sum of the prices of the edges with the flag 1."""
        return (self.cost & self.full * flags) % self.full

    def joint(self, first: Arc, second: Arc) -> Gap:
        """The empty gap between two edges of a run."""
        (a, x, y), (b, _, z), flats = first, second, self.grid.flats
        return y, y if a >= flats else x, y, y if b >= flats else z

    @remembered
    def early_joint(self, first: Arc, second: Arc) -> int:
        """:meth:`early` for :meth:`joint`."""
        return self.early(self.joint(first, second))

    @remembered
    def late_joint(self, first: Arc, second: Arc) -> int:
        """:meth:`late` for :meth:`joint`."""
        return self.late(self.joint(first, second))

    def rivals(self, before: int, arc: Arc, behind: int) -> int:
        """The price of all single faults that beat an own fault, if ``before`` is :meth:`early` of
        the gap before it and ``behind`` is :meth:`late` of the gap behind it.
        """
        return self._priced(self._at_most(before + behind, self.limit(arc)))

    @remembered
    def quiet(self, gap: Gap) -> int:
        """The price of all edges that must not be faults, so that the gap is one."""
        flags, m = self._inside(gap), self.wide * self.grid.m
        return self._priced(flags & (1 << m) - 1 | flags >> m)
