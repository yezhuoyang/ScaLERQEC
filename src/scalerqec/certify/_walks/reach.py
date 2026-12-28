"""What all rivals between two places cost together, by their points.

A *rival* of a part of a walk is another list of faults that is at least as good for the rule. The
price of a list is the product of the probabilities of its faults. :class:`Reach` has for each start
and each stop the sum of the prices of all lists between them with some number of points or more. A
fault that leads to the next level gives 8 points, a sideways fault gives 1, and a sideways edge
that a gap needs costs 6. So a list from one level to another has a largest number of points, and
the sums are stored by how many points are *missing* to it.

The sums follow from each other. The last fault of a list ends somewhere, and what comes before it
is a list to the place where it starts. Both the gap behind the last fault and its points only change
the number of missing points, so they move the sums by some lanes. One number has the sums for all
starts, each with its own *block* of lanes, because the move is the same for all of them. The Lean
structure is ``Blocks``, which checks each number against the ones that it follows from.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from math import prod

from .grid import Arc, Grid
from .numbers import fill

UP, SIDEWAYS, MISSING = 8, 1, 6
"""The points of the two kinds of faults, and what a missing sideways edge costs."""

LEVEL = UP + SIDEWAYS
"""The most points that a list can have for each level."""

SPARE = 12
"""Windows have at least one point more than minus this number."""

Groups = list[tuple[int, list[int]]]
"""Places with the same number of missing points between them and a stop."""


class Reach:
    """The sums for all starts and stops of a grid, in units of ``2 ** -grid.bits``.

    There is one number for each place ``y`` where the lists stop. The lists with a fault are in
    ``low[y]`` if they have no sideways fault on the level of ``y``, and all of them in ``all[y]``.
    ``empty[y]`` is for the list without faults. ``last[y]`` is for the lists whose last fault ends
    at ``y``, ``twice[y]`` for those of them with two faults or more, and ``rising[y]`` for those
    that rise to ``y`` at the end.
    """

    def __init__(self, grid: Grid) -> None:
        self.grid = grid
        n, level = grid.n, grid.level
        self.sides: list[list[Arc]] = [[] for _ in range(n + 1)]
        self.ups: list[list[Arc]] = [[] for _ in range(n + 1)]
        """The sideways and the up edges that lead to a place."""
        for arcs in grid.outs:
            for arc in arcs:
                (self.ups if grid.rises(arc) else self.sides)[arc[2]].append(arc)
        self.shift = 17 + (grid.unit // max(grid.price)).bit_length()
        """The prices of the edges are multiples of ``2 ** -shift`` here."""
        self.rate = [(q >> grid.bits - self.shift) + 1 for q in grid.price]

        self.starts = [grid.near, *range(n)]
        self.size = {x: LEVEL * (grid.top - level[x]) + SPARE + 1 for x in self.starts}
        """The number of lanes for each start."""
        self.first: dict[int, int] = {}
        """The first lane of each start. There is an empty lane between two blocks."""
        self.lanes = 0
        for x in self.starts:
            self.first[x] = self.lanes
            self.lanes += self.size[x] + 1
        # no sum is larger than the price of all lists together
        arcs_at = (
            [a for y in range(n + 1) if level[y] == l for a in into[y]]
            for l in range(1, grid.top + 1)
            for into in (self.ups, self.sides)
        )
        most = prod(1 + sum(grid.price[e] for e, _, _ in arcs) / grid.unit for arcs in arcs_at)
        self.deep = grid.bits + int(most).bit_length() + 1
        """The bits of a sum."""
        weight = max(
            sum(self.rate[e] for e, _, _ in sides + ups) for sides, ups in zip(self.sides, self.ups)
        )
        self.width = self.deep + max(2 * weight, n + 2).bit_length()
        self.thin = min(self.deep, self.width - self.shift - 1)
        """The bits of the sums for the last faults."""
        self.masks = self._masks()
        self.under: list[Groups] = []
        """For each stop the places on lower levels, by their missing points."""
        self.beside: list[Groups] = []
        """The same for the places on its level."""
        self.rest: list[list[int]] = []
        """The places with more missing points than there are lanes."""
        for y in range(n + 1):
            self._sort(y)
        self._fill()

    def block(self, number: int, x: int) -> int:
        """The lanes of a start in a number."""
        return number >> self.width * self.first[x] & (1 << self.width * self.size[x]) - 1

    def _masks(self) -> list[int]:
        """For each number of lanes the lanes that stay in their block if they move so far."""
        w = self.width
        full = sum((1 << w * self.size[x]) - 1 << w * self.first[x] for x in self.starts)
        out = [full]
        for _ in range(LEVEL * self.grid.top + SPARE + 1):
            out.append(out[-1] & out[-1] >> w)
        return out

    def _sort(self, y: int) -> None:
        grid, level = self.grid, self.grid.level
        under: dict[int, list[int]] = {}
        beside: dict[int, list[int]] = {}
        rest = []
        for x in range(grid.n + 1):
            lost = MISSING * grid.need(x, y) + LEVEL * max(level[y] - level[x], 0)
            if lost >= len(self.masks):
                rest.append(x)
            else:
                (under if level[x] < level[y] else beside).setdefault(lost, []).append(x)
        self.under.append(sorted(under.items()))
        self.beside.append(sorted(beside.items()))
        self.rest.append(rest)

    def _move(self, number: int, lanes: int) -> int:
        """Each block moved by some lanes; what leaves its block is dropped."""
        return (number & self.masks[lanes]) << self.width * lanes

    def _gather(self, numbers: Sequence[int], groups: Iterable[tuple[int, list[int]]]) -> int:
        """The sum of the numbers of some places, each moved to the stop."""
        return sum(self._move(sum(numbers[x] for x in xs), lost) for lost, xs in groups)

    def _push(self, numbers: Sequence[int], arcs: Sequence[Arc]) -> int:
        """The sum of the numbers at the tails of some edges, times the prices of the edges."""
        return sum(self.rate[e] * numbers[tail] for e, tail, _ in arcs)

    def _fill(self) -> None:
        grid, w, shift = self.grid, self.width, self.shift
        n, level, near = grid.n, grid.level, grid.near
        self.low, self.all, self.empty = ([0] * (n + 2) for _ in range(3))
        self.last, self.twice, self.rising = ([0] * (n + 2) for _ in range(3))
        self.units = [0] * (n + 2)
        """For each start the unit in each of its lanes."""
        for x in self.starts:
            self.units[x] = fill(w, grid.unit, self.size[x]) << w * self.first[x]
        self.empty[near] = self.units[near]
        ones = fill(w, 1, self.lanes)
        spare, whole = ((1 << shift) - 1) * ones, ((1 << w - shift) - 1) * ones

        def rounded(number: int) -> int:
            return number + spare >> shift & whole

        for l in range(1, grid.top + 1):
            here = [y for y in range(n + 1) if level[y] == l]
            for y in here:
                empty = self._move(self._push(self.empty, self.ups[y]), 1)
                self.rising[y] = rounded(self._push(self.all, self.ups[y]) + empty)
                self.empty[y] = self._gather(self.units, self.under[y] + self.beside[y])
                self.empty[y] += self._move(self.units[near], LEVEL * l)
            for y in here:
                self.low[y] = self._gather(self.rising, self.beside[y])
                self.low[y] += self._gather(
                    self.last, ((lost - 1, xs) for lost, xs in self.under[y])
                )
            for y in here:
                sides, ups = self.sides[y], self.ups[y]
                more = self._push(self.low, sides) + self._move(self._push(self.all, ups), 1)
                empty = self._push(self.empty, sides) + self._move(self._push(self.empty, ups), 2)
                self.twice[y] = rounded(more)
                self.last[y] = rounded(more + empty)
            for y in here:
                self.all[y] = self._gather(self.last, self.under[y] + self.beside[y])

    def two(self, y: int) -> int:
        """The lists to ``y`` with two faults or more."""
        return self._gather(self.twice, self.under[y] + self.beside[y])
