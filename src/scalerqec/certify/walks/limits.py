"""Limits for the price of the rivals of a window with several faults of its own.

A *rival* of a part of a walk is another list of faults that is at least as good for the rule.
:class:`.reach.Reach` has what all rivals between two places cost, for each pair of places. A
payment depends only on the form of the window, so there is one row for each form, with the largest
sum of all windows like that. The Lean structure is ``Book``; ``Blocks.barOk`` compares the rows with the
sums, and ``Book.levelsOk`` checks the limits for all numbers of levels.
"""

from __future__ import annotations

from collections.abc import Callable
from itertools import product

from .grid import Grid
from .numbers import lane, pack, up_div
from .reach import LEVEL, SPARE, Reach

POINTS = (32, 26, 25, 24, 18, 17, 16, 11, 10, 9, 8, 4, 3, 2, 1)
"""The numbers of points that an open window can have; others are rounded down to one of these."""


class Panel:
    """A table with three indices, packed in one number."""

    def __init__(
        self, kinds: int, ranks: int, columns: int, value: Callable[[int, int, int], int]
    ) -> None:
        self.kinds, self.ranks, self.columns = kinds, ranks, columns
        keys = product(range(kinds), range(ranks), range(columns))
        self.values = {key: value(*key) for key in keys}
        self.width = max(self.values.values()).bit_length() + 1

    @property
    def data(self) -> int:
        """All entries, the last index first."""
        return pack(self.width, self.values.values())


class Limits:
    """The limits for all windows of a grid."""

    ratio = 3
    """What a limit may grow by for each level."""
    offset, columns = SPARE, 54
    """The column of 0 points, and the number of columns."""

    def __init__(self, grid: Grid) -> None:
        self.grid, self.reach = grid, Reach(grid)
        self.rows = self._rows()
        """The sums by the number of missing points, for windows of each form: whether they start at
        the near side and stop at the far side, for how many rivals, and over how many levels.
        """
        self.by_level = Panel(3, 2, self.columns, self._level_entry)

    def _rows(self) -> dict[tuple[bool, bool, int, int], list[int]]:
        grid, reach = self.grid, self.reach
        out: dict[tuple[bool, bool, int, int], list[int]] = {}
        for y in range(grid.n + 1):
            for k, number in ((1, reach.all[y]), (2, reach.two(y))):
                for x in reach.starts:
                    rise = grid.level[y] - grid.level[x]
                    if rise < 0:
                        continue
                    form = (x == grid.near, y == grid.far, k, rise)
                    block, size = reach.block(number, x), reach.size[x]
                    here = [lane(reach.width, block, j) for j in range(size)]
                    row = out.setdefault(form, [])
                    row += [0] * (size - len(row))
                    row[:size] = map(max, row, here)
        return out

    def row(self, near: bool, far: bool, k: int, rise: int) -> int:
        """The sums of a form in one number."""
        return pack(self.reach.width, self.rows.get((near, far, k, rise), []))

    def bar(self, level: int, k: int) -> int:
        """The limits for all windows that stop on a level, as one number of :class:`Reach`."""
        grid, reach = self.grid, self.reach
        total = 0
        for x in reach.starts:
            if grid.level[x] <= level:
                row = self.row(x == grid.near, level == grid.top, k, level - grid.level[x])
                part = row & (1 << reach.width * reach.size[x]) - 1
                total |= part << reach.width * reach.first[x]
        return total

    def _level_entry(self, k: int, side: int, i: int) -> int:
        """The limit divided by the power of :attr:`ratio` for the levels, for all levels."""
        levels = range(self.grid.top + 1)
        return max(up_div(self.window(False, bool(side), k, j, i), self.ratio**j) for j in levels)

    def window(self, near: bool, far: bool, k: int, rise: int, i: int) -> int:
        """The limit for ``k`` rivals or more in a window over so many levels with ``i - offset``
        points or more.
        """
        row, missing = self.rows.get((near, far, k, rise), []), LEVEL * rise + SPARE + 1 - i
        return row[missing] if 0 <= missing < len(row) else 0
