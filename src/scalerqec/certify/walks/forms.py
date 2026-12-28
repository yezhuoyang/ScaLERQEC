"""What a window pays at a gap or along a run.

A *window* is a piece of a reading. While a walk is followed, a window is *open* with a state: how
many points its own faults have given, and which sideways edges are missing. The payment at the next
gap or run depends only on the state and on a few numbers, the *form* of the gap or of the run. So
there is one list of terms for each form and state. A term is the number of a row of the next door
and a factor. The Lean structures are ``Forms``, ``Form`` and ``Op``.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise
from typing import NamedTuple

from .doors import Doors, Lot, Stop
from .limits import POINTS, Limits
from .numbers import up_div
from .reach import MISSING, SIDEWAYS, UP

Terms = list[tuple[int, int]]
"""Rows of the next door with their factors."""


class Form(NamedTuple):
    """What the prices need to know of a gap."""

    near: bool
    far: bool
    starts: int
    stops: int
    """The number of places where a window can start and stop in the gap: 1 or 2."""
    need: int
    rise: int
    level: int
    """The level where the gap stops."""


class State(NamedTuple):
    """An open window. ``kind`` is ``fresh`` if it has no own fault yet, ``side`` if it started at
    the near side, and ``many`` otherwise.
    """

    kind: str
    near: bool
    points: int
    """The points, or for a fresh window the number of missing sideways edges."""

    @property
    def earned(self) -> int:
        """The points of the own faults."""
        return 0 if self.kind == "fresh" else self.points

    @property
    def missing(self) -> int:
        """The sideways edges that are missing so far."""
        return self.points if self.kind == "fresh" else 0

    @property
    def least(self) -> int:
        """A window with one own fault has another price for single rivals, so only two or more
        count.
        """
        return 2 if self.kind == "fresh" else 1


class Shape(NamedTuple):
    """The form of a run: which edges lead to the next level, and the level behind the first one."""

    ups: tuple[bool, ...]
    level: int


@dataclass
class GapRow:
    """The payments of a gap."""

    form: Form
    alone: int
    """For the window that is only this gap."""
    weight: int
    """The factor of the windows that start here, whose state is the row ``start``."""
    start: int
    steps: list[Terms]
    """For each state, first after a sideways fault and then after an up fault."""


@dataclass
class RunRow:
    """The payments of a run."""

    shape: Shape
    middle: Terms
    """For the windows that start in the run."""
    steps: list[Terms]
    """For each state."""


# the rows of a door for the reading that the next run belongs to: the walks themselves, their
# payments, the states, and one for each gap that stops at the door; for the other reading: the
# same, but two for each state, and one for each gap that starts at the door
ONE, TOTAL, FIRST = 0, 1, 2


class Forms:
    """The table with one entry for each form that occurs on a route."""

    def __init__(self, route: Doors, limits: Limits) -> None:
        self.grid, self.limits, self.fine = route.grid, limits, route.ruler.fine
        gaps: dict[Form, int] = {}
        runs: dict[Shape, int] = {}
        self.of: list[list[tuple[int, int]]] = []
        """For each fan of each door the numbers of the forms of its gap and of its runs."""
        for stop in route.stops:
            numbers = []
            for fan in stop.fans:
                form = self._form(stop, route.stops[fan.next])
                shape = self._shape(fan.lots[0])
                numbers.append(
                    (gaps.setdefault(form, len(gaps)), runs.setdefault(shape, len(runs)))
                )
            self.of.append(numbers)
        last = Form(False, True, 1, 1, 0, 0, self.grid.top)
        self.last = gaps.setdefault(last, len(gaps))
        """The gap at the far side."""
        self.states = self._states(list(gaps), list(runs))
        self.row = {s: i for i, s in enumerate(self.states)}
        self.gaps = [self._gap_row(form) for form in gaps]
        self.runs = [self._run_row(shape) for shape in runs]

    def _form(self, stop: Stop, to: Stop) -> Form:
        grid, x, y = self.grid, stop.door.place, to.door.place
        return Form(
            x == grid.near,
            y == grid.far,
            1 + (x != stop.door.back),
            1 + (y != to.door.ahead),
            grid.need(x, y),
            max(grid.level[y] - grid.level[x], 0),
            grid.level[y],
        )

    def _shape(self, lot: Lot) -> Shape:
        ups = tuple(self.grid.rises(arc) for arc in lot.arcs)
        return Shape(ups, self.grid.level[lot.arcs[0][2]] if len(ups) > 1 else 0)

    @staticmethod
    def _joint(up: bool, then: bool, level: int) -> Form:
        """The empty gap between two edges of a run."""
        return Form(False, False, 2 - up, 2 - then, 0, 0, level)

    def _states(self, gaps: list[Form], runs: list[Shape]) -> list[State]:
        """All states that can occur."""
        out = {State("fresh", False, 0), State("fresh", True, 0)}
        out |= {State("fresh", g.near, g.need) for g in gaps}
        todo = list(out)
        while todo:
            state = todo.pop()
            new = {self._next(state, up, g) for up in (False, True) for g in gaps}
            for ups, level in runs:
                after = state
                for up, then in pairwise(ups):
                    after = self._next(after, up, self._joint(up, then, level))
                    new.add(after)
                    level += then
            todo += new - out
            out |= new
        return sorted(out)

    def _column(self, points: int, missing: int) -> int:
        i = points + self.limits.offset - MISSING * missing
        if not 0 < i < self.limits.columns:
            raise ArithmeticError("the table with the limits for several rivals is too narrow")
        return i

    def _shut(self, state: State, up: bool, gap: Form) -> int:
        """What a window pays that ends in the gap, after one more own fault."""
        limits, k = self.limits, state.least
        i = self._column(state.earned + (UP if up else SIDEWAYS), state.missing + gap.need)
        if state.near:
            return gap.stops * limits.window(True, gap.far, k, gap.level, i)
        levels: int = limits.ratio ** (up + gap.rise)
        return gap.stops * limits.by_level.values[k, int(gap.far), i] * levels

    def _next(self, state: State, up: bool, gap: Form) -> State:
        """The state after one more own fault and the gap behind it."""
        missing = state.missing + gap.need
        points = max(state.earned + (UP if up else SIDEWAYS) - MISSING * missing, 0)
        points = next((k for k in POINTS if k <= points), 1)
        return State("side" if state.near else "many", state.near, points)

    def _factor(self, state: State, up: bool, gap: Form) -> int:
        """What the limits by levels have to be multiplied by."""
        return 1 if state.near else self.limits.ratio ** (up + gap.rise)

    def alone(self, gap: Form) -> int:
        """What the window pays that is only this gap."""
        i = self._column(0, gap.need)
        return gap.starts * gap.stops * self.limits.window(gap.near, gap.far, 2, gap.rise, i)

    def _weight(self, gap: Form) -> int:
        return 1 if gap.near else gap.starts * self.limits.ratio**gap.rise

    def own_row(self, state: State) -> int:
        """The row of a state for the reading that the next run belongs to."""
        return FIRST + self.row[state]

    def gap_row(self, state: State, up: bool) -> int:
        """The row of a state after one more own fault for the other reading."""
        return FIRST + 2 * self.row[state] + up

    def _rounded(self, terms: Terms) -> Terms:
        return [(i, up_div(c, 1 << self.grid.bits - self.fine)) for i, c in terms]

    def _gap_row(self, gap: Form) -> GapRow:
        steps = []
        for state in self.states:
            for up in (False, True):
                terms = [(ONE, self._shut(state, up, gap))]
                if not gap.far:
                    row = self.own_row(self._next(state, up, gap))
                    terms.append((row, self._factor(state, up, gap) * self.grid.unit))
                steps.append(self._rounded(terms))
        return GapRow(
            gap,
            self._rounded([(ONE, self.alone(gap))])[0][1],
            self._weight(gap) << self.fine,
            self.own_row(State("fresh", gap.near, gap.need)),
            steps,
        )

    def _along(self, state: State, ups: tuple[bool, ...], level: int, times: int) -> Terms:
        """What a window with this state pays along a run, ``times`` as often."""
        paid = 0
        for up, then in pairwise(ups):
            joint = self._joint(up, then, level)
            paid += times * self._shut(state, up, joint)
            times *= self._factor(state, up, joint)
            state, level = self._next(state, up, joint), level + then
        return [(ONE, paid), (self.gap_row(state, ups[-1]), times * self.grid.unit)]

    def _run_row(self, shape: Shape) -> RunRow:
        middle: Terms = []
        level = shape.level
        for i, (up, then) in enumerate(zip(shape.ups, shape.ups[1:])):
            joint = self._joint(up, then, level)
            level += then
            fresh = State("fresh", False, 0)
            middle.append((ONE, self.alone(joint)))
            middle += self._along(fresh, shape.ups[i + 1 :], level, self._weight(joint))
        steps = [self._rounded(self._along(s, shape.ups, shape.level, 1)) for s in self.states]
        return RunRow(shape, self._rounded(middle), steps)
