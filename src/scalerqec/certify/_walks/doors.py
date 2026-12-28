"""The walks of the lower end as ways through a list of doors.

A walk crosses the strip in *runs* of at most three edges, which belong in turn to the first and to
the second of two readings; what lies between two runs of a reading is a gap of the other one. A
*door* is what the next run has to know: the place, the places before and behind it that decide how
the gap there is counted, and for how many runs no sideways edge may be used.

The two shares of a walk differ by a factor that is a product over its runs. It is kept in *lanes*,
powers of ``ratio``; the weight of a run is split between two lanes next to each other. The Lean
structures are ``Route``, ``Stop``, ``Fan`` and ``Lot``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from math import floor, log
from typing import NamedTuple

from .._model import Unsupported
from .grid import Arc, Grid
from .numbers import remembered, up_div
from .ruler import Gap, Ruler

LONGEST = 3
"""The largest number of edges of a run."""

_SAFE = 1 - 1e-12  # the weights are computed with floating-point numbers and then rounded down


class Door(NamedTuple):
    """Where a run stops, and what it leaves to the next one."""

    place: int
    back: int
    """The place from which a gap that starts here may also be counted: the tail of a sideways edge
    that ends here, otherwise the place itself."""
    ahead: int
    """The same for a gap that stops here: the head of a sideways edge that starts here."""
    hold: int
    """For so many runs no sideways edge may be used."""
    held: Arc | None = None
    """The first edge of the next run, if its mark is already chosen, see :mod:`.shares`."""


@dataclass
class Pick:
    """A choice of the marks for the edges of a run, see :mod:`.shares`."""

    marks: tuple[int, ...]
    """The marks of the edges, without the first one if the door asks for it."""
    other: int | None
    """The partner of the mark with an event."""
    own: int
    gap: int
    """The shares for the part of the run and for the other part."""
    link: int = 0
    """The number of the mark with an event among those that choose a partner."""
    kind: int = 0
    """The number of the class of the gap among those of the crew."""
    x: float = 0.0
    y: float = 0.0
    """The weights in the two lanes."""
    low: int = 0
    high: int = 0
    """The same as whole numbers."""
    source: int = 0
    """Its number in the search."""

    @property
    def code(self) -> int:
        """A number for the order of the choices for a run."""
        out = 1
        for m in (*self.marks, 0, *([] if self.other is None else [self.other])):
            out = (out << 20) + m
        return out


@dataclass
class Lot:
    """A run between two doors."""

    arcs: tuple[Arc, ...]
    own: int = 0
    """The normalisation of the gaps inside the run."""
    turn: int = 0
    """The lane to which the weight ``low`` moves the walks behind the run; ``high`` moves them by
    one lane more."""
    low: int = 0
    high: int = 0
    tail: int = 0
    """Which of the tails of the next door it has, if it has more than one edge."""
    picks: list[Pick] = field(default_factory=list)

    @property
    def code(self) -> int:
        """A number for the order of the runs of a fan."""
        out = 0
        for e, _, head in self.arcs:
            out = ((out << 20) + e + 1 << 20) + head
        return out


@dataclass
class Fan:
    """All runs from one door to another one."""

    next: int
    flat: int
    """The number of sideways edges in each of them."""
    norm: int = 0
    """The normalisation of the gap of the other reading."""
    slot: int = 0
    """Which of the slots of its team the next door has."""
    kin: int = 0
    """The class of the gap to the next door among those that stop there."""
    kout: int = 0
    """The class of the same gap among those that start at this door."""
    lots: list[Lot] = field(default_factory=list)


@dataclass
class Stop:
    """A door with the fans that lead away from it."""

    door: Door
    team: int
    fans: list[Fan] = field(default_factory=list)
    ins: list[list[tuple[int, int]]] = field(default_factory=list)
    """The starts of the gaps that stop here, each with the place and the place before, in classes
    that share the prices of single rivals."""
    outs: list[list[tuple[int, int]]] = field(default_factory=list)
    """The stops of the gaps that start here, each with the place and the place behind."""
    tails: list[tuple[Arc, Arc]] = field(default_factory=list)
    """The last two edges of the longer runs to this door."""
    exponent: int = 0
    """The numbers of this door are multiples of ``2 ** -exponent``."""

    def before(self, start: tuple[int, int]) -> Gap:
        """The gap from another door to this one."""
        return *start, self.door.place, self.door.ahead

    def behind(self, end: tuple[int, int]) -> Gap:
        """The gap from this door to another one."""
        return self.door.place, self.door.back, *end


Step = tuple[Door, tuple[Arc, ...], int]
"""A run from a door: where it stops, its edges, and the number of sideways edges."""


@dataclass
class Team:
    """All doors that differ only in :attr:`Door.ahead`."""

    place: int
    back: int
    hold: int
    members: list[int] = field(default_factory=list)
    slots: list[tuple[int, int]] = field(default_factory=list)
    """The places and turns of the next doors, in order. :attr:`Fan.slot` is an index of it."""


class Doors:
    """The list of all doors. A run leads only to doors with smaller numbers; the first one is at
    the far side and the last one at the near side. The classes that use it say what the runs weigh.

    Args:
        grid: The strip.
        ruler: The prices of the edges that must be quiet.
        ratio: Numerator and denominator of the step from one lane to the next.
        mid: The number of lanes on each side of the middle one.
        base: The weights of runs are multiples of ``2 ** -base``.
        bits: The numbers in the lanes have at most so many bits.
    """

    def __init__(
        self,
        grid: Grid,
        ruler: Ruler,
        ratio: tuple[int, int],
        mid: int,
        base: int,
        bits: int,
    ) -> None:
        self.grid, self.ruler, self.ratio = grid, ruler, ratio
        self.mid, self.base, self.bits = mid, base, bits
        self.span = 2 * mid + 1
        self.doors: list[Door] = []
        self.stops: list[Stop] = []

    def weigh(self, stop: Stop, fan: Fan, lot: Lot) -> None:
        """Set the lane and the weights of a run for the exponents of its doors."""
        raise NotImplementedError

    def size(self, fan: Fan, lot: Lot) -> float:
        """About what the walks through a run weigh, without what is before and behind it."""
        raise NotImplementedError

    def _find(self) -> dict[Door, list[Step]]:
        """Set the list of the doors, and return the steps from each of them."""
        grid = self.grid
        start = Door(grid.near, grid.near, grid.near, 0)
        steps = {start: self._steps(start)}
        todo = [start]
        while todo:
            for door, _, _ in steps[todo.pop()]:
                if door not in steps:
                    steps[door] = self._steps(door)
                    todo.append(door)

        # a part of a strip can have places without a way to the far side
        while lost := {s for s in steps if not steps[s] and s.place != grid.far}:
            steps = {
                s: [step for step in found if step[0] not in lost]
                for s, found in steps.items()
                if s not in lost
            }
        if start not in steps:
            raise Unsupported("no walk from one side of the strip to the other")

        def order(s: Door) -> tuple[int, bool, int, int, int, Arc, int]:
            # doors with the same next doors are neighbours
            held = s.held or (-1, -1, -1)
            return -grid.level[s.place], s.hold == 0, s.place, s.back, s.hold, held, s.ahead

        self.doors = sorted(steps, key=order)
        return steps

    def _link(self) -> None:
        """Number the ends of the gaps and the tails of the runs at each door."""
        far, near = self.grid.far, self.grid.near
        ins: list[dict[tuple[int, int], int]] = [{} for _ in self.stops]
        tails: list[dict[tuple[Arc, Arc], int]] = [{} for _ in self.stops]
        ins[-1][near, near] = 0
        for stop in self.stops:
            outs: dict[tuple[int, int], int] = {}
            for fan in stop.fans:
                to, known = self.stops[fan.next].door, tails[fan.next]
                start = stop.door.place, stop.door.back
                fan.kin = ins[fan.next].setdefault(start, len(ins[fan.next]))
                fan.kout = outs.setdefault((to.place, to.ahead), len(outs))
                for lot in fan.lots:
                    if len(lot.arcs) > 1:
                        lot.tail = known.setdefault((lot.arcs[-2], lot.arcs[-1]), len(known))
            stop.outs = [[end] for end in outs] or [[(far, far)]]
        for stop, starts, known in zip(self.stops, ins, tails):
            stop.ins = [[start] for start in starts]
            stop.tails = list(known)

    @property
    def start(self) -> int:
        """The door at the near side."""
        return len(self.stops) - 1

    @remembered
    def _runs(self, x: int, wait: bool) -> list[tuple[tuple[Arc, ...], int]]:
        """The runs from a place, with their numbers of sideways edges: at most one, and none if
        ``wait``. A run has no more of them than its ends need.
        """
        grid = self.grid
        out: list[tuple[tuple[Arc, ...], int]] = []
        todo: list[tuple[tuple[Arc, ...], int]] = [
            ((arc,), int(not grid.rises(arc)))
            for arc in grid.outs[x]
            if grid.rises(arc) or not wait
        ]
        while todo:
            path, flat = todo.pop()
            y = path[-1][2]
            if grid.need(x, y) == flat:
                out.append((path, flat))
            if len(path) < LONGEST and y != grid.far:
                todo += [
                    ((*path, arc), flat + (not grid.rises(arc)))
                    for arc in grid.outs[y]
                    if grid.rises(arc) or (flat == 0 and not wait)
                ]
        return out

    def product(self, values: Sequence[int], path: Sequence[Arc]) -> int:
        """The product of the values of the edges, in units of ``2 ** (-3 * bits)``."""
        out = 1
        for e, _, _ in path:
            out *= values[e]
        return out << self.grid.bits * (LONGEST - len(path))

    def _steps(self, door: Door) -> list[Step]:
        """The runs from a door, each with the doors where it can stop."""
        if door.place == self.grid.far:
            return []
        return [
            (to, path, flat)
            for path, flat in self._runs(door.place, door.hold != 0)
            if self._fits(door, path[0])
            for to in self._ends(door, path, 2 if flat else max(door.hold - 1, 0))
        ]

    def _turn(self, arc: Arc) -> int:
        """The place where a gap in front of an edge may also be counted, see :attr:`Door.ahead`."""
        return arc[1] if self.grid.rises(arc) else arc[2]

    def _fits(self, door: Door, first: Arc) -> bool:
        """Whether a run that starts with an edge can leave a door."""
        return door.ahead == self._turn(first)

    def _ends(self, door: Door, path: tuple[Arc, ...], hold: int) -> list[Door]:
        """The doors where a run can stop."""
        grid, last = self.grid, path[-1]
        z = last[2]
        ahead = [z]
        if hold == 0 and z != grid.far:
            ahead += [arc[2] for arc in grid.outs[z] if not grid.rises(arc)]
        return [Door(z, z if grid.rises(last) else last[1], c, hold) for c in ahead]

    def gap(self, stop: Stop, to: Stop) -> Gap:
        """The gap between two doors."""
        a, b = stop.door, to.door
        return a.place, a.back, b.place, b.ahead


class Route(Doors):
    """The doors for the lower end that uses only flips which no detector outside the strip sees, or
    that is for decoders which do not read them. The arguments are those of :class:`Doors`.
    """

    def __init__(
        self,
        grid: Grid,
        ruler: Ruler,
        ratio: tuple[int, int],
        mid: int,
        base: int,
        bits: int,
    ) -> None:
        super().__init__(grid, ruler, ratio, mid, base, bits)
        self.norms: dict[int, dict[int, int]] = {}
        """For each place and value of ``hold`` the odds of all gaps from there, by their end."""
        for x in range(grid.n):
            for hold in range(3):
                self.norms[3 * x + hold] = self._odds(x, hold)
        self.norms[3 * grid.near] = self._odds(grid.near, 0)

        steps = self._find()
        number = {s: i for i, s in enumerate(self.doors)}
        teams = sorted({(s.place, s.back, s.hold) for s in self.doors})
        self.teams = [Team(*t) for t in teams]
        team_of = {t: i for i, t in enumerate(teams)}
        for i, door in enumerate(self.doors):
            stop = Stop(door, team_of[door.place, door.back, door.hold])
            self.teams[stop.team].members.append(i)
            fans: dict[int, Fan] = {}
            for to, path, flat in steps[door]:
                j = number[to]
                if j not in fans:
                    fans[j] = Fan(j, flat, self._norm(door.place, door.hold, to.place, to.ahead))
                fans[j].lots.append(Lot(path, self._inner(max(door.hold - 1, 0), path)))
            stop.fans = [fans[j] for j in sorted(fans)]
            for fan in stop.fans:
                fan.lots.sort(key=lambda lot: lot.code)
            self.stops.append(stop)
        self._link()
        for team in self.teams:
            leads = [fan for i in team.members for fan in self.stops[i].fans]
            ends = [(self.doors[fan.next].place, self.doors[fan.next].ahead) for fan in leads]
            team.slots = sorted(set(ends))
            slot_of = {end: i for i, end in enumerate(team.slots)}
            for fan, end in zip(leads, ends):
                fan.slot = slot_of[end]

    def size(self, fan: Fan, lot: Lot) -> float:
        """About what the walks through a run weigh, without what is before and behind it."""
        unit = self.grid.unit
        norms = fan.norm / unit * lot.own / unit
        return float(self.product(self.grid.price, lot.arcs) / unit**LONGEST / norms**0.5)

    def _odds(self, x: int, hold: int) -> dict[int, int]:
        total: dict[int, int] = defaultdict(int)
        for path, _ in self._runs(x, hold != 0):
            total[path[-1][2]] += self.product(self.grid.odds, path)
        return {z: up_div(v, 1 << 2 * self.grid.bits) for z, v in sorted(total.items())}

    def _norm(self, x: int, hold: int, u: int, v: int) -> int:
        """The odds of all gaps from ``x`` that stop at ``u`` or at ``v``."""
        odds = self.norms.get(3 * x + hold, {})
        none = self.grid.unit if x in (u, v) else 0
        return none + odds.get(u, 0) + (0 if u == v else odds.get(v, 0)) + 1

    def _inner(self, hold: int, path: Sequence[Arc]) -> int:
        """The normalisation of the empty gaps inside a run."""
        rises, unit = self.grid.rises, self.grid.unit
        out = unit
        for a, b in pairwise(path):
            hold = hold if rises(a) else 2
            out *= self._norm(b[1], hold, b[1], b[1] if rises(b) else b[2])
        return up_div(out, unit ** (len(path) - 1))

    def weigh(self, stop: Stop, fan: Fan, lot: Lot) -> None:
        """Find the lanes and the weights of a run. The walks behind it, times the weights, are at
        most the probability of the run and of a quiet gap, over either of the two normalisations.
        """
        grid, to = self.grid, self.stops[fan.next]
        ratio = self.ratio[0] / self.ratio[1]
        quiet = self.ruler.quiet(self.gap(stop, to)) << grid.bits - self.ruler.fine
        quiet = max(quiet - sum(grid.price[e] for e, _, _ in lot.arcs), 0)
        rate = self.product(grid.price, lot.arcs) * (grid.unit - quiet)
        scale = 2.0 ** (self.base + stop.exponent - to.exponent) / 2.0 ** (LONGEST * grid.bits)
        shift = floor(log(lot.own / fan.norm) / (2 * log(ratio)))
        shift = max(min(shift, self.mid - 1), -self.mid)
        first = rate / fan.norm * scale / ratio**shift
        second = rate / lot.own * scale * ratio**shift
        high = (first - second) / (ratio - 1 / ratio)
        low = (ratio * second - first / ratio) / (ratio - 1 / ratio)
        if low < 0:
            low, high = 0, min(first / ratio, second * ratio)
        if high < 0:
            low, high = min(first, second), 0
        lot.turn = shift + self.mid
        lot.low, lot.high = floor(low * _SAFE), floor(high * _SAFE)
