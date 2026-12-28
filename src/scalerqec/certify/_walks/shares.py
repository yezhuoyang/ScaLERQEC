"""The walks of the lower end for every decoder, with marks that other detectors see, too.

A walk needs two sets of faults that no decoder can tell apart. If a fault on the walk has an event,
then the other set has to have the same event. So the mark of such a fault has a *partner* on the
other part of the walk, which is one of two things:

* a mark that only shows the event and nothing in the strip. It has to be next to the run, so these
  marks are split into independent parts, one for each level of the strip;
* the mark of the next edge of the walk. The door behind the run then asks for this edge: its
  :attr:`~.doors.Door.held`.

Many walks use the same marks, so there are *shares* that say which part of its probability a mark
gives to each use: ``parts`` is what a mark gives to the runs that have it as a partner, a *bond* has
the shares of the partners of a mark, and the *gaps* of a *crew*, which are all doors that differ only
by the edge that leaves them, have shares in classes. All shares of a mark, bond or class together are
at most one. The search here starts with equal shares and gives more to those that carry more weight.
The Lean files are ``Told``, ``ToldRoute``, ``ToldShares`` and ``ToldWeights``.
"""

from __future__ import annotations

from array import array
from bisect import bisect_left
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import groupby
from math import floor, prod
from typing import Any, NamedTuple

import numpy as np

from .._model import TooStrong
from .doors import _SAFE, Door, Doors, Fan, Lot, Pick, Stop
from .grid import Arc, Grid
from .marks import NONE, Marks
from .ruler import Ruler

_Rows = np.ndarray[Any, np.dtype[Any]]
_TINY = 1e-300
_CUTS = (4, 8)  # the steps of the search after which runs and uses with small weights are dropped
_FEW = 0.2  # which part of the loss by this is for uses of runs that are kept


class Mark(NamedTuple):
    """A mark of the certificate: a symptom of the circuit, or a part of it."""

    edge: int
    """The number of the edge plus one, or 0."""
    event: int
    level: int
    """For a mark without an edge the level of the edges that have it as a partner."""
    rate: int


@dataclass
class Near:
    """The marks without an edge near the gaps of a crew that stop between two places."""

    marks: list[int]
    toll: int
    """The sum of their rates."""


@dataclass
class Crew:
    """All doors that differ only in :attr:`Door.ahead`."""

    place: int
    back: int
    hold: int
    held: int
    """The number of the edge that the doors ask for plus one, or 0."""
    members: list[int] = field(default_factory=list)
    nears: dict[tuple[int, int], Near] = field(default_factory=dict)
    """These lists by the two places, in order."""
    kinds: list[int] = field(default_factory=list)
    """The classes of the gaps that start here, in the order of their numbers."""


class _Choice(NamedTuple):
    """A use of marks that is kept."""

    crew: Crew
    to: Door
    path: tuple[Arc, ...]
    at: int
    """Which of the edges of :attr:`mine` has the event."""
    event: int
    other: int
    """The partner, or -1."""

    @property
    def mine(self) -> tuple[Arc, ...]:
        """The edges whose marks belong to the run."""
        return self.path[1:] if self.crew.held else self.path

    @property
    def ends(self) -> tuple[int, int]:
        """The places where the gap can stop, in order."""
        return min(self.to.place, self.to.ahead), max(self.to.place, self.to.ahead)

    @property
    def kind(self) -> int:
        """A number for the class of the gap."""
        if self.to.held:
            return 2 * self.other + 1
        return 2 * ((_pair(*self.ends) << 20) + self.other + 1)


def _smallest(values: _Rows, total: float) -> _Rows:
    """Which numbers are among the smallest ones that together are at most ``total``."""
    order = np.argsort(values, kind="stable")
    out = np.zeros(len(values), bool)
    out[order[np.cumsum(values[order]) <= total]] = True
    return out


def _pair(u: int, v: int) -> int:
    """A number for two places in any order."""
    return (min(u, v) << 20) + max(u, v)


class _Uses:
    """The uses of the marks: for each run and each choice of a partner a row of these numbers."""

    names = (
        "fan",
        "run",
        "quiet",
        "kind",  # the class of its gap
        "fill",  # how much of the class it would like to have
        "level",  # which part of a mark without an edge is the partner, or -1
        "twin",  # the probability of the partner
        "asked",  # which mark with an edge is the partner, or -1
        "rest",  # the probability of its own marks
        "near",  # which list of marks has to be quiet, or -1
        "bond",  # the choice of the partner, if there are others, or -1
        "first",  # the first own mark if that can be a partner, or -1
        "event",
        "at",  # which edge of the run has the event
    )
    parts = "quiet", "fill", "twin", "rest"
    """Those that are not whole numbers."""

    def __init__(self) -> None:
        self.data = array("d")

    def add(self, *row: float) -> None:
        self.data.extend(row)

    def columns(self) -> dict[str, _Rows]:
        table = np.frombuffer(self.data).reshape(-1, len(self.names))
        return {
            name: table[:, i].copy() if name in self.parts else table[:, i].astype(int)
            for i, name in enumerate(self.names)
        }


class Shares(Doors):
    """The doors, runs and marks of the lower end for every decoder.

    Args:
        grid: The strip.
        ruler: The prices of the edges that must be quiet.
        ratio: Numerator and denominator of the step from one lane to the next.
        mid: The number of lanes on each side of the middle one.
        base: The weights of runs are multiples of ``2 ** -base``.
        bits: The numbers in the lanes have at most so many bits.
        marks: The symptoms of the circuit.
        steps: How often the search improves the shares.
        cut: Three times in the search, the certificate is made smaller if that costs at most this
            part of the weight.
    """

    def __init__(
        self,
        grid: Grid,
        ruler: Ruler,
        ratio: tuple[int, int],
        mid: int,
        base: int,
        bits: int,
        marks: Marks,
        steps: int = 12,
        cut: float = 0.003,
    ) -> None:
        super().__init__(grid, ruler, ratio, mid, base, bits)
        self.symptoms = marks
        self.weight = 0.0
        """What all walks weigh in the last step of the search but one, before anything is paid."""
        self._step = ratio[0] / ratio[1]
        number = {e: k for k, e in enumerate(grid.order)} | {NONE: NONE}
        self._index = {(number[s.edge], s.event): i for i, s in enumerate(marks.symptoms)}
        self._rate = {key: marks.rates[i] / grid.unit for key, i in self._index.items()}
        self._pure = [self._rate.get((e, 0), 0.0) for e in range(grid.m)]
        self._odds = [q / (1 - q) for q in self._pure]
        self._events: list[list[int]] = [[] for _ in range(grid.m)]
        """The events that some faults on an edge have."""
        for (e, o), rate in self._rate.items():
            if e != NONE and o and rate:
                self._events[e].append(o)
        self._all = self._list()
        self._search(steps, cut)

        self.marks: list[Mark] = []
        self.counts: list[int] = []
        """For each symptom the number of its marks."""
        self.parts: dict[int, int] = {}
        """For each mark that is a partner what it gives to the runs that have it as one."""
        self.bonds: list[tuple[int, list[tuple[int, int]]]] = []
        """The key of each mark with an event, and its partners with their shares."""
        self.crews: list[Crew] = []
        self.finish()

    # the doors

    def _fits(self, door: Door, first: Arc) -> bool:
        return first == door.held if door.held else super()._fits(door, first)

    def _ends(self, door: Door, path: tuple[Arc, ...], hold: int) -> list[Door]:
        out = super()._ends(door, path, hold)
        last, z = path[-1], out[0].place
        if z != self.grid.far and not (door.held and len(path) == 1):
            mine = set(self._events[last[0]])
            for arc in self.grid.outs[z]:
                if (
                    arc[0] != last[0]
                    and (self.grid.rises(arc) or hold == 0)
                    and not mine.isdisjoint(self._events[arc[0]])
                ):
                    out.append(Door(z, out[0].back, self._turn(arc), hold, arc))
        return out

    # the search

    def _list(self) -> dict[str, _Rows]:
        """List all doors, runs and uses of marks."""
        steps = self._find()
        number = {s: i for i, s in enumerate(self.doors)}
        self._fans: list[tuple[int, int]] = []
        """The doors at the two ends of each fan."""
        self._paths: list[tuple[Arc, ...]] = []
        uses = _Uses()
        self._numbers: dict[str, dict[Any, int]] = {
            key: {} for key in ("kind", "level", "asked", "near", "bond")
        }
        for i, door in enumerate(self.doors):
            fans: dict[int, list[tuple[Arc, ...]]] = defaultdict(list)
            for to, path, _ in steps[door]:
                fans[number[to]].append(path)
            for j in sorted(fans):
                gap = door.place, door.back, self.doors[j].place, self.doors[j].ahead
                quiet = self.ruler.quiet(gap) / 2.0**self.ruler.fine
                for path in fans[j]:
                    self._use(uses, quiet, door, self.doors[j], path)
                    self._paths.append(path)
                self._fans.append((i, j))
        return uses.columns()

    def _number(self, what: str, key: Any) -> int:
        known = self._numbers[what]
        return known.setdefault(key, len(known))

    def _use(self, uses: _Uses, quiet: float, door: Door, to: Door, path: tuple[Arc, ...]) -> None:
        """Add all uses of marks for a run."""
        head = len(self._fans), len(self._paths), quiet
        crew = door.place, door.back, door.hold, door.held
        rate, start = self._rate, int(door.held is not None)
        mine = path[start:]

        def product(values: list[float], arcs: Iterable[Arc]) -> float:
            return prod(values[arc[0]] for arc in arcs)

        if to.held:
            if not mine:
                return
            (a, _, _), (b, _, _), rest = mine[-1], to.held, mine[:-1]
            fill, own = product(self._odds, rest), product(self._pure, rest)
            alone = len(path) == 1
            for o in self._events[b]:
                if (a, o) not in rate or not own * rate[a, o]:
                    continue
                pair = self._number("asked", (b, o))
                uses.add(
                    *(*head, self._number("kind", (crew, (b, o)))),
                    *(fill * rate[a, o], -1, rate[b, o], pair, own * rate[a, o], -1),
                    self._number("bond", ((a, o, alone, True), (b, o))),
                    self._number("asked", (a, o)) if alone else -1,
                    *(o, len(mine) - 1),
                )
            return
        ends = _pair(to.place, to.ahead)
        near = self._number("near", (crew, ends))
        own = product(self._pure, mine)
        if own:
            kind = self._number("kind", (crew, ends, 0, 0))
            uses.add(*head, kind, product(self._odds, mine), -1, 1.0, -1, own, near, -1, -1, 0, -1)
        for k, arc in enumerate(mine):
            if not self.grid.rises(arc):
                continue
            rest, a, level = mine[:k] + mine[k + 1 :], arc[0], self.grid.level[arc[1]]
            fill, own = product(self._odds, rest), product(self._pure, rest)
            if not own:
                continue
            first = k == 0 and not start
            for o in self._events[a]:
                if not rate.get((NONE, o)):
                    continue
                part = self._number("level", (o, level))
                last = k == len(mine) - 1
                uses.add(
                    *(*head, self._number("kind", (crew, ends, o, level)), fill * rate[a, o]),
                    *(part, rate[NONE, o], -1, own * rate[a, o], near),
                    self._number("bond", ((a, o, first, True), (NONE, level))) if last else -1,
                    self._number("asked", (a, o)) if first else -1,
                    *(o, k),
                )

    def _groups(self, what: str) -> _Rows:
        """For each number the group whose shares have the sum one."""
        groups: dict[Any, int] = {}
        return np.array([groups.setdefault(k[0], len(groups)) for k in self._numbers[what]], int)

    def _search(self, steps: int, cut: float) -> None:
        """Improve the shares step by step."""
        u = self._all
        self._keep = np.ones(len(u["fan"]), bool)
        self._group = {what: self._groups(what) for what in ("level", "bond")}
        self._share = {what: 1.0 / np.bincount(g)[g] for what, g in self._group.items()}
        self._lam = np.full(len(self._numbers["asked"]), 0.5)
        self._none = np.array([self._rate[NONE, o] for o, _ in self._numbers["level"]])
        for k in range(steps):
            flow = self._better(*self._weights())
            if cut and k in _CUTS:
                runs = np.bincount(u["run"], flow, len(self._paths))
                self._keep &= ~_smallest(runs, (1 - _FEW) * cut * self.weight)[u["run"]]
                self._keep &= ~_smallest(flow * self._keep, _FEW * cut * self.weight)
        self._join_lanes(cut)

    def _join_lanes(self, cut: float) -> None:
        """A run whose uses are in several lanes needs a lot for each of them. Put its uses into one
        lane if that costs little: all this together at most a part ``cut`` of the weight.
        """
        u, keep, mid, count = self._all, self._keep, self.mid, len(self._paths)
        first, second = self._weights()
        carried, run = self._carried(first, second), u["run"]
        lanes, _, _ = self._split(first, second)

        def value(lanes: _Rows) -> _Rows:
            _, low, high = self._split(first, second, lanes)
            fan, lane = u["fan"], lanes + mid
            each = (low * carried[fan, lane] + high * carried[fan, lane + 1]) * keep
            return np.bincount(run, each, count)

        least, last = np.full(count, mid), np.full(count, -mid)
        np.minimum.at(least, run[keep], lanes[keep])
        np.maximum.at(last, run[keep], lanes[keep])
        best, most = least.copy(), np.full(count, -1.0)
        for step in range(max(int((last - least).max()), 0) + 1):
            lane = np.minimum(least + step, mid - 1)
            found = value(lane[run])
            better = (lane <= last) & (found > most)
            best, most = np.where(better, lane, best), np.where(better, found, most)
        loss = np.where(last > least, value(lanes) - most, 0.0)
        joined = _smallest(loss, cut * self.weight)
        u["lane"] = np.where(joined[run], best[run], lanes)

    def _weights(self) -> tuple[_Rows, _Rows]:
        """What a use weighs for the other part of the walk and for the part of the run."""
        u, keep, n = self._all, self._keep, len(self._none)

        def at(values: _Rows, i: _Rows, other: float) -> _Rows:
            return np.where(i >= 0, values[i], other) if len(values) else np.full(len(i), other)

        full = np.bincount(u["kind"], u["fill"] * keep, len(self._numbers["kind"]))
        gap = u["fill"] * keep / np.maximum(full[u["kind"]], _TINY)
        hot = keep & (u["level"] >= 0)
        slots, levels = np.divmod(
            np.unique(u["near"][hot] * max(n, 1) + u["level"][hot]), max(n, 1)
        )
        toll = np.bincount(
            slots, (self._none * self._share["level"])[levels], len(self._numbers["near"])
        )
        calm = np.maximum(1 - u["quiet"] - at(toll, u["near"], 0.0), 1e-9) * keep
        gap = gap * u["twin"] * at(self._share["level"], u["level"], 1.0)
        own = u["rest"] * at(self._share["bond"], u["bond"], 1.0)
        return (
            np.maximum(gap * at(self._lam, u["asked"], 1.0) * calm, _TINY),
            np.maximum(own * (1 - at(self._lam, u["first"], 0.0)) * calm, _TINY),
        )

    def _split(
        self, first: _Rows, second: _Rows, lanes: _Rows | None = None
    ) -> tuple[_Rows, _Rows, _Rows]:
        """The lane of each use and its weights in this lane and in the next one."""
        r, mid = self._step, self.mid
        shift = np.floor(np.log(first / second) / (2 * np.log(r))) if lanes is None else lanes
        shift = np.clip(shift, -mid, mid - 1).astype(int)
        x, y = first / r**shift, second * r**shift
        high, low = (x - y) / (r - 1 / r), (r * y - x / r) / (r - 1 / r)
        up, down = low < 0, high < 0
        low, high = np.where(up, 0, low), np.where(up, np.minimum(x / r, y * r), high)
        return shift, np.where(down, np.minimum(x, y), low), np.where(down, 0, high)

    def _better(self, first: _Rows, second: _Rows) -> _Rows:
        """Give more to the shares that carry more. Returns the weight that each use carries."""
        u, keep, mid = self._all, self._keep, self.mid
        carried = self._carried(first, second)

        def value(first: _Rows, second: _Rows) -> _Rows:
            shift, low, high = self._split(first, second)
            lanes = u["fan"], shift + mid
            return low * carried[lanes] + high * carried[lanes[0], lanes[1] + 1]

        more = 1.02
        flow = value(first, second) * keep
        gain = [
            (value(first * a, second * b) * keep - flow) / (more - 1)
            for a, b in ((more, 1), (1, more))
        ]

        def add(what: str, part: int, count: int) -> _Rows:
            used = u[what] >= 0
            return np.maximum(np.bincount(u[what][used], gain[part][used], count), 0)

        for what, part in (("level", 0), ("bond", 1)):
            share, group = self._share[what], self._group[what]
            if not len(share):
                continue
            wins = add(what, part, len(share))
            total = np.bincount(group, wins)[group]
            new = np.where(total > 0, wins / np.maximum(total, _TINY), share)
            share = np.sqrt(share * np.maximum(new, 1e-7))
            self._share[what] = share / np.bincount(group, share)[group]
        if len(self._lam):
            yes, no = (add(what, i, len(self._lam)) for i, what in enumerate(("asked", "first")))
            to = np.where(yes + no > 0, yes / np.maximum(yes + no, _TINY), self._lam)
            a = np.sqrt(self._lam * np.maximum(to, 1e-5))
            b = np.sqrt((1 - self._lam) * np.maximum(1 - to, 1e-5))
            self._lam = a / (a + b)
        return flow

    def _carried(self, first: _Rows, second: _Rows) -> _Rows:
        """For each fan and lane what the walks weigh that use it, for a run of the weight one."""
        u, keep, mid, span = self._all, self._keep, self.mid, self.span
        shift, low, high = self._split(first, second)
        fans = np.array(self._fans)
        kernel = np.zeros((len(fans), 2 * mid + 1))
        np.add.at(kernel, (u["fan"], shift + mid), low * keep)
        np.add.at(kernel, (u["fan"], shift + mid + 1), high * keep)
        lanes = np.arange(-mid, mid + 1)
        to = -(lanes[:, None] + lanes[None, :])
        inside = np.abs(to) <= mid
        to = np.where(inside, to + mid, 0)
        ends = np.searchsorted(fans[:, 0], np.arange(len(self.doors) + 1))
        used = [np.nonzero(row)[0] for row in kernel]
        behind = np.zeros((len(self.doors), span))
        for i, door in enumerate(self.doors):
            if door.place == self.grid.far:
                behind[i] = self._step ** -np.abs(lanes)
            for f in range(ends[i], ends[i + 1]):
                t = used[f]
                if len(t):
                    row = behind[fans[f, 1]]
                    behind[i] += np.where(inside[:, t], row[to[:, t]], 0.0) @ kernel[f, t]
        self.weight = float(behind[-1, mid])
        before = np.zeros((len(self.doors), span))
        before[-1, mid] = 1.0
        carried = np.zeros((len(fans), 2 * mid + 1))
        for i in reversed(range(len(self.doors))):
            if not before[i].any():
                continue
            for f in range(ends[i], ends[i + 1]):
                t, j = used[f], fans[f, 1]
                if not len(t):
                    continue
                near = np.unique(
                    np.concatenate([t, np.minimum(t + 1, 2 * mid), np.maximum(t - 1, 0)])
                )
                row = np.where(inside[:, near], behind[j][to[:, near]], 0.0)
                carried[f, near] = before[i] @ row
                for k in t:
                    m = inside[:, k]
                    before[j][to[m, k]] += before[i][m] * kernel[f, k]
        return carried

    # the certificate

    def finish(self) -> None:
        """Set the doors, runs, marks and shares in whole numbers from the uses that are kept."""
        self._reached()
        self._all = u = {name: column[self._keep] for name, column in self._all.items()}
        self._keep = np.ones(len(u["fan"]), bool)
        if not len(self._keep):
            raise TooStrong("no walk is left for this noise")
        level_marks = self._number_marks()
        self._number_doors()
        asked = list(self._numbers["asked"])
        self._chosen = [
            _Choice(
                crew=self.crews[self.stops[self._new[self._fans[fan][0]]].team],
                to=self.doors[self._fans[fan][1]],
                path=self._paths[run],
                at=at,
                event=event,
                other=level_marks[level]
                if level >= 0
                else self._mark[asked[pair]]
                if pair >= 0
                else -1,
            )
            for fan, run, at, event, level, pair in zip(
                *(u[name].tolist() for name in ("fan", "run", "at", "event", "level", "asked"))
            )
        ]
        self._number_nears()
        self._number_kinds()
        self._bind()
        picks = self._picks()
        first, second = self._sizes(picks)
        good = np.nonzero(np.minimum(first, second) > 0)[0]
        shift, low, high = self._split(first[good], second[good], u["lane"][good])
        lots: dict[int, dict[tuple[Arc, ...], list[tuple[int, Pick]]]] = defaultdict(
            lambda: defaultdict(list)
        )
        for k, i in enumerate(good.tolist()):
            pick = picks[i]
            pick.x, pick.y, pick.source = float(low[k]), float(high[k]), i
            lots[int(u["fan"][i])][self._chosen[i].path].append((int(shift[k]) + self.mid, pick))
        self._fill_fans(lots)
        self._link()

    def _number_nears(self) -> None:
        """Set the marks that have to be quiet beside the runs."""
        for c in self._chosen:
            if not c.to.held:
                near = c.crew.nears.setdefault(c.ends, Near([], 0))
                if c.other >= 0 and c.other not in near.marks:
                    near.marks.append(c.other)
        for crew in self.crews:
            crew.nears = {ends: crew.nears[ends] for ends in sorted(crew.nears)}
            for near in crew.nears.values():
                near.marks.sort()
                near.toll = sum(self.marks[m].rate for m in near.marks)

    def _number_kinds(self) -> None:
        """Set the classes of the gaps."""
        kinds: dict[int, set[int]] = defaultdict(set)
        for c in self._chosen:
            kinds[id(c.crew)].add(c.kind)
        for crew in self.crews:
            crew.kinds = sorted(kinds[id(crew)])

    def _bind(self) -> None:
        """Set the shares of the partners of each mark with an event."""
        unit, share, bonds = self.grid.unit, self._share["bond"], self._all["bond"].tolist()
        found: dict[int, dict[int, int]] = defaultdict(dict)
        for c, k in zip(self._chosen, bonds):
            if c.other >= 0:
                found[self._bond(c)][c.other] = floor(share[k] * unit) if k >= 0 else unit
        self.bonds = [(key, sorted(found[key].items())) for key in sorted(found)]

    def _bond(self, c: _Choice) -> int:
        """A number for the mark with an event, and whether it is the first and the last one."""
        mark = self._mark[c.mine[c.at][0], c.event]
        return (2 * mark + (c.at == 0 and not c.crew.held)) * 2 + (c.at == len(c.mine) - 1)

    def _picks(self) -> list[Pick]:
        """The choices with their marks and shares."""
        u, unit, out = self._all, self.grid.unit, []
        full = np.bincount(u["kind"], u["fill"])
        parts = (u["fill"] / full[u["kind"]] * _SAFE).tolist()
        link = {key: i for i, (key, _) in enumerate(self.bonds)}
        shares = [dict(partners) for _, partners in self.bonds]
        for c, part in zip(self._chosen, parts):
            marks = tuple(
                self._mark[arc[0], c.event if k == c.at else 0] for k, arc in enumerate(c.mine)
            )
            own = unit if c.crew.held or not marks else unit - self.parts.get(marks[0], 0)
            kind = bisect_left(c.crew.kinds, c.kind)
            if c.other < 0:
                out.append(Pick(marks, None, own, floor(part * unit), 0, kind))
                continue
            bond = link[self._bond(c)]
            most = self.parts[c.other] if c.to.held else unit
            own = shares[bond][c.other] * own // unit
            out.append(Pick(marks, c.other, own, floor(part * most), bond, kind))
        return out

    def _sizes(self, picks: list[Pick]) -> tuple[_Rows, _Rows]:
        """What the choices weigh for the other part of the walk and for the part of the run."""
        unit, fine = self.grid.unit, self.grid.bits - self.ruler.fine
        out = np.zeros((2, len(picks)))
        for i, (c, pick) in enumerate(zip(self._chosen, picks)):
            gap = c.crew.place, c.crew.back, c.to.place, c.to.ahead
            toll = 0 if c.to.held else c.crew.nears[c.ends].toll
            calm = max(unit - (self.ruler.quiet(gap) << fine) - toll, 0) / unit
            twin = 1.0 if pick.other is None else self.marks[pick.other].rate / unit
            out[0, i] = pick.gap / unit * twin * calm
            out[1, i] = pick.own / unit * prod(self.marks[m].rate / unit for m in pick.marks) * calm
        return out[0], out[1]

    def _reached(self) -> None:
        """Keep only the uses in walks from one side to the other one."""
        fans, u = self._fans, self._all
        used = set(u["fan"][self._keep].tolist())
        good = [door.place == self.grid.far for door in self.doors]
        for f, (i, j) in enumerate(fans):
            good[i] |= f in used and good[j]
        reached = [False] * len(self.doors)
        reached[-1] = True
        through = np.zeros(len(fans), bool)
        order = sorted(range(len(fans)), key=lambda f: -fans[f][0])
        for f in order:
            i, j = fans[f]
            if reached[i] and good[j] and f in used:
                through[f] = reached[j] = True
        self._keep &= through[u["fan"]]
        self._kept_doors = [i for i, yes in enumerate(reached) if yes and good[i]]
        self._new = {i: k for k, i in enumerate(self._kept_doors)}

    def _number_marks(self) -> dict[int, int]:
        """Set the marks and what they give to the runs that have them as partners. Returns the
        marks for the parts by levels.
        """
        u, unit, share = self._all, self.grid.unit, self._share
        numbers = {what: list(known) for what, known in self._numbers.items()}
        for what in ("level", "bond"):
            # the shares that nobody uses are for the others
            used = np.zeros(len(share[what]))
            used[u[what][u[what] >= 0]] = 1
            left, group = share[what] * used, self._group[what]
            total = np.bincount(group, left)[group] if len(group) else left
            share[what] = left / np.maximum(total, _TINY) * _SAFE
        levels: dict[int, list[int]] = defaultdict(list)
        for k in np.unique(u["level"][u["level"] >= 0]):
            levels[numbers["level"][k][0]].append(int(k))
        self.marks, self.counts, out = [], [], {}
        self._mark: dict[tuple[int, int], int] = {}
        for (edge, event), i in self._index.items():
            before = len(self.marks)
            rate = self.symptoms.rates[i]
            if edge != NONE:
                self._mark[edge, event] = before
                self.marks.append(Mark(edge + 1, event, 0, rate))
            else:
                for k in levels[event]:
                    out[k] = len(self.marks)
                    level = numbers["level"][k][1]
                    self.marks.append(Mark(0, event, level, floor(share["level"][k] * rate)))
            self.counts.append(len(self.marks) - before)
        asked, first = (set(u[what][u[what] >= 0].tolist()) for what in ("asked", "first"))
        self.parts = {
            self._mark[numbers["asked"][k]]: floor(self._lam[k] * unit) if k in first else unit
            for k in sorted(asked)
        }
        return out

    def _number_doors(self) -> None:
        """Set the doors and their crews."""

        def key(door: Door) -> tuple[int, int, int, int]:
            return door.place, door.back, door.hold, door.held[0] + 1 if door.held else 0

        doors = [self.doors[i] for i in self._kept_doors]
        teams = sorted({key(door) for door in doors})
        number = {team: i for i, team in enumerate(teams)}
        self.crews = [Crew(*team) for team in teams]
        self.stops = []
        for i, door in enumerate(doors):
            self.stops.append(Stop(door, number[key(door)]))
            self.crews[self.stops[-1].team].members.append(i)

    def _fill_fans(self, lots: dict[int, dict[tuple[Arc, ...], list[tuple[int, Pick]]]]) -> None:
        """Set the runs of the doors. Lean wants the choices of a fan in strict order, so a run has
        several lots if its choices are in several lanes.
        """
        for f in sorted(lots, key=lambda f: self._fans[f]):
            i, j = (self._new[k] for k in self._fans[f])
            paths = sorted((Lot(path).code, path) for path in lots[f])
            fan = Fan(j, sum(not self.grid.rises(arc) for arc in paths[0][1]))
            to = self.stops[j].door
            if not to.held:
                ends = min(to.place, to.ahead), max(to.place, to.ahead)
                fan.slot = list(self.crews[self.stops[i].team].nears).index(ends)
            for _, path in paths:
                picks = sorted(lots[f][path], key=lambda pick: pick[1].code)
                for turn, same in groupby(picks, key=lambda pick: pick[0]):
                    fan.lots.append(Lot(path, turn=turn, picks=[pick for _, pick in same]))
            self.stops[i].fans.append(fan)

    def trim(self) -> bool:
        """Drop the choices whose weights are zero as whole numbers. Returns whether there were some;
        then the certificate is another one.
        """
        good = [
            pick.source
            for stop in self.stops
            for fan in stop.fans
            for lot in fan.lots
            for pick in lot.picks
            if pick.low + pick.high
        ]
        if len(good) == len(self._keep):
            return False
        self._keep[:] = False
        self._keep[good] = True
        self.finish()
        return True

    def size(self, fan: Fan, lot: Lot) -> float:
        """About what the walks through a run weigh, without what is before and behind it."""
        return sum(pick.x + pick.y for pick in lot.picks)

    def weigh(self, stop: Stop, fan: Fan, lot: Lot) -> None:
        """Set the weights of a run and of its choices for the exponents of its doors."""
        scale = 2.0 ** (self.base + stop.exponent - self.stops[fan.next].exponent) * _SAFE
        for pick in lot.picks:
            pick.low, pick.high = floor(pick.x * scale), floor(pick.y * scale)
        lot.low = sum(pick.low for pick in lot.picks)
        lot.high = sum(pick.high for pick in lot.picks)
