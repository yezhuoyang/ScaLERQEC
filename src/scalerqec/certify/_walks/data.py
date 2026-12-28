"""The certificate as files for the Lean command ``values``: one line for each definition, with its
name, its type and its value. ``@name`` stands for the value of an earlier line or of an earlier
file. Numbers are written in hexadecimal digits; a list or a tree starts with its length.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain
from typing import Any

from .doors import Pick, Route
from .forms import GapRow, RunRow, State, Terms
from .grid import Grid
from .limits import POINTS, Limits
from .numbers import fill, pack
from .reach import Groups
from .ruler import Ruler
from .shares import Shares
from .table import Table


def _join(*parts: Any) -> str:
    """Numbers in hexadecimal digits, and texts as they are."""
    return " ".join(p if isinstance(p, str) else format(p, "x") for p in parts)


def _items(values: Sequence[Any], write: Callable[[Any], str] = _join) -> str:
    return _join(len(values), *map(write, values))


def _tuple(values: Iterable[int]) -> str:
    return _join(*values)


def _named(stem: str, count: int) -> str:
    return _join(count, *(f"@{stem}{i}" for i in range(count)))


def _grid(grid: Grid, limits: Limits) -> str:
    bits, levels, sides = grid.bits, range(grid.top + 1), (False, True)
    panel = limits.by_level
    rows = [
        limits.row(near, far, k, rise)
        for rise in levels
        for k in (1, 2)
        for far in sides
        for near in sides
    ]
    return _join(
        *(grid.n, grid.top, grid.m, grid.flats),
        pack(48, (l | a << 16 | b << 32 for l, a, b in grid.places)),
        _items(grid.outs, lambda arcs: _items(arcs, _tuple)),
        pack(40, (a | b << 20 for a, b in grid.ends)),
        pack(40, grid.key),
        pack(bits + 1, grid.price),
        pack(bits + 1, grid.odds),
        *(bits, limits.reach.width),
        _items(rows),
        *(panel.width, panel.ranks, panel.columns, panel.data, limits.ratio),
        _items(POINTS),
    )


_SUMS = ("low", "all", "empty", "last", "twice", "rising")


def sums(limits: Limits) -> Iterator[str]:
    """The lines with what the rivals between two places cost, for :func:`_reach`."""
    reach = limits.reach
    for stem in ("masks", "units", *_SUMS):
        for i, x in enumerate(getattr(reach, stem)):
            yield f"rivals_{stem}{i} Nat {_join(x)}"
    for level in range(limits.grid.top + 1):
        for k in (1, 2):
            yield f"rivals_bars{2 * level + k - 1} Nat {_join(limits.bar(level, k))}"


def _reach(limits: Limits) -> str:
    reach, n = limits.reach, limits.grid.n

    def groups(items: Groups) -> str:
        return _items(items, lambda group: _join(group[0], _items(group[1])))

    return _join(
        *("@sheet", reach.shift, reach.deep, reach.thin, reach.lanes),
        fill(reach.width, 1, reach.lanes),
        pack(24, (reach.first.get(x, 0) for x in range(n + 2))),
        _named("rivals_masks", len(reach.masks)),
        _named("rivals_units", n + 2),
        *(_items(arcs, lambda into: _items(into, _tuple)) for arcs in (reach.sides, reach.ups)),
        *(_items(of, groups) for of in (reach.under, reach.beside)),
        _items(reach.rest, _items),
        *(_named(f"rivals_{stem}", n + 2) for stem in _SUMS),
        _named("rivals_bars", 2 * limits.grid.top + 2),
    )


def _ruler(ruler: Ruler) -> str:
    return _join(
        *(ruler.wide, ruler.ones, ruler.lifts, ruler.keys, ruler.fine, ruler.cost),
        *ruler.tails,
        *ruler.heads,
        _named("from", len(ruler.froms)),
        _named("to", len(ruler.tos)),
    )


def _terms(terms: Terms) -> str:
    return _items(terms, _tuple)


def _gap(row: GapRow) -> str:
    steps = _items(row.steps, _terms)
    return _join(_tuple(map(int, row.form)), row.alone, row.weight, row.start, steps)


def _run(row: RunRow) -> str:
    ups = _items([int(up) for up in row.shape.ups])
    return _join(ups, row.shape.level, _terms(row.middle), _items(row.steps, _terms))


def _state(state: State) -> str:
    if state.kind == "fresh":
        return _join(0, int(state.near), state.points)
    return _join(1 if state.kind == "many" else 2, state.points)


def _some(values: dict[int, int]) -> str:
    """A tree that has only some of the entries."""
    return _join("*", _items(sorted(values.items()), _tuple))


def rows(table: Table) -> Iterator[str]:
    """The lines with the rows of the doors."""
    block = table.block
    for i in range(len(table.own)):
        # the rows for the two readings take turns
        page = pack(2 * block, table.own[i]) | pack(2 * block, table.gap[i]) << block
        yield f"page{i} Nat {_join(page)}"
        yield f"low{i} Nat {_join(table.own_weight[i] | table.gap_weight[i] << block)}"


def large(table: Table, limits: Limits) -> Iterator[str]:
    """The lines with the large numbers, which are most of the data."""
    yield from rows(table)
    yield from sums(limits)


def _pick(pick: Pick) -> str:
    other = [] if pick.other is None else [pick.other]
    numbers = pick.own, pick.gap, pick.low, pick.high, pick.link, pick.kind
    return _join(_items(pick.marks), _items(other), *numbers)


def shares(route: Shares) -> Iterator[str]:
    """The lines with the marks and shares. The last one is the Lean structure ``Pool``."""
    marks, wide = route.marks, route.grid.bits + 1
    yield f"out Tree Nat {_items(route.symptoms.events)}"
    yield f"ks List Nat {_items(route.counts)}"
    yield f"parts Tree Nat {_some(route.parts)}"
    pairs = ((key, _items(partners, _tuple)) for key, partners in route.bonds)
    yield f"bonds Tree Bond {_items([_join(*pair) for pair in pairs])}"
    for i, crew in enumerate(route.crews):
        nears = _items(
            list(crew.nears.items()),
            lambda near: _join(*near[0], _items(near[1].marks), near[1].toll),
        )
        door, kinds = (crew.place, crew.back, crew.hold, crew.held), _items(crew.kinds)
        yield f"crew{i} Crew {_join(*door, _items(crew.members), nears, kinds, len(crew.kinds))}"
    for i, stop in enumerate(route.stops):
        fans = [_items(fan.lots, lambda lot: _items(lot.picks, _pick)) for fan in stop.fans]
        yield f"pick{i} List List List Pick {_items(fans)}"
    columns = (
        pack(width, (getattr(mark, name) for mark in marks))
        for name, width in (("edge", 20), ("event", 20), ("level", 20), ("rate", wide))
    )
    yield "pool Pool " + _join(
        *("@route", len(marks), *columns, "@parts", "@bonds", len(route.bonds)),
        *(_named("crew", len(route.crews)), len(route.crews)),
        _named("pick", len(route.stops)),
    )


def lines(table: Table, limits: Limits, ruler: Ruler) -> Iterator[str]:
    """The lines with all other parts. The last one is the Lean structure ``Balance``, or ``Pool``
    if there are marks with shares.
    """
    route, forms, grid = table.route, table.forms, table.route.grid
    yield f"sheet Sheet {_grid(grid, limits)}"
    yield f"blocks Blocks {_reach(limits)}"
    for stem, numbers in (("from", ruler.froms), ("to", ruler.tos)):
        for i, x in enumerate(numbers):
            yield f"{stem}{i} Nat {_join(x)}"
    yield f"ruler Ruler @sheet {_ruler(ruler)}"
    for i, (stop, numbers_of) in enumerate(zip(route.stops, forms.of)):
        fans = [
            _join(
                *(f.next, f.flat, f.norm, f.slot, *of, f.kin, f.kout),
                _items(
                    f.lots,
                    lambda lot: _join(
                        *(_items(lot.arcs, _tuple), lot.own, lot.turn, lot.low, lot.high, lot.tail)
                    ),
                ),
            )
            for f, of in zip(stop.fans, numbers_of)
        ]
        ends = _join(
            *(_items(gaps, lambda same: _items(same, _tuple)) for gaps in (stop.ins, stop.outs)),
            *(_items(stop.tails, lambda arcs: _tuple(chain(*arcs))), len(stop.tails)),
        )
        door = stop.door.place, stop.door.back, stop.door.ahead, stop.door.hold
        yield f"stop{i} Stop {_join(*door, stop.team, stop.exponent, _items(fans), ends)}"
    teams = route.teams if isinstance(route, Route) else []
    for i, team in enumerate(teams):
        members, slots = _items(team.members), _items(team.slots, _tuple)
        yield f"team{i} Team {_join(team.place, team.back, team.hold, members, slots)}"
    norms = route.norms if isinstance(route, Route) else {}
    trees = [norms.get(i, {}) for i in range(3 * (grid.n + 2))] if norms else []
    yield f"norms Tree Tree Nat {_items(trees, _some)}"
    count = len(route.stops)
    yield "route Route " + _join(
        "@ruler",
        *(_named("stop", count), count, _named("team", len(teams)), len(teams)),
        "@norms",
        *(*route.ratio, route.mid, route.base, route.bits, pack(route.bits, table.last)),
    )
    yield "forms Forms " + _join(
        _items(forms.states, _state),
        *(_items(forms.gaps, _gap), len(forms.gaps)),
        *(_items(forms.runs, _run), len(forms.runs)),
    )
    pages = _named("page", count)
    yield f"account Account @route @forms {_join(table.width, route.bits, pages, forms.last)}"
    yield f"balance Balance @account {_named('low', count)} {_join(route.start)}"
    if isinstance(route, Shares):
        yield from shares(route)
