"""The certificate of a lower end as a small file: the ways through the strip with their weights.

All other numbers follow from these with sums, products and comparisons of whole numbers: what the
rivals of a window cost, the forms of the gaps, and the rows of the table. The commands in the Lean
file ``LoadWays`` compute them when they read the file, and the kernel checks each of them.

The head of the file says how it is written.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import chain
from typing import Any

from .doors import Pick, Route, Stop
from .numbers import pack
from .shares import Shares
from .table import Table

_HEAD = """\
# A lower end of a logical error rate: all ways through the strip that count, with their weights.
# In this file: places, edges with their probabilities, doors, and the runs between the doors.
# Not in this file, because it follows: what the rivals cost, and the table with the sums.
# All numbers are hexadecimal, and a.b.c is a list.
#   strip   how many places, and the bits of a probability
#   places  level.a.b for each place; then come the far side and the near side
#   edges   place.place.probability for each edge
#   lanes   the ratio of two lanes as two numbers, the lanes on each side of the middle one, and the
#           bits of a weight, of a number in the table, of a price, and of a lane
"""

_DOORS = """\
#   door    place.back.ahead.hold and its exponent, from the far side to the near side
#   to      a door that comes next, the class of the gap there and here, and all runs to this door,
#           each as edge.edge.edge:lane.weight.weight
"""

_SHARES = """\
# This lower end is for every decoder. It also counts flips that other detectors see, so its doors
# have more numbers. Each other line is a name, the name of a type in Lean, and a value: a list
# starts with its length, and @a is the value of the line a.
"""


def _dots(*values: int) -> str:
    return ".".join(format(v, "x") for v in values)


def ways(table: Table) -> Iterator[str]:
    """The lines of the file."""
    route, grid = table.route, table.route.grid
    yield (_HEAD + (_DOORS if isinstance(route, Route) else _SHARES)).rstrip("\n")
    yield f"strip {grid.n:x} {grid.bits:x}"
    yield " ".join(["places", *(_dots(*p) for p in grid.places)])
    edges = zip(grid.ends, grid.price, strict=True)
    yield " ".join(["edges", *(_dots(a, b, q) for (a, b), q in edges)])
    sizes = *route.ratio, route.mid, route.base, route.bits, route.ruler.fine, table.width
    yield " ".join(["lanes", *(format(x, "x") for x in sizes)])
    if isinstance(route, Shares):
        yield from _values(table, route)
        return
    for stop in route.stops:
        door = stop.door
        yield f"door {_dots(door.place, door.back, door.ahead, door.hold)} {stop.exponent:x}"
        for fan in stop.fans:
            runs = (
                f"{_dots(*(e for e, _, _ in lot.arcs))}:{_dots(lot.turn, lot.low, lot.high)}"
                for lot in fan.lots
            )
            yield " ".join([f"to {fan.next:x} {fan.kin:x} {fan.kout:x}", *runs])


def _join(*parts: Any) -> str:
    """Numbers in hexadecimal digits, and texts as they are."""
    return " ".join(p if isinstance(p, str) else format(p, "x") for p in parts)


def _items(values: Sequence[Any], write: Callable[[Any], str] = _join) -> str:
    return _join(len(values), *map(write, values))


def _tuple(values: Iterable[int]) -> str:
    return _join(*values)


def _named(stem: str, count: int) -> str:
    return _join(count, *(f"@{stem}{i}" for i in range(count)))


def _stop(stop: Stop, forms: list[tuple[int, int]]) -> str:
    """A door with the numbers of the forms of its gaps and runs."""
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
        for f, of in zip(stop.fans, forms, strict=True)
    ]
    ends = _join(
        *(_items(gaps, lambda same: _items(same, _tuple)) for gaps in (stop.ins, stop.outs)),
        *(_items(stop.tails, lambda arcs: _tuple(chain(*arcs))), len(stop.tails)),
    )
    door = stop.door.place, stop.door.back, stop.door.ahead, stop.door.hold
    return _join(*door, stop.team, stop.exponent, _items(fans), ends)


def _pick(pick: Pick) -> str:
    other = [] if pick.other is None else [pick.other]
    numbers = pick.own, pick.gap, pick.low, pick.high, pick.link, pick.kind
    return _join(_items(pick.marks), _items(other), *numbers)


def _values(table: Table, route: Shares) -> Iterator[str]:
    """The doors, the marks and the shares. The last line is the Lean structure ``Pool``."""
    for i, (stop, forms) in enumerate(zip(route.stops, table.forms.of, strict=True)):
        yield f"stop{i} Stop {_stop(stop, forms)}"
    marks, wide = route.marks, route.grid.bits + 1
    yield f"out Tree Nat {_items(route.symptoms.events)}"
    yield f"ks List Nat {_items(route.counts)}"
    # a tree that has only some of the entries
    yield f"parts Tree Nat * {_items(sorted(route.parts.items()), _tuple)}"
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
        picks = [_items(fan.lots, lambda lot: _items(lot.picks, _pick)) for fan in stop.fans]
        yield f"pick{i} List List List Pick {_items(picks)}"
    columns = (
        pack(width, (getattr(mark, name) for mark in marks))
        for name, width in (("edge", 20), ("event", 20), ("level", 20), ("rate", wide))
    )
    yield "pool Pool " + _join(
        *("@route", len(marks), *columns, "@parts", "@bonds", len(route.bonds)),
        *(_named("crew", len(route.crews)), len(route.crews)),
        _named("pick", len(route.stops)),
    )
