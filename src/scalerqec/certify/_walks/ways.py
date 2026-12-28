"""The certificate of a lower end in a small file: the ways through the strip with their weights.

All other numbers follow from these with sums, products and comparisons of whole numbers: what the
rivals of a window cost, the forms of the gaps, and the rows of the table. :func:`read_ways` computes
them again, so it says exactly what a reader of the file has to do. No number in it is rounded
by a floating-point operation, and none is chosen: the choices are all in the file.

The head of the file says how it is written.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from fractions import Fraction

from .._strip import Strip
from .doors import Door, Fan, Lot, Route, Step, Stop
from .forms import Forms
from .grid import Grid
from .limits import Limits
from .ruler import Ruler
from .table import Table

HEADER = """\
# A lower end of a logical error rate: all ways through the strip that count, with their weights.
# In this file: places, edges with their probabilities, doors, and the runs between the doors.
# Not in this file, because it follows: what the rivals cost, and the table with the sums.
# All numbers are hexadecimal, and a.b.c is a list.
#   strip   how many places, and the bits of a probability
#   places  level.a.b for each place; then come the far side and the near side
#   edges   place.place.probability for each edge
#   lanes   the ratio of two lanes as two numbers, the lanes on each side of the middle one, and the
#           bits of a weight, of a number in the table, of a price, and of a lane
#   door    place.back.ahead.hold and its exponent, from the far side to the near side
#   to      a door that comes next, the class of the gap there and here, and all runs to this door,
#           each as edge.edge.edge:lane.weight.weight
"""


def _dots(*values: int) -> str:
    return ".".join(format(v, "x") for v in values)


def _numbers(text: str) -> list[int]:
    return [int(v, 16) for v in text.split(".")]


def ways(table: Table) -> Iterator[str]:
    """The lines of the file."""
    route = table.route
    if not isinstance(route, Route):
        raise ValueError("marks with shares are not in this file yet")
    grid = route.grid
    yield HEADER.rstrip("\n")
    yield f"strip {grid.n:x} {grid.bits:x}"
    yield " ".join(["places", *(_dots(*p) for p in grid.places)])
    edges = zip(grid.ends, grid.price, strict=True)
    yield " ".join(["edges", *(_dots(a, b, q) for (a, b), q in edges)])
    sizes = *route.ratio, route.mid, route.base, route.bits, route.ruler.fine, table.width
    yield " ".join(["lanes", *(format(x, "x") for x in sizes)])
    for stop in route.stops:
        door = stop.door
        # the exponent at the far side can be negative if the noise is strong
        yield f"door {_dots(door.place, door.back, door.ahead, door.hold)} {stop.exponent:x}"
        for fan in stop.fans:
            runs = (
                f"{_dots(*(e for e, _, _ in lot.arcs))}:{_dots(lot.turn, lot.low, lot.high)}"
                for lot in fan.lots
            )
            yield " ".join([f"to {fan.next:x} {fan.kin:x} {fan.kout:x}", *runs])


class _Given(Route):
    """The doors and the runs of a file."""

    def __init__(self, grid: Grid, ruler: Ruler, sizes: list[int], lines: list[list[str]]) -> None:
        self._lines = lines
        num, den, mid, base, bits = sizes
        super().__init__(grid, ruler, (num, den), mid, base, bits)
        blocks = iter(self._blocks)
        for stop in self.stops:
            stop.exponent, fans = next(blocks)
            for fan, (_, kin, kout, runs) in zip(stop.fans, fans, strict=True):
                fan.kin, fan.kout = kin, kout
                for lot, (path, weights) in zip(fan.lots, runs, strict=True):
                    if [e for e, _, _ in lot.arcs] != path:
                        raise ValueError("the runs are not in order")
                    lot.turn, lot.low, lot.high = weights
        self._classes()

    def _find(self) -> dict[Door, list[Step]]:
        """The doors and runs of the file in the form of the search."""
        self._blocks: list[
            tuple[int, list[tuple[int, int, int, list[tuple[list[int], list[int]]]]]]
        ]
        self._blocks = []
        for word, *rest in self._lines:
            if word == "door":
                place, back, ahead, hold = _numbers(rest[0])
                self.doors.append(Door(place, back, ahead, hold))
                self._blocks.append((int(rest[1], 16), []))
            else:
                to, kin, kout = (int(x, 16) for x in rest[:3])
                runs = [
                    (_numbers(a), _numbers(b)) for a, _, b in (x.partition(":") for x in rest[3:])
                ]
                self._blocks[-1][1].append((to, kin, kout, runs))
        steps: dict[Door, list[Step]] = {}
        for door, (_, fans) in zip(self.doors, self._blocks, strict=True):
            steps[door] = found = []
            for to, _, _, runs in fans:
                for path, _ in runs:
                    arcs, x = [], door.place
                    for e in path:
                        a, b = self.grid.ends[e]
                        arcs.append((e, x, b if x == a else a))
                        x = arcs[-1][2]
                    flat = sum(not self.grid.rises(arc) for arc in arcs)
                    found.append((self.doors[to], tuple(arcs), flat))
        return steps

    def _classes(self) -> None:
        """Put the gaps into the classes of the file."""

        def grouped(of: Iterable[tuple[tuple[int, int], int]]) -> list[list[tuple[int, int]]]:
            out: dict[int, list[tuple[int, int]]] = {}
            for gap, k in dict(of).items():
                out.setdefault(k, []).append(gap)
            return [out[k] for k in range(len(out))]

        leads: list[list[tuple[tuple[int, int], int]]] = [[] for _ in self.stops]
        for stop in self.stops:
            for fan in stop.fans:
                leads[fan.next].append(((stop.door.place, stop.door.back), fan.kin))
            if stop.fans:
                ends = ((self.stops[f.next].door, f.kout) for f in stop.fans)
                stop.outs = grouped(((d.place, d.ahead), k) for d, k in ends)
        for stop, found in zip(self.stops[:-1], leads):
            stop.ins = grouped(found)

    def weigh(self, stop: Stop, fan: Fan, lot: Lot) -> None:
        """The weights are in the file."""


class _Filled(Table):
    """The rows for the exponents of the file."""

    def _fill(self, i: int, stop: Stop) -> None:
        lots = [(fan, lot) for fan in stop.fans for lot in fan.lots]
        copies = [self._copies(True, [lot]) for _, lot in lots]
        own = self._own_rows(i, stop, lots, copies)
        gap = self._gap_rows(i, stop, [self._copies(False, fan.lots) for fan in stop.fans])
        self._append(stop, lots, copies, own, gap)


def read_ways(lines: Iterable[str]) -> tuple[Table, Limits]:
    """The whole certificate from the lines of the file."""
    words = [line.split() for line in lines if line.strip() and not line.startswith("#")]
    (_, count, unit), (_, *places), (_, *edges), (_, *lanes), *doors = words
    n, bits = int(count, 16), int(unit, 16)
    ends = [_numbers(x) for x in edges]
    links = [(a, b, 1) for a, b, _ in ends]
    strip = Strip(list(range(n)), [], [], links, [0] * n, [0] * len(links))
    spots = [(p[0], p[1], p[2]) for p in map(_numbers, places)]
    grid = Grid(strip, [Fraction(q, 1 << bits) for _, _, q in ends], spots, bits)
    *sizes, fine, width = (int(x, 16) for x in lanes)
    route = _Given(grid, Ruler(grid, fine), sizes, doors)
    limits = Limits(grid)
    return _Filled(route, Forms(route, limits), width), limits
