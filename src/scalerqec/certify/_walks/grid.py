"""The strip of a surface code as a grid of places, with whole numbers only.

Each node of the strip gets the place ``(level, a, b)``. An edge to the next level, called an *up*
edge, adds 0 or 1 to ``a`` and to ``b``. An edge within a level, called a *sideways* edge, changes one
of them by 1. The number of sideways edges on a way from one place to another then has a lower limit
that is a formula, :meth:`Grid.need`. Lean checks that all edges have this form.

If only a part of the strip has this form, such as one of the blocks of a lattice surgery, then the
other faults are given to the decoder for free, see :mod:`.parts`.
"""

from __future__ import annotations

from collections import Counter, deque
from collections.abc import Mapping, Sequence
from fractions import Fraction
from itertools import pairwise
from math import floor

import stim

from .._model import read_circuit
from .._strip import Strip
from .numbers import remembered, up_div

Place = tuple[int, int, int]
"""The level and the two coordinates."""

Arc = tuple[int, int, int]
"""An edge with a direction: the number of the edge, its tail and its head."""

NEVER = 10**6
"""More sideways edges than there are: no way leads there."""

Spot = tuple[float, float, int]
"""The position of a detector: two coordinates, and how many detectors are there before it."""


def spots(circuit: stim.Circuit) -> dict[int, Spot]:
    """The position of each detector, from the coordinates of the qubits.

    A detector is where the first qubit is that is measured for it: the ancilla of a stabilizer, also
    for the last detectors, which compare it with the data qubits. The coordinates of the detectors
    themselves have no fixed meaning.
    """
    program, at = read_circuit(circuit), circuit.get_final_qubit_coordinates()
    qubit = {op[2]: op[1] for op in program.ops if op[0] == "M"}
    out: dict[int, Spot] = {}
    seen: Counter[tuple[float, float]] = Counter()
    for i, records in enumerate(program.detectors):
        place = at.get(qubit[min(records)], []) if records else []
        if len(place) >= 2:
            x, y = place[:2]
            out[i] = (x, y, seen[x, y])
            seen[x, y] += 1
    return out


def levels(strip: Strip) -> list[int]:
    """The smallest number of edges between the near side and each node."""
    others: list[list[int]] = [[] for _ in range(strip.n + 2)]
    for a, b, _ in strip.links:
        others[a].append(b)
        others[b].append(a)
    level = [-1] * (strip.n + 2)
    level[strip.near] = 0
    todo = deque([strip.near])
    while todo:
        x = todo.popleft()
        if x == strip.far:
            continue
        for y in others[x]:
            if level[y] < 0:
                level[y] = level[x] + 1
                todo.append(y)
    return level


class Grid:
    """The strip as the Lean structure ``Sheet`` describes it.

    The nodes are numbered in the order of their places, then follow the far side ``n`` and the near
    side ``n + 1``. The sideways edges come first.

    Args:
        strip: The part of the matching graph that the observable crosses.
        price: For each edge of the strip a number that is at most the probability of the mark.
        places: The place of each node, see :func:`places_of` and :func:`.parts.parts_of`.
        bits: The prices are multiples of ``2 ** -bits``.

    """

    def __init__(
        self, strip: Strip, price: Sequence[Fraction], places: Sequence[Place], bits: int = 40
    ) -> None:
        n = self.n = strip.n
        self.far, self.near, self.bits, self.unit = n, n + 1, bits, 1 << bits
        level = levels(strip)
        self.top = level[strip.far]
        order = sorted(range(n), key=places.__getitem__)
        self.places: list[Place] = [places[x] for x in order]
        number = {x: i for i, x in enumerate(order)} | {strip.far: self.far, strip.near: self.near}
        self.detectors = [strip.detectors[x] for x in order]
        self.level = [p[0] for p in self.places] + [self.top, 0]

        links = [(a, b) if level[a] <= level[b] else (b, a) for a, b, _ in strip.links]
        flat = [level[a] == level[b] for a, b in links]
        self.order = sorted(range(len(links)), key=lambda e: not flat[e])
        """For each edge its number in the strip."""
        self.flats = sum(flat)
        self.ends = [(number[links[e][0]], number[links[e][1]]) for e in self.order]
        self.m = len(self.ends)
        self.price = [floor(price[e] * self.unit) for e in self.order]
        self.odds = [up_div(q * self.unit, self.unit - q) for q in self.price]
        self.outs: list[list[Arc]] = [[] for _ in range(n + 2)]
        for e, (a, b) in enumerate(self.ends):
            self.outs[a].append((e, a, b))
            if e < self.flats:
                self.outs[b].append((e, b, a))
        for arcs in self.outs:
            arcs.sort(key=lambda arc: arc[2])
        self.key = self._keys()

    def _keys(self) -> list[int]:
        """The strict order of the up edges, which decides between two readings with equal gains:
        first by the level, from both sides to the middle, then by the place.
        """
        top, base = self.top - 1, 4 * max(max(p[1:]) for p in self.places) + 4
        keys = []
        for e, (a, b) in enumerate(self.ends):
            if e < self.flats:
                keys.append(0)
                continue
            x, y = self.places[b if a == self.near else a], self.places[a if b == self.far else b]
            low = self.level[a]
            layer = 2 * low if 2 * low <= top else 2 * (top - low) + 1
            keys.append((layer * base + x[1] + y[1]) * base + x[2] + y[2])
        return keys

    def rises(self, arc: Arc) -> bool:
        """Whether the edge leads to the next level."""
        return arc[0] >= self.flats

    @remembered
    def need(self, x: int, y: int) -> int:
        """The least number of sideways edges on a way from ``x`` to ``y``."""
        if x == self.near or y == self.far:
            return 0
        if x == self.far or y == self.near:
            return NEVER
        (l, a, b), (m, c, d) = self.places[x], self.places[y]
        out = NEVER * max(l - m, 0)
        for u, v in ((a, c), (b, d)):
            out += max(u - v, 0) + max(v + l - u - m, 0)
        return out


def places_of(strip: Strip, spots: Mapping[int, Spot]) -> list[Place] | None:
    """The places if the whole strip has the form of a surface code, and else None."""
    level = levels(strip)
    tries = (_places(strip, level, spots, axis, sign) for axis in (0, 1) for sign in (1, -1))
    return next((p for p in tries if p), None)


def _places(
    strip: Strip, level: Sequence[int], spots: Mapping[int, Spot], axis: int, sign: int
) -> list[Place] | None:
    """The places if the coordinate ``axis`` runs along the sides, in the direction ``sign``, and
    None if an edge does not fit.
    """
    try:
        at = [(sign * spots[d][axis], spots[d][2]) for d in strip.detectors]
    except KeyError:
        return None
    values = sorted({x for x, _ in at})
    if len(values) < 2:
        return None
    apart = min(y - x for x, y in pairwise(values))
    raw = []
    for i, (x, t) in enumerate(at):
        a = (round((x - values[0]) / apart) + level[i]) // 2
        raw.append((a, a + t))
    low = [min(place[i] for place in raw) for i in (0, 1)]
    places = [(level[i], a - low[0], b - low[1]) for i, (a, b) in enumerate(raw)]
    if len(set(places)) < len(places):
        return None
    if all(fits(places[a], places[b]) for a, b, _ in strip.links if max(a, b) < strip.n):
        return places
    return None


def fits(a: Place, b: Place) -> bool:
    """Whether an edge between these places is an up edge or a sideways edge."""
    p, q = sorted((a, b))
    step = (q[1] - p[1], q[2] - p[2])
    return q[0] - p[0] <= 1 and step in (_UP if q[0] > p[0] else _SIDEWAYS)


_UP = ((0, 0), (0, 1), (1, 0), (1, 1))
_SIDEWAYS = ((1, 0), (-1, 0), (0, 1), (0, -1))
