"""Parts of a strip that have the form of a surface code, such as the blocks of a lattice surgery.

A decoder that is told which of the other faults happened is at least as good. So a lower end for the
noise in some parts of the strip is one for the circuit. Here are found parts that fit to a
:class:`.grid.Grid`, one after the other. They are laid out far from each other in the same grid.

A decoder that reads some detectors can as well answer the question for the observable together with
these detectors, see the Lean file ``Shift``. With the right detectors only faults at a side of the
strip flip the observable, also if it is the outcome of a surgery, which is a product of many results.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from itertools import combinations_with_replacement, pairwise, product
from math import floor, sqrt

import stim

from .._model import Unsupported, read_circuit
from .._strip import Strip
from .grid import Place, Spot, fits, levels

_APART = 6
"""How far the coordinates of two parts are from each other, at least."""

Map = Callable[[int, int], tuple[int, int]]
"""The coordinates of a node, from its number in the strip and its level."""


@dataclass
class _Part:
    nodes: list[int]
    edges: list[int]
    places: list[Place]
    top: int
    worth: float


def shifted(circuit: stim.Circuit, detectors: Sequence[int]) -> stim.Circuit:
    """The circuit whose observable is the observable together with these detectors."""
    results, sets = circuit.num_measurements, read_circuit(circuit).detectors
    out = circuit.flattened()
    for d in detectors:
        if sets[d]:
            targets = [stim.target_rec(r - results) for r in sets[d]]
            out.append("OBSERVABLE_INCLUDE", targets, 0)
    return out


def _moments(circuit: stim.Circuit, detectors: Sequence[int]) -> dict[int, Spot]:
    """The positions of these detectors, and the round of each one. Checks that begin later, such as
    those between the blocks of a lattice surgery, begin with a later round.
    """
    program, at = read_circuit(circuit), circuit.get_final_qubit_coordinates()
    qubit = {op[2]: op[1] for op in program.ops if op[0] == "M"}
    tick, moment = 0, []
    for ins in circuit.flattened():
        tick += ins.name == "TICK"
        moment += [tick] * ins.num_measurements
    last = {d: moment[max(program.detectors[d])] for d in detectors}
    number = {m: i for i, m in enumerate(sorted(set(last.values())))}
    out: dict[int, Spot] = {}
    before: dict[tuple[float, float], int] = {}
    for d in sorted(detectors, key=lambda d: max(program.detectors[d])):
        place = at.get(qubit[min(program.detectors[d])], [])
        if len(place) >= 2:
            x, y = place[:2]
            before[x, y] = max(number[last[d]], before.get((x, y), -1) + 1)
            out[d] = (x, y, before[x, y])
    return out


def within(strip: Strip, nodes: Sequence[int], edges: Sequence[int]) -> Strip:
    """The strip with these nodes and edges only."""
    number = {x: i for i, x in enumerate(nodes)}
    number |= {strip.far: len(nodes), strip.near: len(nodes) + 1}
    links = [strip.links[e] for e in edges]
    return replace(
        strip,
        detectors=[strip.detectors[x] for x in nodes],
        edges=[strip.edges[e] for e in edges],
        links=[(number[a], number[b], w) for a, b, w in links],
        side=[strip.side[x] for x in nodes],
        forest=[],
    )


def _grown(strip: Strip, nodes: list[int], place: Map, price: Sequence[Fraction]) -> _Part | None:
    """The part of these nodes whose edges fit to the places, found by leaving out the others until
    nothing changes.
    """
    inside = {*nodes, strip.near, strip.far}
    edges = [e for e, (a, b, _) in enumerate(strip.links) if a in inside and b in inside]
    while nodes and edges:
        part = within(strip, nodes, edges)
        level = levels(part)
        top = level[part.far]
        if top < 2:
            return None
        found: dict[int, Place] = {}
        for i, x in enumerate(nodes):
            spot = (level[i], *place(x, level[i]))
            if 0 < level[i] < top and spot not in found.values():
                found[i] = spot
        # edges to the sides leave from the first and from the last level
        ends = found | {part.near: (0, 0, 0), part.far: (top, 0, 0)}
        good = [
            e
            for e, (a, b, _) in zip(edges, part.links, strict=True)
            if a in ends
            and b in ends
            and (
                fits(ends[a], ends[b]) if max(a, b) < part.n else abs(ends[a][0] - ends[b][0]) == 1
            )
        ]
        if len(found) == len(nodes) and len(good) == len(edges):
            low = [min(p[i] for p in found.values()) for i in (1, 2)]
            places = [(p[0], p[1] - low[0], p[2] - low[1]) for p in found.values()]
            return _Part(nodes, edges, places, top, _worth(part, level, [price[e] for e in edges]))
        nodes, edges = [nodes[i] for i in found], good
    return None


def _worth(part: Strip, level: Sequence[int], price: Sequence[Fraction]) -> float:
    """How much the shortest ways from side to side count, about: a decoder cannot tell the two
    halves of a way apart, and the smaller one of two numbers is about the root of their product.
    """
    ups: list[list[tuple[int, float]]] = [[] for _ in level]
    for (a, b, _), chance in zip(part.links, price, strict=True):
        if level[a] != level[b]:
            low, high = sorted((a, b), key=level.__getitem__)
            ups[low].append((high, sqrt(chance)))
    sums = [0.0] * len(level)
    sums[part.near] = 1.0
    for x in sorted(range(len(level)), key=level.__getitem__):
        for y, root in ups[x]:
            sums[y] += sums[x] * root
    return sums[part.far]


def _maps(at: Sequence[Spot], nodes: Sequence[int]) -> Iterator[Map]:
    """Places for the nodes: for a part whose sides are opposite edges of a block, in each direction
    along them, and for one whose sides are two moments.
    """
    for axis in (0, 1):
        values = sorted({at[x][axis] for x in nodes})
        apart = min((y - x for x, y in pairwise(values)), default=1)
        for (start, step), odd in product(((values[0], apart), (values[-1], -apart)), (0, 1)):

            def along(x: int, up: int, axis=axis, start=start, step=step, odd=odd):
                a = (round((at[x][axis] - start) / step) + up + odd) // 2
                return a, a + at[x][2]

            yield along
    spots = {at[x][:2] for x in nodes}
    lines = [
        sum(abs(p - q) for p, q in zip(a, b, strict=True)) for a in spots for b in spots if a < b
    ]
    apart, signs = min(lines, default=1), (1, -1)
    for turned, wide, odd, u, v in product((False, True), (1, 2), (0, 1), signs, signs):

        def across(x: int, up: int, turned=turned, step=wide * apart, odd=odd, u=u, v=v):
            a, b, _ = at[x]
            a, b = (a + b, a - b) if turned else (a, b)
            return u * floor(a / step + odd / 2 + 0.6), v * floor(b / step + odd / 2 + 0.6)

        yield across


def _blocks(strip: Strip, at: Sequence[Spot]) -> list[list[int]]:
    """The nodes of each block: neighbours that are there from the same time to the same time."""
    times: dict[tuple[float, float], set[int]] = {}
    for x, y, t in at:
        times.setdefault((x, y), set()).add(t)
    ends = {spot: (min(ts), max(ts)) for spot, ts in times.items()}
    block = {spot: {spot} for spot in times}
    for a, b, _ in strip.links:
        if max(a, b) < strip.n:
            p, q = at[a][:2], at[b][:2]
            if ends[p] == ends[q] and block[p] is not block[q]:
                block[p] |= block[q]
                for spot in block[q]:
                    block[spot] = block[p]
    return [
        [x for x in range(strip.n) if at[x][:2] in spots]
        for spots in {id(b): b for b in block.values()}.values()
    ]


def parts_of(
    strip: Strip, circuit: stim.Circuit, price: Sequence[Fraction]
) -> tuple[Strip, list[Place]]:
    """The likely parts of the strip that have the form of a surface code, with their places.

    Args:
        strip: The part of the matching graph that the observable crosses. No edge between two
            detectors may flip the observable, see :func:`shifted`.
        circuit: The circuit, with coordinates for its qubits.
        price: How likely each edge of the strip is.

    Raises:
        Unsupported: if there is no such part.
    """
    spots, found = _moments(circuit, strip.detectors), list[_Part]()
    at = [spots[d] for d in strip.detectors] if len(spots) == strip.n else []
    left = set(range(strip.n)) if at else set()
    windows = list(combinations_with_replacement(sorted({t for _, _, t in at}), 2))
    # one part in each block, the largest block first, and with the last block all that is left
    *blocks, last = sorted(_blocks(strip, at), key=len, reverse=True) if at else [[]]
    choices: list[list[list[int]]] = [*([block] for block in blocks), [last, sorted(left)]]
    for choice in choices:
        tries = [
            part
            for block in choice
            for low, high in windows
            if (nodes := [x for x in block if x in left and low <= at[x][2] <= high])
            for place in _maps(at, nodes)
            if (part := _grown(strip, nodes, place, price)) and part.top == (found or [part])[0].top
        ]
        if tries:
            found.append(max(tries, key=lambda part: part.worth))
            left -= {*found[-1].nodes}
    if not found:
        raise Unsupported(
            "a matching graph that does not have the form of a surface code, "
            "or a circuit without QUBIT_COORDS for the ancillas"
        )
    places: dict[int, Place] = {}
    edges: list[int] = []
    for part in found:
        shift = max((max(p[1:]) + _APART for p in places.values()), default=0)
        moved = ((up, a + shift, b + shift) for up, a, b in part.places)
        places |= zip(part.nodes, moved, strict=True)
        edges += part.edges
    nodes = sorted(places)
    return within(strip, nodes, sorted(edges)), [places[x] for x in nodes]
