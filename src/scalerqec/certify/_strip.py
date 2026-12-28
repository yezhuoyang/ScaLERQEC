"""The part of the matching graph that the observable crosses, and the prices of its edges.

Nodes are numbered from 0; the boundary behind the observable is called *near*, the other one *far*.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass
from fractions import Fraction

import stim

from ._model import Edge, Program, Unsupported, effects, error_model, matching_graph


@dataclass
class Strip:
    """The component of a matching graph that the observable crosses."""

    detectors: list[int]  # node i is detector detectors[i]
    edges: list[Edge]
    rest: list[Edge]  # the edges of the other components
    links: list[tuple[int, int, int]]  # the edges again, as (node, node, weight)
    side: list[int]  # gauge: which side of the observable's cut the node lies on
    forest: list[int]  # for each edge the detector plus one that it adds to a spanning forest, or 0

    @property
    def n(self) -> int:
        """The number of detectors in the strip."""
        return len(self.detectors)

    @property
    def far(self) -> int:
        """The node of the far boundary."""
        return self.n

    @property
    def near(self) -> int:
        """The node of the near boundary, which is behind the observable."""
        return self.n + 1

    @property
    def starts(self) -> list[int]:
        """Where a run can begin."""
        return [*range(self.n), self.near]

    def ends(self) -> list[list[int]]:
        """The edges at each node."""
        at: list[list[int]] = [[] for _ in range(self.n + 2)]
        for i, (u, v, _) in enumerate(self.links):
            at[u].append(i)
            at[v].append(i)
        return at


def _in_order(edges: list[Edge]) -> tuple[list[Edge], list[int]]:
    """Sort the edges by their detectors, such that some of them form a forest that grows from the
    boundary.

    Also returns the detector plus one that each edge adds to the forest, or 0. Detectors are
    numbered in the order of time, so the edges that the faults in one part of a circuit flip get
    numbers close to each other.
    """
    at: dict[int, list[int]] = {}
    for i, e in enumerate(edges):
        for a in e.detectors:
            at.setdefault(a, []).append(i)
    heap = [(e.detectors[0], i) for i, e in enumerate(edges) if len(e.detectors) == 1]
    heapq.heapify(heap)
    seen: set[int] = set()
    adds = [0] * len(edges)
    place = [(max(e.detectors), len(edges)) for e in edges]
    last = 0
    while heap:
        top, i = heapq.heappop(heap)
        for a in edges[i].detectors:
            if a not in seen:
                last = max(last, top)
                adds[i], place[i] = a + 1, (last, len(seen))
                seen.add(a)
                for j in at[a]:
                    if not seen.issuperset(edges[j].detectors):
                        heapq.heappush(heap, (max(edges[j].detectors), j))
    if len(seen) < len(at):
        lost = min(set(at) - seen)
        raise Unsupported(
            f"no boundary can be reached from detector {lost}, so some syndromes have no matching"
        )
    order = sorted(range(len(edges)), key=place.__getitem__)
    return [edges[i] for i in order], [adds[i] for i in order]


def find_strip(graph: list[Edge]) -> Strip:
    """Cut the graph along the observable. Raises :class:`Unsupported` if the observable is not such
    a cut.
    """
    observables = {o for e in graph for o in e.observables}
    if not observables:
        raise Unsupported("no edge of the matching graph flips an observable")
    if len(observables) > 1:
        raise Unsupported("more than one observable")
    parent: dict[int, int] = {a: a for e in graph for a in e.detectors}

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in graph:
        if len(e.detectors) == 2:
            parent[root(e.detectors[0])] = root(e.detectors[1])
    roots = {root(e.detectors[0]) for e in graph if e.observables}
    if len(roots) > 1:
        raise Unsupported("the observable crosses more than one component of the matching graph")
    (r,) = roots
    detectors = [a for a in sorted(parent) if root(a) == r]
    number = {a: i for i, a in enumerate(detectors)}
    edges, fresh = _in_order([e for e in graph if e.detectors[0] in number])
    rest, fresh_rest = _in_order([e for e in graph if e.detectors[0] not in number])

    neighbours: list[list[tuple[int, int]]] = [[] for _ in detectors]
    for e in edges:
        if len(e.detectors) == 2:
            a, b = (number[x] for x in e.detectors)
            neighbours[a].append((b, len(e.observables)))
            neighbours[b].append((a, len(e.observables)))
    side = [-1] * len(detectors)
    side[0] = 0
    stack = [0]
    while stack:
        a = stack.pop()
        for b, flips in neighbours[a]:
            if side[b] < 0:
                side[b] = side[a] ^ flips
                stack.append(b)
            elif side[b] != side[a] ^ flips:
                raise Unsupported(
                    "the observable is not a cut between two boundaries of the matching graph"
                )
    n = len(detectors)
    links = []
    for e in edges:
        ends = [number[x] for x in e.detectors]
        if len(ends) == 1:
            ends.append(n + 1 if len(e.observables) ^ side[ends[0]] else n)
        links.append((ends[0], ends[1], e.weight))
    if not {n, n + 1} <= {v for _, v, _ in links}:
        raise Unsupported(
            "the observable does not separate two boundaries: it is a function of the syndrome"
        )
    forest = fresh + fresh_rest
    return Strip(detectors, edges, rest, links, side, forest)


def edge_prices(strip: Strip, program: Program) -> list[Fraction]:
    """Add up the probabilities of all faults behind each edge."""
    detectors, sets = set(strip.detectors), len(program.detectors)
    names = [1 << d if d in detectors else 0 for d in range(sets)] + [1 << sets] * len(
        program.observables
    )
    index = {
        sum(1 << d for d in e.detectors) | (len(e.observables) << sets): i
        for i, e in enumerate(strip.edges)
    }
    total = [Fraction(0)] * len(strip.edges)
    for p, effect in effects(program, names):
        if effect:
            if effect == 1 << sets:
                raise Unsupported("a fault that flips the observable without any detector")
            if effect not in index:
                raise Unsupported("a fault that does not flip a single edge of the matching graph")
            total[index[effect]] += p
    return total


def strip_detectors(circuit: stim.Circuit) -> list[int]:
    """The detectors that a matching decoder for the circuit reads: those in the part of
    PyMatching's graph that the observable crosses.

    Raises:
        Unsupported: if there is no such graph, or if the observable crosses more than one of its
            parts.
    """
    model, _ = error_model(circuit)
    return sorted(find_strip(matching_graph(model)).detectors)
