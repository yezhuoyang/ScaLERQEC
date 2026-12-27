"""What ``corrects T | …`` says for one graph.

``T`` is any set of edges: the errors that have happened. If it satisfies the condition behind the bar, the
decoder has an answer, and the answer is what ``T`` flips. The condition has parts with ``∧`` between them:

============================================  =========================================================
``k·weight(T) < g.distance``                  what the edges in ``T`` weigh, against the `distance`
``|T| ≤ n``                                   how many they are
``g.edges + g.detectors < n``                 about the graph, with ``<``, ``≤``, ``=``, ``+`` and ``·``
``∀ e < g.edges, |g.ends[e]| ≤ 2 ∧ …``        about each edge: its detectors, and ``g.weight[e]``
============================================  =========================================================

The weights are the whole numbers ``g.weight``, which the decoder gets, and not the exact logarithms: see
:func:`scalerqec.decoder_names.weight_of`. So the distance is one of weights, too, and no number of errors.

``written/lean/DecoderProof/Meant.lean`` says the same in Lean, with ``Value.holds``.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from .decoder_names import Graph
from .decoder_tree import (
    SIZES,
    Below,
    Big,
    Binary,
    Field,
    Length,
    Name,
    Number,
    Power,
    Value,
    Weight,
)
from .language.shown import many
from .language.source import LanguageError
from .promised import Sums
from .promises import Promise

_FORMS = (
    "a condition of corrects has parts such as 2·weight(T) < g.distance, |T| ≤ 3, g.edges < 100 or "
    "∀ e < g.edges, |g.ends[e]| ≤ 2, with ∧ between them"
)
_COMPARED = {"<": int.__lt__, "≤": int.__le__, "=": int.__eq__}


# ---------------------------------------------------------------- the distance


def distance(g: Graph) -> float:
    """The weight of the lightest set of edges that flips an observable and no detector: ``g.distance``.
    It is infinite if there is no such set.

    For a graph for matching this is a shortest path. Otherwise it is a search.

    Raises:
        ValueError: if the search takes too long, or if it needs a package that is missing.
    """
    if any(len(ends) > 2 for ends, _, _ in g.edges):
        return _searched(g)
    at: list[list[tuple[int, int, int]]] = [[] for _ in range(g.detectors + 1)]
    pairs = []
    for ends, flips, w in g.edges:
        a, b = (*ends, g.detectors, g.detectors)[:2]
        pairs.append((a, b))
        at[a].append((b, flips, w))
        at[b].append((a, flips, w))
    best = math.inf
    for k in range(g.observables):
        # a closed way that flips this observable has an edge that does. The rest of it goes from one end of
        # this edge to the other one and flips the observable an even number of times
        for (a, b), (_, flips, w) in zip(pairs, g.edges, strict=True):
            if flips >> k & 1:
                best = min(best, w + _way(at, a, b, k, best - w))
    return best


def _way(at: list[list[tuple[int, int, int]]], a: int, b: int, k: int, most: float) -> float:
    """The length of the shortest way from ``a`` to ``b`` that flips observable ``k`` an even number of times,
    if it is below ``most``.
    """
    known, left = {(a, 0): 0}, [(0, a, 0)]
    while left:
        far, v, odd = heapq.heappop(left)
        if far >= most:
            break
        if (v, odd) == (b, 0):
            return far
        if far > known[v, odd]:
            continue
        for u, flips, w in at[v]:
            there = u, odd ^ (flips >> k & 1)
            if far + w < known.get(there, math.inf):
                known[there] = far + w
                heapq.heappush(left, (far + w, *there))
    return math.inf


def _searched(g: Graph) -> float:
    """The same for edges with any number of detectors: each observable is a detector more."""
    from .hypergraph import Hypergraph, needs_numba

    needs_numba("the distance of a graph with more than two detectors at an edge")
    best = math.inf
    for k in range(g.observables):
        rows = [(w, (*ends, g.detectors) if f >> k & 1 else ends, ()) for ends, f, w in g.edges]
        joint = Hypergraph(rows, g.detectors + 1, 0)
        wanted = np.zeros((1, g.detectors + 1), np.uint8)
        wanted[0, -1] = 1
        found = joint.lightest_batch(wanted, ties=False)
        if not found.finished[0]:
            raise ValueError("the search for the distance of this graph takes too long")
        if found.weight[0] >= 0:
            best = min(best, int(found.weight[0]))
    return best


def far(promises: Sequence[Corrects], g: Graph) -> str:
    """One line about the `distance` of a graph, if a promise is about it. Otherwise nothing."""
    times = max((which.times for which in promises), default=0)
    if not times:
        return ""
    weight = distance(g)
    if weight == math.inf:
        return "no set of edges flips an observable and no detector, so every number is below g.distance"
    heavy = max(w for _, _, w in g.edges)
    most = min(int(max(weight - 1, 0) // (times * heavy)) if heavy else len(g.edges), len(g.edges))
    return (
        f"g.distance = {weight:,}, in the units of g.weight. The heaviest edge weighs {heavy:,}, so every set of at "
        f"most {many(most, 'edge')} satisfies {times}·weight(T) < g.distance, and larger sets of lighter edges do, too"
    )


# ---------------------------------------------------------------- the condition


def _parts(e: Value) -> Iterator[Value]:
    """The parts with ``∧`` between them."""
    if isinstance(e, Binary) and e.sign == "∧":
        yield from _parts(e.left)
        yield from _parts(e.right)
    else:
        yield e


def _number(e: Value, g: Graph, names: dict[str, int]) -> int:
    """A number that depends on the graph."""
    if isinstance(e, Number):
        return e.value
    if isinstance(e, Name):
        return names[e.text]
    if isinstance(e, Power):
        return _number(e.of, g, names) ** e.to
    if isinstance(e, Binary):
        a, b = _number(e.left, g, names), _number(e.right, g, names)
        return a + b if e.sign == "+" else a * b
    if isinstance(e, Length):
        assert isinstance(e.of, Field) and e.of.at is not None
        return len(g.edges[_number(e.of.at, g, names)][0])
    assert isinstance(e, Field)
    if e.at is not None:
        return g.edges[_number(e.at, g, names)][2]
    return len(g.edges) if e.what == "edges" else int(getattr(g, e.what))


def _true(e: Value, g: Graph, names: dict[str, int]) -> bool:
    """Whether a part about the graph is true."""
    if isinstance(e, Big):
        assert isinstance(e.over, Below)
        numbers = range(_number(e.over.first, g, names), _number(e.over.end, g, names))
        return all(_true(p, g, {**names, e.over.name: i}) for i in numbers for p in _parts(e.of))
    assert isinstance(e, Binary)
    return _COMPARED[e.sign](_number(e.left, g, names), _number(e.right, g, names))


@dataclass(frozen=True)
class Corrects:
    """Which sets of edges a decoder promises to correct.

    Attributes:
        promise: The promise.
        graph: The name of the graph in it.
    """

    promise: Promise
    graph: str = "g"

    def __post_init__(self) -> None:
        """Look at every part.

        Raises:
            LanguageError: if there is one that has no meaning here.
        """
        self._sorted  # noqa: B018

    @cached_property
    def _sorted(self) -> tuple[list[int], list[int], list[Value]]:
        """The numbers ``n`` in ``|T| ≤ n``, the numbers ``k`` in ``k·weight(T) < g.distance``, and the parts
        about the graph.
        """
        p = self.promise
        if not p.errors:
            return [int(p.number)], [], []
        few, times, about = [], [], []
        size, weight = Length(Name(p.errors)), Weight(Name(p.errors))
        distance = Field(self.graph, "distance", None)
        for e in _parts(p.number):
            left, sign, right = (e.left, e.sign, e.right) if isinstance(e, Binary) else (e, "", e)
            if (left, sign) == (size, "≤") and isinstance(right, Number):
                few.append(right.value)
            elif (left, sign, right) == (weight, "<", distance):
                times.append(1)
            elif isinstance(left, Binary) and (sign, right) == ("<", distance):
                if not (
                    left.sign == "·" and left.right == weight and isinstance(left.left, Number)
                ):
                    raise LanguageError(f"'{e}' has no meaning here: {_FORMS}", e.place)
                times.append(left.left.value)
            elif self._says(e, ()):
                about.append(e)
            else:
                raise LanguageError(f"'{e}' has no meaning here: {_FORMS}", e.place)
        return few, times, about

    def _says(self, e: Value, names: tuple[str, ...]) -> bool:
        """Whether this is a statement about the graph. The names are those of edges."""
        if isinstance(e, Big) and isinstance(e.over, Below) and e.sign == "∀":
            every = e.over.end == Field(self.graph, "edges", None) and self._counts(
                e.over.first, names
            )
            return every and all(self._says(part, (*names, e.over.name)) for part in _parts(e.of))
        if not isinstance(e, Binary) or e.sign not in _COMPARED:
            return False
        return self._counts(e.left, names) and self._counts(e.right, names)

    def _counts(self, e: Value, names: tuple[str, ...]) -> bool:
        """Whether this is a number about the graph."""
        if isinstance(e, Binary):
            return e.sign in "+·" and self._counts(e.left, names) and self._counts(e.right, names)
        if isinstance(e, Power):
            return self._counts(e.of, names)
        if isinstance(e, Name):
            return e.text in names
        field, tables = (e.of, ("ends",)) if isinstance(e, Length) else (e, ("weight",))
        if not isinstance(field, Field):
            return isinstance(e, Number)
        if field.at is None:
            return field is e and field.graph == self.graph and field.what in SIZES
        mine = field.graph == self.graph and field.what in tables
        return mine and isinstance(field.at, Name) and field.at.text in names

    def false(self, g: Graph) -> str:
        """The first part about the graph that is not true for this one, or "". Then nothing is promised."""
        return next((str(e) for e in self._sorted[2] if not _true(e, g, {})), "")

    @property
    def times(self) -> int:
        """The number ``k`` in ``k·weight(T) < g.distance``, or 0 if there is no such part."""
        return max(self._sorted[1], default=0)

    def tried(self, sets: int) -> str:
        """What is known after so many `sets` of edges were tried."""
        if self.promise.errors:
            return f"true for all {sets:,} sets of edges with this condition"
        few = self.promise.number
        return f"true for all sets of at most {many(int(few), 'edge')}" if few else "true"

    def sets(self, g: Graph, most: int) -> list[Sums] | None:
        """The sets of edges that satisfy the condition, without the parts about the graph.

        Args:
            g: The graph.
            most: How many sets there may be, at least 1.

        Returns:
            For each set what it flips, detectors and observables, and the set, all as bits. None if there
            are more than ``most``.

        Raises:
            ValueError: if the `distance` is needed and cannot be found.
        """
        few, times, _ = self._sorted
        size = min([*few, len(g.edges)])
        below = distance(g) if times else math.inf
        if below <= 0:
            return []
        order = sorted(range(len(g.edges)), key=lambda e: g.edges[e][2])
        edges = [
            (sum(1 << d for d in ends), flips, self.times * w, 1 << e)
            for e in order
            for ends, flips, w in (g.edges[e],)
        ]
        found = [(0, 0, 0)]
        last = [(0, 0, 0, 0, 0)]  # with the weight and the next edge, too
        for _ in range(size):
            longer = []
            for detectors, flips, chosen, weight, first in last:
                for e in range(first, len(edges)):
                    d, f, w, bit = edges[e]
                    if weight + w >= below:
                        break
                    longer.append((detectors ^ d, flips ^ f, chosen | bit, weight + w, e + 1))
                    if len(found) + len(longer) > most:
                        return None
            if not longer:
                break
            found += [row[:3] for row in longer]
            last = longer
        return found


__all__ = ["Corrects", "distance"]
