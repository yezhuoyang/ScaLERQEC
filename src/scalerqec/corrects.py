"""What ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }`` says for one graph.

``T`` is any set of edges: the errors that have happened. If it satisfies the condition ``φ``, the decoder returns
what ``T`` flips, or, with ``{ c ≠ ⊥ }`` at the end, anything. The condition has parts with ``∧`` between them:

=============================================  =========================================================
``k·weight(T) < g.distance``                   what the edges in ``T`` weigh, against the `distance`
``|T| ≤ n``, ``2·|T| < g.edges``               how many they are
``weight(T) < n``                              what they weigh, against a number
``|∂T| ≤ n``                                   how many detectors fire
``T[2] = 0``, ``T[2] = 1``                     that the edge 2 is none of them, or that it is one
``g.edges + g.detectors < n``                  about the graph, with ``<``, ``≤``, ``=``, ``+``, ``·`` and ``^``
``∀ e < g.edges, |g.ends[e]| ≤ 2 ∧ …``         about each edge: its detectors, ``g.weight[e]`` and ``g.flips[e]``
``∀ d < g.detectors, g.near[d] = {d, d + 1}``  which edges are at a detector. Lists are compared as sets, with ``=``
                                               and ``≠``, and ``∅`` is the empty one
=============================================  =========================================================

The weights are the whole numbers ``g.weight``, which the decoder gets, and not the exact logarithms: see
:func:`scalerqec.decoder_names.weight_of`. So the distance is one of weights, too, and no number of errors.

``written/lean/DecoderProof/Meant.lean`` says the same in Lean, with ``Value.holds``.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cached_property
from typing import NamedTuple

import numpy as np

from .decoder_names import Graph
from .decoder_tree import (
    LISTS,
    SIZES,
    TABLES,
    Below,
    Big,
    Binary,
    Braces,
    Field,
    Flipped,
    Item,
    Length,
    Name,
    Number,
    Power,
    Value,
    Weight,
    parts,
    texts,
)
from .language.shown import many
from .language.source import LanguageError
from .promised import Sums
from .promises import Promise

_FORMS = (
    "a condition for a set T of edges has parts such as 2·weight(T) < g.distance, weight(T) < 1000, |T| ≤ 3, |∂T| ≤ 4, T[2] = 0, g.edges < 100 or "
    "∀ e < g.edges, |g.ends[e]| ≤ 2, with ∧ between them"
)
_COMPARED = {"<": int.__lt__, "≤": int.__le__, "=": int.__eq__, "≠": int.__ne__}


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
    """One line about the `distance` of a graph, if a promise is about it. Otherwise nothing. If nobody can find the
    distance here, the line says why.
    """
    times = max((which.times for which in promises), default=0)
    if not times:
        return ""
    try:
        weight = distance(g)
    except ValueError as error:
        return f"g.distance is not known here: {error}"
    if weight == math.inf:
        return "no set of edges flips an observable and no detector, so every number is below g.distance"
    heavy = max(w for _, _, w in g.edges)
    most = min(int(max(weight - 1, 0) // (times * heavy)) if heavy else len(g.edges), len(g.edges))
    return (
        f"g.distance = {weight:,}, in the units of g.weight. The heaviest edge weighs {heavy:,}, so every set of at "
        f"most {many(most, 'edge')} satisfies {times}·weight(T) < g.distance, and larger sets of lighter edges do, too"
    )


# ---------------------------------------------------------------- the condition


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
        return {"+": a + b, "·": a * b, "=": int(a == b)}[e.sign] if e.sign != "^" else a**b
    if isinstance(e, Length):
        assert isinstance(e.of, Field) and e.of.at is not None
        at = _number(e.of.at, g, names)
        return len(g.near[at] if e.of.what == "near" else g.edges[at][0])
    assert isinstance(e, Field)
    if e.at is not None:
        _, flips, weight = g.edges[_number(e.at, g, names)]
        return flips if e.what == "flips" else weight
    return len(g.edges) if e.what == "edges" else int(getattr(g, e.what))


def _true(e: Value, g: Graph, names: dict[str, int]) -> bool:
    """Whether a part about the graph is true."""
    if isinstance(e, Big):
        assert isinstance(e.over, Below)
        numbers = range(_number(e.over.first, g, names), _number(e.over.end, g, names))
        return all(_true(p, g, {**names, e.over.name: i}) for i in numbers for p in parts(e.of))
    assert isinstance(e, Binary)
    if is_list(e.left):
        same = _set(e.left, g, names) == _set(e.right, g, names)
        return same == (e.sign == "=")
    return _COMPARED[e.sign](_number(e.left, g, names), _number(e.right, g, names))


def is_list(e: Value) -> bool:
    """Whether this is a list of the graph, or numbers in braces."""
    return isinstance(e, Braces) or (isinstance(e, Field) and e.what in LISTS)


def _set(e: Value, g: Graph, names: dict[str, int]) -> set[int]:
    """The numbers in a list."""
    if isinstance(e, Braces):
        return {_number(x, g, names) for x in e.of}
    assert isinstance(e, Field) and e.at is not None
    at = _number(e.at, g, names)
    return {*(g.near[at] if e.what == "near" else g.edges[at][0])}


_Bound = tuple[int, str, Value]
"""``k``, the sign and ``n`` in ``k·x < n``."""


class _Parts(NamedTuple):
    """The parts of a condition.

    Attributes:
        few: What is said of ``|T|``.
        light: What is said of ``weight(T)``, with a number on the other side.
        fired: What is said of ``|∂T|``.
        times: The numbers ``k`` in ``k·weight(T) < g.distance``.
        about: The parts about the graph.
    """

    few: list[_Bound]
    light: list[_Bound]
    fired: list[_Bound]
    times: list[int]
    about: list[Value]

    def most(self, name: str, g: Graph, all: int) -> int:
        """The largest number that ``few``, ``light`` or ``fired`` allows for this graph, and at most ``all``."""
        bounds: list[_Bound] = getattr(self, name)
        return min([all, *((_number(n, g, {}) - (sign == "<")) // k for k, sign, n in bounds)])


@dataclass(frozen=True)
class Corrects:
    """The sets ``T`` of edges for which a decoder promises ``c = L(T)``, or ``c ≠ ⊥``.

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
        self._sorted, self.fixed  # noqa: B018

    @cached_property
    def _sorted(self) -> _Parts:
        """What the condition says of each thing."""
        p = self.promise
        found = _Parts([], [], [], [], [])
        T = Name(p.errors)
        weight = Weight(T)
        bounded = {Length(T): found.few, weight: found.light, Length(Flipped(T)): found.fired}
        distance = Field(self.graph, "distance", None)
        for e in parts(p.number):
            left, sign, right = (e.left, e.sign, e.right) if isinstance(e, Binary) else (e, "", e)
            many, of = 1, left
            if isinstance(left, Binary) and left.sign == "·" and isinstance(left.left, Number):
                many, of = left.left.value, left.right
            if of in bounded and many and sign in ("<", "≤") and self._counts(right, {}):
                bounded[of].append((many, sign, right))
            elif (left, sign, right) == (weight, "<", distance):
                found.times.append(1)
            elif isinstance(left, Binary) and (sign, right) == ("<", distance):
                if not (
                    left.sign == "·" and left.right == weight and isinstance(left.left, Number)
                ):
                    raise LanguageError(f"'{e}' has no meaning here: {_FORMS}", e.place)
                found.times.append(left.left.value)
            elif self._says(e, {}):
                found.about.append(e)
            elif self._edge(e) is None:
                raise LanguageError(f"'{e}' has no meaning here: {_FORMS}", e.place)
        return found

    def _edge(self, e: Value) -> tuple[int, int] | None:
        """The edge and 0 or 1, in ``T[2] = 0`` and ``T[2] = 1``."""
        if not isinstance(e, Binary) or e.sign != "=" or not isinstance(e.right, Number):
            return None
        x, is_in = e.left, e.right.value
        if isinstance(x, Item) and x.of == self.promise.errors and isinstance(x.at, Number):
            return (x.at.value, is_in) if is_in < 2 else None
        return None

    @cached_property
    def fixed(self) -> dict[int, int]:
        """The edges that the condition names: 1 for those that are in ``T``, and 0 for those that are not.

        Raises:
            LanguageError: if it says both of one edge.
        """
        found: dict[int, int] = {}
        for e in parts(self.promise.number):
            if (edge := self._edge(e)) and found.setdefault(*edge) != edge[1]:
                raise LanguageError(
                    f"no set {self.promise.errors} has both '{e}' and what stands before it",
                    e.place,
                )
        return found

    def _says(self, e: Value, names: dict[str, str]) -> bool:
        """Whether this is a statement about the graph. The names are those of ``edges`` and ``detectors``."""
        if isinstance(e, Big) and isinstance(e.over, Below) and e.sign == "∀":
            first, end = e.over.first, e.over.end
            of = names.get(end.text, "") if isinstance(end, Name) else ""
            if isinstance(end, Field) and end.graph == self.graph and end.at is None:
                of = end.what
            if of not in ("edges", "detectors") or not self._counts(first, names):
                return False
            return all(self._says(part, {**names, e.over.name: of}) for part in parts(e.of))
        if not isinstance(e, Binary) or e.sign not in _COMPARED:
            return False
        if e.sign in "=≠" and (is_list(e.left) or is_list(e.right)):
            return self._lists(e.left, names) and self._lists(e.right, names)
        return self._counts(e.left, names) and self._counts(e.right, names)

    def _lists(self, e: Value, names: dict[str, str]) -> bool:
        """Whether this is a list of the graph, or numbers in braces."""
        if isinstance(e, Braces):
            return all(self._counts(x, names) for x in e.of)
        return self._entry(e, names, LISTS)

    def _entry(self, e: Value, names: dict[str, str], tables: dict[str, str]) -> bool:
        """Whether this is an entry of one of these tables, for a number that has one."""
        if not isinstance(e, Field) or e.graph != self.graph or e.what not in tables:
            return False
        return isinstance(e.at, Name) and names.get(e.at.text) == tables[e.what]

    def _counts(self, e: Value, names: dict[str, str]) -> bool:
        """Whether this is a number about the graph."""
        if isinstance(e, Binary):
            return e.sign in "+·=^" and self._counts(e.left, names) and self._counts(e.right, names)
        if isinstance(e, Power):
            return self._counts(e.of, names)
        if isinstance(e, Name):
            return e.text in names
        if isinstance(e, Length):
            return self._entry(e.of, names, LISTS)
        if isinstance(e, Field) and e.at is None:
            return e.graph == self.graph and e.what in SIZES
        return isinstance(e, Number) or self._entry(e, names, TABLES)

    @property
    def about(self) -> list[Value]:
        """The parts about the graph."""
        return self._sorted.about

    @property
    def few(self) -> str:
        """The parts about the errors, as text."""
        return " ∧ ".join(str(e) for e in parts(self.promise.number) if e not in self.about)

    @property
    def name(self) -> str:
        """``G(g)``, the name in `shown` for all that the condition says about the graph, or "" if this is short."""
        return f"G({self.graph})" if len(self.about) > 1 else ""

    @property
    def where(self) -> str:
        """``G(g) ≔ …``, what the `name` means, with a line for each part if it is long, or ""."""
        if not self.name:
            return ""
        each = texts(self.about)
        space = (
            " "
            if len(self.name) + len(" ∧ ".join(each)) < 75
            else "\n" + " " * (len(self.name) + 7)
        )
        return f"{self.name} ≔ {f'{space}∧ '.join(each)}"

    @property
    def shown(self) -> str:
        """The promise, with the `name` for what it says about the graph."""
        if not self.name:
            return str(self.promise)
        return self.promise.shown(" ∧ ".join(filter(None, [self.few, self.name])))

    def most(self, g: Graph) -> int | None:
        """The largest number of edges that always satisfy the condition, for this graph: -1 if there is none, and None
        if the condition speaks of the `distance`, of what the edges weigh, of how many detectors fire, or of a certain edge.
        """
        said = self._sorted
        if said.times or said.light or said.fired or self.fixed:
            return None
        return -1 if self.false(g) else max(said.most("few", g, len(g.edges)), -1)

    def limit(self, g: Graph) -> int | None:
        """The largest number of edges that the parts about ``|T|`` allow, or None if there is no such part."""
        few = self._sorted.few
        return min(((_number(n, g, {}) - (sign == "<")) // k for k, sign, n in few), default=None)

    def false(self, g: Graph) -> str:
        """The first part about the graph that is not true for this one, or "". Then nothing is promised. ``T[2] = 0`` needs
        an edge 2.
        """
        found = [str(e) for e in self.about if not _true(e, g, {})]
        found += [f"{e} < {self.graph}.edges" for e in self.fixed if e >= len(g.edges)]
        return next(iter(found), "")

    @property
    def times(self) -> int:
        """The number ``k`` in ``k·weight(T) < g.distance``, or 0 if there is no such part."""
        return max(self._sorted.times, default=0)

    def tried(self, sets: int) -> str:
        """What is known after so many `sets` of edges were tried."""
        return f"true for {'all ' * (sets > 1)}{many(sets, 'set')} {self.promise.errors}"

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
        within = [e for e, is_in in self.fixed.items() if is_in]
        said = self._sorted
        size = said.most("few", g, len(g.edges)) - len(within)
        heavy = said.most("light", g, sum(w for _, _, w in g.edges))
        fired = said.most("fired", g, g.detectors)
        if min(size, heavy, fired) < 0 or max(within, default=-1) >= len(g.edges):
            return []
        below, k = distance(g) if said.times else math.inf, self.times
        if below <= 0:
            return []
        rows = [
            (sum(1 << d for d in ends), flips, 1 << e, w)
            for e, (ends, flips, w) in enumerate(g.edges)
        ]
        edges = sorted((x for e, x in enumerate(rows) if e not in self.fixed), key=lambda x: x[3])
        detectors = flips = chosen = weight = 0
        for e in within:
            d, f, bit, w = rows[e]
            detectors, flips, chosen, weight = detectors ^ d, flips ^ f, chosen | bit, weight + w
        if k * weight >= below or weight > heavy:
            return []
        found = [(detectors, flips, chosen)]
        last = [(detectors, flips, chosen, weight, 0)]  # with the weight and the next edge, too
        for _ in range(size):
            longer = []
            for detectors, flips, chosen, weight, first in last:
                for e in range(first, len(edges)):
                    d, f, bit, w = edges[e]
                    if k * (weight + w) >= below or weight + w > heavy:
                        break
                    longer.append((detectors ^ d, flips ^ f, chosen | bit, weight + w, e + 1))
                    if len(found) + len(longer) > most:
                        return None
            if not longer:
                break
            found += [row[:3] for row in longer]
            last = longer
        return [row for row in found if row[0].bit_count() <= fired]


__all__ = ["Corrects", "distance", "is_list"]
