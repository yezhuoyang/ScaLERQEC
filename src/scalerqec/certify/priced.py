"""Union bounds that know the noise: lists of logical operators for ``cluster_prices`` and
``cluster_weights``.

The certificate of ``cluster.py`` counts the irreducible logical operators of each size, and its
bound charges each half of an operator the largest price of all symptoms. With unequal error rates
this is far from what the halves cost. Here the operators up to the size of the search are listed,
and each pays the own prices of its symptoms. The same lists serve a decoder whose weights follow
the noise: an operator ``F`` then pays for the sets of its symptoms that weigh at least
``ceil((weight(F) - kappa) / 2)``.

Lean checks the lists against the searches of the certificate (``Listed.lean``): for each edge, a
list must have as many operators through it as the search from its start edge has found. So the
lists are for the graph *with the extra edges* of the symmetries, and nothing in this file has to be
trusted. The format of the file is described in ``LoadPriced.lean``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction

import numpy as np
import stim

from . import cluster
from .model import _number

_QUIET = ("DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS")
"""Instructions whose arguments are no probabilities."""


def denominator(circuit: stim.Circuit) -> int:
    """The common denominator that the Lean reader gives a circuit: 15 times a power of ten that
    fits all its arguments.
    """
    k = 0
    for ins in circuit.flattened():
        if ins.name not in _QUIET:
            for a in ins.gate_args_copy():
                k = max(k, -int(Decimal(_number(a)).as_tuple().exponent))
    return 15 * int(10**k)


def _irreducible(masks: Sequence[int]) -> bool:
    """Whether a cycle with these detector masks contains no smaller cycle: without the first one
    they are independent.
    """
    basis: dict[int, int] = {}
    for x in masks[1:]:
        while x:
            low = x & -x
            if low not in basis:
                basis[low] = x
                break
            x ^= basis[low]
        if not x:
            return False
    return True


def all_operators(
    graph: cluster.ClusterGraph, moves: cluster.Symmetries, forest: cluster.Forest
) -> list[list[tuple[int, ...]]]:
    """All irreducible logical operators of the graph with the extra edges, by size: entry ``w`` has
    those with ``w`` edges. The edges of an operator ascend, and the operators are in the order of
    their largest edges, then of the second largest, and so on. This is the order of their masks,
    which Lean checks.

    The lists go up to the size of the forest, or stop before the first size at which Lean could not
    see that the list is complete. Lean compares, for each edge, the number of listed operators
    through it with the number of cycles that flip an observable in the search from its start edge
    (``Listed.edgesOk``). A search also counts cycles that contain a smaller cycle: two logical
    operators side by side, or a logical operator and a cycle that flips nothing, which can be
    smaller than any logical operator. Such a set is no entry of a list, so from the first size at
    which a search counts more than the irreducible operators through its start edge, there is no
    list that Lean accepts.
    """
    size, rows = forest.size, []
    for start, stops in moves.starts:
        _, _, _, found = cluster._grow(
            cluster._begin(graph, moves, size, forest.work), start, -1, True
        )
        ends = np.flatnonzero(found < 0)
        table = np.full((len(ends), size), -1, dtype=np.int64)
        for row, x in zip(table, np.split(found, ends + 1)):
            row[: len(x) - 1] = x[:-1]
        images: list[np.ndarray] = [table]
        for move, times in zip(moves.moves, stops):
            step, layer = np.append(move.edge, -1), images  # the last entry keeps the number -1
            for _ in range(times - 1):
                layer = [step[x] for x in layer]
                images = images + layer
        rows.append(np.concatenate(images))
    every = np.unique(np.sort(np.concatenate(rows), axis=1), axis=0)
    out: list[list[tuple[int, ...]]] = [[] for _ in range(size + 1)]
    for x in every:
        edges = tuple(x[x >= 0].tolist())
        out[len(edges)].append(edges)
    masks = [sum(1 << c for c in ends) for ends in graph.edges + moves.extra]
    for w in range(size + 1):
        # the searches return some of the sets that contain a smaller cycle, and count others
        # without returning them
        out[w] = [F for F in out[w] if _irreducible([masks[e] for e in F])]
        through = [sum(start in F for F in out[w]) for start, _ in moves.starts]
        if any(n != int(table[0, w]) for n, table in zip(through, forest.tables)):
            del out[w:]
            break
    return [sorted(ops, key=lambda F: F[::-1]) for ops in out]


def cost(
    F: Sequence[int], a: Sequence[int], den: int, need: int, weights: Sequence[int] | None = None
) -> int:
    """What the operator ``F`` costs, times ``den ** len(F)``, if the price of the symptom ``i`` is
    ``a[i] / den``: the sum over the sets of ``Lean``'s ``covers`` of the products of their prices.
    Going along ``F``, a set ends where the chosen symptoms weigh ``need`` together. With unit
    weights these are the parts with ``need`` symptoms.
    """
    row = [1] + [0] * need
    for i in reversed(F):
        w = 1 if weights is None else weights[i]
        row = [den * row[0]] + [
            a[i] * row[max(t - w, 0)] + den * row[t] for t in range(1, need + 1)
        ]
    return row[need]


def need(F: Sequence[int], weights: Sequence[int] | None = None, kappa: int = 0) -> int:
    """The least weight inside the operator with which a decoder with the tolerance ``kappa`` can
    fail by it.
    """
    weight = len(F) if weights is None else sum(weights[i] for i in F)
    return (max(weight - kappa, 0) + 1) // 2


@dataclass(frozen=True)
class Priced:
    """A bound ``listed + rest`` and what Lean needs to check it."""

    size: int
    """Logical operators up to this size are listed."""
    top: int
    """Unit weights: operators up to this size are counted. Weights: so many symptoms at once cover
    each larger operator.
    """
    listed: tuple[int, int]
    """What the listed operators cost, rounded up, as a fraction."""
    rest: tuple[int, int]
    """The counted operators and the tail, rounded up."""
    sums: list[int]
    """For each size the cost of the listed operators without extra edges, times ``den ** size``."""
    kappa: int = 0
    lo: int = 1
    hi: int = 1

    @property
    def value(self) -> float:
        """The bound as a floating-point number."""
        return self.listed[0] / self.listed[1] + self.rest[0] / self.rest[1]

    @property
    def parts(self) -> tuple[float, float]:
        """The listed part and the rest."""
        return self.listed[0] / self.listed[1], self.rest[0] / self.rest[1]


def _numerators(graph: cluster.ClusterGraph, den: int) -> list[int]:
    a = [p * den for p in graph.prices]
    if any(x.denominator != 1 for x in a):
        raise ValueError(f"the prices do not have the denominator {den}")
    return [int(x) for x in a]


def _sums(
    graph: cluster.ClusterGraph,
    ops: list[list[tuple[int, ...]]],
    a: list[int],
    den: int,
    weights: Sequence[int] | None,
    kappa: int,
) -> list[int]:
    n = len(graph.edges)
    return [
        sum(cost(F, a, den, need(F, weights, kappa), weights) for F in rows if F[-1] < n)
        for rows in ops
    ]


def priced_bound(
    graph: cluster.ClusterGraph,
    forest: cluster.Forest,
    ops: list[list[tuple[int, ...]]],
    den: int,
    size: int | None = None,
) -> Priced:
    """The union bound for a decoder that explains each syndrome with the fewest symptoms: the
    operators with at most ``size`` symptoms pay their own prices, the larger ones are counted and
    pay the largest price. Without a ``size`` it is the one among the sizes of the lists that gives
    the least bound.
    """
    a = _numerators(graph, den)
    sums = _sums(graph, ops, a, den, None, 0)
    q, T = graph.largest, graph.total
    known: dict[int, int] = {}

    def bound(W: int) -> tuple[Fraction, Fraction, int]:
        def count(w: int) -> int:
            if w <= W:
                return 0
            if w not in known:
                known[w] = forest.count(w)
            return known[w]

        top = max(W, cluster.best_top(count, q, T))
        listed = sum((Fraction(s, den**w) for w, s in enumerate(sums[: W + 1])), Fraction(0))
        return listed, cluster.union_bound(count, q, T, top), top

    sizes = range(len(ops)) if size is None else [size]
    W = min(sizes, key=lambda W: sum(bound(W)[:2]))
    listed, rest, top = bound(W)
    return Priced(W, top, cluster._round_up(listed), cluster._round_up(rest), sums[: W + 1])


def weighted_bound(
    graph: cluster.ClusterGraph,
    forest: cluster.Forest,
    ops: list[list[tuple[int, ...]]],
    den: int,
    weights: Sequence[int],
    kappa: int = 0,
    size: int | None = None,
) -> Priced:
    """The union bound for a decoder that returns an explanation of least weight, up to ``kappa``:
    the operators with at most ``size`` symptoms pay for their heavy parts with their own prices,
    and every larger one needs ``K`` symptoms at once.
    """
    W = len(ops) - 1 if size is None else size
    a = _numerators(graph, den)
    sums = _sums(graph, ops[: W + 1], a, den, weights, kappa)
    listed = sum((Fraction(s, den**w) for w, s in enumerate(sums)), Fraction(0))
    lo, hi = min(weights), max(weights)
    K = (lo * (W + 1) + 2 * hi - kappa - 1) // (2 * hi)
    if K < 1:
        raise ValueError("the tolerance is too large for the weights")
    tail = graph.total**K / math.factorial(K)
    return Priced(W, K, cluster._round_up(listed), cluster._round_up(tail), sums, kappa, lo, hi)


def rounded_weights(graph: cluster.ClusterGraph, base: Fraction) -> list[int]:
    """Weights that follow the noise: the weight ``w`` of a symptom with the odds
    ``o = p / (1 - p)`` is the whole number with
    ``base ** (2 w + 1) <= o ** 2 < base ** (2 w - 1)``, that is, the logarithm of the odds to the
    base ``base``, rounded.
    """
    out = []
    for p in graph.prices:
        odds2 = (p / (1 - p)) ** 2
        w = max(0, round(math.log(float(odds2)) / math.log(float(base)) / 2))
        while base ** (2 * w + 1) > odds2:
            w += 1
        while w > 0 and odds2 * base > base ** (2 * w):
            w -= 1
        out.append(w)
    return out


def lists_text(
    graph: cluster.ClusterGraph,
    ops: list[list[tuple[int, ...]]],
    den: int,
    bound: Priced,
    weights: Sequence[int] | None = None,
) -> str:
    """The file for ``cluster_prices``, or for ``cluster_weights`` if there are weights."""

    def row(numbers: Sequence[int]) -> str:
        return " ".join(f"{int(x):x}" for x in numbers)

    head = [bound.size, bound.top, *bound.listed, *bound.rest]
    lines = [
        row(head if weights is None else [*head, bound.kappa, bound.lo, bound.hi]),
        row(_numerators(graph, den)),
    ]
    if weights is not None:
        lines.append(row(weights))
    lines += [
        row([s, *(e for F in rows for e in F)])
        for s, rows in zip(bound.sums, ops[: bound.size + 1])
    ]
    return "\n".join(lines) + "\n"
