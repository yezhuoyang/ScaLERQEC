"""Classes of half logical operators: limits of the logical error rate from both sides.

The lightest logical operators of a code with the even distance ``2 h`` consist of two halves with
``h`` symptoms each. The halves have the same syndrome and different observables. A *class* has all
halves with one syndrome, divided into *groups* with the same observables. Whatever a decoder
answers for the syndrome of a class, it is wrong on all groups but one. So

* ``every``, the sum of the sizes of all groups but the largest one, counts patterns on which every
  decoder fails,
* ``cheapest``, the sum of the sizes of all groups but the smallest one, counts the patterns on
  which a decoder can fail that explains each syndrome with the fewest symptoms.

Nothing here is trusted. The Lean command ``cluster_halves`` reads the list of the classes, and the
kernel checks it.
"""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np

from .cluster import (
    MOST_STEPS,
    ClusterGraph,
    Forest,
    Symmetries,
    best_top,
    logical_operators,
    search,
    union_bound,
)

Pattern = tuple[int, ...]


@dataclass
class Classes:
    """A sorted list of classes of patterns with ``h`` symptoms each."""

    h: int
    detectors: int
    marks: list[int]
    """What each symptom flips: the detectors, and above them the observables."""
    windows: list[int]
    """The window of each symptom; a number from ``count_windows`` on if it is in none."""
    count_windows: int
    size: int
    """The number of symptoms in each window."""
    classes: list[list[list[Pattern]]] = field(default_factory=list)
    every: int = 0
    cheapest: int = 0
    pairs: int = 0
    count: int = 0

    def add(self, groups: list[list[Pattern]]) -> None:
        """Add a class, and what it adds to the four numbers."""
        sizes = [len(g) for g in groups]
        total = sum(sizes)
        self.classes.append(groups)
        self.every += total - max(sizes)
        self.cheapest += total - min(sizes)
        self.pairs += total**2 - sum(c * c for c in sizes)
        self.count += total


def marks_of(graph: ClusterGraph) -> list[int]:
    """What each symptom flips, as one number: the detectors, and above them the observables."""
    return [
        sum(1 << d for d in dets) | flips << graph.detectors
        for dets, flips in zip(graph.edges, graph.flips)
    ]


def windows_of(graph: ClusterGraph, operators: Sequence[Pattern]) -> tuple[list[int], int]:
    """The finest division of the symptoms into windows such that each of the given logical
    operators lies in one window.

    With perfect syndromes this is one window with all symptoms. With noisy rounds it is one window
    for the errors on the data in each round, and wrong measurements are in no window. Returns the
    window of each symptom and the number of windows; a symptom in no window has this number. If the
    windows have different sizes, or the symptoms in them different probabilities, only the most
    frequent kind of window is kept, since the floor needs the same law in each of them.
    """
    n = len(graph.edges)
    root = list(range(n))

    def find(i: int) -> int:
        while root[i] != i:
            root[i] = root[root[i]]
            i = root[i]
        return i

    used = [False] * n
    for z in operators:
        for i in z:
            used[i] = True
            root[find(i)] = find(z[0])
    parts: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        if used[i]:
            parts[find(i)].append(i)
    kinds: dict[tuple[int, Fraction | None], list[list[int]]] = defaultdict(list)
    for part in parts.values():
        prices = {graph.prices[i] for i in part}
        kinds[len(part), prices.pop() if len(prices) == 1 else None].append(part)
    same = [v for (_, price), v in kinds.items() if price is not None]
    kept = max(same, key=len, default=[])
    labels = [len(kept)] * n
    for t, part in enumerate(sorted(kept)):
        for i in part:
            labels[i] = t
    return labels, len(kept)


def _order(pattern: Pattern) -> Pattern:
    """Patterns are in the order of their largest symptoms, then of the second largest, etc."""
    return pattern[::-1]


def classes_of(
    graph: ClusterGraph,
    operators: Sequence[Pattern],
    windows: Sequence[int] | None = None,
    count_windows: int = 1,
) -> Classes:
    """The classes of the halves of the given logical operators, which all have the same even number
    of symptoms.

    With ``windows``, only the halves count that lie in one window, and only the classes all of
    whose halves lie in the same window. All windows must have the same number of symptoms.
    """
    sizes = {len(z) for z in operators}
    if len(sizes) != 1 or min(sizes) % 2:
        raise ValueError("the logical operators should all have the same even number of symptoms")
    h = min(sizes) // 2
    n, m = len(graph.edges), graph.detectors
    marks = marks_of(graph)
    labels = list(windows) if windows is not None else [0] * n
    inside = [sum(1 for w in labels if w == t) for t in range(count_windows)]
    if len(set(inside)) != 1:
        raise ValueError(f"the windows have different numbers of symptoms: {inside}")
    found: dict[int, set[Pattern]] = defaultdict(set)
    for z in operators:
        z = tuple(sorted(z))
        for a in itertools.combinations(z, h):
            key = 0
            for i in a:
                key ^= marks[i]
            found[key].add(a)
    low = (1 << m) - 1
    by_syndrome: dict[int, list[int]] = defaultdict(list)
    for key in found:
        by_syndrome[key & low].append(key)
    out = Classes(h, m, marks, labels, count_windows, inside[0])
    for syndrome in sorted(by_syndrome):
        keys = sorted(by_syndrome[syndrome])
        groups = [sorted(found[key], key=_order) for key in keys]
        where = {labels[i] for g in groups for a in g for i in a}
        if len(where) == 1 and min(where) < count_windows:
            out.add(groups)
    return out


def floor(classes: Classes, p: Fraction) -> Fraction:
    """Every decoder fails at least with this probability, if the symptoms are independent and those
    in the windows have the probability ``p``: one of the patterns occurs in its window with no
    other symptom there, and the decoder is wrong on it. Two patterns in different windows can occur
    together, which is subtracted.
    """
    one = p**classes.h * (1 - p) ** (classes.size - classes.h)
    both = (one * classes.count) ** 2 / 2 if classes.count_windows > 1 else 0
    return max(Fraction(0), one * classes.every - both)


def round_down(x: Fraction, digits: int = 5) -> tuple[int, int]:
    """The largest fraction with a power of ten below that is at most ``x`` and has so many
    digits.
    """
    ten = 1
    while x * ten < 10 ** (digits - 1) and ten < 10**60:
        ten *= 10
    return int(x * ten), ten


def round_up(x: Fraction, digits: int = 5) -> tuple[int, int]:
    """The least fraction with a power of ten below that is not less than ``x`` and has so many
    digits.
    """
    ten = 1
    while x * ten < 10 ** (digits - 1) and ten < 10**60:
        ten *= 10
    return math.ceil(x * ten), ten


@dataclass(frozen=True)
class Above:
    """Upper bounds from the classes, with what Lean needs to check them."""

    top: int
    """Logical operators with more symptoms than the smallest ones and at most so many are counted
    one by one.
    """
    tail: tuple[int, int]
    """A bound for these and all larger ones, as a fraction."""
    fewest: tuple[int, int]
    """The bound for decoders that explain each syndrome with the fewest symptoms."""
    majority: tuple[int, int]
    """The bound for decoders that also break ties by majority."""
    terms: dict[str, Fraction]
    """The exact terms of the bounds, for tables."""


def above(classes: Classes, graph: ClusterGraph, forest: Forest) -> Above | None:
    """The bounds from above, if the classes have all halves of all smallest logical operators.

    A decoder that explains each syndrome with the fewest symptoms fails only if half of a logical
    operator has occurred. If it is one of the listed patterns ``a`` and nothing else has occurred,
    it fails on at most ``cheapest`` of them (``every`` with ties by majority). Otherwise ``a`` and
    one more symptom have occurred, or more than half of a smallest operator, which contains ``a``
    and one more symptom; or half of a larger operator.
    """
    h = classes.h
    if (
        forest.size < 2 * h
        or forest.distance != 2 * h
        or classes.pairs != forest.count(2 * h) * math.comb(2 * h, h)
    ):
        return None
    known: dict[int, int] = {}

    def larger(w: int) -> int:
        if w <= 2 * h:
            return 0
        if w not in known:
            known[w] = forest.count(w)
        return known[w]

    q, T = graph.largest, graph.total
    top = best_top(larger, q, T)
    exact = union_bound(larger, q, T, top)
    tail = round_up(exact, 8)
    rest = classes.count * q**h * T + Fraction(*tail)
    terms = {
        "fewest": classes.cheapest * q**h,
        "majority": classes.every * q**h,
        "more": classes.count * q**h * T,
        "larger": exact - T ** ((top + 2) // 2) / math.factorial((top + 2) // 2),
        "many": T ** ((top + 2) // 2) / math.factorial((top + 2) // 2),
    }
    return Above(
        top,
        tail,
        round_up(classes.cheapest * q**h + rest),
        round_up(classes.every * q**h + rest),
        terms,
    )


def ties_bound(count: Callable[[int], int], q: Fraction, T: Fraction, top: int) -> Fraction:
    """The union bound in which half of a logical operator with an even number of symptoms counts
    once and not twice.

    A decoder that explains each syndrome with the fewest symptoms fails only if more than half of a
    logical operator has occurred, or exactly half of one with an even number ``w`` of symptoms. In
    the second case the other half explains the syndrome as well, and the decoder is wrong on one of
    the two halves only; so ``comb(w, w / 2) / 2`` sets count, which is ``comb(w - 1, w / 2 - 1)``.
    This needs independent symptoms. See ``Ties.lean``.
    """
    k = (top + 2) // 2
    total = T**k / math.factorial(k)
    for w in range(1, top + 1):
        n = count(w)
        if n:
            total += n * math.comb(w, w // 2 + 1) * q ** (w // 2 + 1)
            if w % 2 == 0:
                total += n * math.comb(w - 1, w // 2 - 1) * q ** (w // 2)
    return total


def ties(graph: ClusterGraph, forest: Forest) -> tuple[int, int, int]:
    """The best such bound for the circuit: up to which size the logical operators are counted one
    by one, and the bound as a fraction.
    """
    known: dict[int, int] = {}

    def count(w: int) -> int:
        if w not in known:
            known[w] = forest.count(w)
        return known[w]

    q, T = graph.largest, graph.total
    start = best_top(count, q, T)
    best = min(range(max(0, start - 4), start + 5), key=lambda top: ties_bound(count, q, T, top))
    return (best, *round_up(ties_bound(count, q, T, best)))


def halves_text(
    classes: Classes,
    p: Fraction,
    low: tuple[int, int],
    high: Above | None = None,
    tie: tuple[int, int, int] | None = None,
) -> str:
    """The file for the command ``cluster_halves``. The format is described in
    ``LoadHalves.lean``.
    """

    def row(numbers: Sequence[int]) -> str:
        return " ".join(f"{int(x):x}" for x in numbers)

    lines = [
        row([classes.h, classes.count_windows, classes.size, p.numerator, p.denominator]),
        row(classes.windows),
        row(low),
    ]
    lines.append(
        row([*([high.top, *high.tail, *high.fewest, *high.majority] if high else []), *(tie or [])])
    )
    for groups in classes.classes:
        lines.append(
            row([len(groups), *map(len, groups), *(i for g in groups for a in g for i in a)])
        )
    return "\n".join(lines) + "\n"


@dataclass
class Limits:
    """What the classes of a circuit give, for :func:`scalerqec.certify.certify` with
    ``classes=True``.
    """

    p: Fraction | None = None
    """The probability of each symptom in a window."""
    classes: Classes | None = None
    low: tuple[int, int] = (0, 1)
    """The floor for every decoder, as a fraction."""
    high: Above | None = None
    tie: tuple[int, int, int] | None = None
    notes: list[str] = field(default_factory=list)

    def text(self) -> str:
        """The file for ``cluster_halves``."""
        assert self.classes is not None and self.p is not None
        return halves_text(self.classes, self.p, self.low, self.high, self.tie)


def limits(
    graph: ClusterGraph, moves: Symmetries, forest: Forest, states: int, most: int = 4_000_000
) -> tuple[Forest, Limits]:
    """The classes of the halves of the smallest logical operators, and the bounds that follow from
    them.

    The search must have found all smallest logical operators. If the given one has not, larger ones
    are tried, with at most ``states`` states. If this fails, or the smallest operators have an odd
    number of symptoms, or they have more than ``most`` halves, only the bound that counts a tie
    once is left. Returns the search that the certificate has to contain.
    """
    out = Limits()
    while forest.distance > forest.size:
        larger = search(graph, moves, forest.size + 1, states) if forest.size < MOST_STEPS else None
        if larger is None:
            out.notes.append(
                f"the smallest logical operators were not found with {states} states, so there are no classes"
            )
            break
        forest = larger
    d = forest.distance
    out.tie = ties(graph, forest)
    if d > forest.size:
        return forest, out
    if d % 2:
        out.notes.append(
            f"the smallest logical operators have {d} symptoms, an odd number, so there are no classes of halves"
        )
        return forest, out
    if forest.count(d) * math.comb(d, d // 2) > most:
        out.notes.append(
            f"the {forest.count(d)} smallest logical operators have more than {most} halves, so they are not listed"
        )
        return forest, out
    operators = [z for z in logical_operators(graph, moves, forest, d) if len(z) == d]
    labels, count = windows_of(graph, operators)
    if not count:
        out.notes.append(
            "the smallest logical operators lie in no windows with the same law, so there are no classes"
        )
        return forest, out
    out.classes = classes_of(graph, operators, labels, count)
    out.p = graph.prices[labels.index(0)]
    out.low = round_down(floor(out.classes, out.p))
    out.high = above(out.classes, graph, forest)
    if out.high is None:
        out.notes.append(
            "not all halves of the smallest logical operators lie in the windows, so they give no bound from above"
        )
    return forest, out


@dataclass(frozen=True)
class Answered:
    """What a decoder answers for the syndromes of the classes. This is a test of the decoder, not a
    proof.
    """

    classes: int
    outside: int
    """Classes in which the answer is not that of any listed pattern: there the decoder does not
    take the fewest symptoms.
    """
    majority: int
    """Classes in which the answer is that of a largest group, as ties by majority demand."""
    wrong: int
    """The number of patterns on which the decoder is wrong: between ``every`` and ``cheapest`` if
    ``outside`` is zero.
    """


def answered(found: Classes, predict: Callable[[np.ndarray], np.ndarray]) -> Answered:
    """Run a decoder on the syndrome of each class. ``predict`` maps rows of detection events to
    rows of flipped observables, like the decoders of :mod:`scalerqec.certify.decoders` and the
    guard of :mod:`scalerqec.certify.lightest`.
    """
    m = found.detectors
    keys = [[_flips(found, g[0]) for g in groups] for groups in found.classes]
    syndromes = np.array([[k[0] >> d & 1 for d in range(m)] for k in keys], dtype=np.uint8).reshape(
        len(keys), m
    )
    answers = np.asarray(predict(syndromes)).astype(np.int64)
    outside = majority = wrong = 0
    for groups, key, answer in zip(found.classes, keys, answers):
        flipped = sum(int(bit) << i for i, bit in enumerate(answer))
        sizes = {k >> m: len(g) for k, g in zip(key, groups)}
        outside += flipped not in sizes
        majority += sizes.get(flipped, 0) == max(sizes.values())
        wrong += sum(sizes.values()) - sizes.get(flipped, 0)
    return Answered(len(keys), outside, majority, wrong)


def _flips(found: Classes, pattern: Pattern) -> int:
    """What a pattern flips: the detectors, and above them the observables."""
    out = 0
    for i in pattern:
        out ^= found.marks[i]
    return out


def majority_decoder(graph: ClusterGraph) -> dict[int, int]:
    """A decoder that explains each syndrome with the fewest symptoms and breaks ties by majority,
    for a small graph: for each syndrome the observables that most of its smallest explanations
    flip. All sets of symptoms are enumerated, so this is for up to about twenty symptoms.
    """
    n, m = len(graph.edges), graph.detectors
    if n > 24:
        raise ValueError(f"{n} symptoms are too many to enumerate all sets of them")
    flips: np.ndarray = np.zeros(1, dtype=np.int64)
    size: np.ndarray = np.zeros(1, dtype=np.int64)
    for mark in marks_of(graph):
        flips, size = np.concatenate([flips, flips ^ mark]), np.concatenate([size, size + 1])
    syndrome, logical = flips % (1 << m), flips >> m
    fewest = np.full(1 << m, n + 1)
    np.minimum.at(fewest, syndrome, size)
    best = size == fewest[syndrome]
    count = np.zeros((1 << m, 1 << graph.observables), dtype=np.int64)
    np.add.at(count, (syndrome[best], logical[best]), 1)
    return {int(s): int(count[s].argmax()) for s in np.flatnonzero(count.any(axis=1))}
