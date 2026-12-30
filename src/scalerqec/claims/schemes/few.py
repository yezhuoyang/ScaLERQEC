"""An assertion of `near.py` for a small distance and little noise, where there are too many detectors for a sum over all patterns.

Three errors at once are rare then. So Lean adds up all cases with two errors at most, and for each of them it searches for the lightest sets of edges. The lower end has
those in which every set of edges close to a lightest one gives another value of L than the errors do. The upper end has all others but those in which every such set gives the
same value, and it has the cases with three errors or more, whatever happens in them.

An error can be a pair of edges or any other set of them. This is where the tables of `walked.py` stop: there every error is one edge.
"""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Generator, Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

from ...certify._syndromes import _three_flips
from .near import _PROPER, Near

R = 64
"""The probabilities of the joined errors are whole numbers divided by 2^64."""
Kind = list[tuple[int, int]]
"""The errors of one place: the share of each one, and the bits that it flips."""


@dataclass(frozen=True)
class Pairs:
    """What the kernel needs, and both ends.

    Attributes:
        order: The detectors that count for L. The first one is bit 1, and L is bit 0.
        hints: How to write the errors of one place as three independent ones.
        joined: The errors after those that flip the same are joined, as shares of 1/2^64.
        lost: What was lost by this, as a share of 1/2^64.
        edges: The weight of each edge, and the bits that it flips.
        table: The edges that flip each bit, the lightest ones first.
        odds: For each of the joined errors its odds, what it flips, and the weight of the lightest edges that flip this.
        still: The probability that nothing happens, as a share of 1/2^64.
        depth: So many edges are enough for each search.
        same: The sum of the cases that do not count for the upper end.
        other: The sum of those that count for the lower end.
    """

    order: list[int]
    hints: list[list[int]]
    joined: list[Kind]
    lost: int
    edges: Kind
    table: list[Kind]
    odds: list[list[tuple[int, int, int]]]
    still: int
    depth: int
    same: int
    other: int

    @cached_property
    def shares(self) -> tuple[Fraction, Fraction]:
        """At least so often every close set gives another value than the errors, and at least so often every close set gives the same one."""
        kept = Fraction((2**R - self.lost) * self.still, 2 ** (4 * R))
        return kept * self.other, kept * self.same


@dataclass(frozen=True)
class Few(Near):
    """The same assertion as `Near`, with both ends from the cases with two errors at most."""

    @cached_property
    def pairs(self) -> Pairs:
        """The search."""
        side = self._side
        last = {d: max(self.bits[0][d]) for d in side}
        order = sorted(side, key=lambda d: (last[d], d))
        bit = {d: 2 << j for j, d in enumerate(order)}
        detectors = self.graph.detectors

        def seen(v: int) -> int:
            return sum(b for d, b in bit.items() if v >> d & 1) | v >> detectors & 1

        joined, lost, hints = _joined(self.shares, seen, self.unit)
        edges = [
            (weight, sum(bit[d] for d in at) + flips)
            for (at, flips, _), weight in zip(self.edges, self.fine)
            if at and at[0] in bit
        ]
        edges.sort(key=lambda e: e[1].bit_length())
        table = [sorted(e for e in edges if e[1] >> b & 1) for b in range(len(order) + 1)]
        light, one, lightest = min(w for w, _ in edges), 2**R, _Lightest(table)
        heavy = 4 * max(w for w, _ in edges)
        odds, still = [], Fraction(1)
        for kind in joined:
            left = one - sum(p for p, _ in kind)
            still *= Fraction(left, one)
            odds.append([(p * one // left, e, lightest(e, heavy)) for p, e in kind])
        near = self.tolerance[0]
        most = max(t for kind in odds for _, _, t in kind)
        if most > heavy:
            raise ValueError(f"{self.name}: an error is no small set of edges")
        same = other = 0
        for share, v, budget in _cases(odds, one):
            a = lightest(v, budget)
            b = lightest(v ^ 1, a + near)
            same += share * (b > a + near and a <= budget)
            other += share * (b + near < a)
        return Pairs(
            order,
            hints,
            joined,
            lost,
            edges,
            table,
            odds,
            math.floor(still * one),
            -(-(2 * most + near + 2) // light),
            same,
            other,
        )

    @cached_property
    def _side(self) -> list[int]:
        """The detectors that count for L: those that are connected with an edge that flips L."""
        side = {d for at, flips, _ in self.edges if flips for d in at}
        while more := {d for at, _, _ in self.edges if side & {*at} for d in at} - side:
            side |= more
        return sorted(side)

    @cached_property
    def _parts(self) -> tuple[int, int, int]:
        """Both ends with seven digits, and what they are divided by."""
        low, good = self.pairs.shares
        if not low:
            raise ValueError("two errors never make every close set give another value")
        unit = 10 ** (6 - math.floor(math.log10(low)))
        return math.floor(low * unit), math.ceil((1 - good) * unit), unit

    @property
    def low(self) -> Fraction:
        """The lower end."""
        return Fraction(self._parts[0], self._parts[2])

    @property
    def high(self) -> Fraction:
        """The upper end."""
        return Fraction(self._parts[1], self._parts[2])

    @property
    def _also(self) -> list[str]:
        return ["LogicalQ.FewErrors", *super()._also]

    @cached_property
    def _sum(self) -> tuple[list[str], list[str], list[str]]:
        found, up = self.pairs, self.tolerance[0]
        graph = "(refined Blossom.board.graph fine)"
        low, high, unit = self._parts
        light = min(w for w, _ in found.edges)
        kinds = "List LerProof.Syndromes.Kind"
        return (
            [self._circuit],
            [
                "/-- The detectors that count for L -/",
                f"def side : List ℕ := {found.order}",
                "/-- The errors, joined if they flip the same of these detectors and of L. The bit 0 is L. Each share is one of 1/2^64. -/",
                f"def joint : {kinds} := {_rows(found.joined)}",
                "/-- The weight of each edge, and what it flips -/",
                f"def light : LerProof.Syndromes.Kind := {found.edges}",
                "/-- The edges that flip each bit -/",
                f"def table : {kinds} := {_rows(found.table)}",
                "/-- The odds of each error, what it flips, and the weight of some edges that flip this -/",
                f"def odds : List (List Few.Entry) := {_rows(found.odds)}",
            ],
            [
                _PROPER,
                f"theorem joins : Few.joins circuit {found.hints} side (2 ^ {R}) {found.lost} joint = true := by decide +kernel",
                f"theorem gathered : LerProof.Syndromes.gather side (LerProof.scope side) {graph} (fun E => decide (E = light)) = true := by decide +kernel",
                f"theorem listed : Few.listed {light} light table = true := by decide +kernel",
                f"theorem fits : Few.odds (2 ^ {R}) joint odds = true := by decide +kernel",
                f"theorem still : Few.still (2 ^ {R}) {found.still} joint = true := by decide +kernel",
                "/-- All cases with two errors at most -/",
                f"theorem summed : Few.adds (2 ^ {R}) {found.lost} {found.still} {up} {light} {found.depth} table odds {low} {high} {unit} = true := by decide +kernel",
                f"theorem sum : LerProof.Syndromes.Near circuit side {graph} {up} ({low} / {unit}) ({high} / {unit}) :=",
                "  Few.few_sound proper (Few.joins_sound joins) fits still (Few.edges_of gathered) listed summed",
            ],
        )


def _rows(rows: list[Kind] | list[list[tuple[int, int, int]]]) -> str:
    return "[\n  " + ",\n  ".join(map(str, rows)) + "]"


def _joined(rows, seen, den: int) -> tuple[list[Kind], int, list[list[int]]]:
    """The errors of all places as fewer independent ones, step by step as `shorten` in Lean, what is lost by this, and the hints for it."""
    one, kinds = 2**R, []
    for row in rows:
        shares: dict[int, int] = {}
        for v, k in reversed(row):
            if e := seen(v):
                shares[e] = shares.get(e, 0) + k
        if shares:
            kinds.append([(k, e) for e, k in shares.items()])

    def highest(kind: Kind) -> int:
        every = 0
        for _, e in kind:
            every |= e
        return every.bit_length()

    flips: dict[int, int] = {}
    others: list[Kind] = []
    hints: dict[tuple[int, ...], list[int] | None] = {}
    lost = 0

    def join(q: int, e: int) -> None:
        p = flips.get(e)
        flips[e] = q if p is None else max(0, p + q - 2 * p * q // one - 1)

    for kind in sorted(kinds, key=highest)[::-1]:
        parts = tuple(k for k, _ in kind)
        if len(kind) == 1:
            join(parts[0] * one // den, kind[0][1])
            lost += 4
            continue
        if len(kind) == 3 and kind[2][1] == kind[0][1] ^ kind[1][1]:
            if parts not in hints:
                hints[parts] = _three_flips(parts, den, R)
            if three := hints[parts]:
                for q, (_, e) in reversed(list(zip(three, kind, strict=True))):
                    join(q, e)
                lost += 14
                continue
        others.insert(0, [(k * one // den, e) for k, e in kind])
        lost += 2 * len(kind)
    found = [[(q, e)] for e, q in sorted(flips.items())]
    return found + others, lost, [[*k, *v] for k, v in hints.items() if v]


class _Lightest:
    """The weight of the lightest edges that flip some bits together. What was found once is remembered, with every step of the way to it."""

    def __init__(self, table: list[Kind]):
        self.table = table
        self.found: dict[int, int] = {0: 0}
        self.beyond: dict[int, int] = {}

    def __call__(self, flips: int, most: int) -> int:
        """This weight, or `most` + 1 if it is more than `most`."""
        if (known := self._known(flips, most)) is not None:
            return known
        # a way can have a thousand edges, more than calls may stand in each other
        waiting, answer = [self._search(flips, most)], None
        while waiting:
            try:
                waiting.append(self._search(*waiting[-1].send(answer)))
                answer = None
            except StopIteration as end:
                waiting.pop()
                answer = end.value
        assert answer is not None
        return answer

    def _known(self, flips: int, most: int) -> int | None:
        if (known := self.found.get(flips)) is not None:
            return min(known, most + 1)
        return most + 1 if self.beyond.get(flips, -1) >= most else None

    def _search(self, flips: int, most: int) -> Generator[tuple[int, int], int | None, int]:
        """The answer of `__call__`. It asks for each weight that is not known yet."""
        best = most + 1
        for w, e in self.table[flips.bit_length() - 1]:
            if w >= best:
                break
            rest = flips ^ e, best - w - 1
            if (known := self._known(*rest)) is None:
                known = yield rest
                assert known is not None
            best = min(best, w + known)
        if best <= most:
            self.found[flips] = best
        else:
            self.beyond[flips] = most
        return best


def _cases(odds: list[list[tuple[int, int, int]]], one: int) -> Iterator[tuple[int, int, int]]:
    """Two errors at most: the product of their odds, what they flip, and the weight of some edges that flip this. Cases that flip the same are one."""
    found: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    none = (one, 0, 0)
    for i, kind in enumerate([[none], *odds]):
        before = [none] if i == 0 else [none, *(b for k in odds[: i - 1] for b in k)]
        for p, e, t in kind:
            for q, f, u in before:
                case = found[e ^ f]
                case[0] += p * q
                case[1] = max(case[1], t + u)
    for v, (share, budget) in found.items():
        yield share, v, budget
