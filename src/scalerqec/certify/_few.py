"""The cases with one or two errors: what a decoder close to a lightest set answers, and the first two numbers of a probability.

A sum over all patterns of the detectors is too long if there are many of them. If few errors happen, only the patterns count that one or two errors give, and
there are a few hundred. For each of them this module searches the graph for a set of edges that gives the answer, and asks whether every set that gives the other
one is heavier by more than `near` and has no fewer edges. Nothing of it is trusted: ``LogicalQ.FewTimes`` and ``LogicalQ.FewAnswers`` do the check again.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

from . import _spectrum

Places = Sequence[Sequence[tuple[int, int]]]
"""For each place its errors: what they flip, as bits, and their shares."""
Weighted = tuple[int, int]
"""The weight of an edge, and what it flips."""

DIGIT, ROOM = 1 << 14, 64
"""An edge is the digit ROOM·b + j + 1: the entry j of the edges that flip the bit b."""
SEEN = 64
"""Lean's kernel finds a number by so many of its last bits."""
SOME = 300
"""So many cases are enough to choose the order of the bits."""


@dataclass(frozen=True)
class Edges:
    """The graph for the search.

    Attributes:
        masks: What each edge flips: the detectors, and L as the bit behind them.
        between: Two whole numbers for each edge. Its weight is between them, plus one number that is the same for all edges.
        near: How much heavier than a lightest set the set of a decoder may be, in the same whole numbers.
        detectors: How many there are.
        first: The bits from this one on come first in the search, see `turn`. This changes how long Lean needs, and nothing else.
    """

    masks: tuple[int, ...]
    between: tuple[tuple[int, int], ...]
    near: int
    detectors: int
    first: int = 0

    def turn(self, v: int) -> int:
        """The bits in the order of the search: those from `first` on, then L, then the others."""
        return v >> self.first | v % (1 << self.first) << self.detectors + 1 - self.first

    @cached_property
    def gap(self) -> int:
        """The second number of an edge is not larger than the first one plus this."""
        return max(high - low for low, high in self.between)

    @cached_property
    def _rows(self) -> list[list[tuple[int, int, int]]]:
        """The edges of `rows`, each with its place in `masks`."""
        edges = sorted(
            (low, self.turn(v), i)
            for i, ((low, _), v) in enumerate(zip(self.between, self.masks, strict=True))
        )
        return [[e for e in edges if e[1] >> b & 1] for b in range(self.detectors + 1)]

    @property
    def rows(self) -> list[list[Weighted]]:
        """For each bit in the order of the search the edges that flip it, the lightest ones first."""
        return [[(low, v) for low, v, _ in row] for row in self._rows]

    @cached_property
    def least(self) -> int:
        """No edge weighs less."""
        return min(low for low, _ in self.between)

    @cached_property
    def most(self) -> int:
        """No edge weighs more."""
        return max(low for low, _ in self.between)

    def lightest(self, v: int, below: int) -> tuple[int, tuple[int, ...]] | None:
        """The lightest edges that flip `v` together, if they weigh less than `below`: their weight, and their places in `masks`."""
        found = None
        rows = self._rows

        def go(v: int, weight: int, some: tuple[int, ...]) -> None:
            nonlocal below, found
            if not v:
                below, found = weight, (weight, some)
                return
            for low, flips, i in rows[v.bit_length() - 1]:
                if weight + low >= below:
                    return
                go(v ^ flips, weight + low, (*some, i))

        go(self.turn(v), 0, ())
        return found

    def fewer(self, v: int, number: int) -> bool:
        """Whether some edges flip `v`, and they are fewer than this number."""

        def go(v: int, number: int) -> bool:
            if number and v:
                return any(go(v ^ e[1], number - 1) for e in self._rows[v.bit_length() - 1])
            return number > 0

        return go(self.turn(v), number)

    def bound(self, some: Sequence[int]) -> int:
        """A set with the other answer has to weigh so much, if these edges give the answer."""
        return sum(self.between[i][0] for i in some) + len(some) * self.gap + self.near + 1

    def sure(self, v: int) -> tuple[int, tuple[int, ...]] | None:
        """The answer to this value of d, with the places of edges that give it, or `None` if two answers are possible."""
        other = 1 << self.detectors
        # an edge more at a time: the search is fast if the limit is close to the weight of the lightest set
        for number in range(1, len(self.masks) + 1):
            below = number * self.most + 1
            found = [(x, a) for a in (0, 1) if (x := self.lightest(v | other * a, below))]
            if found:
                break
        else:
            return None
        (_, some), answer = min(found, key=lambda x: x[0][0])
        rest = v | other * (1 - answer)
        if self.lightest(rest, self.bound(some)) or self.fewer(rest, len(some)):
            return None
        return answer, some

    def code(self, some: Sequence[int]) -> int:
        """The number with these edges as its digits."""
        out = 0
        for i in reversed(some):
            flips = self.turn(self.masks[i])
            b = (flips & -flips).bit_length() - 1
            j = next(j for j, e in enumerate(self._rows[b]) if e[2] == i)
            assert j < ROOM
            out = out * DIGIT + ROOM * b + j + 1
        return out

    # The order of the bits

    def _values(self, v: int, some: Sequence[int]) -> Iterator[int]:
        """What is left to flip, at each step of the two searches of Lean for sets with the other answer."""
        rows, below = self._rows, self.bound(some)

        def light(v: int, weight: int) -> Iterator[int]:
            yield v
            if v:
                for low, flips, _ in rows[v.bit_length() - 1]:
                    if weight + low >= below:
                        return
                    yield from light(v ^ flips, weight + low)

        def few(v: int, number: int) -> Iterator[int]:
            yield v
            if number and v:
                for e in rows[v.bit_length() - 1]:
                    yield from few(v ^ e[1], number - 1)

        yield from light(self.turn(v), 0)
        yield from few(self.turn(v), len(some))

    def cost(self, cases: Sequence[tuple[int, Sequence[int]]]) -> float:
        """About how long the kernel needs for these values, each with the edges of its answer: the number of steps, times how many values have the same last bits."""
        steps = [u for v, some in cases for u in self._values(v, some)]
        same = Counter(u % (1 << SEEN) for u in {*steps})
        return len(steps) * sum(n * n for n in same.values()) / same.total()

    def ordered(self, answers: Mapping[int, tuple[int, Sequence[int]]]) -> Edges:
        """The same graph with the best order of the bits, for these values of d and their answers. If a number has at most 64 bits, every order is good."""
        if self.detectors < SEEN:
            return self
        cases = [
            (v | (1 - a) << self.detectors, some)
            for v, (a, some) in [*answers.items()][:: len(answers) // SOME + 1]
        ]
        every = (replace(self, first=r) for r in range(0, self.detectors, 6))
        return min((self, *every), key=lambda e: e.cost(cases))


def merged(places: Places) -> list[list[tuple[int, int]]]:
    """The places in the order that `Noise.Spectrum.seen` gives them: errors that flip the same are one, and those that flip nothing are none."""
    out = []
    for place in places:
        row: list[tuple[int, int]] = []
        for flips, share in reversed(place):
            if not flips:
                continue
            for i, (other, so_far) in enumerate(row):
                if other == flips:
                    row[i] = (other, so_far + share)
                    break
            else:
                row.append((flips, share))
        if row:
            out.append(row)
    return out


@dataclass(frozen=True)
class Few:
    """The errors one by one and in pairs.

    Attributes:
        places: The errors at each place, see `merged`.
        first: So many of the first bits have to be 0 at the end.
    """

    places: list[list[tuple[int, int]]]
    first: int

    @cached_property
    def groups(self) -> dict[int, list[tuple[int, int]]]:
        """All errors by their first bits, each of them once with its whole share."""
        whole: dict[int, int] = defaultdict(int)
        for place in self.places:
            for flips, share in place:
                whole[flips] += share
        out = defaultdict(list)
        for flips, share in sorted(whole.items()):
            out[flips % (1 << self.first)].append((flips, share))
        return dict(out)

    @cached_property
    def values(self) -> list[int]:
        """What one or two errors flip together, if they flip none of the first bits."""
        pairs = {a ^ b for some in self.groups.values() for a, _ in some for b, _ in some}
        return sorted(pairs | {a for a, _ in self.groups.get(0, [])})

    @cached_property
    def deals(self) -> tuple[int, ...]:
        """The numbers that sort all errors by their first bits."""
        every = [flips for place in self.places for flips, _ in place]
        some = 1 << self.first
        return _spectrum._deals(
            sorted(range(len(every)), key=lambda i: (every[i] % some, every[i]))
        )

    def numbers(self, event: Callable[[int], bool]) -> tuple[int, int]:
        """The numbers for one and two errors: the shares of the ways to flip a value with this event. It has to be false for 0, as two errors that cancel are not counted."""
        some = 1 << self.first

        def pairs(row: Sequence[tuple[int, int]]) -> Iterator[int]:
            for i, (a, s) in enumerate(row):
                for b, t in row[i + 1 :]:
                    if not (a ^ b) % some and event(a ^ b):
                        yield s * t

        each = [sum(s for a, s in row if not a % some and event(a)) for row in self.places]
        whole = [sum(s for _, s in row) for row in self.places]
        two = sum(x for row in self.groups.values() for x in pairs(row))
        two += sum(r * x for r, x in zip(whole, each, strict=True))
        return sum(each), two - sum(x for row in self.places for x in pairs(row))


def tree(entries: Sequence[tuple[int, int]]) -> str:
    """A search tree for Lean, with these keys in order and their numbers."""
    if not entries:
        return ".leaf"
    k = len(entries) // 2
    key, value = entries[k]
    left, right = (
        x if x == ".leaf" else f"({x})" for x in (tree(entries[:k]), tree(entries[k + 1 :]))
    )
    return f".node {left} {key} {value} {right}"
