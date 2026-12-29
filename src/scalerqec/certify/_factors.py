"""How likely it is that several conditions on the results of a circuit hold.

A condition is a formula over sets of results, such as "the first two rounds of checks differ", or
"the answer of the decoder for the last round is not the observable". Lean goes backwards through the
errors with a table (``LerProof.Factors``): if the errors that are not yet seen flip ``v``, how likely
is it that all conditions hold? That depends only on whether ``v`` is odd on a few sets of results,
and each of them has a bit of the table. This module finds these sets and the steps, and does the
same sums to know the numbers. Nothing of it is trusted.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from fractions import Fraction

import numpy as np

from ._kept import Row, Table, _basis, _odd, _row
from ._model import Unsupported

MOST = 17
"""So many bits of the table are practical."""


@dataclass(frozen=True)
class Test:
    """A condition: ``bit`` says that an odd number of the results in ``results`` are flipped, and
    ``not``, ``and`` and ``xor`` are about other conditions.
    """

    __test__ = False
    kind: str
    results: int = 0
    parts: tuple[Test, ...] = ()

    def __invert__(self) -> Test:
        return Test("not", parts=(self,))

    def __and__(self, other: Test) -> Test:
        return Test("and", parts=(self, other))

    def __xor__(self, other: Test) -> Test:
        return Test("xor", parts=(self, other))

    def __or__(self, other: Test) -> Test:
        return ~(~self & ~other)

    @property
    def sets(self) -> list[int]:
        """The sets of results that it is about."""
        return [self.results] if self.kind == "bit" else [s for a in self.parts for s in a.sets]

    def holds(self, flipped: int) -> bool:
        """Whether it holds if these results are flipped."""
        if self.kind == "bit":
            return _odd(self.results, flipped)
        values = [a.holds(flipped) for a in self.parts]
        if self.kind == "not":
            return not values[0]
        return all(values) if self.kind == "and" else values[0] != values[1]

    def text(self) -> str:
        """The condition as a term of the type ``LerProof.Factors.Test``."""
        if self.kind == "bit":
            return f"(.bit {_list(_places(self.results))})"
        return f"(.{self.kind} {' '.join(a.text() for a in self.parts)})"


def bit(*results: int) -> Test:
    """An odd number of these results are flipped."""
    mask = 0
    for i in results:
        mask ^= 1 << i
    return Test("bit", mask)


def every(tests: Sequence[Test]) -> Test:
    """All of them hold: ``LerProof.Factors.Test.every``."""
    *rest, out = tests
    for test in reversed(rest):
        out = test & out
    return out


@dataclass(frozen=True)
class Chance:
    """Two ends for the probability that all conditions hold, and the steps of the table."""

    low: Fraction
    high: Fraction
    tests: tuple[Test, ...]
    steps: tuple[tuple, ...]
    slots: int
    width: int
    bits: int


def _places(mask: int) -> list[int]:
    return [i for i in range(mask.bit_length()) if mask >> i & 1]


def _list(items: Iterable[object]) -> str:
    return "[" + ", ".join(map(str, items)) + "]"


class _Sets:
    """Sets of results that the conditions need, few at a time.

    Each has the step at which it gets its slot, and the last row that is odd on it. If two have the
    same last row, the later one is replaced by both together, which ends earlier.
    """

    def __init__(self, rows: Sequence[Row], tests: Sequence[Test]) -> None:
        self.vectors: list[int] = []
        self.at: list[int] = []
        for k, row in enumerate(rows):
            for v in _basis(flips for flips, _ in row):
                self.vectors.append(v)
                self.at.append(k)
        self.when: dict[int, list[Test]] = {}
        for test in tests:
            first = [self.at[a[0]] for s in test.sets if (a := self._ends(s))]
            self.when.setdefault(min(first, default=len(rows)), []).append(test)
        self.sets: list[int] = []
        self.span: list[tuple[int, int]] = []  # the first and the last row
        self._echelon: list[tuple[int, int]] = []
        holder: dict[int, int] = {}
        for k in sorted(self.when):
            for test in self.when[k]:
                for s in test.sets:
                    if not self._reduce(s)[0]:
                        continue
                    while (a := self._ends(s)) and a[1] in holder:
                        s ^= self.sets[holder[a[1]]]
                    if a:
                        holder[a[1]] = len(self.sets)
                    rest, which = self._reduce(s)
                    self._echelon.append((rest, which ^ 1 << len(self.sets)))
                    self._echelon.sort(reverse=True)
                    self.sets.append(s)
                    self.span.append((k, self.at[a[1]] if a else k - 1))

    def _ends(self, s: int) -> tuple[int, int] | None:
        at = [i for i, v in enumerate(self.vectors) if _odd(s, v)]
        return (at[0], at[-1]) if at else None

    def _reduce(self, s: int) -> tuple[int, int]:
        which = 0
        for b, w in self._echelon:
            if s ^ b < s:
                s, which = s ^ b, which ^ w
        return s, which

    def parts(self, s: int) -> list[int]:
        """Which of the sets are ``s`` together."""
        rest, which = self._reduce(s)
        assert rest == 0
        return _places(which)


def _slots(span: list[tuple[int, int]]) -> list[int]:
    """A slot for each set. Those that are open for long get the low ones."""

    def ends(j: int) -> tuple[int, int]:
        first, last = span[j]
        return 2 * first, max(2 * last + 1, 2 * first)

    taken: list[list[int]] = []
    slot = [0] * len(span)
    for j in sorted(range(len(span)), key=lambda j: (ends(j)[0] - ends(j)[1], j)):
        first, last = ends(j)
        free = (
            k
            for k, others in enumerate(taken)
            if all(ends(i)[1] < first or ends(i)[0] > last for i in others)
        )
        slot[j] = next(free, len(taken))
        if slot[j] == len(taken):
            taken.append([])
        taken[slot[j]].append(j)
    return slot


def plan(table: Table, tests: Sequence[Test]) -> tuple[list[tuple], int]:
    """The steps without their shifts, and the number of slots. The last errors come first."""
    rows = [row for row in map(_row, table.rows) if row]
    sets = _Sets(rows, tests)
    slot = _slots(sets.span)
    out: list[tuple] = []
    now: list[int] = []

    def leave(before: int) -> None:
        for j in [j for j in now if sets.span[j][1] < before]:
            now.remove(j)
            out.append(("leave", slot[j]))

    for k in range(len(rows) + 1):
        for j, (first, _) in enumerate(sets.span):
            if first == k:
                now.append(j)
                out.append(("enter", slot[j], tuple(_places(sets.sets[j]))))
        for test in sets.when.get(k, []):
            how = {s: tuple(slot[j] for j in sets.parts(s)) for s in test.sets}
            out.append(("times", test, how))
        leave(k)
        if k == len(rows):
            break
        common = math.gcd(table.denominator, *(share for _, share in rows[k]))
        entry = {
            flips: sum(1 << slot[j] for j in now if _odd(sets.sets[j], flips))
            for flips, _ in rows[k]
        }
        kind = tuple((share // common, flips) for flips, share in rows[k])
        out.append(("errors", table.denominator // common, common, kind, entry))
        leave(k + 1)
    return out, max(slot, default=-1) + 1


def _where(test: Test, how: dict[int, tuple[int, ...]], index: np.ndarray) -> np.ndarray:
    if test.kind == "bit":
        out = np.zeros(len(index), bool)
        for i in how[test.results]:
            out ^= (index >> i & 1).astype(bool)
        return out
    values = [_where(a, how, index) for a in test.parts]
    if test.kind == "not":
        return ~values[0]
    return values[0] & values[1] if test.kind == "and" else values[0] ^ values[1]


def chance(table: Table, tests: Sequence[Test], digits: int = 9, most: int = MOST) -> Chance:
    """Do the sums of Lean, with whole numbers that are rounded down, and count what is lost."""
    return add_up(*plan(table, tests), tests, digits, most)


def add_up(
    found: Sequence[tuple],
    slots: int,
    tests: Sequence[Test],
    digits: int = 9,
    most: int = MOST,
) -> Chance:
    """The sums for these steps, which are those of `plan`, maybe with other shares."""
    if slots > most:
        raise Unsupported(
            f"{slots} sets of results are open at a time, at most {most} are practical"
        )
    # a lane of 64 bits is enough, if the denominators are small
    large = max((s[1] for s in found if s[0] == "errors"), default=1).bit_length()
    small = large < 22
    bits, number = (62 - large, np.uint64) if small else (64, int)
    scale, shift, bound, lost, width = 1 << bits, 0, 1 << bits, 0, bits + 1
    index = np.arange(1 << slots)
    entries = np.zeros(1 << slots, dtype=np.uint64 if small else object)
    entries[0] = 1 << bits
    zero, steps = entries[0] * 0, []
    for step in found:
        if step[0] == "enter":
            old = np.where(index >> step[1] & 1, zero, entries)
            entries = old + old[index ^ 1 << step[1]]
        elif step[0] == "leave":
            entries = np.where(index >> step[1] & 1, zero, entries)
        elif step[0] == "times":
            entries = np.where(_where(step[1], step[2], index), entries, zero)
        else:
            _, den, common, errors, entry = step
            r = den.bit_length()
            if scale * den >> (shift + r - 1) <= 1 << bits:
                r -= 1  # so the scale stays between a half and one
            shares: dict[int, int] = {}
            for share, flips in errors:
                shares[entry[flips]] = shares.get(entry[flips], 0) + share
            new = entries * number(den - sum(share for share, _ in errors))
            for u, share in shares.items():
                new = new + entries[index ^ u] * number(share)
            entries = new >> number(r)
            width = max(width, (bound * den).bit_length() + 1)
            scale, shift, bound, lost = (
                scale * den,
                shift + r,
                bound * den >> r,
                (lost * den >> r) + 2,
            )
            step = ("errors", den, common, r, errors)
        steps.append(step)
    value = int(entries[0])
    unit = 1
    while value * unit << shift < 10 ** (digits - 1) * scale and unit < scale:
        unit *= 10
    low = (value * unit << shift) // scale
    high = -(-((value + lost) * unit << shift) // scale)
    return Chance(
        Fraction(low, unit), Fraction(high, unit), tuple(tests), tuple(steps), slots, width, bits
    )


def steps_text(found: Chance) -> str:
    """The steps as a term of the type ``List LerProof.Factors.Step``."""
    lines = []
    for name, *rest in found.steps:
        if name == "enter":
            words = [str(rest[0]), _list(rest[1])]
        elif name == "leave":
            words = [str(rest[0])]
        elif name == "times":
            how = _list(f"({_list(_places(s))}, {_list(x)})" for s, x in rest[1].items())
            words = [rest[0].text(), how]
        else:
            words = [*map(str, rest[:3]), _list(rest[3])]
        lines.append(" ".join([f".{name}", *words]))
    return "[" + ",\n  ".join(lines) + "]"


def theorem_text(found: Chance, name: str, circuit: str, steps: str) -> str:
    """The theorem about ``circuit``, whose steps are the definition ``steps``."""
    unit = math.lcm(found.low.denominator, found.high.denominator)
    low, high = (f"({int(x * unit)} / {unit})" for x in (found.low, found.high))
    tests = "[" + ", ".join(t.text() for t in found.tests) + "]"
    return (
        f"theorem {name} : LerProof.Factors.Within {circuit} {tests} {low} {high} :=\n"
        f"  LerProof.Factors.ok_sound (w := {found.width}) (n := {found.slots}) (s := {found.bits})"
        f" (steps := {steps}) (by decide +kernel)\n"
    )
