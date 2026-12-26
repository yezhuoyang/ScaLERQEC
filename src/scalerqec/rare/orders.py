"""In which order, and in which basis, are the bits closed that have to be 0?

This decides how much memory and time an exact sum over all faults needs.

A bit is open from the first fault that flips it to the last one. Then only the patterns in which it
has the right value go on, and it can be forgotten. If all of these bits must have given values,
then so do all their sums (XOR). So any other basis of the same sums does the same job, and the best
one is that in which every sum lives for a short time only: 15 open bits instead of 23 for a circuit
of arXiv:2503.18657 that compares every check with the first one. The order and the basis are
improved in turns.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from functools import cached_property

import numpy as np

from .strata import TooLittleTime

QUICK = 1e8  # faults times patterns: below this no better basis is looked for
MOST = 64  # open bits: an order with more of them is of no use
MARGIN = 10  # so many times as long as the first order takes all that follows, about


@dataclass
class Plan:
    """rows: the sums that are used instead of the bits, as binary numbers: first those that are
    closed, then the others. steps: (the number of the row that is closed, the faults that are added
    before that), and at the end (None, the other faults). width: how many rows are open at the same
    time, at most. work: faults times patterns, summed over all steps. searched: False if the time
    was over before all was tried, so there may be a better plan.
    """

    rows: list[int]
    steps: list[tuple[int | None, list[int]]]
    width: int
    work: float
    searched: bool = True

    @cached_property
    def _rows_with(self) -> dict[int, int]:
        return _columns(self.rows)

    def flips(self, bits: int) -> int:
        """The rows that a fault flips, as a binary number, if it flips these bits."""
        return _sum(self._rows_with, bits)


def plan(
    faults: Sequence[Sequence[int]],
    closing: Sequence[int],
    others: Sequence[int] = (),
    max_bits: int = 25,
    rounds: int = 4,
    quick: float | None = None,
    end: float = np.inf,
) -> Plan:
    """A good order and a good basis.

    faults: the bits that each fault flips, as binary numbers; more than one if it does one of
        several things. closing: the numbers of the bits that are closed.
    others: those of the bits that stay. If the bits as they are do not need more than `max_bits`
        open ones and less work than `quick`, no better basis is looked for.
    end: when the search must be over, as a time of `perf_counter`. If there is not even one order
        by then, it raises a `TooLittleTime`.
    """
    began = time.perf_counter()
    given = [1 << bit for bit in (*closing, *others)]
    best = _with_rows(faults, given, len(closing), end)
    took = time.perf_counter() - began  # the others take about as long
    for start in ("this order", "the order of the circuit"):
        last, now = np.inf, best
        for _ in range(rounds):
            if best.work < (QUICK if quick is None else quick) and best.width <= max_bits:
                return best
            if time.perf_counter() + took > end:
                return replace(best, searched=False)
            order = (
                [i for _, new in now.steps for i in new]
                if start == "this order" and now.steps
                else range(len(faults))
            )
            start = "this order"
            now = _with_rows(
                faults,
                short_lived(
                    [bits for i in order for bits in faults[i]],
                    given[: len(closing)],
                    given[len(closing) :],
                ),
                len(closing),
            )
            if now.work < best.work:
                best = now
            if now.work >= last:
                break
            last = now.work
    return best


def _with_rows(
    faults: Sequence[Sequence[int]], rows: list[int], closing: int, end: float = np.inf
) -> Plan:
    basis = Plan(rows, [], MOST + 1, np.inf)
    flips = [0] * len(faults)  # all rows that a fault can flip
    for i, members in enumerate(faults):
        for bits in members:
            flips[i] |= basis.flips(bits)
    low = (1 << closing) - 1
    # which others a fault flips together with this one, and all faults that flip it
    near, touching = [0] * closing, [[] for _ in range(closing)]
    for i, mask in enumerate(flips):
        for row in _members(mask & low):
            near[row] |= mask & low
            touching[row].append(i)
    order = good_order(near, end=end)
    if order is None:
        return basis
    added, opened, width, work = set(), 0, 0, 0.0
    for step in [*order, None]:
        new = [
            i for i in (range(len(faults)) if step is None else touching[step]) if i not in added
        ]
        added.update(new)
        for i in new:
            opened |= flips[i]
        width = max(width, opened.bit_count())
        work += len(new) * 2.0 ** opened.bit_count()
        basis.steps.append((step, new))
        if step is not None:
            opened &= ~(1 << step)
    basis.width, basis.work = width, work
    return basis


def good_order(
    near: list[int], most: int = MOST, beam: int = 16, *, end: float = np.inf
) -> list[int] | None:
    """An order in which the bits can be closed. near[i] is the set of all bits that share a fault
    with number i, as a binary number.

    The best order is hard to find. This one is good: it goes on with `beam` beginnings, those with
    the least work so far and the fewest open bits, and always closes one of the open bits next. It
    starts at either end of the circuit, and what it finds can be used backwards. None: it has met
    no order with at most `most` open bits. If it has none at the time `end` (of `perf_counter`), it
    raises a `TooLittleTime`.
    """
    everything, began = (1 << len(near)) - 1, time.perf_counter()
    found: list[list[int]] = []
    for start in {0, len(near) - 1} if near else ():
        states, steps = {0: (0.0, 1 << start)}, []  # closed bits: the work so far, open bits
        for step in range(len(near)):
            if (now := time.perf_counter()) > end:
                if found:
                    break
                needed = MARGIN * (now - began) * len(near) / max(step, 1)
                raise TooLittleTime("the exact method", needed, "`monte_carlo`")
            after: dict[int, tuple[float, int]] = {}
            before: dict[int, tuple[int, int]] = {}
            for closed, (done, opened) in states.items():
                left = everything & ~closed
                # nothing is open: go on with a part that has nothing to do with the others
                for q in _members(opened or left & -left):
                    wide = opened | near[q] & left | 1 << q
                    if wide.bit_count() > most:
                        continue
                    total, then = done + 2.0 ** wide.bit_count(), closed | 1 << q
                    if then not in after or total < after[then][0]:
                        after[then], before[then] = (total, wide & ~(1 << q)), (closed, q)
            states = dict(
                sorted(after.items(), key=lambda x: x[1][0] + 4.0 * 2.0 ** x[1][1].bit_count())[
                    :beam
                ]
            )
            steps.append(before)
            if not states:
                break
        else:
            order, closed = [], everything
            for before in reversed(steps):
                closed, q = before[closed]
                order.append(q)
            found += [order, order[::-1]]
    return min(found, key=lambda order: _work(near, order), default=None) if near else []


def short_lived(
    faults: Sequence[int], closing: Sequence[int], others: Sequence[int] = ()
) -> list[int]:
    """Another basis of the sums of `closing`: every sum has its own first and its own last fault.

    Then `others`, each plus the sum that makes it begin latest.

    All sets are binary numbers. faults: the bits that each fault flips, in the order in which the
    faults are added.
    """
    flipped_by = _columns(faults)

    def life(row: int) -> int:  # the faults that flip it
        return _sum(flipped_by, row)

    def reduced(life: int, row: int) -> tuple[int, int]:
        while life and (begin := life & -life) in begins:
            life, row = life ^ begins[begin][0], row ^ begins[begin][1]
        return life, row

    begins: dict[int, tuple[int, int]] = {}
    never = []  # no fault flips these sums
    for row in closing:
        lived, row = reduced(life(row), row)
        if lived:
            begins[lived & -lived] = lived, row
        else:
            never.append(row)
    later = [reduced(life(row), row)[1] for row in others]
    ends: dict[int, tuple[int, int]] = {}
    # the latest beginning first: adding one of those before it leaves the beginning as it is
    for lived, row in sorted(begins.values(), key=lambda x: -(x[0] & -x[0])):
        while (end := lived.bit_length()) in ends:
            lived, row = lived ^ ends[end][0], row ^ ends[end][1]
        ends[end] = lived, row
    return [*(row for _, row in ends.values()), *never, *later]


def _work(near: list[int], order: list[int]) -> float:
    """The sum of the numbers of patterns over all steps."""
    closed = opened = 0
    total = 0.0
    for q in order:
        opened |= near[q] & ~closed | 1 << q
        total += 2.0 ** opened.bit_count()
        closed |= 1 << q
        opened &= ~(1 << q)
    return total


def _columns(rows: Sequence[int]) -> dict[int, int]:
    """The transposed matrix: for every bit, the numbers of the rows that have it."""
    found: dict[int, list[int]] = {}
    for i, row in enumerate(rows):
        for bit in _members(row):
            found.setdefault(bit, []).append(i)
    columns, length = {}, (len(rows) + 7) // 8
    for bit, members in found.items():
        packed = bytearray(length)
        for i in members:
            packed[i >> 3] |= 1 << (i & 7)
        columns[bit] = int.from_bytes(packed, "little")
    return columns


def _sum(columns: dict[int, int], bits: int) -> int:
    """The sum (XOR) of the columns with these numbers."""
    total = 0
    for bit in _members(bits):
        total ^= columns.get(bit, 0)
    return total


def _members(mask: int) -> Iterator[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low
