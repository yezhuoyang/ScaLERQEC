"""The table of the lower end: what all walks from each door weigh, and what they pay.

There is one row of lanes for each door and each kind of payment. A row of a door is at least the
sum over the runs to the next doors of their weights times rows of these doors, so the rows are
computed door by door, from the far side to the near side, and rounded up. The lower end is what the
walks from the near side weigh, rounded down, less what they pay. The Lean structures are
``Account`` and ``Balance``; the kernel checks each of these inequalities.
"""

from __future__ import annotations

from collections.abc import Iterable
from fractions import Fraction
from functools import reduce
from operator import or_

from .._model import TooStrong
from .doors import Doors, Fan, Lot, Stop
from .forms import FIRST, ONE, TOTAL, Form, Forms, State, Terms
from .numbers import fill, lane, pack

_TOO_LARGE = "the noise is so strong that the prices of the walks do not fit into their lanes"

Copies = list[tuple[int, int]]
"""For each run its weights in two neighbouring lanes, and the bits by which they are shifted."""


def _spread(copies: Copies, x: int) -> int:
    """The sum of the copies of a row. A row is long and the weights are short, so this is much
    faster than the product with one number for all copies.
    """
    return sum(x * weights << bits for weights, bits in copies)


class Table:
    """The rows of all doors.

    Args:
        route: The doors. The weights of their runs and their exponents are set here.
        forms: The payments at gaps and runs.
        width: The bits of a lane.
    """

    def __init__(self, route: Doors, forms: Forms, width: int) -> None:
        if route.bits + route.base + forms.fine >= width:
            raise ValueError("the lanes are too narrow for the numbers in them")
        self.route, self.forms, self.width = route, forms, width
        self.block = width * route.span
        self.count = len(forms.states)
        self._ones = fill(width, 1, route.span)
        self._mask = (1 << self.block) - 1
        self.own: list[list[int]] = []
        """For each door the rows for the reading that the next run belongs to."""
        self.gap: list[list[int]] = []
        """For each door the rows for the other reading."""
        self.own_weight: list[int] = []
        self.gap_weight: list[int] = []
        """For each door what the walks weigh, rounded down, for the two readings."""
        self._behind: list[list[int]] = []
        """For each door the rows of the ruler for the classes of gaps that start there."""
        self.last: list[int] = []
        """The lanes behind the last run."""
        for i, stop in enumerate(route.stops):
            late = route.ruler.late
            self._behind.append(
                [route.ruler.least(*(late(stop.behind(g)) for g in same)) for same in stop.outs]
            )
            if stop.fans:
                self._fill(i, stop)
            else:
                self._finish(stop)

    @property
    def needs(self) -> int:
        """The bits that a lane must have for the checks of Lean. It replaces each number in the rows
        by the largest one there can be, so this may be more than what the sums need.
        """
        route, forms = self.route, self.forms
        unit, cap = 1 << forms.fine, (1 << route.bits) - 1
        # the prices of all edges together, because the lanes add up modulo all ones
        rivals = route.ruler.cost % ((1 << route.ruler.wide) - 1)

        def total(terms: Terms) -> int:
            return sum(c for _, c in terms)

        gaps = [
            max(row.alone + row.weight + unit, *map(total, row.steps), unit) for row in forms.gaps
        ]
        runs = [max(unit + total(row.middle), *map(total, row.steps), unit) for row in forms.runs]
        most = 0
        for stop, numbers in zip(route.stops, forms.of, strict=True):
            own = gap = single = 0
            for fan, (g, r) in zip(stop.fans, numbers, strict=True):
                share = cap * sum(lot.low + lot.high for lot in fan.lots)
                own += share * (runs[r] + unit + rivals)
                gap += share * (gaps[g] + unit)
                single += share * (len(route.stops[fan.next].outs) + 1) * rivals
            most = max(most, own, gap, single, cap * len(stop.outs) * rivals)
        return most.bit_length()

    def _up(self, x: int, bits: int) -> int:
        """Each lane divided by ``2 ** bits`` and rounded up."""
        high = self._ones * ((1 << self.width - bits) - 1)
        return (x & self._mask) + self._ones * ((1 << bits) - 1) >> bits & high

    def _down(self, x: int, bits: int) -> int:
        return (x & self._mask) >> bits & self._ones * ((1 << self.width - bits) - 1)

    def _finish(self, stop: Stop) -> None:
        """The rows of a door at the far side. Strong noise has prices above one there, so the
        exponent is chosen such that the numbers fit into the lanes.
        """
        route, fine, mid = self.route, self.forms.fine, self.route.mid
        last = self.forms.gaps[self.forms.last]
        paid = [last.alone, *(sum(c for i, c in terms if i == ONE) for terms in last.steps)]
        most = max(paid) >> fine
        stop.exponent = route.bits - max(2, most.bit_length())
        # a little less than one, times the power of the ratio
        ratio, scale = (
            Fraction(*route.ratio),
            Fraction(2) ** stop.exponent * (1 - Fraction(1, 10**12)),
        )
        self.last = [int(scale / ratio ** abs(j - mid)) for j in range(route.span)]
        gap, own = pack(self.width, self.last), pack(self.width, reversed(self.last))
        self.own.append([own] + [0] * (1 + self.count + len(stop.ins)))
        rows = [gap, *(self._up(gap * c, fine) for c in paid), gap]
        self.gap.append(rows + self._tails(stop, rows, self._behind[-1]))
        if self._bits(self.gap[-1]) > route.bits:
            raise TooStrong(_TOO_LARGE)
        self.own_weight.append(own)
        self.gap_weight.append(gap)

    def _copies(self, own: bool, lots: Iterable[Lot]) -> Copies:
        """The weights of some runs to a door in the lanes to which they move its rows. The rows are
        for the other reading, so their lanes are in the opposite order.
        """
        w = self.width
        if own:
            return [(lot.low + (lot.high << w), w * lot.turn) for lot in lots]
        last = 2 * self.route.mid
        return [(lot.high + (lot.low << w), w * (last - lot.turn)) for lot in lots]

    def _moved(self, own: bool, x: int) -> int:
        """Drop the lanes that a row does not have."""
        return x >> self.width * (self.route.mid + (not own))

    def _row(self, own: bool, terms: Iterable[tuple[int, Copies, Terms]]) -> int:
        """The row for a sum over runs, each with its next door, its copies and its terms."""
        rows, total = self.gap if own else self.own, 0
        for door, copies, factors in terms:
            if factors:
                total += _spread(copies, sum(c * rows[door][i] for i, c in factors))
        return self._up(self._moved(own, total), self.route.base + self.forms.fine)

    def _bits(self, rows: Iterable[int]) -> int:
        """The bits of the largest number in the lanes of some rows."""
        x, span = reduce(or_, rows), self.route.span
        while span > 1:
            span = span + 1 >> 1
            x = x >> self.width * span | x & (1 << self.width * span) - 1
        return x.bit_length()

    def _fill(self, i: int, stop: Stop) -> None:
        """The rows of a door. Its exponent is chosen such that the numbers are as large as the
        lanes allow; it needs at most two corrections.
        """
        route, fans = self.route, stop.fans
        one = [(ONE, 1 << self.forms.fine)]
        lots = [(fan, lot) for fan in fans for lot in fan.lots]
        first = max(route.stops[fan.next].exponent for fan in fans)

        def weigh() -> list[Copies]:
            for fan, lot in lots:
                route.weigh(stop, fan, lot)
            return [self._copies(True, [lot]) for _, lot in lots]

        stop.exponent = first
        weights = self._row(True, ((f.next, c, one) for (f, _), c in zip(lots, weigh())))
        room = route.bits - 2 - self._bits([weights])
        stop.exponent = max(first + room, first - route.base)
        for _ in range(3):
            copies = weigh()
            own = self._own_rows(i, stop, lots, copies)
            gap = self._gap_rows(i, stop, [self._copies(False, fan.lots) for fan in fans])
            excess = self._bits([*own, *gap]) - route.bits
            if excess <= 0:
                break
            stop.exponent -= excess
        else:
            raise TooStrong(_TOO_LARGE)
        self.own.append(own)
        self.gap.append(gap)
        rest = sum(_spread(c, self.gap_weight[f.next]) for (f, _), c in zip(lots, copies))
        self.own_weight.append(self._down(self._moved(True, rest), route.base))
        others = ((f, self._copies(False, f.lots)) for f in fans)
        rest = sum(_spread(c, self.own_weight[f.next]) for f, c in others)
        self.gap_weight.append(self._down(self._moved(False, rest), route.base))

    def _own_rows(
        self, i: int, stop: Stop, lots: list[tuple[Fan, Lot]], copies: list[Copies]
    ) -> list[int]:
        """The walks, their payments, the open windows, and for each class of gaps that stop at the
        door the price of single rivals of the first own fault behind it.
        """
        forms, ruler = self.forms, self.route.ruler
        unit = 1 << forms.fine
        bundles = [
            (fan.next, self._copies(True, fan.lots), forms.runs[run])
            for fan, (_, run) in zip(stop.fans, forms.of[i])
        ]
        inside = [(fan.next, c, self._later(fan, lot)) for (fan, lot), c in zip(lots, copies)]
        total = [(door, c, [(TOTAL, unit), *row.middle]) for door, c, row in bundles]
        out = [
            self._row(True, ((door, c, [(ONE, unit)]) for door, c, _ in bundles)),
            self._row(True, total + inside),
        ]
        for r in range(self.count):
            out.append(self._row(True, ((door, c, row.steps[r]) for door, c, row in bundles)))
        for same in stop.ins:
            before = ruler.least(*(ruler.early(stop.before(start)) for start in same))
            terms = ((f.next, c, self._first(before, f, lot)) for (f, lot), c in zip(lots, copies))
            out.append(self._row(True, terms))
        return out

    def _later(self, fan: Fan, lot: Lot) -> Terms:
        """The price of single rivals of all faults of a run but the first one."""
        ruler, arcs = self.route.ruler, lot.arcs
        if len(arcs) == 1:
            return []
        tails = FIRST + 2 * self.count + len(self.route.stops[fan.next].outs)
        out = [(tails + lot.tail, 1 << self.forms.fine)]
        if len(arcs) == 3:
            before, behind = ruler.early_joint(*arcs[:2]), ruler.late_joint(*arcs[1:])
            out.append((ONE, ruler.rivals(before, arcs[1], behind)))
        return out

    def _first(self, before: int, fan: Fan, lot: Lot) -> Terms:
        """The price of single rivals of the first fault of a run, if ``before`` is the row of the
        ruler for the gap before it.
        """
        ruler, arcs, base = self.route.ruler, lot.arcs, FIRST + 2 * self.count
        if len(arcs) == 1:
            behind = self._behind[fan.next]
            return [(base + k, ruler.rivals(before, arcs[0], row)) for k, row in enumerate(behind)]
        return [(ONE, ruler.rivals(before, arcs[0], ruler.late_joint(*arcs[:2])))]

    def _tails(self, stop: Stop, rows: list[int], behind: list[int]) -> list[int]:
        """For the last fault of the longer runs to a door, the walks behind it times the price of
        its single rivals. All doors that lead to this one use these rows.
        """
        ruler, base, out = self.route.ruler, FIRST + 2 * self.count, []
        for pair in stop.tails:
            before = ruler.early_joint(*pair)
            total = sum(
                ruler.rivals(before, pair[1], row) * rows[base + k] for k, row in enumerate(behind)
            )
            out.append(self._up(total, self.forms.fine))
        return out

    def _gap_rows(self, i: int, stop: Stop, copies: list[Copies]) -> list[int]:
        """The walks, their payments, the open windows, the walks by the class of their gap, and the
        rows of :meth:`_tails`.
        """
        forms, unit = self.forms, 1 << self.forms.fine
        rows = [forms.gaps[gap] for gap, _ in forms.of[i]]
        fans = list(zip(stop.fans, copies, rows))
        total: list[tuple[int, Copies, Terms]] = [
            (
                f.next,
                c,
                [
                    (ONE, row.alone),
                    (FIRST + self.count + f.kin, unit),
                    (row.start, row.weight),
                    (TOTAL, unit),
                ],
            )
            for f, c, row in fans
        ]
        out = [
            self._row(False, ((f.next, c, [(ONE, unit)]) for f, c, _ in fans)),
            self._row(False, total),
        ]
        for r in range(2 * self.count):
            out.append(self._row(False, ((f.next, c, row.steps[r]) for f, c, row in fans)))
        for k in range(len(stop.outs)):
            ends = ((f.next, c, [(ONE, unit)]) for f, c, _ in fans if f.kout == k)
            out.append(self._row(False, ends))
        return out + self._tails(stop, out, self._behind[i])

    @property
    def bound(self) -> Fraction:
        """The lower end."""
        route, forms = self.route, self.forms
        s, bits = route.start, route.grid.bits

        def at(x: int) -> int:
            return lane(self.width, x, route.mid)

        own, gap = self.own[s], self.gap[s]
        side = forms.alone(Form(True, False, 1, 1, 0, 0, 0))
        fresh = forms.own_row(State("fresh", True, 0))
        paid = [own[FIRST + self.count], own[fresh], own[TOTAL], gap[TOTAL]]
        left = (at(self.own_weight[s]) - sum(map(at, paid)) << bits) - side * at(own[ONE])
        return Fraction(max(left, 0), 1 << route.stops[s].exponent + bits)
