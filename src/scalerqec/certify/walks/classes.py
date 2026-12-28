"""Classes of gaps that share the prices of single rivals.

The price of the single rivals of an own fault depends on the gap before it and on the one behind it,
so a check of all pairs of gaps at two doors is the largest part of the work for Lean. Gaps with
similar prices are put into a class here. The row of a class in the ruler has in each lane the least
number of its gaps, so its prices are limits for all of them. The Lean file is ``Classes``.

Which gaps are joined is a matter of taste: the walks lose a little by each step, and the steps go on
as long as the loss is small. The numbers here are only estimates; the table computes the right ones.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from .doors import Doors, Stop
from .grid import Arc
from .ruler import Ruler

_MOST = 4  # no limit of an edge is larger, see Ruler.limit

_Rows = np.ndarray[Any, np.dtype[Any]]


class _Lanes:
    """The rows of the ruler as arrays."""

    def __init__(self, ruler: Ruler) -> None:
        self.ruler = ruler
        self.bytes = ruler.size * ruler.wide // 8
        self.cost = self._array(ruler.cost) / 2.0**ruler.fine
        self._limits: dict[Arc, _Rows] = {}

    def _array(self, x: int) -> _Rows:
        raw = x.to_bytes(self.bytes, "little")
        return np.frombuffer(raw, f"<u{self.ruler.wide // 8}")

    def row(self, x: int) -> _Rows:
        """The lanes of a row. Numbers above all limits are the same."""
        return np.minimum(self._array(x), _MOST + 1).astype(np.uint8)

    def limit(self, arc: Arc) -> _Rows:
        """The limits for the rivals of an edge."""
        if arc not in self._limits:
            self._limits[arc] = self.row(self.ruler.limit(arc))
        return self._limits[arc]

    def rows(self, numbers: Sequence[int]) -> _Rows:
        """Some rows, one below the other."""
        return np.array([self.row(x) for x in numbers])


def _shares(route: Doors) -> tuple[list[_Rows], list[_Rows], list[list[list[float]]]]:
    """Which part of all walks comes through each gap that stops at a door, through each gap that
    starts there, and through each run.
    """
    stops = route.stops
    runs = [[[route.size(fan, lot) for lot in fan.lots] for fan in stop.fans] for stop in stops]
    behind: list[float] = []
    for stop, fans in zip(stops, runs):
        rest = sum(sum(lots) * behind[fan.next] for fan, lots in zip(stop.fans, fans))
        behind.append(rest if stop.fans else 1.0)
    before = [0.0] * len(stops)
    before[-1] = 1 / behind[-1]
    ins = [np.zeros(len(stop.ins)) for stop in stops]
    outs = [np.zeros(len(stop.outs)) for stop in stops]
    for i in reversed(range(len(stops))):
        for fan, lots in zip(stops[i].fans, runs[i]):
            for k, x in enumerate(lots):
                lots[k] = before[i] * x * behind[fan.next]
            before[fan.next] += sum(lots) / behind[fan.next]
            ins[fan.next][fan.kin] += sum(lots)
            outs[i][fan.kout] += sum(lots)
    return ins, outs, runs


def _part(shares: _Rows) -> _Rows:
    total = shares.sum()
    return shares / total if total else shares + 1 / len(shares)


def _at_most(rows: _Rows, shares: _Rows) -> _Rows:
    """For each lane and each number, which part has a row with at most this number there."""
    return np.array([shares @ (rows <= v) for v in range(_MOST + 1)])


def _need(part: _Rows, limit: _Rows, share: float) -> _Rows:
    """For each number and lane: ``share`` times the part of the gaps on the other side with which an
    edge is a rival, if it needs this number on this side.
    """
    rest = limit.astype(int) - np.arange(_MOST + 1)[:, None]
    lanes = np.arange(len(limit))
    return share * np.where(rest >= 0, part[np.maximum(rest, 0), lanes], 0)


def _group(rows: _Rows, shares: _Rows, prices: _Rows, loss: float) -> list[list[int]]:
    """Join two classes again and again, always those with the smallest loss, up to ``loss``."""
    used = np.nonzero(prices[0] > 0)[0]
    worth = np.concatenate([prices[:, used], np.zeros((1, len(used)))])
    lanes = np.arange(len(used))
    # a number for which an edge is no rival is as good as each larger one
    most = np.where(worth > 0, np.arange(_MOST + 2)[:, None], -1).max(0, initial=-1) + 1
    first: dict[bytes, list[int]] = {}
    for i, row in enumerate(np.minimum(rows[:, used], most).astype(np.uint8)):
        first.setdefault(row.tobytes(), []).append(i)
    classes = list(first.values())
    table = np.array([np.frombuffer(key, np.uint8) for key in first])
    weights = np.array([shares[same].sum() for same in classes])
    if len(classes) == 1 or not len(used):
        return [sorted(sum(classes, []))]

    def value(some: _Rows) -> _Rows:
        return np.asarray(worth[some, lanes].sum(-1))

    values = value(table)

    def losses(i: int) -> _Rows:
        both = value(np.minimum(table, table[i]))
        more = (both - values[i]) * weights[i] + (both - values) * weights
        # equal losses have to be equal numbers, for the same classes on each computer
        return np.round(more / loss, 3)

    cost: _Rows = np.array([losses(i) for i in range(len(classes))])
    np.fill_diagonal(cost, np.inf)
    while True:
        i, j = divmod(int(np.argmin(cost)), len(classes))
        if not cost[i, j] <= 1:
            return sorted(sorted(same) for same in classes if same)
        table[i] = np.minimum(table[i], table[j])
        weights[i] += weights[j]
        values[i] = value(table[i])
        classes[i] += classes[j]
        classes[j] = []
        cost[j] = cost[:, j] = np.inf
        new = losses(i)
        new[[not same for same in classes]] = np.inf
        new[i] = np.inf
        cost[i] = cost[:, i] = new


def join_gaps(route: Doors, loss: float) -> None:
    """Put the gaps at each door into few classes.

    Args:
        route: The doors. Each gap has to be a class of its own; the classes are changed.
        loss: How much of all walks one step may lose. With 0 the classes stay as they are.
    """
    if not loss:
        return
    ruler, stops = route.ruler, route.stops
    lanes = _Lanes(ruler)
    ins, outs, runs = _shares(route)

    def rows_in(stop: Stop) -> _Rows:
        return lanes.rows([ruler.early(stop.before(gap)) for (gap,) in stop.ins])

    def rows_out(stop: Stop) -> _Rows:
        return lanes.rows([ruler.late(stop.behind(gap)) for (gap,) in stop.outs])

    before = [_at_most(rows_in(stop), _part(x)) for stop, x in zip(stops, ins)]
    behind = [_at_most(rows_out(stop), _part(x)) for stop, x in zip(stops, outs)]
    one = np.ones(1)
    needs_in, needs_out = ([np.zeros((_MOST + 1, ruler.size)) for _ in stops] for _ in range(2))
    for i, (stop, fans) in enumerate(zip(stops, runs)):
        for fan, shares in zip(stop.fans, fans):
            here, there = (float(ins[k].sum()) or 1.0 for k in (i, fan.next))
            for lot, share in zip(fan.lots, shares):
                arcs = lot.arcs
                first, last = behind[fan.next], before[i]
                if len(arcs) > 1:
                    first = _at_most(lanes.row(ruler.late_joint(*arcs[:2]))[None], one)
                    last = _at_most(lanes.row(ruler.early_joint(*arcs[-2:]))[None], one)
                needs_in[i] += _need(first, lanes.limit(arcs[0]), share / here)
                needs_out[fan.next] += _need(last, lanes.limit(arcs[-1]), share / there)
    for i, stop in enumerate(stops):
        new_in = _group(rows_in(stop), ins[i], needs_in[i] * lanes.cost, loss)
        new_out = _group(rows_out(stop), outs[i], needs_out[i] * lanes.cost, loss)
        stop.ins = [[stop.ins[k][0] for k in same] for same in new_in]
        stop.outs = [[stop.outs[k][0] for k in same] for same in new_out]
    classes_in = [{gap: k for k, same in enumerate(stop.ins) for gap in same} for stop in stops]
    for stop in stops:
        classes_out = {gap: k for k, same in enumerate(stop.outs) for gap in same}
        for fan in stop.fans:
            to = stops[fan.next].door
            fan.kin = classes_in[fan.next][stop.door.place, stop.door.back]
            fan.kout = classes_out[to.place, to.ahead]
