"""All histories with few faults, judged without sampling.

A code of distance d corrects most sets of fewer than d / 2 faults, and at low p nearly all shots
are such sets. To sample them wastes the shots, and a bound on "no failure in n shots" says less
than a proof that there is none.

Many faults have the same effect: of the 7,049 faults of a distance-5 surface code memory only 1,677
flip different sets of detectors and observables. So the decoder is asked once for every combination
of k *effects*: 1.4 million pairs instead of 25 million. Only the combinations that it gets wrong
are taken apart into histories again.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

from .noise_polynomial import log_sum, log_sums

if TYPE_CHECKING:
    from .general_noise import LinearNoiseModel

BLOCK = 1 << 16  # combinations that are written out together, at most
PIECE = 1 << 18  # histories that are written out together; fewer if there are long chains
# failing histories with the same number of faults that are written out, at most
MOST_FAILING = 1_000_000
DEEPEST = 40  # faults
CHEAP = 5_000  # a level with fewer decoder calls is not worth a thought


class GivenUp(Exception):
    """A level takes too long, or too many of its histories fail."""


class Pace:
    """For work with the decoder that has to end before a deadline.

    It is done in steps of 1, 2, 4, ... rows, at most `batch`: so a slow decoder is noticed in time,
    but not every delay means that it is slow.
    """

    def __init__(self, rows: int, deadline: float, batch: int):
        self.left, self.deadline, self.batch = rows, deadline, batch
        self.done, self.rate, self.begun = 0, math.inf, perf_counter()
        # until then nothing is concluded from the speed
        self.trial = self.begun + 0.1 * (deadline - self.begun)

    @property
    def size(self) -> int:
        """Rows of the next step."""
        return min(self.done + 1, self.batch, self.left)

    def step(self, rows: int) -> None:
        """So many rows are done now.

        Raises GivenUp if it is known that the rest cannot be done in time: that is when more rows
        at once do not make a row cheaper any more.
        """
        spent = perf_counter() - self.begun
        known, self.rate = spent > max(0.05, 0.7 * self.rate * rows), min(self.rate, spent / rows)
        self.done, self.left = self.done + rows, self.left - rows
        self.check(known)

    def check(self, known: bool = True) -> None:
        """Raises GivenUp if the time is over, or if the rest would take too long at the present
        speed. Without `known`, the speed is not looked at.
        """
        self.begun = now = perf_counter()
        if (
            now > self.deadline
            or known
            and self.trial < now
            and self.rate < math.inf
            and now + self.rate * self.left > self.deadline
        ):
            raise GivenUp


@dataclass(frozen=True)
class FewFaults:
    """All histories with few faults that fail, and their probabilities."""

    most: int  # every history with at most this many faults was judged; -1: none
    complete: bool  # and there are no others
    histories: int  # how many that are
    decoded: int  # combinations of effects that were decoded for this
    keys: np.ndarray  # those that fail, as in `LinearNoiseModel._keys`
    logs: np.ndarray  # and the logarithms of their probabilities at the reference p

    @classmethod
    def nothing(cls) -> FewFaults:
        """The result if no history was judged."""
        return cls(-1, False, 0, 0, np.zeros((0, 2), np.int32), np.zeros(0))

    def log_total(self, model: LinearNoiseModel, ps: np.ndarray) -> np.ndarray:
        """The logarithm of the probability of all of these histories that fail, for every p."""
        total, step = np.full(len(ps), -np.inf), 1 + min(1 << 16, 2_000_000 // (len(ps) + 1))
        for start in range(0, len(self.keys), step):
            part = slice(start, start + step)
            total = np.logaddexp(
                total, log_sum(self.logs[part, None] + model._log_ratio(self.keys[part], ps))
            )
        return total

    def total(self, model: LinearNoiseModel, ps: np.ndarray) -> np.ndarray:
        """The probability of all of these histories that fail, for every p."""
        return np.exp(self.log_total(model, ps))


@dataclass
class _Units:
    """What is combined: u_1, u_2, ..., each of them at least follow[u] of the one before.

    Unit u stands for the faults members[begin[u] : begin[u + 1]], which have the same effect.
    """

    members: np.ndarray
    begin: np.ndarray
    follow: np.ndarray
    room: np.ndarray  # how many units can come after this one
    sizes: list[int]  # how many combinations of 0, 1, 2, ... units there are

    def reach(self, budget: int) -> tuple[int, int]:
        """The largest k that can be reached, and minus the number of decoder calls for this."""
        most, spent = -1, 0
        for size in self.sizes:
            if spent + size > budget:
                break
            most, spent = most + 1, spent + size
        return most, -spent


def _by_effect(model, faults: np.ndarray, deepest: int) -> _Units:
    start, bits = model._effects
    ends, data = (start * bits.itemsize).tolist(), bits.tobytes()
    numbers: dict[bytes, int] = {}
    which = np.array(
        [numbers.setdefault(data[ends[f] : ends[f + 1]], len(numbers)) for f in faults.tolist()],
        np.int64,
    )
    order, n = np.argsort(which, kind="stable"), len(numbers)
    begin = np.searchsorted(which[order], np.arange(n + 1))
    sizes = [1] + [math.comb(n + k - 1, k) for k in range(1, deepest + 1)]
    return _Units(faults[order], begin, np.arange(n), np.full(n, deepest), sizes)


def _by_fault(model, faults: np.ndarray, numbers: list[int]) -> _Units:
    location = np.unique(model._owner[faults], return_inverse=True)[1]
    follow, room = (
        np.searchsorted(location, location, side="right"),
        location.max(initial=0) - location,
    )
    return _Units(faults, np.arange(len(faults) + 1), follow, room, numbers)


def _numbers_of_histories(model, faults: np.ndarray, deepest: int) -> list[int]:
    """How many histories have 0, 1, ..., `deepest` faults."""
    numbers = [1] + [0] * deepest
    for size in np.unique(model._owner[faults], return_counts=True)[1].tolist():
        for k in range(deepest, 0, -1):
            numbers[k] += numbers[k - 1] * size
    return numbers


def judge_few_faults(
    model: LinearNoiseModel,
    decoder,
    budget: int,
    deadline: float = math.inf,
    worth: Callable[[FewFaults, int], bool] | None = None,
    batch: int = 8192,
) -> FewFaults:
    """Judge all histories with 0, 1, 2, ... faults, as far as `budget` calls of the decoder allow,
    at most `batch` at once.

    Of the histories that fail up to 64 per level are judged a second time, to find decoders that
    guess.

    A level is given up if it cannot be finished before `deadline` (on the clock of perf_counter),
    or if more than MOST_FAILING of its histories fail: then random histories soon tell how many.
    Before a level of more than CHEAP calls, `worth(what is known so far, calls)` can refuse it.
    """
    if model._effects is None:
        model.compile_responses()
    faults = model._possible
    locations = len(np.unique(model._owner[faults]))
    numbers = _numbers_of_histories(model, faults, min(locations, DEEPEST))
    units = max(
        (_by_effect(model, faults, len(numbers) - 1), _by_fault(model, faults, numbers)),
        key=lambda u: u.reach(budget),
    )
    few = FewFaults.nothing()
    for k in range(units.reach(budget)[0] + 1):
        calls, keys, logs = units.sizes[k], [few.keys], [few.logs]
        try:
            if worth is not None and calls > CHEAP and not worth(few, calls):
                break
            chosen = _failing(model, decoder, units, k, numbers[k], deadline, batch)
            again = chosen[:: 1 + len(chosen) // min(64, batch)]
            if len(again) and not _judged(model, decoder, units, again).all():
                raise ValueError(
                    "The decoder gives different answers to the same syndrome. Histories with few "
                    "faults are judged only once, "
                    "which needs a deterministic decoder; with exact_budget=0 they are left to the "
                    "random samples."
                )
            for histories in _histories(model, units, chosen):
                part = group(
                    [model._keys(histories)],
                    len(model.rates),
                    logs=model._log_quiet + model._log_odds[histories].sum(axis=1),
                )
                keys.append(part[0])
                logs.append(part[1])
                if perf_counter() > deadline:
                    raise GivenUp
        except GivenUp:
            break
        merged = group(keys, len(model.rates), logs=np.concatenate(logs))
        few = FewFaults(k, k == locations, few.histories + numbers[k], few.decoded + calls, *merged)
    return few


def _judged(model, decoder, units: _Units, chosen: np.ndarray) -> np.ndarray:
    """Whether the decoder gets these combinations wrong: one fault can stand for all of its unit."""
    return model._judge(decoder, model._flips(units.members[units.begin[chosen]]))


def _failing(
    model, decoder, units: _Units, k: int, number: int, deadline: float, batch: int
) -> np.ndarray:
    """The combinations of k units that the decoder gets wrong."""
    sizes, failing, ways = np.diff(units.begin), [np.zeros((0, k), np.int64)], 0.0
    pace = Pace(units.sizes[k], deadline, batch)
    for chosen in _combinations(units, k):
        while len(chosen):
            now, chosen = chosen[: pace.size], chosen[pace.size :]
            failing.append(now[_judged(model, decoder, units, now)])
            pace.step(len(now))
            ways += np.prod(sizes[failing[-1]].astype(float), axis=1).sum()
            if min(ways, number) > MOST_FAILING:
                raise GivenUp
    return np.concatenate(failing)


def _children(low: np.ndarray, high, most: int) -> tuple[int, np.ndarray, np.ndarray]:
    """Row i has the children low[i], ..., high[i] - 1.

    Take as many rows as have at most `most` children together, but at least one: how many rows
    these are, and for all their children the row and the number.
    """
    counts = np.maximum(high - low, 0)
    ends = np.cumsum(counts)
    rows = max(1, int(np.searchsorted(ends, most, side="right")))
    row = np.repeat(np.arange(rows), counts[:rows])
    return rows, row, low[row] + np.arange(len(row)) - (ends - counts)[row]


def _combinations(units: _Units, k: int) -> Iterator[np.ndarray]:
    """All combinations of k units in blocks. Depth first: at most k blocks are in memory."""
    todo = [np.zeros((1, 0), np.int64)]
    while todo:
        chosen = todo.pop()
        i = chosen.shape[1]
        if i == k:
            yield chosen
            continue
        low = units.follow[chosen[:, -1]] if i else np.zeros(1, np.int64)
        rows, row, unit = _children(low, np.count_nonzero(units.room >= k - 1 - i), BLOCK)
        if rows < len(chosen):
            todo.append(chosen[rows:])
        if len(row):
            todo.append(np.column_stack([chosen[row], unit]))


def _histories(model, units: _Units, chosen: np.ndarray) -> Iterator[np.ndarray]:
    """All histories whose faults belong to the chosen units, in pieces, depth first."""
    todo = [(chosen, np.zeros((len(chosen), 0), np.int64), np.zeros(len(chosen), np.int64))]
    while todo:
        # `last` is the place of the last fault among the members
        part, histories, last = todo.pop()
        i = histories.shape[1]
        if i == part.shape[1]:
            yield histories
        # one more fault; of equal units in increasing order, so that every set appears once
        elif len(part):
            unit = part[:, i]
            low, high = (
                units.begin[unit],
                units.begin[unit + 1] - (part[:, i + 1 :] == unit[:, None]).sum(axis=1),
            )
            if i:
                low = np.where(unit == part[:, i - 1], last + 1, low)
            rows, row, place = _children(low, high, PIECE // model._removed.shape[1])
            if rows < len(part):
                todo.append((part[rows:], histories[rows:], last[rows:]))
            fault = units.members[place]
            # one per location
            fits = (model._owner[histories[row]] != model._owner[fault][:, None]).all(axis=1)
            row, fault = row[fits], fault[fits]
            todo.append((part[row], np.column_stack([histories[row], fault]), place[fits]))


def group(
    parts: Sequence[np.ndarray], empty: int, *counts: np.ndarray, logs: np.ndarray | None = None
) -> tuple[np.ndarray, ...]:
    """Sorted keys, each of them once, with the sums of the counts, or of the probabilities
    exp(logs).
    """
    width = max((keys.shape[1] for keys in parts), default=2)
    padded = [
        np.pad(keys, ((0, 0), (0, width - keys.shape[1])), constant_values=empty) for keys in parts
    ]
    keys = np.concatenate(
        [np.zeros((0, width), np.int32), *padded], dtype=np.int32, casting="unsafe"
    )
    # One number for every key, in the same order: much faster to sort than rows.
    numbers, size = np.zeros(len(keys), np.int64), 1
    for column in keys.T:
        n = int(column.max(initial=0)) + 1
        if size * n >= 2**63:
            numbers = np.unique(numbers, return_inverse=True)[1]
            size = len(keys)
        numbers, size = numbers * n + column, size * n
    order = np.argsort(numbers, kind="stable")
    numbers = numbers[order]
    first = np.flatnonzero(np.append(True, numbers[1:] != numbers[:-1])[: len(numbers)])
    sums = [np.add.reduceat(count[order], first) for count in counts]
    if logs is not None:
        sums.append(log_sums(logs[order], first))
    return (keys[order[first]], *sums)
