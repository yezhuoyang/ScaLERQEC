"""The search for small sets of errors that flip an observable and no detector, in compiled code."""

from __future__ import annotations

from collections.abc import Sequence
from importlib import import_module
from importlib.util import find_spec
from typing import Any, NamedTuple

import numpy as np

from ...hypergraph import needs_numba, njit

ROOM = 1000
"""So many sets with the same first error are written down in the first run of the search."""
prange: Any = import_module("numba").prange if find_spec("numba") else range


class _Table(NamedTuple):
    """The errors for compiled code: the detectors of each one as words with 64 bits, its observables, for each detector the errors that flip it, those of `d` are
    ``near[begin[d]:begin[d + 1]]``, and how many detectors an error flips at most.
    """

    seen: Any
    other: Any
    begin: Any
    near: Any
    most: int


@njit(cache=True)
def _ones(x: Any) -> Any:
    """How many of these 64 bits are 1."""
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(cache=True)
def _unseen(first: int, table: _Table, size: int, out: Any) -> int:
    """How many sets of at most `size` errors flip no detector, but an observable. `first` is the error with the smallest number in them.

    Each next error flips the first detector that those before it leave flipped. So a set can be found several times, in several orders. The sets are written
    into `out` as far as there is room, with −1 behind a shorter one.
    """
    seen, other, begin, near, most = table
    wide = seen.shape[1]
    left, flips = np.zeros((size + 1, wide), np.uint64), np.zeros(size + 1, np.uint64)
    chosen, at, end = np.zeros((3, size + 1), np.int64)
    chosen[1], left[1], flips[1] = first, seen[first], other[first]
    k, new, found = 1, True, 0  # so many errors are chosen
    while k:
        if new:
            many, d = 0, -1
            for w in range(wide):
                x = left[k, w]
                if x and d < 0:
                    d = 64 * w + int(_ones((x & (~x + np.uint64(1))) - np.uint64(1)))
                many += int(_ones(x))
            if many == 0 and flips[k]:
                if found < len(out):
                    out[found, :k] = chosen[1 : k + 1]
                found += 1
            if many == 0 or many > most * (size - k):
                k, new = k - 1, False
                continue
            at[k], end[k] = begin[d], begin[d + 1]
        new = False
        while at[k] < end[k] and not new:
            e = near[at[k]]
            at[k] += 1
            new = e > first
            for j in range(2, k + 1):
                new = new and chosen[j] != e
        if new:
            for w in range(wide):
                left[k + 1, w] = left[k, w] ^ seen[e, w]
            flips[k + 1] = flips[k] ^ other[e]
            k += 1
            chosen[k] = e
        else:
            k -= 1
    return found


@njit(cache=True, parallel=True)
def _all(firsts: Any, table: _Table, size: int, out: Any) -> Any:
    """How many sets `_unseen` finds for each of these first errors. They are in the rows of `out`."""
    found = np.zeros(len(firsts), np.int64)
    for i in prange(len(firsts)):
        found[i] = _unseen(firsts[i], table, size, out[i])
    return found


def unseen(
    values: Sequence[int], detectors: int, observables: int, size: int
) -> list[tuple[int, ...]]:
    """All sets of at most `size` errors that flip no detector, but an observable. No smaller part of such a set is one, if none has half as many errors.

    Args:
        values: What each error flips: the lowest bits are the detectors, and those behind them the observables.
        detectors: How many detectors there are.
        observables: How many observables there are.
        size: So many errors are in a set at most.

    For 2232 errors with 6 detectors at most and ``size=6`` this takes about 4 seconds.
    """
    low = (1 << detectors) - 1
    if observables > 64:
        raise ValueError(f"{observables} observables, and 64 are the most")
    wide = range(0, detectors, 64)
    words = [[x >> w & 0xFFFFFFFFFFFFFFFF for w in wide] for x in ((x & low) for x in values)]
    near = [[i for i, x in enumerate(values) if x >> d & 1] for d in range(detectors)]
    table = _Table(
        np.array(words, np.uint64),
        np.array([x >> detectors for x in values], np.uint64),
        np.cumsum([0, *map(len, near)]),
        np.array([i for some in near for i in some], np.int64),
        max((x & low).bit_count() for x in values),
    )
    needs_numba("the search for families of errors")
    found: set[tuple[int, ...]] = set()
    firsts, room = np.arange(len(values)), ROOM
    while len(firsts):
        out = np.full((len(firsts), room, size), -1, np.int16)
        count = _all(firsts, table, size, out)
        for rows, many in zip(out, count, strict=True):
            some = np.sort(rows[: many * (many <= room)], axis=1).tolist()
            found |= {tuple(x for x in row if x >= 0) for row in some}
        firsts, room = firsts[count > room], int(count.max())
    return sorted(found)
