"""Rounds that a circuit has written out are found, so that a diagram shows one of them in a frame.

`folded` writes the same circuit with ``REPEAT``. That it is the same one is not assumed: Stim compares both without their ``REPEAT``.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import stim

PERIODS = 24
"""So many lengths of a round are tried."""
LARGE = 1_500_000
"""A circuit with more lines is left as it is."""
Shift = tuple[float, ...]


def folded(circuit: stim.Circuit) -> stim.Circuit:
    """The same circuit with a ``REPEAT`` for what comes several times in a row, or the circuit itself if nothing does."""
    if not 20 < len(circuit) < LARGE:
        return circuit
    lines = [*circuit]
    found = stim.Circuit()
    far: Shift = ()  # how far the coordinates have moved
    for start, size, times in _blocks(lines):
        block = [_moved(x, far) for x in lines[start : start + size]]
        if times == 1:
            for x in block:
                found.append(x)
            continue
        step = _step(lines, start, size)
        body = stim.Circuit()
        for x in block:
            body.append(x)
        if any(step):
            body.append("SHIFT_COORDS", [], step)
        found.append(stim.CircuitRepeatBlock(times, body))
        far = _sum(far, step, times)
    same = len(found) < len(circuit) and found.flattened() == circuit.flattened()
    return found if same else circuit


def _blocks(lines: Sequence[Any]) -> list[tuple[int, int, int]]:
    """The circuit in parts: where each one begins, how many lines it has, and how often it comes."""
    known = dict[str, int]()
    names = np.array([known.setdefault(_key(x), len(known)) for x in lines], np.int64)
    tick = {i for i, x in enumerate(lines) if x.name == "TICK"}
    out, rest = list[tuple[int, int, int]](), [(0, len(lines))]
    while rest:
        a, b = rest.pop()
        best = _best(names[a:b], {i - a for i in tick if a <= i < b})
        if best is None:
            out += [(a, b - a, 1)] * (b > a)
            continue
        start, size, times = best
        out.append((a + start, size, times))
        rest += [(a, a + start), (a + start + size * times, b)]
    return sorted(out)


def _key(x: Any) -> str:
    """A line, but for a detector without its coordinates."""
    text = str(x)
    return "DETECTOR" + text.partition(")")[2] if x.name == "DETECTOR" and ")" in text else text


def _best(names: np.ndarray, tick: set[int]) -> tuple[int, int, int] | None:
    """The part that saves the most lines if it is written once: where it begins, how many lines it has, and how often it comes."""
    if len(names) < 12:
        return None
    order = np.argsort(names, kind="stable")
    gaps = np.diff(order)[np.diff(names[order]) == 0]
    sizes, often = np.unique(gaps, return_counts=True)
    best, most = None, 9
    for size in sizes[np.argsort(-often * sizes, kind="stable")][:PERIODS].tolist():
        if size < 3:
            continue
        same = np.concatenate([[False], names[size:] == names[:-size], [False]])
        ends = np.flatnonzero(np.diff(same))
        start, stop = ends[::2], ends[1::2]
        if not len(start):
            continue
        k = int(np.argmax(stop - start))
        a, run = int(start[k]), int(stop[k] - start[k])
        # a round begins behind a TICK if it can
        begins = [i for i in range(a, a + min(size, run) + 1) if i == 0 or i - 1 in tick]
        ways = [(i, (run - (i - a)) // size + 1) for i in (*begins, a)]
        times = max(t for _, t in ways)
        i, times = next((w for w in ways if w[1] >= max(2, times - 1)), (a, times))
        if times > 1 and (times - 1) * size > most:
            best, most = (i, size, times), (times - 1) * size
    return best


def _step(lines: Sequence[Any], start: int, size: int) -> Shift:
    """How far the coordinates move from one round to the next one."""
    for i in range(start, start + size):
        if lines[i].name == "DETECTOR" and (first := lines[i].gate_args_copy()):
            then = lines[i + size].gate_args_copy()
            return tuple(b - a for a, b in zip(first, then, strict=True))
    return ()


def _sum(far: Shift, step: Shift, times: int) -> Shift:
    size = max(len(far), len(step))
    a, b = (v + (0.0,) * (size - len(v)) for v in (far, step))
    return tuple(x + times * y for x, y in zip(a, b, strict=True))


def _moved(x: Any, far: Shift) -> Any:
    """The line behind rounds whose coordinates move."""
    if not any(far) or x.name not in ("DETECTOR", "QUBIT_COORDS"):
        return x
    at = [v - (far[i] if i < len(far) else 0) for i, v in enumerate(x.gate_args_copy())]
    return stim.CircuitInstruction(x.name, x.targets_copy(), at, tag=x.tag)


def shortened(circuit: stim.Circuit, times: int = 2) -> tuple[stim.Circuit, int, int]:
    """The circuit with fewer rounds, and how many of how many rounds are left. It is the same one if it has no longer ``REPEAT``."""
    out, left, there = stim.Circuit(), 0, 0
    for x in circuit:
        if isinstance(x, stim.CircuitRepeatBlock) and x.repeat_count > times:
            out.append(stim.CircuitRepeatBlock(times, x.body_copy(), tag=x.tag))
            left, there = max(left, times), max(there, x.repeat_count)
        else:
            out.append(x)
    return (out, left, there) if there else (circuit, 0, 0)


__all__ = ["folded", "shortened"]
