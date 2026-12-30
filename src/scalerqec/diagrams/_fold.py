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
ROUNDS = 8
"""At most so many rounds are left in a shortened circuit."""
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
    at = [(i, x.gate_args_copy()) for i, x in enumerate(lines) if x.name == "DETECTOR"]
    far = np.zeros((len(lines), max((len(x) for _, x in at), default=0)))
    for i, x in at:
        far[i, : len(x)] = x
    seen = np.array([i for i, x in at if x], np.int64)
    out, rest = list[tuple[int, int, int]](), [(0, len(lines))]
    while rest:
        a, b = rest.pop()
        here = seen[(seen >= a) & (seen < b)] - a
        best = _best(names[a:b], {i - a for i in tick if a <= i < b}, far[a:b], here)
        if best is None:
            out += [(a, b - a, 1)] * (b > a)
            continue
        start, size, times = best
        out.append((a + start, size, times))
        rest += [(a, a + start), (a + start + size * times, b)]
    return sorted(out)


def _key(x: Any) -> str:
    """A line, but for a detector only how many coordinates it has."""
    text = str(x)
    if x.name != "DETECTOR" or ")" not in text:
        return text
    first, _, rest = text.partition(")")
    return f"DETECTOR{',' * first.count(',')}){rest}"


def _best(
    names: np.ndarray, tick: set[int], far: np.ndarray, seen: np.ndarray
) -> tuple[int, int, int] | None:
    """The part that saves the most lines if it is written once: where it begins, how many lines it has, and how often it comes.

    `far` has the coordinates of the detectors, which are the lines `seen`.
    """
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
        # all detectors of a loop move by the same step
        pairs = seen[seen < len(names) - size]
        pairs = pairs[same[pairs + 1]]
        moves = far[pairs + size] - far[pairs]
        run = np.searchsorted(start, pairs, "right")
        other = np.flatnonzero((moves[1:] != moves[:-1]).any(axis=1) & (run[1:] == run[:-1]))
        if len(other):
            start = np.sort(np.concatenate([start, pairs[other] + 1]))
            stop = np.sort(np.concatenate([stop, pairs[other + 1]]))
        lengths = (stop - start).tolist()
        run = max(lengths)
        a = int(start[lengths.index(run)])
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
    found: Shift = ()
    for i in range(start, start + size):
        if lines[i].name == "DETECTOR" and len(first := lines[i].gate_args_copy()) > len(found):
            then = lines[i + size].gate_args_copy()
            found = tuple(b - a for a, b in zip(first, then, strict=True))
    return found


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


def shortened(circuit: stim.Circuit) -> tuple[stim.Circuit, int, int]:
    """The circuit with two of its rounds, and how many of how many rounds are left.

    What a detector or an observable reads behind the rounds is moved with them. More rounds are left if a detector reads an early round,
    or if a logical operator is another one after two rounds, as in a color code whose colors take turns.
    """
    there = max(
        (x.repeat_count for x in circuit if isinstance(x, stim.CircuitRepeatBlock)), default=0
    )
    first = None
    for times in range(2, min(there, ROUNDS + 1)):
        out = _with(circuit, times)
        if out is not None and _steady(out):
            return out, times, there
        first = first or (out and (out, times, there))
    return first or (circuit, 0, 0)


def _steady(circuit: stim.Circuit) -> bool:
    """Whether no detector and no observable flips without an error."""
    try:
        circuit.without_noise().detector_error_model()
    except ValueError:
        return False
    return True


def _with(circuit: stim.Circuit, times: int) -> stim.Circuit | None:
    """The circuit with at most so many rounds, or nothing if a detector reads a round that is left out."""
    out, was, now = (
        stim.Circuit(),
        0,
        0,
    )  # the results before a line, in the circuit and in the new one
    parts = [
        (0, 0, 0, 0)
    ]  # from which result on, where it is now, the results of a round, and the rounds left out

    def place(at: int) -> int | None:
        """Where a result is now, or nothing if it is left out."""
        start, here, size, less = next(x for x in reversed(parts) if x[0] <= at)
        turn, rest = divmod(at - start, size) if less else (0, at - start)
        if turn and turn <= less:
            return None
        return here + (turn - less if turn else 0) * size + rest

    for x in circuit:
        if isinstance(x, stim.CircuitRepeatBlock):
            body, keep = x.body_copy(), min(times, x.repeat_count)
            size = body.num_measurements
            out.append(stim.CircuitRepeatBlock(keep, body, tag=x.tag))
            parts.append((was, now, size, (x.repeat_count - keep) if size else 0))
            was, now = was + size * x.repeat_count, now + size * keep
            parts.append((was, now, 0, 0))
            continue
        if x.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            looks = [
                t if not t.is_measurement_record_target else place(was + t.value)
                for t in x.targets_copy()
            ]
            if None in looks and x.name == "DETECTOR":
                return None
            targets = [
                stim.target_rec(t - now) if isinstance(t, int) else t
                for t in looks
                if t is not None
            ]
            x = stim.CircuitInstruction(x.name, targets, x.gate_args_copy(), tag=x.tag)
        out.append(x)
        was, now = was + x.num_measurements, now + x.num_measurements
    return out


__all__ = ["folded", "shortened"]
