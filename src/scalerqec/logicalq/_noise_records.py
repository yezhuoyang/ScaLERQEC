"""Results that the noise adds to a circuit, such as the report of an erasure, and the numbers of all other results.

A line such as ``DETECTOR rec[-3]`` counts back from the last result. A report between them is one more result, so the
same detector is then ``DETECTOR rec[-4]``. In a loop, the first rounds can need other numbers than the later ones,
because they look back at what is before the loop. Then they are written out.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Generic, TypeAlias, TypeVar

import stim

ADDED = "added by the noise model: "
"""The first part of the tag of a result that the noise adds, and of its detector, until `counted` has seen it."""
HERALD = "herald"
"""The tag of a detector that is only a report."""

_IN_PARTS: ContextVar[bool] = ContextVar("_IN_PARTS", default=False)
T = TypeVar("T")
Runs: TypeAlias = list[tuple[list[bool], int]]
"""Results, and how often they are there, one after the other. True is one that the noise adds."""


@dataclass(frozen=True)
class Loop(Generic[T]):
    """Lines that happen so many times. The lines are a tuple, so that two loops can be compared."""

    times: int
    lines: tuple[T | Loop[T], ...]
    tag: str = ""


def recounted(
    lines: Sequence[T | Loop[T]],
    results: Callable[[T], tuple[int, bool]],
    moved: Callable[[T, Callable[[int], int]], T],
) -> list[T | Loop[T]]:
    """The same lines with new numbers.

    Args:
        lines: Lines and loops.
        results: How many results a line has, and whether they are new.
        moved: The line, if ``rec[-k]`` becomes ``rec[-new(k)]``.
    """

    def run(lines: Sequence[T | Loop[T]], past: Runs) -> tuple[list[T | Loop[T]], Runs, int]:
        """The new lines, their results, and how many old results before their beginning they need."""
        out, own, far = list[T | Loop[T]](), Runs(), 0

        def new(k: int) -> int:
            nonlocal far
            found, left = _back(own, k)
            if left:
                far = max(far, left)
                more, lost = _back(past, left)
                if lost:
                    raise ValueError(f"rec[-{k}] is before the beginning of this circuit")
                found += more
            return found

        for line in lines:
            if not isinstance(line, Loop):
                out.append(moved(line, new))
                count, added = results(line)
                if not own or own[-1][1] > 1:
                    own.append(([], 1))
                own[-1][0].extend([added] * count)
                continue
            done: list[tuple[int, tuple[T | Loop[T], ...]]] = []
            flags, i = list[bool](), 0
            while i < line.times:
                made, inner, need = run(line.lines, [*past, *own, (flags, i)])
                flags = [flag for some, times in inner for flag in some * times]
                # from here on, all rounds look back at rounds that are alike
                same = line.times - i if i * flags.count(False) >= need else 1
                far = max(far, need - i * flags.count(False) - sum(_old(own)))
                if done and done[-1][1] == tuple(made):
                    done[-1] = (done[-1][0] + same, done[-1][1])
                else:
                    done.append((same, tuple(made)))
                i += same
            for times, some in done:
                out += some if times == 1 and len(done) > 1 else (Loop(times, some, line.tag),)
            own.append((flags, line.times))
        return out, own, far

    return run(lines, [])[0]


def _old(runs: Runs) -> list[int]:
    return [flags.count(False) * times for flags, times in runs]


def _back(runs: Runs, k: int) -> tuple[int, int]:
    """How many results there are from the k-th old one before the end on, and how many old ones are missing."""
    found = 0
    for (flags, times), old in zip(reversed(runs), reversed(_old(runs))):
        if old < k:
            found, k = found + len(flags) * times, k - old
            continue
        each = flags.count(False)
        rounds = (k - 1) // each
        found, k = found + rounds * len(flags), k - rounds * each
        for flag in reversed(flags):
            found, k = found + 1, k - (not flag)
            if not k:
                return found, 0
    return found, k


@contextmanager
def in_parts() -> Iterator[None]:
    """In here `counted` changes nothing, because this is only a part of a circuit, and lines of it point to results before. Call `counted` for the whole."""
    token = _IN_PARTS.set(True)
    try:
        yield
    finally:
        _IN_PARTS.reset(token)


def counted(circuit: stim.Circuit) -> stim.Circuit:
    """A circuit in which the results with the tag `ADDED` are new: all other lines point to the same results as before."""
    if _IN_PARTS.get():
        return circuit

    def results(op: stim.CircuitInstruction) -> tuple[int, bool]:
        return op.num_measurements, op.tag.startswith(ADDED)

    def moved(op: stim.CircuitInstruction, new: Callable[[int], int]) -> stim.CircuitInstruction:
        targets, mine = op.targets_copy(), op.tag.startswith(ADDED)
        if not (mine or any(t.is_measurement_record_target for t in targets)):
            return op
        if not mine:
            targets = [
                stim.target_rec(-new(-t.value)) if t.is_measurement_record_target else t
                for t in targets
            ]
        tag = op.tag.removeprefix(ADDED)
        return stim.CircuitInstruction(op.name, targets, op.gate_args_copy(), tag=tag)

    return _circuit(recounted(_lines(circuit), results, moved))


def _lines(circuit: stim.Circuit) -> list[stim.CircuitInstruction | Loop[stim.CircuitInstruction]]:
    return [
        Loop(op.repeat_count, tuple(_lines(op.body_copy())), op.tag)
        if isinstance(op, stim.CircuitRepeatBlock)
        else op
        for op in circuit
    ]


def _circuit(
    lines: Sequence[stim.CircuitInstruction | Loop[stim.CircuitInstruction]],
) -> stim.Circuit:
    out = stim.Circuit()
    for line in lines:
        if isinstance(line, Loop):
            out.append(stim.CircuitRepeatBlock(line.times, _circuit(line.lines), tag=line.tag))
        else:
            out.append(line)
    return out


__all__ = ["ADDED", "HERALD", "Loop", "counted", "in_parts", "recounted"]
