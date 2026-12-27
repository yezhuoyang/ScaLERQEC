"""One shot after the other, with real results: the referee for all faster ways.

Every shot runs the function itself on Stim's TableauSimulator. So nothing here depends on how the
paths of a program are found or joined, and a program may do what it likes with its results. This
takes about a millisecond for every shot of a small program.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from itertools import islice
from typing import Any, NamedTuple

import numpy as np
import stim

from .inside import Judges, decoded
from .program import Bit, Decodes, Dynamic, Machine, Stop, Text

CHECKS = 20  # shots without noise that say which value of an observable is right,
MOST = 1000  # out of so many, if some do not come to the end


class Single(Machine):
    """Runs a program for one shot. All bits are known at once."""

    def __init__(self, noise: Any, texts: dict[Any, Text], seed: int, ideal: bool):
        super().__init__(noise, texts)
        self.simulator, self.ideal = stim.TableauSimulator(seed=seed), ideal
        self.values: Counter[int] = Counter()  # of the observables, as sums
        self.counts: Counter[str] = Counter()

    def _run(self, text: Text) -> list[Bit]:
        before = len(self.simulator.current_measurement_record())
        self.simulator.do(text.circuit.without_noise() if self.ideal else text.circuit)
        return [Bit(self, 0, v) for v in self.simulator.current_measurement_record()[before:]]

    def _value(self, bit: Bit) -> bool:
        return bit.flip

    def _flip(self, pauli: str, qubit: int, bit: Bit) -> None:
        if bit.flip:
            getattr(self.simulator, pauli.lower())(qubit)

    def _observe(self, number: int, bit: Bit) -> None:
        self.values[number] += bit.flip

    def _count(self, name: str, amount: int) -> None:
        self.counts[name] += amount

    def _detect(self, *what: Any) -> None:
        raise Decodes  # the program has to be `decoded`

    def _syndrome(self, bit: Bit) -> None:
        raise Decodes


class Shots(NamedTuple):
    """What happened in some shots of a program."""

    shots: int
    failed: int  # ended by c.fail(), or by a loop that wanted to go on for too long
    wrong: int  # an observable was wrong in the end
    discarded: int
    limit: int  # a loop wanted to go on for too long
    counts: dict[str, float]  # the means over all shots

    @property
    def ler(self) -> float:
        """Failures for every shot that was not discarded."""
        return (self.failed + self.wrong) / max(self.shots - self.discarded, 1)


def run(
    program: Dynamic,
    shots: int,
    noise: Any = None,
    decoder: Any = None,
    *,
    seed: int | None = None,
) -> Shots:
    """Runs a program shot by shot."""
    try:
        return _run(program, program, shots, noise, seed)
    except Decodes:
        clean = decoded(program, Judges(noise, decoder, clean=True))
        return _run(decoded(program, Judges(noise, decoder)), clean, shots, None, seed)


def _run(program: Dynamic, clean: Dynamic, shots: int, noise: Any, seed: int | None) -> Shots:
    """Some shots of a program. `clean` is the same for shots without noise. If this is another one,
    the observables are those that are wrong.
    """
    texts: dict[Any, Text] = {}
    seeds = np.random.default_rng(
        seed
    )  # not seed, seed + 1, ...: these are shots of the next seeds

    def shot(ideal: bool) -> tuple[str, bool, dict[int, int], Counter[str]]:
        m = Single(noise, texts, int(seeds.integers(0, 2**64, dtype=np.uint64)), ideal)
        end = "end", False
        try:
            (clean if ideal else program)(m)
        except Stop as stop:
            end = stop.how, stop.limit
        return *end, {k: v % 2 for k, v in m.values.items()}, m.counts

    ideal = (shot(True) for _ in range(MOST))
    right = right_values(islice((values for how, _, values, _ in ideal if how == "end"), CHECKS))
    if clean is not program and right:
        right = dict.fromkeys(right, 0)
    ends: Counter[str] = Counter()
    counts: Counter[str] = Counter()
    for _ in range(shots):
        how, limit, values, counted = shot(False)
        if how == "end":
            how = "wrong" if check(values, right) else "good"
        ends[how] += 1
        ends["limit"] += limit
        counts += counted
    means = {k: v / max(shots, 1) for k, v in counts.items()}
    return Shots(shots, ends["fail"], ends["wrong"], ends["discard"], ends["limit"], means)


def right_values(found: Iterable[dict[int, int]]) -> dict[int, int] | None:
    """The values of the observables in shots without faults. None if no such shot comes to its end.

    Raises:
        ValueError: If they are not the same in all of them.
    """
    right: dict[int, int] | None = None
    for values in found:
        right = values if right is None else right
        check(values, right)
        for k, v in values.items():
            if v != right[k]:
                raise ValueError(
                    f"observable {k} is not the same in all shots without faults, so no value of it "
                    "is the right one"
                )
    return right


def check(values: dict[int, int], right: dict[int, int] | None) -> bool:
    """Whether an observable is wrong.

    Raises:
        ValueError: If a shot has not the same observables as others.
    """
    if right is None:
        raise ValueError("no shot without faults comes to the end of the program")
    if values.keys() != right.keys():
        missing = min(values.keys() ^ right.keys())
        raise ValueError(
            f"observable {missing} is measured on some paths and not on others. A shot in which it "
            "cannot be measured should end with c.fail() or c.discard()"
        )
    return values != right
