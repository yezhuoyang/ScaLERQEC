"""The text of a `scalerqec.dynamic` program with the errors of a noise model.

The program runs with `scalerqec.diagrams._dynamic.explore`, so each piece of its text gets the noise that it has there. Here such a piece stands in
the place of its lines. All other lines stay: decisions, loops, sums of results, and what a decoder is asked. The noise can add results of its own,
such as the reports of erasures. They have the names ``report[0]``, ``report[1]``, ..., and ``rec[-k]`` does not count them.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from typing import Any

import stim

from ..feedback.program import Dynamic
from ..language import clifford as c
from ._text import groups, measures, results_of

SUMS = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS"}
"""Lines in which nothing happens."""


class Noisy:
    """Writes the lines of a program with its noise.

    Attributes:
        varies: Whether a piece has other noise at another time, such as in the first turn of a loop. Then it has what it has most often.
        missing: Whether no run came to some piece. Then it stands here without noise.
    """

    def __init__(self, of: Dynamic, runs: Iterable[Any]) -> None:
        self.flips = of.flips
        self.pieces = {id(x): p for p in of.pieces for x in p.lines}
        # the circuit of each piece, and which of its results are reports of the noise
        self.found = defaultdict[tuple[int, str], Counter[tuple[str, tuple[int, ...]]]](Counter)
        for machine in runs:
            for e in machine.events:
                if e.node and e.node[0] == "text":
                    said, piece = e.said, (e.node[1], tuple(e.more or ()))
                    self.found[e.line, said][piece] += 1
                    if said.startswith("SHIFT_COORDS"):  # added for this run
                        self.found[e.line, said.partition("\n")[2]][piece] += 1
        self.varies = any(len(x) > 1 for x in self.found.values())
        self.missing = any((p.begin, p.text) not in self.found for p in of.pieces)
        self.reports = 0

    @property
    def notes(self) -> list[str]:
        first = (
            "In a loop, some qubits have other noise in the first turn. Here it is as in most turns"
        )
        return [first] * self.varies + [
            "No run came to some of the lines. They stand here without noise"
        ] * self.missing

    def lines(self, some: Iterable[Any]) -> Iterator[Any]:
        """These lines with their noise."""
        piece, todo, size = None, deque[tuple[Any, int]](), 0
        for x in some:
            now = self.pieces.get(id(x))
            if now is not None and (found := self.found.get((now.begin, now.text))):
                if now is not piece:
                    piece, todo, size = now, deque(self.piece(found, now.lines)), 0
                for y in each([x]):
                    if y.name in SUMS:
                        yield y
                    size += results_of(y)
                    while todo and todo[0][1] < size:
                        yield todo.popleft()[0]
                if x is now.lines[-1]:
                    yield from (y for y, _ in todo)
            elif isinstance(x, c.If):
                yield from self.waits(x)
                ways = tuple((condition, tuple(self.lines(body))) for condition, body in x.branches)
                otherwise = None if x.otherwise is None else tuple(self.lines(x.otherwise))
                yield replace(x, branches=ways, otherwise=otherwise)
            elif isinstance(x, c.While):
                yield from self.waits(x)
                yield replace(x, body=tuple(self.lines(x.body)))
            elif isinstance(x, c.Repeat):
                yield replace(x, body=tuple(self.lines(x.body)))
            elif id(x) not in self.flips:
                yield x
            yield from self.flips.get(id(x), ())

    def waits(self, x: Any) -> Iterator[Any]:
        """The time steps that a decision takes."""
        if found := self.found.get((x.place.line, "TICK")):
            yield from (y for y, _ in self.piece(found, [c.Operation("TICK", place=x.place)]))

    def piece(self, found: Counter[Any], own: Sequence[Any]) -> Iterator[tuple[Any, int]]:
        """A piece of the text with its noise, each result alone, and how many results of the program come before each line.

        What happens stands in the row in which the program has it, and its results have their names.
        """
        ((text, reports), _), *_ = found.most_common(1)
        there = [x for x in each(own) if x.name not in SUMS]
        gates = [x for x in there if not measures(x.name)]
        names = [(x, name) for x in there for name in x.results or [""] * results_of(x)]
        at, ours = own[0].place, list[bool]()
        for x in (y for op in stim.Circuit(text) for y in c.parse(str(op)).lines):
            assert isinstance(x, c.Operation)
            before = sum(ours)
            if results_of(x):
                for g in groups(x):
                    ours.append(len(ours) not in reports)
                    if ours[-1]:
                        of, name = names[before]
                        at, before = of.place, before + 1
                    else:
                        name, self.reports = f"report[{self.reports}]", self.reports + 1
                    on = g.targets
                    if x.name == "MPP":
                        on = tuple(t for q in on for t in (q, c.Star()))[:-1]
                    results = (name,) * bool(name)
                    yield replace(x, targets=on, results=results, place=at), before - ours[-1]
                continue
            if same := [i for i, g in enumerate(gates) if g.name == x.name]:
                at = gates[same[0]].place
                del gates[: same[0] + 1]
            targets = tuple(
                replace(t, back=sum(ours[-t.back :])) if isinstance(t, c.Record) else t
                for t in x.targets
            )
            yield replace(x, targets=targets, place=at), before


def each(lines: Iterable[Any]) -> Iterator[Any]:
    """The operations of some lines, those of a loop as often as they happen."""
    for x in lines:
        if isinstance(x, c.Repeat):
            for _ in range(int(str(x.times))):
                yield from each(x.body)
        elif isinstance(x, c.Operation):
            yield x
