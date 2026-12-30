"""A decoder that the page runs itself: a click makes an error, and one sees each step of the program that explains it.

`script` is the program as lists, for ``pages/decoder.js``, and `graph_of` is the graph that the decoder gets. The numbers of the steps are those of
its diagram.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np
import stim

from .. import decoder_tree as t
from . import _graph

PLACES = 300_000
"""A decoder is too large to watch if its arrays have more places."""
SHOWN: dict[str, dict[str, str | None]] = {
    "UnionFind": {"detectors": "cluster", "edges": "grown"},
    "Likeliest": {"edges": None},
}
"""The arrays that are on the graph at first, None for no array. Of other decoders, they are those that change most often."""


def _value(e: Any) -> Any:
    """A value: a number, a name, or a list with a sign and its parts."""
    match e:
        case t.Number(value):
            return value
        case t.Name(text):
            return text
        case t.Item(of, at, row):
            return ["@", of, _value(at), None if row is None else _value(row)]
        case t.Field(_, what, at):
            return ["g", what, None if at is None else _value(at)]
        case t.Not(of):
            return ["¬", _value(of)]
        case t.Power(of, to):
            return ["^", _value(of), to]
        case t.Binary(sign, left, right):
            return [sign, _value(left), _value(right)]
        case t.Call(name, given):
            return ["call", name, [*map(_value, given)]]
    raise TypeError(f"{e} can only stand in a formula about a program")


def _per(size: Any) -> str:
    """Whether an array has a number for each edge or for each detector of the graph. One more is often the boundary."""
    if isinstance(size, t.Binary) and size.sign == "+" and size.right == t.Number(1):
        size = size.left
    return size.what if isinstance(size, t.Field) and size.what in ("edges", "detectors") else ""


def _step(s: t.Step, numbers: Mapping[int, int]) -> list[Any]:
    n = numbers.get(id(s), 0)
    match s:
        case t.Array(kind, name, size, ghost):
            width = size.right if isinstance(size, t.Binary) and size.sign == "×" else None
            wide = None if width is None else _value(width)
            return ["array", n, kind, name, _value(size), wide, ghost, _per(size)]
        case t.Assign(t.Item(of, at, row), value, ghost):
            line = None if row is None else _value(row)
            return ["put", n, of, _value(at), line, _value(value), ghost]
        case t.Assign(to, value, ghost):
            return ["set", n, str(to), _value(value), ghost]
        case t.Call(name, given):
            return ["call", n, name, [*map(_value, given)]]
        case t.Require(condition):
            return ["require", n, _value(condition)]
        case t.Choice(condition, then, other):
            return ["if", n, _value(condition), _steps(then, numbers), _steps(other, numbers)]
        case t.Repeat(condition, most, body):
            return ["while", n, _value(condition), _value(most), _steps(body, numbers)]
        case t.Count(t.Below(name, first, end), body, most):
            limit = None if most is None else _value(most)
            return ["for", n, name, _value(first), _value(end), limit, _steps(body, numbers)]
        case t.Count(t.Among(name, of), body):
            assert isinstance(of, t.Field)
            return ["each", n, name, of.what, _value(of.at), _steps(body, numbers)]
    raise TypeError(f"{s} is no step of a decoder")


def _steps(steps: t.Steps, numbers: Mapping[int, int]) -> list[Any]:
    return [_step(s, numbers) for s in steps]


def script(program: t.Program, numbers: Mapping[int, int], last: int = 0) -> dict[str, Any]:
    """The program for the page.

    Args:
        program: The decoder.
        numbers: The number of each step, by its id.
        last: The number of the last line, with the answer.
    """
    return {
        "name": program.name,
        "graph": program.graph,
        "syndrome": program.syndrome,
        "parts": {
            p.name: [[*p.parameters], _steps(p.body, {}), _value(p.answer)] for p in program.parts
        },
        "body": _steps(program.body, numbers),
        "answer": _value(program.answer),
        "last": last,
    }


def graph_of(g: Any) -> dict[str, Any]:
    """The graph for the page."""
    return {
        "observables": g.observables,
        "ends": [[*ends] for ends, _, _ in g.edges],
        "near": [[*x] for x in g.near],
        "flips": [flips for _, flips, _ in g.edges],
        "weight": [weight for _, _, weight in g.edges],
    }


def _groups(steps: t.Steps) -> Iterator[str]:
    """The arrays that begin with ``a[v] ← v``: their values are names, and equal ones belong together."""
    for s in steps:
        if isinstance(s, t.Assign) and isinstance(s.to, t.Item) and s.value == s.to.at:
            yield s.to.of
        elif isinstance(s, t.Repeat | t.Count):
            yield from _groups(s.body)


def _ends(steps: t.Steps, inside: str = "") -> Iterator[tuple[str, str]]:
    """For each array that gets an end of an edge, or a value of another array: its name, and "" or the name of the other one."""
    for s in steps:
        if isinstance(s, t.Assign) and isinstance(s.to, t.Item):
            if s.value == t.Name(inside):
                yield s.to.of, ""
            elif isinstance(s.value, t.Item):
                yield s.to.of, s.value.of
        elif isinstance(s, t.Repeat):
            yield from _ends(s.body, inside)
        elif isinstance(s, t.Count):
            listed = isinstance(s.over, t.Among) and str(s.over.of).partition(".")[2][:4] == "ends"
            yield from _ends(s.body, s.over.name if listed else inside)


def _names_of_ends(program: t.Program) -> list[str]:
    """The arrays with the ends of the edges: as numbers on the edges they say nothing."""
    rows = {*_ends(program.body)}
    first = {to for to, by in rows if not by}
    return sorted(first | {to for to, by in rows if by in first})


def data(of: Any, g: Any, numbers: Mapping[int, int], last: int) -> dict[str, Any] | None:
    """What the page needs to run a decoder for a graph, or None if one of them is too large.

    Args:
        of: The decoder.
        g: Its graph.
        numbers: The number of each step in its diagram.
        last: The number of the line with the answer.
    """
    if g.observables > 31 or len(g.edges) > _graph.LINES:
        return None
    try:
        if sum(size(g) for _, size in of.plan.arrays) > PLACES:
            return None
        of.tables(g)
    except ValueError:  # not for this graph
        return None
    return {
        "part": of.name,
        "program": script(of.tree, numbers, last),
        "graph": graph_of(g),
        "groups": sorted({*_groups(of.tree.body)}),
        "ends": _names_of_ends(of.tree),
        "show": {"bits": of._edges, **SHOWN.get(of.name, {})},
    }


@dataclass(frozen=True)
class Example:
    """A small circuit for a decoder alone.

    Attributes:
        name: What it is.
        model: The errors.
        graph: The same for the picture.
        start: Some errors that have happened, by their numbers in the graph.
    """

    name: str
    model: stim.DetectorErrorModel
    graph: _graph.Graph
    start: tuple[int, ...]


@cache
def example(d: int, wide: bool) -> Example:
    """X errors on the qubits of a surface code, or of a repetition code if it is not ``wide``, and perfect Z checks: the smallest
    examples with a graph in the plane.
    """
    from ..codes import surface_code

    if wide:
        code = surface_code(d)
        spots = [(q % d, q // d) for q in range(code.n)]
        checks = [np.flatnonzero(row).tolist() for row in code.hz]
        logical = np.flatnonzero(code.logicals[1][0]).tolist()
    else:
        spots, checks, logical = [(q, 0) for q in range(d)], [[i, i + 1] for i in range(d - 1)], [0]
    at = {i: tuple(np.mean([spots[q] for q in on], axis=0)) for i, on in enumerate(checks)}
    found = dict[tuple[tuple[int, ...], bool], list[int]]()
    for q in range(len(spots)):
        ends = tuple(i for i, on in enumerate(checks) if q in on)
        found.setdefault((ends, q in logical), []).append(q)
    model, errors = stim.DetectorErrorModel(), list[_graph.Error]()
    for (ends, odd), some in found.items():
        flips = [
            *map(stim.target_relative_detector_id, ends),
            *[stim.target_logical_observable_id(0)] * odd,
        ]
        for _ in some:
            model.append("error", [0.01], flips)
        names = tuple(f"X(q[{q}])" for q in some)
        errors.append(_graph.Error(ends, (0,) * odd, 0.01, names, spots[some[0]]))
    names = tuple(f"s[{i}]" for i in range(len(checks)))
    graph = _graph.Graph(names, tuple(errors), at)
    first = {5: (6, 7, 17), 3: (4,)}[d] if wide else (1,)
    start = tuple(i for i, some in enumerate(found.values()) if {*some} & {*first})
    kind = f"a surface code of distance {d}" if wide else f"a repetition code with {d} qubits"
    return Example(f"An example: X errors on {kind}", model, graph, start)


EXAMPLES = (5, True), (3, True), (5, False), (3, False)
"""The first one that a decoder solves is shown, or the first one for which it has answers."""


def asked(of: Any, on: Example, most: int = 3) -> tuple[Any, dict[tuple[int, ...], int | None]]:
    """The machine code of a decoder, and what it answers when up to ``most`` errors of an example happen, by the detectors that they flip.

    None is no answer. The table is empty if the decoder is not for this graph.
    """
    try:
        run = of.compile(unproved=True)(on.model)
    except ValueError:
        return None, {}
    sets: set[tuple[int, ...]] = {()}
    for _ in range(most):
        sets |= {
            tuple(sorted({*old} ^ {*e.detectors})) for old in tuple(sets) for e in on.graph.errors
        }
    shots = np.zeros((len(sets), len(on.graph.names)), np.uint8)
    some = sorted(sets, key=lambda x: (len(x), x))
    for row, fired in zip(shots, some, strict=True):
        row[[*fired]] = 1
    answers, verdicts, _ = run._run(run._packed(shots, False), 1)
    said = zip(answers[:, 0].tolist(), verdicts.tolist(), strict=True)
    return run, dict(zip(some, (None if none else a & 1 for a, none in said), strict=True))


def solves(answers: Mapping[tuple[int, ...], int | None], on: Example) -> int:
    """2 if a decoder repairs each single error of the example, 1 if it only has an answer for each, and otherwise 0."""
    said = [answers.get(e.detectors) for e in on.graph.errors]
    if None in said:
        return 0
    return 1 + (said == [len(e.values) for e in on.graph.errors])
