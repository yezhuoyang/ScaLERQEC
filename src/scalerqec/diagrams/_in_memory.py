"""The same as `scalerqec.diagrams._watch` for the decoders that find everything in their memory, such as ``Matching`` and ``BpOsd``.

Each shot has a memory of its own: the tables of the graph, the syndrome, and for some of them a proposed correction with the numbers that show that no
other one weighs less. The page gets the memory without a syndrome, and what is different for each syndrome.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any, NamedTuple

import numpy as np

from .. import decoder_text as text
from ..decoder_ir import At, Num, Var
from ._links import linked, marked
from ._memory import MemoryDrawer

SIGNS = {"-": "−", "*": "·"}
"""How the page writes a sign, where the text has another one."""


EDGES, SHOTS = 1000, 400
"""How many errors a decoder can have that one can watch, and how many shots with a proof a page has."""


class Table(NamedTuple):
    """A part of the memory. It ends where the next one begins.

    Attributes:
        name: Its name in the program, or in the comments.
        begin: Its first address.
        per: Whether it has a number for each of the "edges" or of the "detectors".
        kind: "words", "bits", or "rest" for what is left of a number.
        width: How many numbers belong together, or 0.
        seen: Whether it is shown although the program never writes to it.
    """

    name: str
    begin: int
    per: str = ""
    kind: str = "words"
    width: int = 0
    seen: bool = False


def _value(e: Any) -> Any:
    """A value: a number, or a list with a sign and its parts."""
    match e:
        case Num(value):
            return value
        case Var(number):
            return ["x", number, f"x{number}"]
        case text.Name(name, Var(number)):
            return ["x", number, name]
        case text.Name(_, At(address)):
            return ["mem", _value(address)]
        case text.Name(_, value):
            return _value(value)
        case text.Given(name):
            return ["given", name]
        case text.Word(address):
            return ["mem", _value(address)]
        case text.Binary(sign, left, right):
            return [SIGNS.get(sign, sign), _value(left), _value(right)]
        case text.Call(name, given):
            return ["call", name, [*map(_value, given)]]
    raise TypeError(f"{e} is no value")


def _steps(some: Any, drawn: Any, numbers: Mapping[int, int]) -> list[Any]:
    """Statements. ``drawn`` are the same ones in the diagram, where they have numbers, or None."""
    return [_step(s, d, numbers) for s, d in zip(some, drawn or [None] * len(some), strict=True)]


def _step(s: Any, drawn: Any, numbers: Mapping[int, int]) -> list[Any]:
    n = numbers.get(id(drawn), 0)

    def inside(name: str) -> list[Any]:
        return _steps(getattr(s, name), drawn and getattr(drawn, name), numbers)

    match s:
        case text.Assign(place, value):
            return ["put", n, _value(place), _value(value)]
        case text.Choice(condition):
            return ["if", n, _value(condition), inside("then"), inside("other")]
        case text.Repeat(condition):
            return ["while", n, _value(condition), inside("body")]
        case text.Count(variable, first):
            return ["down", n, _value(variable), _value(first), inside("body")]
        case text.Require(condition):
            return ["require", n, _value(condition)]
        case text.Given(name):
            return ["given", n, name]
        case text.Call(name, given):
            blocks = [
                _steps(x, None, numbers) if isinstance(x, tuple) else _value(x) for x in given
            ]
            return ["call", n, name, blocks]
    raise TypeError(f"{s} is no statement")


def _rows(name: str, head: str, body: Iterable[tuple[int, str]]) -> list[str]:
    """Lines of the text for the page. A part without parameters has no brackets."""
    inside = ((n, "  " + re.sub(r"\b(\w+)\(\)$", r"\1", line)) for n, line in body)
    rows = ((0, f"{head} ≔ {{"), *inside, (0, "}"))
    return [
        f'<div class="row-of-text"{marked([f"{name}:{n}"] if n else [], [])}>'
        f"{linked(line, [], '', 'span')}</div>"
        for n, line in rows
    ]


def script(of: Any) -> dict[str, Any]:
    """The program of a decoder for the page, with its text."""
    drawer, source = MemoryDrawer(of.source, of.name, ""), of.source
    parts = {
        name: [
            [*part.parameters],
            _steps(part.body, drawer.bodies[name], drawer.numbers)
            if isinstance(part.body, tuple)
            else _value(part.body),
        ]
        for name, part in source.parts.items()
    }
    rows = list[str]()
    for name, body in drawer.rows_of.items():
        given = ", ".join(source.parts[name].parameters)
        head = f"def {name}({given})" if given else f"def {name}"
        rows += _rows(f"{of.name}: {name}", head, body)
    rows += _rows(
        of.name, f"decoder {of.name}", (*drawer.text, (drawer.last, f"return {source.answer}"))
    )
    cells = {
        x.value.address.value: x.text
        for x in source.names.values()
        if isinstance(x.value, At) and isinstance(x.value.address, Num)
    }
    return {
        "name": of.name,
        "parts": parts,
        "body": _steps(source.steps, drawer.program.body, drawer.numbers),
        "answer": _value(source.answer),
        "last": drawer.last,
        "cells": cells,
        "signed": of.name == "BpOsd",
        "text": rows,
    }


def _image(memory: Sequence[int], at: int = 0, mark: str = "") -> list[Table]:
    """The tables of one pass of matching, see ``Checker.image`` in ``Certified.lean``."""
    n, marks, heights, end, _, table, lists, m = memory[at : at + 8]
    return [
        Table(f"table{mark}", table, width=4),
        Table(f"lists{mark}", lists, width=2),
        Table(f"near{mark}", lists + 2 * n, width=2),
        Table(f"fired{mark}", marks, "detectors", seen=True),
        Table(f"height{mark}", heights, "detectors", seen=True),
        Table(f"rest{mark}", end - m, "edges", "rest", seen=True),
        Table(f"proof{mark}", end, seen=True),
    ]


def _matching(of: Any, run: Any, memory: Sequence[int]) -> list[Table]:
    return [Table("mem", 0), *_image(memory)]


def _two_passes(of: Any, run: Any, memory: Sequence[int]) -> list[Table]:
    first, second = memory[:2]
    return [
        *(Table("mem", 0), Table("rules", 8), Table("mem₁", first)),
        *(*_image(memory, first, "₁"), Table("mem₂", second), *_image(memory, second, "₂")),
    ]


def _by_name(of: Any, run: Any, memory: Sequence[int]) -> list[Table]:
    """The tables whose addresses are in words with names."""
    d, m = run.num_detectors, len(_edges(of, run))
    low = of.source.box[0]
    begins = {
        memory[x.value.address.value]: x.text
        for x in of.source.names.values()
        if isinstance(x.value, At) and isinstance(x.value.address, Num)
        and x.text not in ("dirty", "detectors", "edges", "tolerance")
        and low <= memory[x.value.address.value] < len(memory) + 1
    }  # fmt: skip
    ends = [*sorted(begins)[1:], len(memory)]
    found = [Table("mem", 0)]
    for (begin, name), end in zip(sorted(begins.items()), ends, strict=True):
        per = {m: "edges", d: "detectors"}.get(end - begin, "")
        kind = "bits" if name in ("chosen", "isPivot") else "rest" if name == "room" else "words"
        found.append(Table(name, begin, per, kind, seen=name in ("fired", "proposal")))
    return found


LAYOUTS: Mapping[str, Callable[[Any, Any, Sequence[int]], list[Table]]] = {
    "Matching": _matching,
    "TwoPass": _two_passes,
    "Search": _by_name,
    "BpOsd": _by_name,
}
SHOWN: Mapping[str, Mapping[str, str | list[str]]] = {
    "Matching": {"detectors": "height", "edges": "rest"},
    "TwoPass": {"detectors": ["height₁", "height₂"], "edges": ["rest₁", "rest₂"]},
    "Search": {"detectors": "fired", "edges": "room"},
    "BpOsd": {"detectors": "fired", "edges": ["belief", "newBelief"], "bits": "chosen"},
}


def _edges(of: Any, run: Any) -> list[tuple[Sequence[int], int]]:
    """For each edge or column of the decoder: its detectors, and its observables as bits."""
    if of.name == "BpOsd":
        return [(ends, flips) for ends, flips, *_ in run.model.columns]
    if of.name == "Search":
        return [(ends, sum(1 << k for k in flips)) for _, ends, flips in run.graph.edges]
    return [(e.detectors, sum(1 << k for k in e.observables)) for e in run.edges]


def _syndrome(of: Any, memory: Sequence[int]) -> int:
    """Where the packed syndrome is, if the shots differ in nothing else, and otherwise 0."""
    if of.name != "BpOsd":
        return 0
    at: int = memory[of.source.names["syndrome"].value.address.value]
    return at


def data(of: Any, run: Any, fired: Iterable[Sequence[int]]) -> dict[str, Any] | None:
    """What the page needs to run a decoder for these sets of detectors, or None if it is none of these or too large.

    Args:
        of: The decoder.
        run: The same for one graph, with its machine code.
        fired: The detectors that fire in each shot.
    """
    if of.name not in LAYOUTS:
        return None

    def memory(some: Sequence[int]) -> list[int]:
        shot = np.zeros((1, run.num_detectors), np.uint8)
        shot[0, [*some]] = 1
        return [*map(int, run._memory(np.packbits(shot, axis=1, bitorder="little")[0]))]

    if len(edges := _edges(of, run)) > EDGES or run.num_observables > 31:
        return None
    first, shots = memory(()), dict[str, list[int]]()
    place = _syndrome(of, first)
    for some in () if place else fired:
        now = memory(some)
        old = first[: len(now)] + [-1] * (len(now) - len(first))
        other = (x for i, (a, b) in enumerate(zip(old, now, strict=True)) if a != b for x in (i, b))
        shots[",".join(map(str, some))] = [len(now), *other]
    near = [[i for i, (ends, _) in enumerate(edges) if d in ends] for d in range(run.num_detectors)]
    program = script(of)
    return {
        "part": of.name,
        "text": program.pop("text"),
        "program": {**program, "tables": [[*x] for x in LAYOUTS[of.name](of, run, first)]},
        "graph": {
            "observables": run.num_observables,
            "ends": [[*map(int, ends)] for ends, _ in edges],
            "near": near,
            "flips": [int(flips) for _, flips in edges],
        },
        "memory": first,
        "syndrome": place,
        "shots": shots,
        "groups": [],
        "ends": [],
        "show": {**SHOWN[of.name]},
    }
