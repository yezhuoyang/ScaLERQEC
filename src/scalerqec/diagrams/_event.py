"""What an error does to the values of a theorem: pictures of the code with one error that the decoder repairs, and with one for which the event happens.

The decoder is run on these errors. This is an example, and no proof.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator
from itertools import combinations, islice, product
from typing import Any, NamedTuple

from ..logicalq import _meaning as m
from . import _code, _graph

TRIED = 60_000
"""So many sets of errors are tried at most."""
ANSWERS, ERRORS = 4096, 4000
"""A page has at most so many answers of the decoder, and so many errors."""


class Example(NamedTuple):
    """Some errors, what the decoder gets and answers, and whether the event happens."""

    choice: tuple[int, ...]
    syndrome: int
    flips: int
    answer: int | None
    happens: bool

    @property
    def size(self) -> int:
        return sum(map(bool, self.choice))


def tried(of: Any, choices: list[tuple[int, ...]]) -> Iterator[Example]:
    """What happens for these errors, by running the decoder."""
    e = of.experiment
    (gets, differ), wide = e.differ(0), len(e.asked)
    values = [e.flipped(c) for c in choices]
    asked = [v % (1 << wide) ^ gets for v in values]
    for choice, v, s, c in zip(choices, values, asked, e.answered(of.built, asked), strict=True):
        yield Example(choice, s, v >> wide, c, e.happens(v >> wide ^ differ, c))


def examples(of: Any) -> list[Example]:
    """An error that a detector sees and that is repaired, and a smallest one for which the event happens, if one of them is found soon."""
    e, found, repaired = of.experiment, list[Example](), None
    count, kinds, left = e.errors.count, range(1, e.errors.errors + 1), TRIED
    for size in range(1, count + 1):

        def every(size: int = size) -> Iterator[tuple[int, ...]]:
            for where in combinations(range(count), size):
                for which in product(kinds, repeat=size):
                    row = [0] * count
                    for i, k in zip(where, which, strict=True):
                        row[i] = k
                    yield tuple(row)

        some = every()
        while left > 0 and (part := [*islice(some, min(left, 4096))]):
            left -= len(part)
            for x in tried(of, part):
                if x.happens:
                    return [y for y in (repaired, x) if y]
                if repaired is None and x.syndrome:
                    repaired = x
        if left <= 0:
            break
    return [repaired] if repaired else found


class Shown:
    """The pictures of a theorem about one block of a code."""

    def __init__(self, of: Any) -> None:
        self.of, self.e = of, of.experiment
        blocks = {n: v for n, v in self.e.course.inputs.items() if isinstance(v, m.Block)}
        said = re.findall(r"[XYZ]̄(?:\[[^\]]*\])?\((\w+)\)", str(of.tree.event))
        self.name = next((n for n in said if n in blocks), next(iter(blocks), ""))
        self.block = blocks.get(self.name)

    def drawing(self) -> _code.Drawing | None:
        if self.block is None:
            return None
        sheet = self.block.code
        title = f"{self.name} : {sheet.name} ⟦{sheet.n}, {sheet.k}⟧"
        return _code.Drawing(_code.of_sheet(sheet), title, block=self.name)

    def operators(self) -> list[_code.Panel]:
        """The logical operators in the event."""
        assert self.block
        sheet, out = self.block.code, []
        for bar in dict.fromkeys(re.findall(r"([XZ])̄", str(self.of.tree.event))):
            for i, word in enumerate(sheet.X if bar == "X" else sheet.Z):
                at = f"[{i}]" if sheet.k > 1 else ""
                name, letters = f"{bar}̄{at}", _code.letters_of(word)
                out.append(
                    _code.Panel(
                        f"{name}({self.name}) = {_code.spelled(letters)}",
                        letters,
                        name=name,
                        says=("the operator in the event",),
                    )
                )
        return out[:3]

    def panels(self) -> list[_code.Panel]:
        """The operators, and what some errors do."""
        assert self.block
        qubits, out = [*self.block], self.operators()
        for x in examples(self.of):
            errors, others = dict[int, str](), list[str]()
            for name in filter(None, self.e.names(x.choice).split("·")):
                hit = re.fullmatch(r"([XYZ]+)\((.*)\)", name)
                on = [self.number(q) for q in hit[2].split(", ")] if hit else []
                if hit and all(q in qubits for q in on):
                    errors |= {
                        qubits.index(q): letter for q, letter in zip(on, hit[1], strict=True)
                    }
                else:
                    others.append(name)
            lit = frozenset(
                i
                for i, w in enumerate(self.block.code.checks)
                if _apart(_code.letters_of(w), errors)
            )
            says = [*others, *self.said(x)]
            title = "One error" if x.size == 1 else f"{x.size} errors"
            out.append(
                _code.Panel(
                    f"{title}: {self.e.names(x.choice)}" if x.size < 5 else title,
                    {},
                    errors,
                    lit,
                    tuple(says),
                    not x.happens,
                )
            )
        return out

    def number(self, name: str) -> int:
        for q in range(len(self.e.course.qubits)):
            try:
                if self.e.qubit(q) == name:
                    return q
            except LookupError:
                continue
        return -1

    def said(self, x: Example) -> Iterator[str]:
        e, tree = self.e, self.of.tree
        wide, many = len(e.parts), len(e.asked)
        bits = "".join(str(x.syndrome >> i & 1) for i in range(many))
        if many <= 24:
            yield f"{e.reads[0]} = {bits}"
        answer = "⊥" if x.answer is None else "".join(str(x.answer >> i & 1) for i in range(wide))
        own = "".join(str(x.flips >> i & 1) for i in range(wide))
        if wide == 1:
            yield f"flips the value: {'yes' if x.flips else 'no'}, {tree.answer} says: {'yes' if x.answer else 'no'}"
        else:
            yield f"flips the values {own}, {tree.answer} = {answer}"
        yield "the event happens" if x.happens else "repaired: the event does not happen"


def play(of: Any, graph: _graph.Graph) -> dict[str, Any]:
    """What a page needs to show what errors do: what each one flips, and what the decoder answers for all sets of detectors, or for those of few errors."""
    e, tree = of.experiment, of.tree
    (gets, _), wide, parts = e.differ(0), len(e.asked), len(e.parts)

    def ones(v: int) -> list[int]:
        return [i for i in range(v.bit_length()) if v >> i & 1]

    errors, flips = [], []
    for place, row in enumerate(e.errors.flips):
        for i, v in enumerate(row):
            choice = [0] * e.errors.count
            choice[place] = i + 1
            name = e.names(tuple(choice))
            on = name.partition("(")[2].rpartition(")")[0] or name
            errors.append(
                {"name": name, "on": on, "d": ones(v % (1 << wide)), "v": ones(v >> wide)}
            )
            flips.append(v % (1 << wide))
    if 1 << wide <= ANSWERS:
        asked = [*range(1 << wide)]
    else:
        near = dict.fromkeys(s ^ gets for s in (0, *flips))
        near |= dict.fromkeys(a ^ b ^ gets for a, b in islice(combinations(flips, 2), 8 * ANSWERS))
        asked = [*near][:ANSWERS]
    answers = zip(asked, e.answered(of.built, asked), strict=True)
    return {
        "detectors": [*graph.names],
        "values": [*graph.values],
        "errors": errors[:ERRORS],
        "edges": [[[*x.detectors], [*x.values]] for x in graph.errors],
        "begin": ones(gets),
        "reads": str(e.reads[0]),
        "decoder": str(tree.decoder.head),
        "answer": str(tree.answer),
        "answers": {",".join(map(str, ones(s))): c for s, c in answers},
        "happens": [e.happens(x ^ e.differ(0)[1], 0) for x in range(1 << parts)]
        if parts < 11
        else [],
        "none": e.happens(0, None),
        "event": str(tree.event),
    }


def _apart(a: dict[int, str], b: dict[int, str]) -> bool:
    """Whether two operators anticommute."""
    return sum(1 for q, letter in a.items() if b.get(q, letter) != letter) % 2 == 1


def graph(of: Any) -> _graph.Graph:
    """The graph that the decoder of a theorem gets. A detector stands in the middle of its check."""
    e = of.experiment
    wide, reads = len(e.asked), e.reads[0]
    names = tuple(f"{reads}[{i}]" for i in range(wide)) if wide > 1 else (reads,)
    where = dict[int, tuple[float, float]]()
    around = (math.inf, math.inf)
    shown = Shown(of)
    drawing = shown.drawing()
    qubits: list[int] = []
    if drawing and shown.block:
        qubits = [*shown.block]
        spots = {}
        for i, at in enumerate(e.asked):
            if len(at) == 1 and at[0] < len(e.lines) + len(e.measured):
                word = (
                    e.measured[at[0] - len(e.lines)]
                    if at[0] >= len(e.lines)
                    else e.lines[at[0]].word
                )
                on = [qubits.index(q) for q in _code.letters_of(word) if q in qubits]
                if on:
                    near = drawing.at.near(on)
                    spots[i] = (
                        sum(x for x, _ in near) / len(near),
                        sum(y for _, y in near) / len(near),
                    )
        if len(spots) == wide and len({*spots.values()}) == wide:
            a, b = around = drawing.at.around or (math.inf, math.inf)
            where = {
                i: (x % a, y % b) if drawing.at.around else (x, y) for i, (x, y) in spots.items()
            }
    found: dict[int, list[str]] = {}
    for row in e.errors.flips:
        for v in row:
            if v and v not in found:
                found[v] = e.edge(v)
    out = []
    for v, some in found.items():
        dets = tuple(i for i in range(wide) if v >> i & 1)
        towards = None
        hit = re.fullmatch(r"[XYZ]\((.*)\)", some[0]) if some else None
        if where and drawing and hit and (q := shown.number(hit[1])) in qubits:
            towards = drawing.at.at[qubits.index(q)]
        out.append(
            _graph.Error(
                dets,
                tuple(i for i in range(len(e.parts)) if v >> wide + i & 1),
                "p",
                tuple(some),
                towards,
            )
        )
    values = ("L",) if len(e.parts) == 1 else tuple(f"L{i}" for i in range(len(e.parts)))
    noise = next((str(r.errors) for r in of.tree.every if r.noise), "This noise")
    torus = around if where and around[0] < math.inf else None
    return _graph.Graph(names, tuple(out), where, values, torus, noise)
