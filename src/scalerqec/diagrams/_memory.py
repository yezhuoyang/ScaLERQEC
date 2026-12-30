"""Diagrams of the decoders that find everything in their memory themselves, such as ``Matching`` and ``BpOsd``.

``mem[fired + v]`` is the entry ``fired[v]`` of a table, so it gets the same picture as in any other decoder. Each part of the program,
``def raise ≔ { … }``, is a box that opens a diagram of its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from .. import decoder_text as text
from .. import decoder_tree as t
from ..decoder_ir import Num, Var
from ..language.source import Node
from ._decoder import Drawer, _head, sizes
from ._model import Item, Mark, Op, every, touched


@dataclass(frozen=True)
class Down(Node):
    """``i ← n down to 1``."""

    name: str
    first: Any

    def __str__(self) -> str:
        return f"{self.name} ← {self.first} down to 1"


def value(e: Any) -> Any:
    """A value of the text as a value of the other decoders."""
    if isinstance(e, Num):
        return t.Number(e.value)
    if isinstance(e, Var):
        return t.Name(f"x{e.number}")
    if isinstance(e, text.Name | text.Given):
        return t.Name(e.text)
    if isinstance(e, text.Word):
        at = e.address
        if isinstance(at, text.Binary) and at.sign == "+" and isinstance(at.left, text.Name):
            return t.Item(at.left.text, value(at.right))
        return t.Item("mem", value(at))
    if isinstance(e, text.Binary):
        return t.Binary(e.sign, value(e.left), value(e.right))
    given = [
        t.Name("{ " + " ; ".join(map(str, steps(x))) + " }") if isinstance(x, tuple) else value(x)
        for x in e.given
    ]
    return t.Call(e.name, tuple(given))


def steps(some: Any) -> tuple[Any, ...]:
    """The same for statements."""
    return tuple(_step(s) for s in some)


def _step(s: Any) -> Any:
    if isinstance(s, text.Assign):
        return t.Assign(value(s.place), value(s.value))
    if isinstance(s, text.Choice):
        return t.Choice(value(s.condition), steps(s.then), steps(s.other))
    if isinstance(s, text.Repeat):
        return t.Repeat(value(s.condition), t.Number(0), steps(s.body))
    if isinstance(s, text.Count):
        return t.Count(Down(str(value(s.variable)), value(s.first)), steps(s.body))  # type: ignore[arg-type]
    if isinstance(s, text.Require):
        return t.Require(value(s.condition))
    if isinstance(s, text.Given):
        return t.Call(s.text)
    return value(s)


class MemoryDrawer(Drawer):
    """Makes the diagram of one of these decoders, and one for each part."""

    def __init__(self, program: text.MemoryProgram, name: str, state: str) -> None:
        self.source = program
        self.bodies = {
            n: steps(p.body) for n, p in program.parts.items() if isinstance(p.body, tuple)
        }
        spec = str(program).rpartition(f"decoder {name}")[2].partition("≔")[0]
        whole = SimpleNamespace(
            syndrome="s",
            body=steps(program.steps),
            answer=value(program.answer),
            spec=f"decoder {name}{spec}".rstrip(),
        )
        super().__init__(whole, program.text, name, state)  # type: ignore[arg-type]
        self.rows_of = {n: tuple(self._listing(body)) for n, body in self.bodies.items()}
        self.last = len(self.numbers) + 1  # the line with the answer

    def _variables(self, program: Any) -> dict[str, str]:
        found = dict[str, str]()

        def go(e: Any) -> None:
            if isinstance(e, tuple):
                for x in e:
                    go(x)
            elif isinstance(e, t.Item):
                found[e.of] = "words[ ]"
                go(e.at)
            elif isinstance(e, t.Name) and re.fullmatch(r"\w+", e.text):
                found.setdefault(e.text, "number")
            elif isinstance(e, Node):
                if isinstance(e, Down):
                    found.setdefault(e.name, "number")
                for x in vars(e).values():
                    go(x)

        for body in (program.body, *self.bodies.values()):
            go(body)
        for part in self.source.parts.values():
            for name in part.parameters:
                if name not in self.source.names:
                    found[name] = "what the part is given"
        return found

    def comment(self, s: Any) -> str:
        """What the program says above a part. A step has no place in the text."""
        if not isinstance(s, t.Call):
            return ""
        at = next((i for i, row in enumerate(self.rows) if re.match(rf"def {s.name}\b", row)), 0)
        found = list[str]()
        while at and self.rows[at - 1].startswith("--"):
            at -= 1
            found.insert(0, self.rows[at][2:].strip())
        said = " ".join(found)
        first = re.match(r"(.+?[.:;])(?:\s|$)", said)
        return (first[1] if first else said).rstrip(".:;")

    def step(self, s: Any, most: int) -> Iterator[Item]:
        if not isinstance(s, t.Call) or s.name not in self.bodies:
            yield from super().step(s, most)
            return
        body, number = self.bodies[s.name], self.numbers.get(id(s), 0)
        if sizes(body) <= 2 and not self.source.parts[s.name].parameters:
            yield from self.steps(body, most)
            return
        inside = self.steps(body, 10**9)
        on = {w for x in every(inside) for w in touched(x)}
        writes = {
            m.wire
            for x in every(inside)
            if isinstance(x, Op)
            for m in x.marks
            if m.sign not in ("dot", "reads")
        }
        name = f"{self.name}: {s.name}"
        if name not in self.parts:
            self.parts[name] = SimpleNamespace()  # type: ignore[assignment]  # it is being made
            made = self.picture(name, body, self.comment(s), whole=False)
            rows = ((0, f"def {s.name} ≔ {{"), *self.rows_of[s.name], (0, "}"))
            self.parts[name] = _with(made, rows)
        marks = [
            Mark(w, "writes" if w in writes else "reads", "")
            for w in (*self.variables, "c")
            if w in on
        ]
        yield Op("program", tuple(marks), s.name, str(s), number, name)


def _with(picture: Any, rows: tuple[tuple[int, str], ...]) -> Any:
    from dataclasses import replace

    return replace(picture, text=rows)


__all__ = ["MemoryDrawer", "_head"]
