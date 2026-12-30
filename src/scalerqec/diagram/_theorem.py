"""The diagram of a theorem about an error rate: the programs, a star at each place where an error can happen, the decoder, and what is proved.

If there are few qubits, each one has its wire and each measurement its place. Otherwise a block of a code is one thick wire, and each
program is a box, whose diagram opens with a click.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from ..claims.assertion import Loop, Run
from ..claims.runs import Course, Once
from ..language.expressions import Index
from ..logicalq import _meaning as m
from ..logicalq._noise_on import Line, Source
from . import _decoder
from ._circuit import errors, legend
from ._links import known, register
from ._model import Band, Cut, Flow, Frame, Item, Mark, Op, Picture, Wire

QUBITS, STEPS = 12, 24
"""With more qubits, or more measurements in a program, a program is a box."""


def results_of(course: Course) -> dict[int, str]:
    """The name of each result at the end, such as ``d[0]``."""
    found = dict[int, str]()

    def go(name: str, value: Any) -> None:
        if isinstance(value, m.Bits):
            for i, part in enumerate(value):
                go(f"{name}[{i}]", part)
        elif (
            (of := getattr(value, "of", None)) is not None
            and isinstance(of, int)
            and of.bit_count() == 1
        ):
            found.setdefault(of.bit_length() - 1, name)

    for name, value in course.outputs.items():
        if not isinstance(value, m.Qubits):
            go(name, value)
    return found


def divided(lines: list[Line], every: tuple[Once, ...]) -> list[list[Line]]:
    """The lines of the circuit with noise that belong to each run: as many measurements as it has, and the noise before them."""
    out, at = list[list[Line]](), 0
    for once in every:
        left, own = m.size(once.commands), list[Line]()
        while left > 0 and at < len(lines):
            own.append(line := lines[at])
            left -= 0 if line.source or line.note or not line.targets else len(line.targets.split())
            at += 1
        out.append(own)
    if out:
        out[-1] += lines[at:]
    return out


class Drawer:
    """Makes the diagram of one theorem."""

    def __init__(self, of: Any) -> None:
        self.of, self.tree = of, of.tree
        self.experiment = of.experiment
        self.course: Course = self.experiment.course
        self.names = results_of(self.course)
        self.words = known({**self.course.outputs, **self.course.inputs})
        lines = [
            x for part in self.experiment.noisy.lines for _ in range(part.times) for x in part.lines
        ]
        self.runs = divided(lines, self.course.every)
        self.sources: list[Source] = [x.source for own in self.runs for x in own if x.source]
        size = max((m.size(o.commands) for o in self.course.every), default=0)
        self.small = len(self.course.qubits) <= QUBITS and size <= STEPS
        self.parts: dict[str, Picture] = {}
        self.at = self.number = 0  # so many runs, and lines of the text, are drawn
        self.first = 0
        self.text: list[tuple[int, str]] = []

    # Wires

    def blocks(self) -> list[tuple[str, tuple[int, ...]]]:
        """The registers with qubits, and the numbers of their qubits."""
        some = {**self.course.inputs, **self.course.outputs}
        found = {n: tuple(v) for n, v in some.items() if isinstance(v, m.Qubits)}
        out, seen = list[tuple[str, tuple[int, ...]]](), set[int]()
        for name, qubits in found.items():
            if not seen & set(qubits):
                out.append((name, qubits))
                seen |= set(qubits)
        if rest := tuple(q for q in range(len(self.course.qubits)) if q not in seen):
            out.append(("others", rest))
        return out

    def type_of(self, name: str) -> str:
        return next((str(t.type) for t in self.tree.inputs if name in t.names), "")

    def wires(self) -> tuple[list[Wire], list[Band]]:
        wires, bands = list[Wire](), list[Band]()
        for name, qubits in self.blocks():
            kind = self.type_of(name)
            if self.small:
                own = [Wire(self.wire(q), self.wire(q)) for q in qubits]
                wires += own
                if len(own) > 1:
                    bands.append(
                        Band(f"{name} : {kind}" if kind else name, tuple(w.name for w in own))
                    )
            else:
                label = f"{name} : {kind}" if kind else name
                wires.append(Wire(name, label, "block", True, f"{len(qubits)} qubits"))
        bits = dict.fromkeys(register(x) for x in self.names.values())
        wires += [Wire(x, x, "bit", False) for x in bits]
        wires.append(
            Wire(self.tree.answer, self.tree.answer, "bit", False, "what the decoder says")
        )
        return wires, bands

    def wire(self, q: int) -> str:
        try:
            return str(self.experiment.qubit(q))
        except LookupError:
            return self.course.qubits[q]

    # Steps

    def items(self, runs: Any) -> Iterator[Item]:
        for one in runs:
            self.number += 1
            number = self.number
            if isinstance(one, Loop):
                self.text.append((number, f"for {', '.join(map(str, one.over))} {{"))
                start = self.at
                inside = tuple(self.items(one.body))
                times = _times(one, self.of)
                self.at = start + (self.at - start) * times
                self.first = sum(m.size(o.commands) for o in self.course.every[: self.at])
                self.text.append((0, "}"))
                yield Frame("loop", f"for {', '.join(map(str, one.over))}", inside, (), number)
            else:
                self.text.append((number, str(one)))
                yield self.run(one, number)

    def run(self, one: Run, number: int) -> Item:
        lines, once = self.runs[self.at], self.course.every[self.at]
        first, self.at = self.first, self.at + 1
        self.first += m.size(once.commands)
        noise = one.errors if one.noise else ""
        if not self.small:
            return self.box(one, once, noise, number, first)
        ops, at = list[Op](), first
        for line in lines:
            if line.source:
                ops += errors(line, self.wire, number)
        for c in once.commands:
            if isinstance(c, m.Measure):
                word = c.word
                marks = [
                    Mark(self.wire(q), word.letter(q))
                    for q in range(word.qubits.bit_length())
                    if word.qubits >> q & 1
                ]
                if name := self.names.get(at):
                    marks.append(Mark(register(name), "bit", name))
                says = f"{name or '_'} ← M({self.word(word)})"
                of = (self.words[word.x, word.z],) if (word.x, word.z) in self.words else ()
                ops.append(Op("measure", tuple(marks), "", says, number, of=of))
                at += 1
        label = one.call + (f"  ∥  {noise}" if noise else "")
        return Frame("program", label, tuple(ops), (), number)

    def word(self, word: Any) -> str:
        some = (q for q in range(word.qubits.bit_length()) if word.qubits >> q & 1)
        return "·".join(f"{word.letter(q)}({self.wire(q)})" for q in some)

    def box(self, one: Run, once: Once, noise: str, number: int, first: int) -> Op:
        """The program as one box, with a star if it has noise. A click opens the program itself."""
        used = {q for c in once.commands if isinstance(c, m.Measure) for q in _qubits(c.word)}
        used |= set(once.data)
        on = [name for name, qubits in self.blocks() if used & set(qubits)]
        named = [self.names.get(i, "") for i in range(first, first + m.size(once.commands))]
        bits = dict.fromkeys(register(x) for x in named if x)
        head = str(one.program.head)
        out = {str(r): r for r in one.results}
        text = {
            b: next((s for s, r in out.items() if register(s) == b and isinstance(r, Index)), b)
            for b in bits
        }
        marks = (*(Mark(w, "box", head) for w in on), *(Mark(b, "bit", text[b]) for b in bits))
        return Op("program", marks, noise, str(one), number, head, noise)

    def ways(self, said: str) -> Iterator[Flow]:
        """The logical operators in the event, on the wires at the end."""
        for (x, z), name in self.words.items():
            if name in said and name[:1] != "S":
                on = [q for q in range((x | z).bit_length()) if (x | z) >> q & 1]
                letter = {q: "IXZY"[(x >> q & 1) | (z >> q & 1) << 1] for q in on}
                if not self.small:
                    letter = {next(n for n, own in self.blocks() if q in own): c for q, c in letter.items()}
                    yield Flow(name, {0: ("", letter)})  # type: ignore[dict-item]
                else:
                    yield Flow(name, {0: ("", {self.wire(q): c for q, c in letter.items()})})

    def picture(self) -> Picture:
        tree = self.tree
        wires, bands = self.wires()
        items = list[Item](self.items(tree.runs))
        reads = dict.fromkeys(register(str(a)) for a in tree.decoder.arguments)
        there = {w.name for w in wires}
        head = str(tree.decoder.head)
        self.number += 1
        marks = (
            *(Mark(w, "reads") for w in reads if w in there),
            Mark(tree.answer, "writes"),
        )
        line = f"{tree.answer} ← {tree.decoder}"
        items.append(Op("decoder", marks, head, line, self.number, head))
        self.text.append((self.number, line))
        status = str(self.of.proof.status)
        good = status[:1] in "✓○"
        given = [str(tree.input), *map(str, tree.range)]
        said = [f"{name} ≔ {of}" for name, of in (*tree.sets, *tree.lets)]
        items.insert(0, Cut(tuple(given), "before", "given"))
        items.append(
            Cut((str(tree.says(tree.event)), *said), "after", "proved" if good else "open", status)
        )
        head_line = f"theorem {tree.name} {' '.join(f'({t})' for t in tree.parameters)}"
        text = (
            (0, head_line),
            (0, f"{{ {tree.input} }}"),
            *self.text,
            (0, f"{{ {tree.says(tree.event)} }}"),
        )
        notes = [*legend(self.sources), *words(" ".join((*given, str(tree.says(tree.event)))))]
        return Picture(
            tree.name,
            "theorem",
            tuple(wires),
            tuple(items),
            tuple(bands),
            tuple(self.ways(str(tree.event))),
            text,
            status,
            good,
            tuple(notes),
        )


def words(said: str) -> list[str]:
    """What the signs in an assertion mean."""
    known: Mapping[str, str] = {
        r"ℙ\[": "ℙ[ E ]: how likely it is that E holds at the end",
        r"[XYZ]̄": "X̄, Ȳ, Z̄: the logical operators of the block",
        r"\^\(?[a-z⊕ ]*⊕": "x ⊕ c: the decoder says with c whether the value has changed",
    }
    return [text for sign, text in known.items() if re.search(sign, said)]


def _qubits(word: Any) -> set[int]:
    return {q for q in range(word.qubits.bit_length()) if word.qubits >> q & 1}


def _times(one: Loop, of: Any) -> int:
    """How often the runs in a loop happen."""
    found = 1
    for part in one.over:
        found *= len([*m.span(part, {})])
    return found


def pictures(of: Any) -> tuple[Picture, Mapping[str, Picture]]:
    """The diagram of a theorem, and those that its boxes open: the decoder, and each program."""
    from ._logicalq import picture as program

    draw = Drawer(of)
    main = draw.picture()
    parts: dict[str, Picture] = {}
    for name, one in {str(r.program.head): r for r in of.tree.every}.items():
        found = draw.experiment.programs.get(name)
        if found is not None and not draw.small:
            parts[name] = program(found)
    decoder, inside = _decoder.pictures(of.decoder)
    parts[str(of.tree.decoder.head)] = decoder
    return main, {**parts, **inside}
