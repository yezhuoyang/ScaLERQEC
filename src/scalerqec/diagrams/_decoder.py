"""Diagrams of decoders: one wire for each variable and each array.

``x ← x ⊕ s[d]`` looks like a CNOT: a dot on ``s``, which is only read, and ⊕ on ``x``. A loop is a frame. If a program has many steps, its
large loops are boxes, and each one opens a diagram of its own. The comment above a loop stands on its box.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from typing import Any

from .. import decoder_tree as t
from ..decoder_text import MemoryProgram
from ._logicalq import NUMBERS
from ._model import Cut, Frame, Item, Mark, Op, Picture, Wire, every, state, touched

SIGNS = {"⊕": "⊕", "+": "+", "-": "−", "∨": "∨", "∧": "∧", "&": "∧", "|": "∨", "·": "·"}
"""The updates that are a circle with their sign."""
WIRES = 16  # more of them do not fit on a screen
MOST = 14
"""A diagram has at most so many steps. If there are more, loops are closed, the large ones first."""
LETTERS = {
    r"\bT\b": "T: the errors that have happened",
    r"∂T": "∂T: the checks that they flip",
    r"\|T\|": "|T|: how many errors",
    r"weight\(T\)": "weight(T): their weights together",
    r"\bL\(T\)": "L(T): whether they flip the logical value",
    r"\bL\(C\)": "L(C): whether C flips the logical value",
    r"⊥": "⊥: no answer",
    r"g\.distance": "g.distance: the smallest weight of errors that flip the logical value and no check",
}


def sizes(steps: t.Steps) -> int:
    """How many single steps there are, also in loops."""
    return sum(
        sizes((*s.then, *s.other))
        if isinstance(s, t.Choice)
        else sizes(s.body)
        if isinstance(s, t.Repeat | t.Count)
        else not isinstance(s, t.Array) and not getattr(s, "ghost", False)
        for s in steps
    )


class Drawer:
    """Makes the diagram of one decoder, and those of its closed loops."""

    def __init__(self, program: t.Program, source: str, name: str, state: str) -> None:
        self.program, self.name, self.state = program, name, state
        self.rows = source.splitlines()
        self.variables = self._variables(program)
        self.parts: dict[str, Picture] = {}
        self.numbers: dict[int, int] = {}
        self.bound: list[str] = []  # the counters of the loops around: they are no wires
        self.text = tuple(self._listing(program.body))
        self.last = max(self.numbers.values(), default=0) + 1

    def _variables(self, program: t.Program) -> dict[str, str]:
        """The wires in the order in which they appear, and what each one is."""
        found = {program.syndrome: "bits"}

        def go(steps: t.Steps) -> None:
            for s in steps:
                if isinstance(s, t.Array) and not s.ghost:
                    found.setdefault(s.name, f"{s.kind}[{s.size}]")
                elif isinstance(s, t.Assign) and not s.ghost and isinstance(s.to, t.Name):
                    found.setdefault(s.to.text, "number")
                elif isinstance(s, t.Choice):
                    go((*s.then, *s.other))
                elif isinstance(s, t.Repeat | t.Count):
                    go(s.body)

        go(program.body)
        return found

    def _listing(self, steps: t.Steps, front: str = "") -> Iterator[tuple[int, str]]:
        """The program as a text, with a number for each step that is drawn."""
        for s in steps:
            if getattr(s, "ghost", False):
                continue
            if isinstance(s, t.Array):
                yield 0, f"{front}{s}"
                continue
            number = self.numbers[id(s)] = len(self.numbers) + 1
            if isinstance(s, t.Repeat | t.Count) and (about := self.comment(s)):
                yield 0, f"{front}-- {about}"
            if isinstance(s, t.Choice):
                yield number, f"{front}if {s.condition} {{"
                yield from self._listing(s.then, front + "  ")
                if s.other:
                    yield 0, f"{front}}} else {{"
                    yield from self._listing(s.other, front + "  ")
                yield 0, f"{front}}}"
            elif isinstance(s, t.Repeat | t.Count):
                yield number, f"{front}{s.head.removesuffix(' max 0')} {{"
                yield from self._listing(s.body, front + "  ")
                yield 0, f"{front}}}"
            else:
                yield number, f"{front}{s}"

    def comment(self, s: t.Step) -> str:
        """What the program says above a step."""
        found = list[str]()
        i = s.place.line - 2
        while 0 <= i < len(self.rows) and self.rows[i].strip().startswith("--"):
            found.insert(0, self.rows[i].strip()[2:].strip())
            i -= 1
        text = " ".join(found)
        first = re.match(r"(.+?[.:;])(?:\s|$)", text)
        return (first[1] if first else text).rstrip(".:;")

    def reads(self, *values: Any) -> list[str]:
        """The wires that these values read, in the order of the wires."""
        names = set[str]().union(*(t._names(v) for v in values if v is not None))
        names -= {*self.bound}
        return [w for w in self.variables if w in names]

    def asks(self, s: t.Repeat | t.Count) -> list[str]:
        """The wires that decide how often a loop runs. Its own counter is none."""
        if isinstance(s, t.Repeat):
            return self.reads(s.condition)
        return [w for w in self.reads(s.over) if w != s.over.name]

    # Steps

    def step(self, s: t.Step, most: int) -> Iterator[Item]:
        number = self.numbers.get(id(s), 0)
        if getattr(s, "ghost", False) or isinstance(s, t.Array):
            return
        if isinstance(s, t.Assign):
            yield self.assign(s, number)
        elif isinstance(s, t.Require):
            on = self.reads(s.condition)
            text = f"⊥ unless {s.condition}"
            yield Op(
                "stop", (*(Mark(w, "dot") for w in on), Mark("c", "box", text)), "", str(s), number
            )
        elif isinstance(s, t.Call):
            on = self.reads(*s.given)
            yield Op(
                "program", tuple(Mark(w, "box", s.name) for w in on or ["c"]), "", str(s), number
            )
        elif isinstance(s, t.Choice):
            by = tuple(self.reads(s.condition))
            yield Frame("if", f"if {s.condition}", self.steps(s.then, most), by, number)
            if s.other:
                yield Frame("else", "else", self.steps(s.other, most), by)
        elif sizes(s.body) > most:
            yield self.closed(s, number)
        else:
            yield Frame("loop", _head(s), self.body(s, most), tuple(self.asks(s)), number)

    def steps(self, steps: t.Steps, most: int) -> tuple[Item, ...]:
        return tuple(x for s in steps for x in self.step(s, most))

    def body(self, s: t.Repeat | t.Count, most: int) -> tuple[Item, ...]:
        """The steps of a loop, and first what holds in every turn."""
        self.bound += [s.over.name] if isinstance(s, t.Count) else []
        inside = self.steps(s.body, most)
        if isinstance(s, t.Count):
            self.bound.pop()
        facts = tuple(map(str, s.invariants))
        return (Cut(facts, "always", self.state), *inside) if facts else inside

    def assign(self, s: t.Assign, number: int) -> Op:
        to, value = s.to, s.value
        name = to.text if isinstance(to, t.Name) else str(getattr(to, "of", "c"))
        place = [to.at, to.row] if isinstance(to, t.Item) else []
        if isinstance(value, t.Binary) and value.sign in SIGNS and value.left == to:
            other = value.right
            on = [w for w in self.reads(other, *place) if w != name]
            text = "" if isinstance(other, t.Name) and on else str(other)
            if isinstance(to, t.Item):
                text = f"[{to.at}] {SIGNS[value.sign]} {other}"
            return Op(
                "set",
                (*(Mark(w, "dot") for w in on), Mark(name, SIGNS[value.sign])),
                text,
                str(s),
                number,
            )
        given = value.given if isinstance(value, t.Call) else (value,)
        on = [w for w in self.reads(*given, *place) if w != name]
        text = str(value) if isinstance(to, t.Name) else f"[{to.at}] ← {value}"
        if len(text) > 34:
            text = text[:32] + " …"
        return Op(
            "set", (*(Mark(w, "dot") for w in on), Mark(name, "box", text)), "", str(s), number
        )

    def closed(self, s: t.Repeat | t.Count, number: int) -> Op:
        """A loop as a box, and its own diagram."""
        inside = self.body(s, 10**9)
        on = {w for x in every(inside) for w in touched(x)}
        writes = {
            m.wire for x in every(inside) if isinstance(x, Op) for m in x.marks if m.sign != "dot"
        }
        on |= set(self.asks(s))
        name = f"{self.name}, step {number}"
        said = self.comment(s)
        self.parts[name] = self.picture(name, (s,), said, whole=False)
        marks = [
            Mark(w, "writes" if w in writes else "reads", "")
            for w in (*self.variables, "c")
            if w in on
        ]
        return Op("program", tuple(marks), said or _head(s), f"{_head(s)} …", number, name)

    # Pictures

    def picture(self, title: str, steps: t.Steps, about: str = "", whole: bool = True) -> Picture:
        """The diagram of some steps with not more parts than people can look at."""
        limits = [10**9, 9, 6, 4, 2, 1]

        def build(most: int) -> tuple[Item, ...]:
            if whole or len(steps) > 1 or not isinstance(only := steps[0], t.Repeat | t.Count):
                return self.steps(steps, most)
            asks, number = tuple(self.asks(only)), self.numbers[id(only)]
            return (Frame("loop", _head(only), self.body(only, most), asks, number),)

        items: tuple[Item, ...] = ()
        for most in limits:
            items = build(most)
            if sum(isinstance(x, Op) for x in every(items)) <= MOST:
                break
        if whole:
            on = self.reads(self.program.answer)
            answer = str(self.program.answer)
            items = (
                *items,
                Op(
                    "answer",
                    (*(Mark(w, "dot") for w in on), Mark("c", "box", answer)),
                    "",
                    f"return {answer}",
                    self.last,
                ),
            )
        wires = self.wires(items, whole)
        return Picture(title, "decoder" if whole else about, wires, without(items, self.hidden))

    def wires(self, items: tuple[Item, ...], whole: bool) -> tuple[Wire, ...]:
        """Those that something on this level touches. A variable that only one closed box uses belongs to this box.

        Where there are many, so do all that only closed boxes use.
        """
        used: dict[str, int] = {}
        for x in every(items):
            for w in set(touched(x)):
                used[w] = used.get(w, 0) + 1
        alone = {
            m.wire
            for x in every(items)
            if isinstance(x, Op) and x.opens
            for m in x.marks
            if used[m.wire] == 1 and self.variables.get(m.wire) == "number"
        }
        if len(used) > WIRES:
            seen = set[str]()
            for x in every(items):
                seen.update(
                    x.reads
                    if isinstance(x, Frame)
                    else touched(x) * (not x.opens)
                    if isinstance(x, Op)
                    else ()
                )
            alone |= {w for w in used if w not in seen and w != self.program.syndrome}
            for x in every(items):  # no box may lose all its wires
                if isinstance(x, Op) and alone.issuperset(on := set(touched(x))):
                    alone -= {*sorted(on, key=lambda w: -used[w])[:2]}
        keep = [w for w in (*self.variables, "c") if w in used and w not in alone]
        self.hidden = alone
        first = self.program.syndrome
        return tuple(
            Wire(
                w,
                w + "[ ]" * ("[" in self.variables.get(w, "")),
                "bit",
                w == first or not whole and w != "c",
                self.variables.get(w, "the answer"),
            )
            for w in keep
        )


def _head(s: t.Repeat | t.Count) -> str:
    return s.head.partition(" max ")[0]


def without(items: tuple[Item, ...], gone: set[str]) -> tuple[Item, ...]:
    """The same items without what stands on these wires."""
    out = list[Item]()
    for x in items:
        if isinstance(x, Op):
            out.append(
                Op(
                    x.kind,
                    tuple(m for m in x.marks if m.wire not in gone),
                    x.text,
                    x.says,
                    x.line,
                    x.opens,
                    x.noise,
                )
            )
        elif isinstance(x, Frame):
            out.append(
                Frame(
                    x.kind,
                    x.label,
                    without(x.items, gone),
                    tuple(w for w in x.reads if w not in gone),
                    x.line,
                    x.opens,
                )
            )
        else:
            out.append(x)
    return tuple(out)


_TRIPLE = re.compile(r"(?:∀ T, ([^{}]*?): )?\{ ([^{}]*) \} ↦ \{ ([^{}]*) \}")


def promises(spec: str) -> tuple[list[str], list[str], list[str], list[str]]:
    """What holds before and after, all other promises, and what the names in them mean."""
    text = "\n".join(x for x in spec.splitlines() if not x.startswith("--")).partition("⊨")[2]
    said, _, names = text.partition("\n    where ")
    said, before, after = re.sub(r"\s+", " ", said), list[str](), list[str]()
    triples = [*_TRIPLE.finditer(said)]
    for i, found in enumerate(triples):
        front = f"{NUMBERS[i]} " if len(triples) > 1 else ""
        before.append(front + " ∧ ".join(y for y in (found[2], found[1]) if y))
        after.append(front + found[3])
    left = _TRIPLE.sub("", said).split(", ")
    others = ["it always ends" if x == "total" else x for y in left if (x := y.strip(" ,"))]
    where = [
        re.sub(r"\s+", " ", x).strip()
        for x in re.split(r",\n(?=\s*\w+(?:\([^)]*\))? ≔)", names)
        if x.strip()
    ]
    return before, after, others, where


def numbered(of: Any) -> tuple[Mapping[int, int], int]:
    """The number of each step in the diagram of a decoder, by its id, and that of the line with the answer."""
    drawer = Drawer(of.tree, "", of.name, "")
    return drawer.numbers, drawer.last


def holds(of: Any) -> list[tuple[str, tuple[str, ...], list[int]]]:
    """The loops of a decoder with what holds in every turn: how the loop begins, its invariants, and the numbers of its steps. A loop comes before those inside of it."""
    numbers, found = numbered(of)[0], list[tuple[str, tuple[str, ...], list[int]]]()

    def go(steps: t.Steps) -> list[int]:
        inside = list[int]()
        for s in steps:
            if id(s) not in numbers:  # an array, or a step that is only for the proof
                continue
            inside.append(numbers[id(s)])
            if isinstance(s, t.Choice):
                inside += go((*s.then, *s.other))
            elif isinstance(s, t.Repeat | t.Count):
                at = len(found)
                own = [numbers[id(s)], *go(s.body)]
                if s.invariants:
                    found.insert(at, (_head(s), tuple(map(str, s.invariants)), own))
                inside += own[1:]
        return inside

    go(of.tree.body)
    return found


def pictures(of: Any) -> tuple[Picture, Mapping[str, Picture]]:
    """The diagram of a decoder, and those that its boxes open."""
    status = str(of.proof.status)
    how = state(status)
    good = how == "proved"
    before, after, others, where = promises(str(of.spec))
    if not after:  # it promises nothing about its answer: then the box says what it does promise
        after, others = others, []
    first: tuple[Item, ...] = (Cut(tuple(before), "before", "given"),) if before else ()
    last: tuple[Item, ...] = (Cut(tuple(after), "after", how, status),) if after else ()
    said = " ".join((*before, *after))
    notes = [words for sign, words in LETTERS.items() if re.search(sign, said)]
    notes += where
    if others:
        notes.append(f"{'Also proved' if good else 'It promises'}: {', '.join(others)}")
    parts: Mapping[str, Picture] = {}
    text: tuple[tuple[int, str], ...]
    items: tuple[Item, ...]
    program = getattr(of, "tree", None) or getattr(of, "source", None)
    if isinstance(program, MemoryProgram):
        from ._memory import MemoryDrawer

        memory = MemoryDrawer(program, of.name, how)
        main = memory.picture(of.name, memory.program.body)
        items, wires, parts = main.items, main.wires, memory.parts
        end = f"return {memory.program.answer}"
        text = ((0, str(memory.program.spec)), *memory.text, (memory.last, end))
    elif not isinstance(program, t.Program):  # nobody sees more of it than its promise
        marks = (Mark("s", "reads"), Mark("c", "writes"))
        items = (Op("decoder", marks, of.name, f"c ← {of.name}(s)", 1),)
        wires = (Wire("s", "s", "bit"), Wire("c", "c", "bit", False))
        text = ((1, f"c ← {of.name}(s)"),)
    else:
        draw = Drawer(program, str(of.program), of.name, how)
        main = draw.picture(of.name, program.body)
        items, wires, parts = main.items, main.wires, draw.parts
        text = ((0, str(program.spec)), *draw.text, (draw.last, f"return {program.answer}"))
    done = Picture(
        of.name, "decoder", wires, (*first, *items, *last), (), (), text, status, good, tuple(notes)
    )
    return done, parts
