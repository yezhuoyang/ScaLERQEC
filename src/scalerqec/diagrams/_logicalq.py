"""Diagrams of LogicalQ programs: one wire for each qubit, and the promises on it."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from typing import Any

from ..logicalq import _algebra as algebra
from ..logicalq import _meaning as m
from ..logicalq import _proof as derivations
from ..logicalq._program import Program
from ..logicalq._syntax import Flow as Said
from ._model import Band, Cut, Flow, Frame, Item, Mark, Op, Picture, Wire, state

NUMBERS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
_DOTS = {"CX": ("dot", "⊕"), "CY": ("dot", "Y"), "CZ": ("dot", "dot"), "SWAP": ("×", "×")}
_CALLED = 12
"""A program that is called is drawn with all its steps if it has at most so many. Otherwise it is one box."""


def _register(name: str) -> str:
    return name.split("[", maxsplit=1)[0]


class Names:
    """The wires of a program: its qubits, and one wire for each name of results."""

    def __init__(self, made: m.Meaning) -> None:
        self.made = made
        self.qubits = list(made.qubits)
        self.bits = list(dict.fromkeys(_register(x) for x in made.results if x))
        self.counts = [x for x in made.counts if x not in self.bits]

    def of(self, sums: algebra.Condition) -> list[str]:
        """The wires of the results in a condition."""
        if isinstance(sums, algebra.Sum):
            names = [self.made.results[i] for i in algebra.bits(sums.of)]
            return list(dict.fromkeys(_register(x) for x in names if x))
        parts = [getattr(sums, k, None) for k in ("of", "left", "right")]
        return list(dict.fromkeys(w for x in parts if x is not None for w in self.of(x)))

    def letters(self, word: algebra.Word) -> dict[str, str]:
        """The letter of an operator on each wire."""
        return {self.qubits[q]: word.letter(q) for q in algebra.bits(word.qubits)}

    def wires(self) -> tuple[Wire, ...]:
        inputs = {q for of in self.made.inputs.values() if isinstance(of, tuple) for q in of}
        every = [Wire(name, name, "qubit", q in inputs) for q, name in enumerate(self.qubits)]
        return (*every, *(Wire(x, x, "bit", False) for x in (*self.bits, *self.counts)))

    def bands(self, typed: Iterable[Any]) -> tuple[Band, ...]:
        """The qubits of each register that has more than one."""
        types = {name: str(t.type) for t in typed for name in t.names}
        found: dict[str, list[str]] = {}
        for x in self.qubits:
            found.setdefault(_register(x), []).append(x)
        return tuple(
            Band(f"{name} : {types.get(name, '𝒬')}", tuple(own), types.get(name, ""))
            for name, own in found.items()
            if len(own) > 1
        )


def steps(names: Names, rows: Sequence[m.Row], first: int = 1) -> Iterator[Item]:
    """The items of these lines. The lines of branches go on with the numbers."""
    number = first
    for row in rows:
        if isinstance(row, m.Fork):
            reads = tuple(names.of(row.condition))
            yes = tuple(steps(names, row.yes, number + 1))
            yield Frame("if", row.text, yes, reads, number)
            if row.no:
                yield Frame(
                    "else", "else", tuple(steps(names, row.no, number + 1 + count(row.yes))), reads
                )
            number += 1 + count((*row.yes, *row.no))
            continue
        # a line such as M(X(b)) gives its result no name. In another branch the result with this number can have one
        named = bool(row.called) or "←" in row.text
        ops = [*commands(names, row.commands, row.first, number, row.text, named)]
        if row.adds:
            name = row.text.partition("←")[0].strip()
            ops.append(Op("set", (Mark(name, "+"),), f"+{row.adds}", row.text, number))
        if row.called and len(ops) > _CALLED:
            on = list(dict.fromkeys(x.wire for op in ops if isinstance(op, Op) for x in op.marks))
            qubits = [w for w in on if w in names.qubits]
            bits = [w for w in on if w not in names.qubits]
            head = row.text.partition("←")[2].partition("(")[0].strip() or row.text
            marks = (*(Mark(w, "box", head) for w in qubits), *(Mark(w, "bit", w) for w in bits))
            yield Op("program", marks, "", row.text, number)
        elif row.called and len(ops) > 1:
            yield Frame("program", row.text, tuple(ops), (), number)
        else:
            yield from ops
        number += 1


def count(rows: Sequence[m.Row]) -> int:
    """How many numbers these lines have."""
    return sum(1 + count((*r.yes, *r.no)) if isinstance(r, m.Fork) else 1 for r in rows)


def commands(
    names: Names,
    of: Sequence[m.Command],
    first: int,
    line: int,
    says: str,
    named: bool = True,
) -> Iterator[Op]:
    """What each command does on its wires. `first` is the number of the first result, and they are `named` if the line gives them names."""
    at = first
    for c in of:
        if isinstance(c, m.Gate):
            on = [names.qubits[q] for q in c.qubits]
            signs = _DOTS.get(c.name)
            yield Op(
                "gate",
                tuple(map(Mark, on, signs)) if signs else tuple(Mark(w, "box", c.name) for w in on),
                "",
                says,
                line,
            )
        elif isinstance(c, m.Prepare | m.Plus):
            ket = "|0⟩" if isinstance(c, m.Prepare) else "|+⟩"
            yield Op("prepare", (Mark(names.qubits[c.qubit], "box", ket),), "", says, line)
        elif isinstance(c, m.Measure):
            letters = [Mark(w, x) for w, x in names.letters(c.word).items()]
            result = names.made.results[at] if named and at < len(names.made.results) else ""
            if result:
                letters.append(Mark(_register(result), "bit", result))
            yield Op("measure", tuple(letters), "", says, line)
        elif isinstance(c, m.Pauli):
            marks = [Mark(w, x) for w, x in names.letters(c.word).items()]
            yield Op(
                "pauli", (*marks, *(Mark(w, "dot") for w in names.of(c.condition))), "", says, line
            )
        elif isinstance(c, m.Abort):
            yield Op("stop", (Mark(names.qubits[0], "box", "discard"),), "", says, line)
        elif isinstance(c, m.Decide):
            for body, front in ((c.yes, ""), (c.no, "not ")):
                for op in commands(names, body, at, line, says):
                    dots = {Mark(w, "dot"): None for w in names.of(c.condition)}
                    dots = {x: None for x in dots if x not in op.marks}
                    yield Op(op.kind, (*op.marks, *dots), f"{front}{op.text}".strip(), says, line)
        elif isinstance(c, m.Again):
            yield Op(
                "program", tuple(Mark(w, "box", "again") for w in names.qubits), "", says, line
            )
        at += c.size


def side(text: str, before: bool) -> str:
    """One side of ``1 ↦ (−1)^d[0]`` in words that say something about the state: ``d[0] = 0``."""
    if text == "1":
        return "any state" if before else "1"
    if text.startswith("(−1)^") and "·" not in text:
        what = text.removeprefix("(−1)^")
        if what[:1] == "(" and what[-1:] == ")":
            what = what[1:-1]
        return f"{what} = 0"
    return text


def promises(flows: Sequence[Said]) -> tuple[list[str], list[str]]:
    """The two sides of the specification. Lines with one number belong together."""
    before, after = list[str](), list[str]()
    for i, flow in enumerate(flows):
        over = f" | {', '.join(map(str, flow.over))}" if flow.over else ""
        front = f"{NUMBERS[i]} " if len(flows) > 1 and i < len(NUMBERS) else ""
        before.append(front + side(str(flow.before), True))
        after.append(front + side(str(flow.after), False) + over)
    return before, after


def flows(of: Program, names: Names) -> Iterator[Flow]:
    """The way of each operator of the specification through the lines, as in the proof."""
    proof = of.proof
    if not of.definition.flows:
        return
    for said, trees in zip(proof.of.instances, proof.derivations[0], strict=False):
        found = next((d for _, d in derivations.leaves(trees)), None)
        if not isinstance(found, derivations.Derivation) or found.wrong:
            continue
        at = {n: held(names, step.before) for n, step in enumerate(in_order(found.steps), 1)}
        at[0] = held(names, found.after)
        yield Flow(f"{said.before} ↦ {said.after}", at)


def in_order(rows: Sequence[derivations.Step]) -> Iterator[derivations.Step]:
    """The steps of a derivation, also those inside an ``if``, in the order of their lines."""
    for step in rows:
        yield step
        if isinstance(step.row, m.Fork):
            yield from in_order(step.yes)
            yield from in_order(step.no)


def held(names: Names, a: algebra.Assertion) -> tuple[str, Mapping[str, str]]:
    """An assertion as people read it, and the letters that it has on the wires."""
    word = a.word if isinstance(a, algebra.Is) else None
    return names.made.shown(a), names.letters(word) if word else {}


def lines(rows: Sequence[m.Row], number: int = 1, front: str = "") -> Iterator[tuple[int, str]]:
    """The program line by line, as the wires show it."""
    for row in rows:
        if isinstance(row, m.Fork):
            yield number, f"{front}{row.text} {{"
            yield from lines(row.yes, number + 1, front + "  ")
            number += 1 + count(row.yes)
            if row.no:
                yield 0, f"{front}}} else {{"
                yield from lines(row.no, number, front + "  ")
                number += count(row.no)
            yield 0, f"{front}}}"
        else:
            yield number, front + row.text
            number += 1


def picture(of: Program, most: int = 10**9) -> Picture:
    """The diagram of a program. With more qubits than ``most``, it does not have the way of each operator.

    Raises:
        ValueError: If a number of the program is still open, such as ``n : ℕ``.
    """
    made = of.cases[0]
    names = Names(made)
    definition = of.definition
    before, after = promises(definition.flows)
    status = of.proof.status
    how = state(status)
    good = how == "proved"
    wires = names.wires()
    ways = tuple(flows(of, names)) if sum(w.kind == "qubit" for w in wires) <= most else ()
    there = [f"{f.before} ↦ {f.after}" for f in definition.flows]
    named = tuple(x if any(w.name == x for w in ways) else "" for x in there)
    items: list[Item] = [Cut(tuple(before), "before", "given", flows=named)] if before else []
    items += steps(names, made.own)
    if after:
        items.append(Cut(tuple(after), "after", how, status.text, named))
    return Picture(
        of.name,
        "program",
        wires,
        tuple(items),
        names.bands((*definition.parameters, *definition.results)),
        ways,
        ((0, definition.signature), *lines(made.own)),
        status.text,
        good,
    )
