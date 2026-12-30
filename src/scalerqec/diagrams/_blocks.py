"""Diagrams of programs on blocks of a code, `scalerqec.Program`: one wire for each block, each operation as it was called, and the way of the logical operators through all of them.

A lattice surgery opens the code to which it joins its blocks, rounds of a scheme open the circuit for one check, and those of Steane and Knill the
program that they are.
"""

from __future__ import annotations

import inspect
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from ..language.shown import many
from ..logical import Block, Joined, LogicalQubit, Program, Step
from ..QEC.gadgets import Gadgets
from ..QEC.ldpc import CheckMatrices
from ..schemes import OnBlocks, named
from . import _code
from ._logicalq import NUMBERS
from ._model import Band, Cut, Flow, Frame, Item, Mark, Op, Picture, Wire

FEW = 4
"""A block with at most so many logical qubits has a wire for each of them, and otherwise one for all."""
STEPS = 200
"""Of a longer program only so many steps are drawn."""
WAYS = 12
"""So many logical operators are followed."""
MANY = 4
"""If more of them are multiplied, only their number is there."""
KETS = {"0": "|0⟩", "+": "|+⟩", "S": "|S⟩", "T": "|T⟩"}


def size(code: CheckMatrices) -> str:
    return f"⟦{code.n}, {len(code.logicals[0])}⟧"


def spelled(x: Any) -> str:
    """An argument, as one writes it in Python."""
    if isinstance(x, Block):
        return x.name
    if isinstance(x, LogicalQubit):
        return f"{x.block.name}[{x.index}]"
    if isinstance(x, CheckMatrices):
        return size(x)
    if isinstance(x, (Gadgets, OnBlocks)):
        return x.name
    if isinstance(x, tuple):
        return f"({', '.join(map(spelled, x))})"
    if isinstance(x, str):
        text = f'"{x}"'.replace("\n", "\\n")
    elif callable(x):
        text = getattr(x, "__name__", type(x).__name__)
    else:
        text = " ".join(str(x).split())
    return (
        text
        if len(text) <= 40
        else f"{text[:36]}…{text[-1:] if text[-1:] in ')]' + chr(34) else ''}"
    )


def said(step: Step) -> str:
    """The line of the program."""
    given = [spelled(x) for x in step.args]
    given += [f"{name}={spelled(x)}" for name, x in step.options.items() if x is not None]
    call = f"p.{step.name}({', '.join(given)})"
    return f"{made(step)} = {call}" if step.name == "block" else call


def factors(kinds: str, of: Sequence[Any]) -> str:
    """A product of logical operators: ``Z̄(a)·Z̄[3](b)``."""
    some = [x if isinstance(x, LogicalQubit) else LogicalQubit(x, 0) for x in of]
    return "·".join(
        f"{letter}̄" + f"[{x.index}]" * (x.block.k > 1) + f"({x.block.name})"
        for letter, x in zip(kinds, some, strict=True)
    )


def made(step: Step) -> str:
    """The name of the new block."""
    return next(iter(step.after.keys() - step.before.keys()))


def values(step: Step) -> dict[str, Any]:
    """The arguments by their names, with those that were not given."""
    signature = inspect.signature(getattr(Program, step.name))
    bound = signature.bind(None, *step.args, **step.options)
    bound.apply_defaults()
    return bound.arguments


# The way of the logical operators


@dataclass
class _Way:
    """An operator on all logical qubits whose value is known. `at` has it before each step.

    Attributes:
        now: What it is now.
        origins: Where its value comes from: the operators of new blocks, and for each outcome that is a part of it the number of the step. The keys number them.
        told: The step in which its value was measured, and nothing is left of it.
    """

    now: Any
    origins: dict[int, Any]
    at: dict[int, Any] = field(default_factory=dict)
    told: int = 0

    def times(self, other: _Way) -> None:
        """The product with another one: all that is known about both of them."""
        self.now = _product(self.now, other.now)
        both = self.origins | other.origins  # what is there twice cancels
        self.origins = {i: both[i] for i in sorted(self.origins.keys() ^ other.origins.keys())}
        for line, before in other.at.items():
            self.at[line] = _product(self.at[line], before) if line in self.at else before


def _product(a: Any, b: Any) -> Any:
    """Without its sign, which the outcomes tell."""
    found = a * b
    return found / found.sign


def _places(word: Any) -> list[int]:
    """Two numbers for each qubit: one for X, one for Z, and both for Y."""
    return [2 * q for q in word.pauli_indices("XY")] + [2 * q + 1 for q in word.pauli_indices("YZ")]


class Ways:
    """What the program knows about its logical qubits, step after step: the stabilizers of the circuit on perfect logical qubits, each with its past."""

    def __init__(self, steps: Sequence[Step], names: Names) -> None:
        import stim

        self.names, self.stim = names, stim
        self.k = max(
            (h.first + len(h.code.logicals[0]) for s in steps for h in s.after.values()), default=0
        )
        self.known = 0
        self.every: list[_Way] = []
        self.alive: list[_Way] = []
        for line, step in enumerate(steps, 1):
            for way in self.alive:
                way.at[line] = way.now
            if step.name == "block":
                self._begin(step)
            elif step.name == "check" and values(step)["product"] == "T":
                continue  # no product of Pauli operators
            elif step.name not in ("idle", "postselect"):
                for op in step.logical:
                    for group in op.target_groups():
                        self._through(op, group, line)

    def _begin(self, step: Step) -> None:
        """New logical qubits: those of an input keep whatever they are, and the others have a state with stabilizers."""
        new = step.after[made(step)]
        mine = range(new.first, new.first + len(new.code.logicals[0]))
        if values(step)["state"] is None:
            words = [self._word({q: letter}) for q in mine for letter in "XZ"]
        elif values(step)["state"] == "T":  # no product of Pauli operators has a value
            return
        else:
            simulator = self.stim.TableauSimulator()
            simulator.set_num_qubits(self.k)
            simulator.do(step.logical)
            words = [
                w
                for w in simulator.canonical_stabilizers()
                if any(q in mine for q in w.pauli_indices())
            ]
        for w in words:
            self._add(w, w)

    def _word(self, letters: dict[int, str]) -> Any:
        word = self.stim.PauliString(self.k)
        for q, letter in letters.items():
            word[q] = letter
        return word

    def _add(self, word: Any, origin: Any) -> None:
        way = _Way(word, {self.known: origin})
        self.known += 1
        self.every.append(way)
        self.alive.append(way)

    def _through(self, op: Any, group: Sequence[Any], line: int) -> None:
        """One gate or one measurement."""
        gate = self.stim.gate_data(op.name)
        if gate.is_unitary:
            for way in self.alive:
                way.now = way.now.after(self.stim.CircuitInstruction(op.name, group))
            return
        if op.name not in ("M", "MX", "MPP"):
            return
        if op.name == "MPP":
            word = self._word({t.value: t.pauli_type for t in group if not t.is_combiner})
        else:
            word = self._word({group[0].value: "X" if op.name == "MX" else "Z"})
        lost = [w for w in self.alive if not w.now.commutes(word)]
        if lost:
            first, *others = lost
            for way in others:  # the product of two that lose their value keeps it
                way.times(first)
            self.alive.remove(first)
            self.every.remove(first)
        if op.name == "MPP":
            same = solved([_places(w.now) for w in self.alive], _places(word))
            if not same:
                self._add(word, line)
                return
            way = _Way(self.stim.PauliString(self.k), {}, told=line)  # its value was known before
            for i in same:
                way.times(self.alive[i])
            if all(w.origins.keys() != way.origins.keys() or not w.told for w in self.every):
                self.every.append(way)
            return
        kept = list[_Way]()
        for way in self.alive:  # the qubit is gone, and its value is an outcome
            if way.now[group[0].value]:
                way.now = way.now.copy()
                way.now[group[0].value] = "I"
            same = solved([_places(w.now) for w in kept], _places(way.now))
            for i in same:
                way.times(kept[i])
            if way.now.weight:
                kept.append(way)
            else:
                way.told = line
        self.alive = kept

    def flows(self) -> tuple[tuple[Flow, ...], list[str], list[str]]:
        """The ways, how each one begins, and what it becomes."""
        found, starts, ends = list[Flow](), list[str](), list[str]()
        there = [
            w
            for w in self.every
            if self.names.drawable(w) and not (w.told and len(w.origins) > MANY)
        ]
        last = sorted(there, key=lambda w: w.told > 0)[:WAYS]  # what is left at the end comes first
        shown = [w for w in there if w in last]
        for i, way in enumerate(shown):
            begin = self._origin(way)
            end = f"the outcome in line {way.told}" if way.told else self.names.word(way.now)
            number = f"{NUMBERS[i]} " if len(shown) > 1 else ""
            starts.append(number + begin)
            ends.append(number + end)
            at = {n: (self.names.word(w), self.names.letters(w)) for n, w in way.at.items()}
            if not way.told:
                at[0] = end, self.names.letters(way.now)
            found.append(Flow(f"{number}{begin} ↦ {end}", at))
        return tuple(found), starts, ends

    def _origin(self, way: _Way) -> str:
        """What is known at first."""
        parts = [*way.origins.values()]
        if len(parts) > MANY:
            return f"product of {len(parts)} known ones"
        if len(parts) == 1 and isinstance(line := parts[0], int) and line + 1 in way.at:
            return f"{self.names.word(way.at[line + 1])} is the outcome in line {line}"
        return "·".join(
            f"the outcome in line {x}" if isinstance(x, int) else self.names.word(x) for x in parts
        )


class Names:
    """The wires of the blocks. A block with a few logical qubits has one for each of them."""

    def __init__(self, before: dict[str, Any], steps: Sequence[Step]) -> None:
        self.wires: list[Wire] = []
        self.on: dict[tuple[str, int], tuple[str, ...]] = {}
        self.at: dict[int, tuple[str, str]] = {}
        """For each logical qubit its wire, and how one writes it: ``a`` or ``[2](a)``."""
        self.bands: list[Band] = []
        for name, held in before.items():
            self._add(name, held, True)
        for step in steps:
            for name in step.after.keys() - step.before.keys():
                self._add(name, step.after[name], values(step).get("state", "") is None)

    def _add(self, name: str, held: Any, there: bool) -> None:
        k = len(held.code.logicals[0])
        own = [name] if k == 1 or k > FEW else [f"{name}:{i}" for i in range(k)]
        for i in range(k):
            wire = own[i] if len(own) > 1 else name
            self.at[held.first + i] = wire, f"[{i}]({name})" if k > 1 else f"({name})"
        if (name, k) in self.on:
            return
        self.on[name, k] = tuple(own)
        kind = size(held.code)
        for i, wire in enumerate(own):
            label = f"{name} : {kind}" if len(own) == 1 else f"{name}[{i}]"
            self.wires.append(Wire(wire, label, "block", there, f"the block {name} : {kind}"))
        if len(own) > 1:
            self.bands.append(Band(f"{name} : {kind}", tuple(own), f"the block {name} : {kind}"))

    def of(self, name: str, held: Any) -> tuple[str, ...]:
        """The wires of a block."""
        return self.on[name, len(held.code.logicals[0])]

    def qubit(self, x: LogicalQubit, there: dict[str, Any]) -> str:
        own = self.of(x.block.name, there[x.block.name])
        return own[x.index] if len(own) > 1 else own[0]

    def drawable(self, way: _Way) -> bool:
        """Whether each logical qubit of this operator has a wire of its own."""
        words = [way.now, *way.at.values()]
        wires = [self.at[q][0] for w in words for q in w.pauli_indices()]
        shared = {w for (_, k), own in self.on.items() if k > FEW for w in own}
        return not shared & {*wires}

    def word(self, w: Any) -> str:
        """An operator on logical qubits: ``X̄(a)·X̄(b)``."""
        parts = ["XYZ"[w[q] - 1] + "̄" + self.at[q][1] for q in w.pauli_indices()]
        return "·".join(parts) or "1"

    def letters(self, w: Any) -> dict[str, str]:
        return {self.at[q][0]: "XYZ"[w[q] - 1] for q in w.pauli_indices()}


# The steps


class Steps:
    """The picture of these steps, and what its boxes open."""

    def __init__(self, before: dict[str, Any], steps: Sequence[Step], scheme: Any) -> None:
        self.names, self.scheme = Names(before, steps), scheme
        self.gadgets: dict[str, tuple[Gadgets, str, int]] = {}
        self.rounds: dict[str, tuple[Step, Sequence[Step]]] = {}
        self.joined: dict[str, Joined] = {}
        self.steps = steps

    def items(self) -> Iterator[Item]:
        """The steps in order. Those with the same tag are in one frame."""
        inside, tag = list[Item](), ""
        for line, step in enumerate(self.steps, 1):
            if step.tag != tag:
                if inside:
                    yield Frame("program", tag, tuple(inside))
                inside, tag = [], step.tag
            ops = [*getattr(self, f"_{step.name}")(step, values(step), line)]
            if tag:
                inside += ops
            else:
                yield from ops
        if inside:
            yield Frame("program", tag, tuple(inside))

    def _wires(self, step: Step, blocks: Iterable[Block] = ()) -> list[str]:
        """The wires of these blocks, or of all."""
        some = [b.name for b in blocks] or [*step.before]
        there = {**step.after, **step.before}
        return [w for name in some for w in self.names.of(name, there[name])]

    def _block(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        name, state = made(step), given["state"]
        for w in self.names.of(name, step.after[name]) if state is not None else ():
            box = Mark(w, "box", KETS.get(state, "product state"))
            yield Op("prepare", (box,), "", said(step), line)

    def _idle(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        rounds, which = given["rounds"], given["checks"]
        scheme = self.scheme if given["scheme"] is None else named(given["scheme"])
        text = many(rounds, "round")
        if which != "XZ":
            text += {"unknown": ": new checks"}.get(which, f": {which} checks")
        if scheme.name != "standard":
            text += f", {scheme.name}"
        blocks = [b.name for b in given["blocks"]] or [*step.before]
        if isinstance(scheme, OnBlocks):
            count = len(step.inside) // rounds
            opens = f"round {scheme.name} {', '.join(blocks)}"
            self.rounds.setdefault(opens, (step, step.inside[:count]))
            marks = (Mark(w, "box", text) for n in blocks for w in self.names.of(n, step.before[n]))
            yield Op("program", tuple(marks), "", said(step), line, opens)
            return
        for name in blocks:
            opens = self._gadget(scheme, step.before[name].code)
            marks = (Mark(w, "box", text) for w in self.names.of(name, step.before[name]))
            yield Op("program", tuple(marks), "", said(step), line, opens)

    def _gadget(self, scheme: Gadgets, code: CheckMatrices) -> str:
        """The name of the picture for the largest check of a code."""
        kind = "XZ" if scheme.x is None and scheme.both is not None else "X"
        rows = code.hx if len(code.hx) else code.hz
        weight = int(max((row.sum() for row in rows), default=0))
        return self.gadget(scheme, kind if len(code.hx) else "Z", weight)

    def gadget(self, scheme: Gadgets, kind: str, weight: int) -> str:
        name = f"{scheme.name} {kind}{weight}"
        self.gadgets.setdefault(name, (scheme, kind, weight))
        return name

    def _pairs(self, step: Step, given: dict[str, Any], line: int, signs: str) -> Iterator[Op]:
        blocks = [x for x in step.args if isinstance(x, Block)]
        blocks += [x for x in step.options.values() if isinstance(x, Block)]
        kind = "dot" if signs[0] == "•" else signs[0], "dot" if signs[1] == "•" else signs[1]
        for a, b in zip(blocks[::2], blocks[1::2], strict=True):
            for on in zip(self._wires(step, [a]), self._wires(step, [b]), strict=True):
                yield Op("gate", tuple(map(Mark, on, kind)), "", said(step), line)

    def _cx(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._pairs(step, given, line, "•⊕")

    def _cz(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._pairs(step, given, line, "••")

    def _swap(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._pairs(step, given, line, "××")

    def _boxes(self, step: Step, given: dict[str, Any], line: int, text: str) -> Iterator[Op]:
        for w in self._wires(step, [given["block"]]):
            yield Op("gate", (Mark(w, "box", text),), "", said(step), line)

    def _h(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._boxes(step, given, line, "H")

    def _s(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._boxes(step, given, line, "S")

    def _turn(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._boxes(step, given, line, "turn")

    def _grow(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        return self._boxes(step, given, line, f"grow to {size(given['code'])}")

    def _apply(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Item]:
        """The gates that these gates on data qubits are for the logical qubits."""
        from ._logicalq import _DOTS

        ops = list[Item]()
        for op in step.logical:
            for group in op.target_groups():
                on = [self.names.at[t.value][0] for t in group]
                signs = _DOTS.get(op.name, ("box",) * len(on))
                words = ["" if op.name in _DOTS else op.name] * len(on)
                ops.append(Op("gate", tuple(map(Mark, on, signs, words)), "", said(step), line))
        wires = self._wires(step, given["blocks"])
        if (
            not ops
            or len(ops) > 12
            or len({*wires}) < sum(len(b.code.logicals[0]) for b in given["blocks"])
        ):
            yield Op("gate", tuple(Mark(w, "box", "gates") for w in wires), "", said(step), line)
        else:
            yield Frame("program", "apply", tuple(ops), (), line)

    def _surgery(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        for one in step.joined:
            name = f"joined {one.kind * len(one.factors)} {', '.join(one.blocks)}"
            self.joined.setdefault(name, one)
            marks = [Mark(self.names.qubit(x, step.before), one.kind) for x in one.factors]
            product = factors(one.kind * len(marks), one.factors)
            text = many(given["rounds"], "round")
            if any(x.block.k > FEW for x in one.factors):
                text = f"{product}, {text}"
            yield Op(
                "measure", tuple(marks), text, said(step), line, name, of=tuple(product.split("·"))
            )

    def _check(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        scheme, times = named(given["scheme"]), given["times"]
        assert isinstance(scheme, Gadgets)  # `Program.check` takes no others
        kind = "Z" if {*given["product"]} == {"Z"} else "X"
        opens = self.gadget(scheme, kind, step.weight)
        marks = list[Mark]()
        for letter, x in zip(given["product"], given["factors"], strict=True):
            x = x if isinstance(x, LogicalQubit) else LogicalQubit(x, 0)
            wire = self.names.qubit(x, step.before)
            marks.append(Mark(wire, "box", "(X+Y)/√2") if letter == "T" else Mark(wire, letter))
        text = scheme.name + f" × {times}" * (times > 1)
        product = "" if given["product"] == "T" else factors(given["product"], given["factors"])
        if any(w.block.k > FEW for w in given["factors"] if isinstance(w, LogicalQubit)):
            text = f"{product}, {text}"
        yield Op(
            "measure", tuple(marks), text, said(step), line, opens, of=tuple(product.split("·"))
        )

    def _measure(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        basis, name = given["basis"], given["block"].name
        for w in self._wires(step, [given["block"]]):
            own = (f"{basis}̄({name})",)
            text = "detector" * given["detect"]
            yield Op("measure", (Mark(w, basis),), text, said(step), line, of=own, ends=True)

    def _postselect(self, step: Step, given: dict[str, Any], line: int) -> Iterator[Op]:
        what = given["what"] or ("detectors", "outcomes")
        words = {
            "detectors": "any detector fires",
            "outcomes": "any outcome is −1",
            "end": "any check is −1 at the end",
        }
        parts = [words.get(x, f"“{x}” fires") if isinstance(x, str) else spelled(x) for x in what]
        wires = self._wires(step) or [w.name for w in self.names.wires[:1]]
        text = f"discard if {' or '.join(parts)}"
        yield Op("stop", (Mark(wires[0], "box", text),), "", said(step), line)


def lines(steps: Sequence[Step]) -> Iterator[tuple[int, str]]:
    """The program as a text."""
    tag = ""
    for number, step in enumerate(steps, 1):
        if step.tag != tag:
            tag = step.tag
            if tag:
                yield 0, f"with p.tagged({spelled(tag)}):"
        yield number, "    " * bool(tag) + said(step)


def observables(of: Program) -> list[str]:
    """What each observable of the circuit compares."""
    import re

    def bars(text: str) -> str:
        text = re.sub(r"\(X\+Y\)_(\w+)", r"(X̄(\1) + Ȳ(\1))/√2", text)
        text = re.sub(r"\b([XYZ])_([^*\s\[]+)(\[\d+\])?", r"\1̄\3(\2)", text)
        return text.replace("*", "·")

    tests, compares = list[str](), list[int]()
    for i, flow in enumerate(of.flows()):
        before, after = bars(flow).split(" -> ")
        if (before, after) == ("1", "1"):
            compares.append(i)
        else:
            tests.append(f"L{i} tests {before} ↦ {after}")
    if len(tests) > MANY:
        tests = [*tests[: MANY - 1], f"and {len(tests) - MANY + 1} more"]
    some = ", ".join(f"L{i}" for i in compares[:MANY]) + ", …" * (len(compares) > MANY)
    return [f"{some} compare{'s' * (len(compares) == 1)} outcomes"] * bool(compares) + tests


def picture(
    steps: Sequence[Step], title: str, scheme: Any, before: Any = None, notes: Sequence[str] = ()
) -> tuple[Picture, Steps]:
    """The diagram of these steps, and what its boxes open."""
    if left := max(0, len(steps) - STEPS):
        notes = [f"Here are the first {STEPS} of {len(steps)} steps", *notes]
    steps = steps[:STEPS]
    made_ = Steps(before or {}, steps, scheme)
    items = [*made_.items()]
    flows, starts, ends = Ways(steps, made_.names).flows() if before is None else ((), [], [])
    if flows and not left:
        names = tuple(f.name for f in flows)
        note = "computed from the stabilizers of the program on perfect logical qubits"
        items = [
            Cut(tuple(starts), "starts", "", note, names),
            *items,
            Cut(tuple(ends), "ends", "", note, names),
        ]
    else:
        flows = ()
    return Picture(
        title,
        "program",
        tuple(made_.names.wires),
        tuple(items),
        tuple(made_.names.bands),
        flows,
        tuple(lines(steps)),
        notes=tuple(notes),
        language="python",
    ), made_


def _shape(of: Joined) -> _code.Shape:
    shape = _code.of_matrices(of.code)
    if of.places is None:
        return shape
    return replace(shape, places=tuple((float(x), float(y)) for x, y in of.places), flat=True)


def joining(of: Joined, block: str = "joined") -> tuple[_code.Drawing, list[_code.Panel]]:
    """The code of a surgery, with the operators of the blocks and the checks whose product is their product."""
    shape = _shape(of)
    names = " and ".join(of.blocks)
    product = factors(of.kind * len(of.factors), of.factors)
    title = f"{names}, joined for {product}"
    drawing = _code.Drawing(shape, title, block=block)
    rows = of.code.hx if of.kind == "X" else of.code.hz
    first = 0 if of.kind == "X" else len(of.code.hx)
    letters, at = dict[int, str](), 0
    for row in of.operators:
        letters |= {at + int(q): of.kind for q in row.nonzero()[0]}
        at += len(row)
    which = solved([[int(q) for q in row.nonzero()[0]] for row in rows], letters)
    extra = [f"{block}[{q}]" for q in range(at, shape.n)]
    new = ", ".join(extra if len(extra) < 5 else [*extra[:2], "…", extra[-1]])
    panels = [
        _code.Panel(
            f"{len(drawing.checks)} checks in each round",
            name="checks",
            says=(f"New between the blocks: {new}",),
        ),
        _code.Panel(
            f"{product} is the product of {many(len(which), 'check')}",
            letters,
            lit=frozenset(first + i for i in which),
            says=("the brown ones. So their values tell the outcome",),
            name="product",
        ),
    ]
    return drawing, panels


def places(of: Program) -> dict[str, tuple[float, float]] | None:
    """Where the qubits of the circuit stand, if a surgery says how its blocks stand beside each other. None if there is only one block."""
    parts = [(mine.tolist(), where) for mine, where in of._drawn().values() if len(mine)]
    if len(parts) < 2:
        return None
    at = dict[int, tuple[float, float]]()

    def put(qubits: Sequence[int], where: Any) -> None:
        """More qubits. Those that have a place already say how the others are turned and moved."""
        new, there = np.asarray(where, float), [i for i, q in enumerate(qubits) if q in at]
        if there:
            ones = np.column_stack([new, np.ones(len(new))])
            goal = np.array([at[qubits[i]] for i in there])
            how, *_ = np.linalg.lstsq(ones[there], goal, rcond=None)
            new = ones @ how
            if len(there) < 3 or np.abs(new[there] - goal).max() > 1e-6:
                return
        elif at:
            old = np.array([*at.values()])
            new = new - new.min(axis=0) + [old[:, 0].max() + 2, old[:, 1].min()]
        taken = {(round(x, 3), round(y, 3)) for x, y in at.values()}
        for q, (x, y) in zip(qubits, new.tolist(), strict=True):
            while q not in at and (round(x, 3), round(y, 3)) in taken:
                x, y = x + 0.2, y + 0.2  # a check that the other code has not
            at.setdefault(q, (x, y))

    for one in (one for step in of.steps for one in step.joined):
        shape = _shape(one)
        found = shape.stand()
        if not found.local or found.around:
            continue
        data = one.qubits[: shape.n].tolist()
        put(data, found.at)
        if data[-1] not in at:
            continue
        old = {q for mine, _ in parts for q in mine if q not in one.qubits[shape.n :]}
        for q, check in zip(one.qubits[shape.n :].tolist(), shape.checks, strict=True):
            if q not in at and q not in old:  # in the middle of its check
                where = np.mean([at[data[i]] for i in check], axis=0)
                at[q] = float(where[0]), float(where[1])
    if not at:
        return {}
    for mine, where in parts:
        put(mine, where)
    return {str(q): p for q, p in at.items()}


def solved(rows: Sequence[Iterable[int]], wanted: Iterable[int]) -> list[int]:
    """The rows whose sum is this one. Without such rows the list is empty."""
    found: dict[int, tuple[int, int]] = {}

    def less(vector: int, used: int) -> tuple[int, int]:
        while vector and (top := vector.bit_length()) in found:
            vector, used = vector ^ found[top][0], used ^ found[top][1]
        return vector, used

    for i, row in enumerate(rows):
        vector, used = less(sum(1 << q for q in row), 1 << i)
        if vector:
            found[vector.bit_length()] = vector, used
    left, used = less(sum(1 << q for q in wanted), 0)
    return [] if left else [i for i in range(len(rows)) if used >> i & 1]


def used(step: Step, scheme: Any) -> Any:
    """The scheme of these rounds."""
    own = values(step)["scheme"]
    return scheme if own is None else named(own)


def gadget(scheme: Gadgets, kind: str, weight: int) -> tuple[Any, dict[str, str], list[str]]:
    """The circuit with which a scheme measures a check, the names of its qubits, and what its outcomes say."""
    import stim

    of = scheme.gadget(kind, weight)
    circuit = stim.Circuit()
    for name, targets in of.steps:
        circuit.append(name, targets)
    count = circuit.num_measurements
    for some in of.flags:
        told = [stim.target_rec(i - count) for i in some]
        circuit.append(stim.CircuitInstruction("DETECTOR", told, tag="flag"))
    names = {str(q): f"data {q}" for q in range(weight)}
    names |= {str(weight + i): f"ancilla {i}" for i in range(of.ancillas)}
    notes = [
        f"{'·'.join(f'{letter}{q}' for q in range(weight))} is the product of the outcomes {', '.join(f'm[{i}]' for i in some)}"
        for letter, some in zip(kind, of.reads, strict=True)
    ]
    if of.flags:
        notes.append(f"{many(len(of.flags), 'flag')}: a sum of outcomes that is 0 without an error")
    if of.frames:
        which = ", ".join(f"m[{i}]" for i, _ in of.frames)
        notes.append(f"With the outcome 1, {which} says that a Pauli operator has hit the data")
    return circuit, names, notes


__all__ = ["Steps", "gadget", "joining", "observables", "picture", "places", "solved", "used"]
