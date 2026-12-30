"""Writes the text of a program as a tree in Lean (`Source.lean`), with the names of its bits and without any condition.

`Source.program` reads this tree. So a test can ask whether the theorem about texts is about the same circuits as the proofs.
"""

from collections.abc import Callable, Mapping, Sequence
from itertools import pairwise

from scalerqec.language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Unary,
    Within,
)
from scalerqec.logicalq import _meaning as meaning
from scalerqec.logicalq import _statement as statement
from scalerqec.logicalq._algebra import FALSE, TRUE, Sum
from scalerqec.logicalq._meaning import (
    Bits,
    Gate,
    Pauli,
    Plus,
    Prepare,
    Qubits,
    is_bit,
    part_name,
)
from scalerqec.logicalq._syntax import If, Return, Stop

JOINED = {"∧": "and", "∨": "or", "⊕": "xor", "=": "eq", "≠": "ne"}


class Labels(dict):
    """The same names, but each bit is a number of its own. `text` has its name."""

    def __init__(self, names: Mapping[str, object]) -> None:
        super().__init__(names)
        self.text: list[str] = []
        for key, value in names.items():
            if is_bit(value):
                self[key] = self.new(key)
            elif isinstance(value, Bits):
                parts = [self.new(part_name(key, i, value)) for i in range(len(value))]
                self[key] = Bits(parts, value.columns)

    def new(self, text: str) -> Sum:
        self.text.append(text)
        return Sum(1 << len(self.text) - 1)

    def of(self, e: Expression) -> list[str]:
        """The names of the bits that `e` stands for."""
        value = meaning.look(e, self)
        return [
            self.text[b.of.bit_length() - 1]
            for b in (value if isinstance(value, Bits) else [value])
        ]


def quoted(name: str) -> str:
    return f'"{name}"'


class Tree(meaning._Builder):
    """Reads the program once more. `out` are the steps in Lean, each one without the next one."""

    def __init__(self, library, n: int) -> None:
        super().__init__(library)
        self.n, self.out, self.ended = n, list[str](), dict[str, object]()

    def inside(self, run: Callable[[], object]) -> tuple[object, str]:
        """The steps that this makes, in a list of their own."""
        before, self.out = self.out, []
        got = run()
        some, self.out = self.out, before
        return got, chain(some)

    def expression(self, e: Expression, names: Mapping[str, object]) -> str:
        labels = Labels(names)

        def go(e: Expression) -> str:
            if isinstance(e, Within):
                bits = labels.of(e.of.arguments[0])
                # which bits take part: the operator of the code, for bits that are 0 except for one
                some = Bits(Sum(1 << i) for i in range(len(bits)))
                total = meaning.with_codes(
                    Within(e.code, Apply(e.of.head, (Name("m"), *e.of.arguments[1:]))),
                    {**names, "m": some},
                    lambda t: self.kind(t, names)[1],
                )
                minus = not isinstance(total, Sum)
                mask = total.of.of if minus else total.of
                parts = [f"(.name {quoted(b)})" for i, b in enumerate(bits) if mask >> i & 1]
                text = join("xor", parts) if parts else "(.const false)"
                return f"(.not {text})" if minus else text
            if isinstance(e, (Name, Index)):
                (name,) = labels.of(e)
                return f"(.name {quoted(name)})"
            if isinstance(e, Unary) and e.sign == "¬":
                return f"(.not {go(e.of)})"
            if isinstance(e, Binary) and e.sign in "∧∨⊕":
                return join(JOINED[e.sign], [go(p) for p in e.parts])
            if (
                isinstance(e, Binary)
                and e.sign in "=≠"
                and any(meaning.measured(p, names) for p in e.parts)
            ):
                return join(
                    "and", [join(JOINED[e.sign], [go(a), go(b)]) for a, b in pairwise(e.parts)]
                )
            value = self.bit(e, names)
            assert value in (TRUE, FALSE)  # about numbers
            return f"(.const {str(value == TRUE).lower()})"

        return go(e)

    def body(self, steps, names, first, inside):
        rows = super().body(steps, names, first, inside)
        self.ended = names
        return rows

    def step(self, step, names, first, inside):
        if isinstance(step, If):
            condition = self.expression(step.condition, names)
            keep, blocks = ([*self.made.qubits], [*self.made.results]), list[str]()
            number = self.bit(step.condition, names) in (TRUE, FALSE)
            for block in (step.yes, step.no):
                blocks.append(
                    self.inside(lambda b=block: self.body(b, dict(names), first, inside))[1]
                )
                if number or block is step.no:  # only one of the blocks is a part of the program
                    self.made.qubits[:], self.made.results[:] = keep
            rows = self.inside(lambda: list(super(Tree, self).step(step, names, first, inside)))[0]
            self.out.append(f".decide {condition} ({blocks[0]}) ({blocks[1]})")
            yield from rows
            return
        if isinstance(step, Stop) and step.word == "abort":
            self.out.append(".abort")
        yield from super().step(step, names, first, inside)

    def gates(self, commands: Sequence[object]) -> None:
        """Commands without a condition"""
        for c in commands:
            if isinstance(c, Plus):
                self.gates(c.parts)
            elif isinstance(c, Prepare):
                self.out.append(f".zero {c.qubit}")
            else:
                assert isinstance(c, Gate) or isinstance(c, Pauli) and c.condition == TRUE
                self.out.append(f".gate ({statement.command(c, 0, self.n)})")

    def bind(self, given, value, place, names, first, inside):
        before = dict(names)
        call = None if isinstance(value, str) else self.called(value)
        measured = isinstance(value, Apply) and str(value.head) == "M"
        moved = isinstance(names.get(str(value)), Qubits)  # a qubit gets another name
        said = isinstance(value, str) or call or measured or moved
        text = None if said else self.expression(value, names)
        row, _ = self.inside(
            lambda: super(Tree, self).bind(given, value, place, names, first, inside)
        )
        target = row.text.split(" ← ")[0]
        if moved:
            pass  # in Lean the qubits are numbers
        elif isinstance(value, str):
            self.gates(row.commands)
        elif measured:
            self.out.append(
                f".measure (some {quoted(target)}) {statement.word(row.commands[0].word, self.n)}"
            )
        elif call is None:
            self.out.append(f".bit {quoted(target)} {text}")
        else:
            self.found(
                call,
                before,
                target.split(", ") if "[" not in target else whole_names(target),
                names,
            )
        return row

    def do(self, e, names, first, inside):
        before = dict(names)
        made, _ = self.inside(lambda: super(Tree, self).do(e, names, first, inside))
        power = isinstance(e, Binary) and e.sign == "^" and len(e.parts) == 2
        if power:
            for c in made:
                self.out.append(
                    f".pauli {statement.word(c.word, self.n)} {self.expression(e.parts[1], before)}"
                )
        elif (call := self.called(e)) is not None:
            self.found(call, before, None, names)
        elif isinstance(e, Apply) and str(e.head) == "M":
            self.out.append(f".measure none {statement.word(made[0].word, self.n)}")
        else:
            self.gates(made)
        return made

    def call(self, e, names, first, inside):
        got, self.inner = self.inside(lambda: super(Tree, self).call(e, names, first, inside))
        self.named = self.ended
        return got

    def found(self, call, before, targets, names) -> None:
        """A program with its own names. Which ones it gets, and what it gives back."""
        definition, own = self.library[str(call.head)].definition, self.named
        typed = [(name, t.type) for t in definition.parameters for name in t.names]
        given, new, labels = [], [], Labels(before)
        for (name, t), a in zip(typed, call.arguments):
            if t.name != "𝔹":
                continue
            if isinstance(a, (Name, Index)):
                outer = [f"(.name {quoted(b)})" for b in labels.of(a)]
            else:
                outer = [self.expression(a, before)]
            size = Bits(
                [FALSE] * len(outer),
                meaning.columns(t, {n: v for n, v in own.items() if type(v) is int}),
            )
            inner_names = [part_name(name, i, size) for i in range(len(outer))]
            given += [f"({quoted(i)}, {o})" for i, o in zip(inner_names, outer)]
        if targets is not None:
            for target, e in zip(targets, returned(definition)):
                value = names[target]
                if not (is_bit(value) or isinstance(value, Bits)):
                    continue
                outer = (
                    [part_name(target, i, value) for i in range(len(value))]
                    if isinstance(value, Bits)
                    else [target]
                )
                new += [
                    f"({quoted(o)}, .name {quoted(i)})"
                    for o, i in zip(outer, Labels(own).of(e), strict=True)
                ]
        self.out.append(f".call [{', '.join(given)}] ({self.inner}) [{', '.join(new)}]")


def whole_names(text: str) -> list[str]:
    """``a, b[0, 1]`` as two names"""
    found, depth = [""], 0
    for c in text:
        depth += (c == "[") - (c == "]")
        if c == "," and not depth:
            found.append("")
        else:
            found[-1] += c
    return [f.strip() for f in found]


def returned(definition) -> list[Expression]:
    last = definition.body[-1] if definition.body else None
    named = [Name(t.names[0]) for t in definition.outputs]
    return list(last.names) if isinstance(last, Return) else named


def join(name: str, parts: Sequence[str]) -> str:
    text, *more = parts
    for p in more:
        text = f"(.{name} {text} {p})"
    return text


def chain(steps: Sequence[str]) -> str:
    text = ".done"
    for s in reversed(steps):
        text = f"{s} ({text})" if text != ".done" else f"{s} .done"
    return text


def source(q) -> str:
    """The text of the program `q`, whose proof has the name `program`: a definition `source` in Lean."""
    n = len(q.cases[0].qubits)
    tree = Tree(q.library, n)
    own = tree.parameters(q.definition, q.numbers)
    begins = [
        (text, b.of.bit_length() - 1)
        for name, value in own.items()
        if isinstance(value, Bits)
        for text, b in zip(Labels({name: value}).text, value)
    ]
    _, steps = tree.inside(lambda: tree.body(q.definition.steps, own, tree.made.known, ""))
    outputs = []
    for t, e in zip(q.definition.outputs, returned(q.definition)):
        value = q.cases[0].outputs[t.names[0]]
        bits = Labels(own).of(e) if isinstance(value, Bits) else []
        outputs.append(f"[{', '.join(map(quoted, bits))}]")
    bits = ", ".join(f"({quoted(x)}, {i})" for x, i in begins)
    return (
        f"def source : Source {n} where\n  inputs := program.inputs\n  known := program.known\n  bits := [{bits}]\n"
        f"  steps := {steps}\n  outputs := program.outputs.zip [{', '.join(outputs)}]\n"
    )
