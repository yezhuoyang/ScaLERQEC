"""What a specification says, and what it leaves open: for the person who reviews it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ._algebra import Assertion, Group, Is, Word
from ._base import listed
from ._meaning import (
    Abort,
    Block,
    Command,
    Decide,
    Meaning,
    Qubits,
    Value,
    X,
    Z,
    at,
    commands,
    placed,
)
from ._syntax import Text, many

if TYPE_CHECKING:
    from ._program import Program


def review(program: Program) -> Text:
    """The specification in words, what it does not fix, and whether any program can meet it."""
    made = program.cases[0]
    out = [str(program.spec), str(program.proof.status), ""]
    flows = program.flows
    for names, text in (
        (made.inputs, "{} is at the beginning a state of the code: all its checks are 1."),
        (made.outputs, "{} is at the end a state of the code: all its checks are 1."),
    ):
        blocks = [name for name, v in names.items() if isinstance(v, Block)]
        out += [f"• {text.format(name)}" for name in blocks]
    for flow in program.definition.flows:
        had = f"the value that {flow.before} had" if str(flow.before) != "1" else "the value 1"
        out.append(f"• {flow}: at the end, {flow.after} has {had}.")
    out += ["", *(_impossible(program, flows) or _open(made, flows)), *_discards(program)]
    return Text("\n".join(out))


def _plain(
    made: Meaning, flows: Sequence[tuple[Word, Assertion]]
) -> list[tuple[int, Word, Word, bool]]:
    """Flows whose operator is the same in all cases: the number of the flow, before, after, and whether the sign is the
    same, too. The operator before has to leave the blocks in their code.
    """
    return [
        (i, a, b.word, not b.sign)
        for i, (a, b) in enumerate(flows)
        if isinstance(b, Is) and all(a.commutes(p) for _, p in made.given)
    ]


def _impossible(program: Program, flows: Sequence[tuple[Word, Assertion]]) -> list[str]:
    """Two flows that contradict each other, or some whose product is 1 ↦ −1."""
    made = program.cases[0]
    texts = [str(f) for f in program.definition.flows]
    checks = [(f"the check {name} of the result", Word(), p, True) for name, p in made.wanted]
    named = checks + [(texts[i], a, b, sure) for i, a, b, sure in _plain(made, flows)]
    end = "Only a program that discards every shot meets"
    for i, (s, a, b, _) in enumerate(named):
        for t, c, d, _ in named[:i]:
            if a.commutes(c) != b.commutes(d):
                first, then = ("commute", "do not") if a.commutes(c) else ("do not commute", "do")
                return [
                    f"IMPOSSIBLE: {s} together with {t}. The operators before {first}, those after "
                    f"{then}. {end} both."
                ]
    group = Group(2 * len(made.qubits))
    used: list[tuple[str, Word, Word]] = []
    given = [(f"the check {name} of the input", p, Word(), True) for name, p in made.given]
    for text, a, b, sure in given + named:
        if not sure:
            continue
        both = _both(a, b, len(made.qubits))
        product = group.add(both)
        if product is None:
            used.append((text, a, b))
        elif group.product(product) != both:
            parts = [name for i, (name, _, _) in enumerate(used) if product >> i & 1]
            return [
                f"IMPOSSIBLE: {listed([*parts, text])}. Together they say that 1 is −1. {end} them."
            ]
    return []


def _both(a: Word, b: Word, n: int) -> Word:
    """The two operators of a flow as one on twice as many qubits: a ⊗ b*. A product of flows gives the product of
    these, and a factor i on both sides disappears.
    """
    return Word((a.a - b.a) % 4, a.x | b.x << n, a.z | b.z << n)


def _open(made: Meaning, flows: Sequence[tuple[Word, Assertion]]) -> list[str]:
    """How many independent statements are missing, and examples."""
    n = len(made.qubits)
    before, after = _operators(made, made.inputs), _operators(made, made.outputs)
    group = Group(2 * n)
    for _, p in made.given:
        group.add(_both(p, Word(), n))
    for _, p in made.wanted:
        group.add(_both(Word(), p, n))
    checks = len(group.words)
    plain = _plain(made, flows)
    for _, a, b, _ in plain:
        group.add(_both(a, b, n))
    count, total = len(group.words) - checks, (len(before) + len(after)) // 2
    if count >= total:
        return ["Nothing is open: the specification fixes what happens to every input."]
    kind = "logical qubit" if made.given or made.wanted else "qubit"
    out = [
        f"OPEN: {total} independent flows fix everything about {many(len(before) // 2, kind)} before and "
        f"{many(len(after) // 2, kind)} after. Here {'is' if count == 1 else 'are'} {count}."
    ]
    sides = (
        ("Not said, what becomes of: {}.", before, made.given, [a for _, a, _, _ in plain]),
        (
            "Not said, what these are at the end: {}.",
            after,
            made.wanted,
            [b for _, _, b, _ in plain],
        ),
    )
    for text, operators, own, words in sides:
        known = Group(n, [*(p for _, p in own), *words])
        free = [name for name, p in operators if known.add(p) is None]
        if free:
            some = free[:4] + [f"{len(free) - 4} more"] * (len(free) > 4)
            out.append("    " + text.format(", ".join(some)))
    return out


def _operators(made: Meaning, names: Mapping[str, Value]) -> list[tuple[str, Word]]:
    """X and Z of every qubit, and X̄ and Z̄ of every logical qubit of the blocks."""
    found: list[tuple[str, Word]] = []
    for name, value in names.items():
        if isinstance(value, Block):
            code = value.code
            for i, (x, z) in enumerate(zip(code.X, code.Z)):
                index = f"[{i}]" if code.k > 1 else ""
                found.append((f"X̄{index}({name})", placed(x, value)))
                found.append((f"Z̄{index}({name})", placed(z, value)))
        elif isinstance(value, Qubits):
            for i, q in enumerate(value):
                own = f"{name}[{i}]" if len(value) > 1 else name
                found += [(f"X({own})", at(X, q)), (f"Z({own})", at(Z, q))]
    return found


def _discards(program: Program) -> list[str]:
    def inside(body: Sequence[Command]) -> bool:
        return any(
            isinstance(c, Abort) or isinstance(c, Decide) and (inside(c.yes) or inside(c.no))
            for c in body
        )

    if not any(inside(commands(made.rows)) for made in program.cases):
        return ["No shot is discarded."]
    if program.proof.empty:
        return ["EVERY SHOT IS DISCARDED: this program meets every specification."]
    return ["SHOTS CAN BE DISCARDED, and the specification says nothing about these."]
