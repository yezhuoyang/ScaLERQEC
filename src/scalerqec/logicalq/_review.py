"""What a specification says, and what it leaves open: for the person who reviews it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from ..language.shown import Text, listed, many
from ._algebra import Assertion, Group, Is, Word
from ._meaning import (
    Abort,
    Block,
    Command,
    Decide,
    Meaning,
    Qubits,
    Value,
    choices,
    commands,
    operators,
    placed,
)

if TYPE_CHECKING:
    from ._program import Program


def review(program: Program) -> Text:
    """The specification in words, what it does not fix, and whether any program can meet it."""
    made = program.cases[0]
    out = [f"{program.spec.text}\n{program.proof.status.text}", ""]
    flows = program.flows
    for names, when, open_ in (
        (
            made.inputs,
            "at the beginning",
            "The checks of {} can have every value at the beginning.",
        ),
        (made.outputs, "at the end", "Nothing is promised about the checks of {} at the end."),
    ):
        for name, block in names.items():
            if isinstance(block, Block):
                ones = f"{name} is {when} a state of the code: all its checks are 1."
                signs = f"The check S[i]({name}) is {when} (−1)^{block.signs}[i]."
                text = {"": ones, "?": open_.format(name)}.get(block.signs, signs)
                out.append(f"• {text}")
    first = 0
    for flow in program.definition.flows:
        had = f"the value that {flow.before} had" if str(flow.before) != "1" else "the value 1"
        out.append(f"• {flow}: at the end, {flow.after} has {had}.")
        number = len(list(choices(flow.over, made.inputs)))
        if program.proof.missing:
            some = ((i, program.found.against(i)) for i in range(first, first + number))
            if found := next(((i, why) for i, why in some if why), None):
                which = f"{program.instances[found[0]]}: " if flow.over else ""
                out.append(f"  ✗ {which}{found[1]}")
        first += number
    out += ["", *(_impossible(program, flows) or _open(made, flows)), *_discards(program)]
    return Text("\n".join(out), program.results, prose=True)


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
    texts = [str(f) for f in program.instances]
    checks = [
        (f"the check {c.name} of the result", Word(), c.word, c.sign is None) for c in made.wanted
    ]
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
    before, after = (operators(made, side) + _unknown(side) for side in (made.inputs, made.outputs))
    group = Group(2 * n)
    for _, p in made.given:
        group.add(_both(p, Word(), n))
    for c in made.wanted:
        group.add(_both(Word(), c.word, n))
    checks = len(group.words)
    plain = _plain(made, flows)
    for _, a, b, _ in plain:
        group.add(_both(a, b, n))
    (some, kind), (last, kind_) = _parts(made.inputs), _parts(made.outputs)
    count, total = len(group.words) - checks, some + last
    if count >= total:
        return ["Nothing is open: the specification fixes what happens to every input."]
    out = [
        f"OPEN: {total} independent flows fix everything about {many(some, kind)} before and "
        f"{many(last, kind_)} after. Here {'is' if count == 1 else 'are'} {count}."
    ]
    sides = (
        ("Not said, what becomes of: {}.", before, made.given, [a for _, a, _, _ in plain]),
        (
            "Not said, what these are at the end: {}.",
            after,
            [(c.name, c.word) for c in made.wanted],
            [b for _, _, b, _ in plain],
        ),
    )
    for text, all_, own, words in sides:
        known = Group(n, [*(p for _, p in own), *words])
        free = [name for name, p in all_ if known.add(p) is None]
        if free:
            first = free[:4] + [f"{len(free) - 4} more"] * (len(free) > 4)
            out.append("    " + text.format(", ".join(first)))
    return out


def _unknown(names: Mapping[str, Value]) -> list[tuple[str, Word]]:
    """The checks of blocks such as ``q : Five[?]``."""
    return [
        (f"S[{i}]({name})", placed(v.code.checks[i], v))
        for name, v in names.items()
        if isinstance(v, Block) and v.signs == "?"
        for i in v.code.free
    ]


def _parts(names: Mapping[str, Value]) -> tuple[int, str]:
    """How many qubits are open on this side: those of a block count as logical qubits, if its checks are known."""
    number, logical = 0, False
    for v in names.values():
        known = isinstance(v, Block) and v.signs != "?"
        number += (
            v.code.k if isinstance(v, Block) and known else len(v) if isinstance(v, Qubits) else 0
        )
        logical |= known
    return number, "logical qubit" if logical else "qubit"


def _discards(program: Program) -> list[str]:
    def inside(body: Sequence[Command]) -> bool:
        return any(
            isinstance(c, Abort) or isinstance(c, Decide) and (inside(c.yes) or inside(c.no))
            for c in body
        )

    if not any(inside(commands(made.rows)) for made in program.cases):
        return ["No shot is discarded."]
    if program.found.empty:
        return ["EVERY SHOT IS DISCARDED: this program meets every specification."]
    return ["SHOTS CAN BE DISCARDED, and the specification says nothing about these."]
