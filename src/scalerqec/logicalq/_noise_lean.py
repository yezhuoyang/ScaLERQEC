"""A noise model as data for Lean, node by node, as it stands in the text.

Nothing is simplified here. Lean prints the model again, and compares: see ``verified/prob/LogicalQ/NoiseText.lean``.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction

import stim

from ..language.expressions import Apply, Binary, Expression, Name, Number, Unary
from ._noise_places import Mistake, equations, upper
from ._noise_rules import QUBIT, type_of
from ._noise_syntax import (
    BOUNDS,
    CLASSES,
    Channel,
    Choice,
    Equal,
    Happens,
    Ideal,
    NoiseDef,
    Pair,
    Rule,
    Where,
    paulis,
    report_of,
)
from ._walk import is_ideal

CONSTRUCTORS = {"flip_result": "wrong"}
"""Channels with another name in Lean."""

SIGNS = {"+": "add", "−": "sub", "·": "mul", "/": "div", "^": "pow"}
RELATIONS = {"≤": "le", "≥": "ge", "=": "eq", "≠": "ne"}
SETS = {"∈": "mem", "∉": "out"}
KINDS = {
    "ℝ": "number",
    "𝒬 → ℝ": "table",
    "𝒬 × 𝒬 → ℝ": "table₂",
    "Set 𝒬": "set",
    "Set (𝒬 × 𝒬)": "set₂",
    "𝒬 → 𝒬": "turn",
}


class CannotSay(Exception):
    """Something has no meaning in Lean yet."""


def text(word: str) -> str:
    """A string of Lean."""
    return '"' + word.replace("\\", "\\\\").replace('"', '\\"') + '"'


def row(items: Sequence[str]) -> str:
    """A list of Lean."""
    return f"[{', '.join(items)}]"


class Writer:
    """Writes the parts of a model.

    Args:
        scope: The types of all names.
    """

    def __init__(self, scope: Mapping[str, str]) -> None:
        self.scope = scope

    def qubit(self, of: Expression) -> str:
        """A qubit."""
        if isinstance(of, Number):
            return f"(.num {int(of.value)})"
        if isinstance(of, Name):
            return f"(.name {text(of.text)})"
        assert isinstance(of, Apply) and isinstance(of.head, Name)
        return f"(.entry {text(of.head.text)} {self.qubit(of.arguments[0])})"

    def rate(self, of: Expression) -> str:
        """A number."""
        if isinstance(of, Number) and of.value < 0:
            raise CannotSay("an exponent below 0, such as in 10⁻³. Write 1/1000 or 0.001")
        if isinstance(of, Number):
            whole, _, digits = str(of).partition(".")
            return f"(.num {int(whole + digits)} {len(digits)})"
        if isinstance(of, Name):
            return f"(.name {text(of.text)})"
        if isinstance(of, Unary):
            return f"(.neg {self.rate(of.of)})"
        if isinstance(of, Apply) and isinstance(of.head, Name):
            head, parts = of.head.text, of.arguments
            if head in ("max", "min"):
                made = self.rate(parts[0])
                for part in parts[1:]:
                    made = f"(.{head} {made} {self.rate(part)})"
                return made
            if head in ("√", "exp"):
                return f"(.{'sqrt' if head == '√' else 'exp'} {self.rate(parts[0])})"
            return f"(.entry {text(head)} {row([self.qubit(q) for q in parts])})"
        assert isinstance(of, Binary)
        made = self.rate(of.parts[0])
        if _again(of) and of.sign != "^":
            made = f"(.same {made})"
        for part in of.parts[1:]:
            made = f"(.{SIGNS[of.sign]} {made} {self.rate(part)})"
        return made

    def condition(self, of: Expression) -> str:
        """A condition."""
        if isinstance(of, Unary):
            return f"(.not {self.condition(of.of)})"
        assert isinstance(of, Binary)
        left, right = of.parts[0], of.parts[-1]
        if of.sign in "∧∨":
            made = self.condition(left)
            if _again(of):
                made = f"(.same {made})"
            for part in of.parts[1:]:
                made = f"(.{'and' if of.sign == '∧' else 'or'} {made} {self.condition(part)})"
            return made
        if of.sign in SETS:
            qubits = left.parts if isinstance(left, Pair) else (left,)
            assert isinstance(right, Name)
            return f"(.{SETS[of.sign]} {row([self.qubit(q) for q in qubits])} {text(right.text)})"
        if len(of.parts) != 2:
            raise CannotSay(f"'{of}' has two signs. Write two conditions with ∧")
        if QUBIT in (type_of(left, self.scope), type_of(right, self.scope)):
            return f"(.{'is' if of.sign == '=' else 'isnt'} {self.qubit(left)} {self.qubit(right)})"
        return f"(.{RELATIONS[of.sign]} {self.rate(left)} {self.rate(right)})"

    def happens(self, of: Happens) -> str:
        """A channel, where it is, and its tag."""
        report = report_of(of)
        if isinstance(of, Channel) and not report:
            made = f".{CONSTRUCTORS.get(of.kind, of.kind)} {self.rate(of.rate)}"
        else:
            of = report or of
            assert isinstance(of, Choice)
            parts = [
                f"({row([f'(.{x}, {text(q)})' for q, x in (paulis(operator) or {}).items()])}, {self.rate(rate)})"
                for operator, rate in of.parts
            ]
            made = f".erase {self.rate(of.erased)}" if of.erased else ".choice"
            made += f" {row(parts)} {_maybe(of.others and self.rate(of.others))}"
        return f"⟨{made}, .{of.side or 'there'}, {text(of.tag)}⟩"

    def rule(self, of: Rule) -> str:
        """A rule."""
        where = of.where
        if where.beside:
            raise CannotSay("rules for two operations of one time step, with the word 'with'")
        inner = Writer({**self.scope, **dict.fromkeys(where.qubits, QUBIT)})
        condition = _maybe(where.condition and inner.condition(where.condition))
        channels = row([inner.happens(c) for c in of.channels])
        return (
            f"⟨{self.spot(where)}, {row([text(q) for q in where.qubits])}, {condition}, {channels}⟩"
        )

    def spot(self, where: Where) -> str:
        """The places of a rule or of an equation, without the names of the qubits."""
        names = row([f".all .{n}" if n in CLASSES else f".only .{n}" for n in where.names])
        return {
            "operation": f".op {names}",
            "idle": f".idle {names}",
            "wait": ".wait",
            "at": f".mark {text(where.names[0])}" if where.names else "",
        }[where.kind]

    def equation(self, of: Equal) -> str:
        """A promise such as ``gate₂ = p``."""
        inner = Writer({**self.scope, **dict.fromkeys(of.qubits, QUBIT)})
        spots = row([self.spot(where) for where in of.parts])
        return f"⟨{spots}, {row([text(q) for q in of.qubits])}, {inner.rate(of.right)}⟩"

    def promise(self, of: Expression | Ideal) -> str:
        """A promise, without ``assume``."""
        if isinstance(of, Ideal):
            return f"(.ideal {row([text(name) for name in of.zero])})"
        if isinstance(of, Name):
            return f".{of.text.lower()}"
        assert isinstance(of, Binary)
        left, right = of.parts
        if isinstance(left, Name) and left.text in BOUNDS:
            return f"(.{left.text} {self.rate(right)})"
        return f"(.range {self.rate(left)} {self.rate(right)})"


def _again(of: Binary) -> bool:
    """Whether the first part has the same sign, as in ``(a + b) + c``. Then the parentheses change nothing."""
    first = of.parts[0]
    return isinstance(first, Binary) and first.sign == of.sign


def _maybe(made: str | Expression | None) -> str:
    return f"(some {made})" if made else "none"


def bare(model: NoiseDef) -> NoiseDef:
    """The model without its equations such as ``gate₂ = p``. They have their own definition in Lean: see `exact`."""
    own = tuple(p for p in model.promises if not isinstance(p.of, Equal))
    return replace(model, promises=own)


def written(model: NoiseDef) -> str:
    """The definition of a model in Lean, and the test that Lean prints the same text. Both are without its equations.

    Raises:
        CannotSay: If a part of it has no meaning in Lean yet.
    """
    model = bare(model)
    write = Writer({name: t.type.name for t in model.parameters for name in t.names})
    parameters = [
        f"({row([text(n) for n in t.names])}, .{KINDS[t.type.name]})" for t in model.parameters
    ]
    promises = [
        f"(.assumed {write.promise(p.of)})" if p.assumed else write.promise(p.of)
        for p in model.promises
    ]
    lets = [f"({text(let.name)}, {write.rate(let.value)})" for let in model.lets]
    rules = ",\n    ".join(map(write.rule, model.rules))
    lines = [model.signature, *map(str, (*model.promises, *model.lets, *model.rules))]
    shown = ",\n  ".join(map(text, lines))
    return (
        f"def model : Model where\n  name := {text(model.name)}\n  parameters := {row(parameters)}\n"
        f"  promises := {row(promises)}\n  lets := {row(lets)}\n  rules := [\n    {rules}]\n\n"
        f"-- This is the text above.\n#guard model.text = [\n  {shown}]"
    )


def exact(model: NoiseDef) -> list[str]:
    """The promises such as ``gate₂ = p`` in Lean, the test that Lean prints the same, and the places without one."""
    if not (own := equations(model)):
        return []
    write = Writer({name: t.type.name for t in model.parameters for name in t.names})
    lines = ",\n  ".join(map(write.equation, own))
    return [
        "/-- The promises with the sign =. At each place, the first one that is about it counts. -/",
        f"def equations : List Equation := [\n  {lines}]",
        "",
        f"#guard equations.map (·.text) = {row([text(str(e)) for e in own])}",
        "-- Rules are also about these places, and no equation is.",
        f"#guard model.upper equations = {row(list(map(text, upper(model))))}",
        "",
    ]


def rates(model: NoiseDef, pairs: Sequence[tuple[Expression, Expression]]) -> list[tuple[str, str]]:
    """Pairs of numbers of a model."""
    write = Writer({name: t.type.name for t in model.parameters for name in t.names})
    return [(write.rate(one), write.rate(other)) for one, other in pairs]


def example(model: NoiseDef, of: Mistake) -> Iterator[str]:
    """The values and the circuit of an example against a promise."""
    kinds = {name: t.type.name for t in model.parameters for name in t.names}

    def values(kind: str) -> str:
        found = ((n, of.entries[n]) for n, k in kinds.items() if k.endswith("ℝ") and (kind in k))
        return row([f"({text(n)}, {_fraction(x)})" for n, x in found])

    numbers = row(
        [f"({text(n)}, {_fraction(of.entries[n])})" for n, k in kinds.items() if k == "ℝ"]
    )
    full = row([text(n) for n, k in kinds.items() if k.startswith("Set") and 0 in of.values[n]])
    yield f"def values : Exact := .of {numbers} {values('→')} {full} {row([*map(_fraction, of.roots)])}"
    yield f"def resting : List ℕ := {row([*map(str, of.resting)])}"
    yield f"def circuit : List Line := {row([*_lines(stim.Circuit(of.circuit))])}"
    name, *found = of.found
    shown = ", ".join([text(name), *map(_fraction, found)])
    if of.exact:
        yield "-- This equation is wrong. The first number is the probability there, and the second one is what the equation says."
        yield f"#guard (model.differences equations values resting circuit).contains ({shown})"
    else:
        yield "-- This is what is wrong, what its value is there, and what it should be at most."
        yield f"#guard (model.findings values resting circuit).contains ({shown})"


def _fraction(of: Fraction) -> str:
    return str(of) if of.denominator == 1 else f"{of.numerator}/{of.denominator}"


def _lines(circuit: stim.Circuit) -> Iterator[str]:
    """A circuit without noise and without loops."""
    for op in circuit:
        if op.name == "TICK":
            yield ".tick"
            continue
        if op.name in ("MPP", "SPP", "SPP_DAG"):
            groups = [[t.value for t in g if not t.is_combiner] for g in op.target_groups()]
        else:
            groups = [[t.value for t in g] for g in op.target_groups()]
        shown = row([row([*map(str, g)]) for g in groups])
        if op.name in ("I_ERROR", "II_ERROR"):
            yield f".mark {text(op.tag)} {shown}"
        else:
            yield f".op .{op.name} {shown}{' true' * is_ideal(op)}"


__all__ = ["CannotSay", "Writer", "example", "row", "text", "written"]
