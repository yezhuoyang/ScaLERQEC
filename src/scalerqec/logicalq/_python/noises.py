"""Noise models as Python functions: how they are read.

.. code-block:: python

    from scalerqec.logicalq import *

    @noise
    def SD6(p: ℝ):
        requires(p <= 3 / 4)
        ensures(independent, local, each <= p, Pauli, implies(p == 0, ideal))
        return {
            gate2: after(depolarize2(p)),
            gate1: after(depolarize(p)),
            reset: after(flip(p)),
            measure: before(flip(p)),
            idle: depolarize(p),
        }

    print(SD6)                # the text, about which Lean proves the promises

======================================================  =========================================================
in Python                                               in the text
======================================================  =========================================================
``p: ℝ``, ``g: Callable[[𝒬, 𝒬], ℝ]``                    ``p : ℝ``, ``g : 𝒬 × 𝒬 → ℝ``
``S: set[𝒬]``, ``S: set[tuple[𝒬, 𝒬]]``                  ``S : Set 𝒬``, ``S : Set (𝒬 × 𝒬)``
``requires(p <= 1 / 5)``                                ``p ≤ 1/5``
``ensures(independent, local, Pauli, each <= p)``       ``independent, local, Pauli, each ≤ p``
``implies(p == 0, ideal)``                              ``ideal if p = 0``
``gate1 | reset == p``, ``idle & wait == q``            ``gate₁, reset = p``, ``idle and wait = q``
``z = p / 3``                                           ``let z ≔ p/3``
``{gate2: after(depolarize2(p))}``                      ``gate₂ ↦ depolarize₂(p) after``
``measure: [flip_result(p), after(depolarize(p))]``     ``measure ↦ flip_result(p), depolarize(p) after``
``{X: p, Z: 2 * p, others: q, erased: r}``              ``{erased : r, X : p, Z : 2·p, others : q}``
``at.round``, ``at("round")``                           ``at round``
``a, b = qubits(2)``, ``gate2(a, b, when=a == 3)``      ``gate₂(a, b) if a = 3``
``idle(during=measure)``                                ``idle during measure``
``CX(a, b, beside=CX(c, d))``                           ``CX(a, b) with CX(c, d)``
``depolarize(p, tag="gates")``                          ``depolarize[gates](p)``
======================================================  =========================================================
"""

from __future__ import annotations

import ast
import collections.abc
import typing
from collections.abc import Callable, Mapping
from dataclasses import replace
from fractions import Fraction
from typing import Any, ClassVar, TypeVar

from ...language.expressions import Apply, Binary, Expression, Name, Promise, Type, Typed
from ...language.python import INSTEAD, Function, Reader
from ...language.reader import LOWERED
from ...language.source import LanguageError, Node, placed
from ...language.words import Thing, assume, implies, total
from .. import _noise as builder
from .. import _noise_syntax as syntax
from .._built import Letters
from .._noise_syntax import (
    RESULTS,
    Channel,
    Choice,
    Equal,
    Happens,
    Ideal,
    Let,
    NoiseDef,
    Pair,
    Rule,
    Where,
)
from .._syntax import grouped, parse
from . import words
from .expressions import Expressions, among

T = TypeVar("T", bound=Node)

CHANNELS = {
    id(builder.depolarize): "depolarize",
    id(builder.depolarize2): "depolarize₂",
    id(builder.flip): "flip",
    id(builder.uniform): "uniform",
    id(builder.erase): "erase",
    id(words.flip_result): "flip_result",
}
BOUNDS = (words.each, words.unreported, total)
PROMISES = (words.independent, words.local, words.Pauli)


class NoiseReader(Expressions):
    """Reads a function with ``@noise``. Every part is written as text and read again, so it has the errors of the text."""

    operations: ClassVar[Mapping[type, str]] = {
        **Reader.operations,
        ast.Div: "/",
        ast.Mod: "%",
    }
    comparisons: ClassVar[Mapping[type, str]] = {
        ast.LtE: "≤",
        ast.GtE: "≥",
        ast.Eq: "=",
        ast.NotEq: "≠",
        ast.In: "∈",
        ast.NotIn: "∉",
    }
    instead: ClassVar[Mapping[type, str]] = {
        **INSTEAD,
        ast.FloorDiv: "write a / b",
        ast.BitAnd: "write a and b",
        ast.BitOr: "write a or b",
        ast.Invert: "write not a",
    }

    def __init__(self, of: Function):
        super().__init__(of)
        self.qubits: set[str] = set()

    def definition(self) -> NoiseDef:
        """The whole model."""
        of = self.of
        parameters = grouped(
            Typed(
                (syntax.with_subscript(p.name),), self.table(p.type, p.node), place=of.place(p.node)
            )
            for p in of.parameters
        )
        lets = [let for node in of.body if (let := self.let(node))]
        promises = [self.range(node) for node in of.requires]
        for promise in of.ensures:
            if promise.when is not None:
                of.fail("write implies(p == 0, ideal)", promise.when)
            promises.append(self.promise(promise.of))
        if not isinstance(of.result, ast.Dict):
            of.fail(
                "a noise model returns what happens at each place: return {gate2: after(depolarize2(p)), ...}",
                of.tree,
            )
        rules = []
        for key, value in zip(of.result.keys, of.result.values):
            if key is None:
                of.fail("write each place of its own", value)
            where = self.same(self.where(key), syntax.NoiseReader.where, key)
            rule = Rule(where, self.channels(value), place=of.place(key))
            self.sides(rule, value)
            rules.append(self.same(rule, syntax.NoiseReader.rule, value))
        made = NoiseDef(
            of.name, parameters, tuple(promises), tuple(lets), tuple(rules), place=of.place(of.tree)
        )
        return self.same(made, lambda reader: parse(str(made))[0], of.tree)

    def same(self, tree: T, get: Callable[[Any], Any], node: ast.AST) -> T:
        """The tree. Its text has to give the same tree, and an error of the text is an error here."""
        try:
            found = get(syntax.NoiseReader(str(tree)))
        except LanguageError as error:
            self.of.fail(error.reason, node)
        if found != tree:
            self.of.fail(
                f"the text {str(tree)!r} means something else. This is a mistake in ScaLERQEC, please report it",
                node,
            )
        return tree

    # -------- expressions

    def number(self, value: int | Fraction, node: ast.expr) -> Expression:
        """Any number: 0.001 is exactly 1/1000."""
        return placed(builder._expression(value), self.of.place(node))

    def name(self, name: str, node: ast.expr) -> Expression:
        """``T1`` is T₁."""
        return Name(syntax.with_subscript(name), place=self.of.place(node))

    def compared(
        self, op: ast.cmpop, left: ast.expr, right: ast.expr, node: ast.expr
    ) -> Expression:
        """One comparison, without ``<``."""
        return Reader.compared(self, op, left, right, node)

    def from_outside(self, value: Any, node: ast.expr) -> Expression:
        """``w``, or the letter I."""
        if among(value, words.w, words.I):
            return Name(value.name, place=self.of.place(node))
        return super().from_outside(value, node)

    def call(self, called: Any, node: ast.Call) -> Expression:
        """``g(a, b)``, ``exp(x)``, ``sqrt(x)``, ``max(a, b)``, or an operator such as ``Z(a)``."""
        place, func = self.of.place(node), node.func
        if called is ... and isinstance(func, ast.Name) and func.id in self.of.local:
            head = Name(syntax.with_subscript(func.id), place=place)
            return Apply(head, self.given(node), place=place)
        if among(called, words.exp, words.sqrt):
            name = "exp" if called is words.exp else "√"
            of = self.read(self.values(node, 1, "x")[0])
            return Apply(Name(name, place=place), (of,), place=place)
        return super().call(called, node)

    def other(self, node: ast.expr) -> Expression:
        """``(a, b)`` in ``(a, b) in near``."""
        if isinstance(node, ast.Tuple):
            return Pair(tuple(map(self.read, node.elts)), place=self.of.place(node))  # type: ignore[return-value]
        if isinstance(node, ast.Subscript):
            self.of.fail(
                f"write {ast.unparse(node.value)}(a) or {ast.unparse(node.value)}(a, b)", node
            )
        return self.refuse(node)

    # -------- parameters and names

    def table(self, node: ast.expr | None, of: ast.AST) -> Type:
        """``ℝ``, ``Callable[[𝒬, 𝒬], ℝ]`` or ``set[𝒬]``."""
        how = "write p: ℝ, g: Callable[[𝒬, 𝒬], ℝ], S: set[𝒬] or S: set[tuple[𝒬, 𝒬]]"
        if node is None:
            self.of.fail(how, of)
        name = self.annotation(node, self.kind)
        if name not in syntax.TYPES:
            self.of.fail(how, node)
        return Type(name, place=self.of.place(node))

    def kind(self, node: ast.expr) -> str:
        """The same type in the text, or something else."""
        value = self.meaning(node)
        if value is words.Q:
            return "𝒬"
        if among(value, words.R, float):
            return "ℝ"
        if not isinstance(node, ast.Subscript):
            return ""
        of, inside = self.meaning(node.value), node.slice
        if (
            among(of, collections.abc.Callable, typing.Callable)
            and isinstance(inside, ast.Tuple)
            and len(inside.elts) == 2
        ):
            given, back = inside.elts
            each = [*map(self.kind, given.elts)] if isinstance(given, ast.List) else []
            return f"{' × '.join(each)} → {self.kind(back)}"
        if of is tuple and isinstance(inside, ast.Tuple):
            return f"({' × '.join(map(self.kind, inside.elts))})"
        return f"Set {self.kind(inside)}" if among(of, set, frozenset) else ""

    def let(self, node: ast.stmt) -> Let | None:
        """``z = p / 3``, or names for qubits."""
        both = self.of.assigned(node)
        if both is None:
            return self.refuse(node)
        to, value = both
        names = [*to.elts] if isinstance(to, (ast.Tuple, ast.List)) else [to]
        if self.of.called(value) is words.qubits:
            for name in names:
                if not isinstance(name, ast.Name):
                    self.of.fail("write a, b = qubits(2)", name)
                self.qubits.add(name.id)
            assert isinstance(value, ast.Call)
            given = [ast.unparse(x) for x in value.args]
            if given != [str(len(names))] or value.keywords:
                self.of.fail(f"write qubits({len(names)}) for {len(names)} names", value)
            return None
        if len(names) > 1 or not isinstance(to, ast.Name):
            self.of.fail("write one assignment for each name", node)
        made = Let(syntax.with_subscript(to.id), self.read(value), place=self.of.place(node))
        return self.same(made, syntax.NoiseReader.let, node)

    # -------- promises

    def range(self, node: ast.expr) -> Promise:
        """``p <= 1 / 5``."""
        found = self.read(node)
        if not isinstance(found, Binary) or found.sign != "≤":
            self.of.fail("requires(...) has the ranges of the numbers, such as p <= 1 / 5", node)
        if len(found.parts) > 2:
            self.of.fail("write p <= 1 / 5: no probability is below 0", node)
        made = Promise(found, place=self.of.place(node))
        return self.same(made, syntax.NoiseReader.promise, node)

    def promise(self, node: ast.expr) -> Promise:
        """One promise."""
        place = self.of.place(node)
        if (inner := self.of.argument(node, assume)) is not None:
            made = replace(self.promise(inner), assumed=True, place=place)
        else:
            made = Promise(self.said(node), place=place)
        return self.same(made, syntax.NoiseReader.promise, node)

    def said(self, node: ast.expr) -> Any:
        """What is promised."""
        place, value = self.of.place(node), self.of.meaning(node)
        if among(value, *PROMISES):
            return Name(value.name, place=place)
        if self.of.called(node) is implies:
            assert isinstance(node, ast.Call)
            when, then = self.values(node, 2, "p == 0", "ideal")
            if self.of.meaning(then) is not words.ideal:
                self.of.fail("write implies(p == 0, ideal)", node)
            return Ideal(self.read(when), place=place)
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, sign = node.left, self.comparisons.get(type(node.ops[0]), "")
            bound = self.of.meaning(left)
            if among(bound, *BOUNDS) and sign:
                right = self.read(node.comparators[0])
                return Binary(sign, (Name(bound.name, place=place), right), place=place)
            if self.is_place(left):
                parts = (
                    [left.left, left.right]
                    if isinstance(left, ast.BinOp) and isinstance(left.op, ast.BitAnd)
                    else [left]
                )
                if sign != "=":
                    self.of.fail(
                        "write each <= ... for the largest value at all places, and gate2 == ... if it is exact",
                        node,
                    )
                return Equal(
                    tuple(map(self.where, parts)), self.read(node.comparators[0]), place=place
                )
        return self.read(node)

    def is_place(self, node: ast.expr) -> bool:
        """Whether this is ``gate2``, ``gate1 | reset``, ``CX(a, b)``, ``at.round`` or ``idle & wait``."""
        if isinstance(node, ast.BinOp):
            return isinstance(node.op, (ast.BitOr, ast.BitAnd))
        if isinstance(node, ast.Call):
            return self.is_place(node.func)
        if isinstance(node, ast.Attribute):
            return self.of.meaning(node.value) is words.at
        value = self.of.meaning(node)
        return isinstance(value, (Thing, Letters)) or among(value, words.R, float)

    # -------- places

    def where(self, node: ast.expr) -> Where:
        """``gate2(a, b, when=(a, b) in near)``."""
        place, qubits, late = self.of.place(node), tuple[str, ...](), dict[str, ast.expr]()
        if isinstance(node, ast.Call) and self.of.called(node) is not words.at:
            qubits = self.names(node.args)
            for k in node.keywords:
                if k.arg not in ("when", "during", "beside"):
                    self.of.fail("a place has when=, during= and beside=", node)
                late[k.arg] = k.value
            node = node.func
        value, names = self.of.meaning(node), tuple[str, ...]()
        kind = value.name if among(value, words.idle, words.wait) else "operation"
        if (mark := self.mark(node)) is not None:
            kind, names = "at", (mark,)
        elif kind == "operation":
            names = self.classes(node)
        if "during" in late:
            if kind != "idle":
                self.of.fail("only idle has during=", node)
            names = self.classes(late["during"])
        beside = None
        if "beside" in late:
            other = late["beside"]
            if not isinstance(other, ast.Call) or other.keywords:
                self.of.fail("write beside=CX(c, d), with names for the qubits", other)
            beside = self.classes(other.func)[0], self.names(other.args)
        condition = self.read(late["when"]) if "when" in late else None
        return Where(kind, names, qubits, beside, condition, place=place)

    def names(self, given: list[ast.expr]) -> tuple[str, ...]:
        """Names of qubits."""
        found = []
        for node in given:
            if not isinstance(node, ast.Name) or node.id not in self.qubits:
                self.of.fail("a place has names for its qubits. Say first: a, b = qubits(2)", node)
            found.append(syntax.with_subscript(node.id))
        return tuple(found)

    def mark(self, node: ast.expr) -> str | None:
        """``at.round`` or ``at("round")``."""
        if isinstance(node, ast.Attribute) and self.of.meaning(node.value) is words.at:
            return node.attr
        if self.of.called(node) is words.at:
            assert isinstance(node, ast.Call)
            name = self.values(node, 1, '"round"')[0]
            if isinstance(name, ast.Constant) and isinstance(name.value, str):
                return name.value
        if self.of.called(node) is words.at or self.of.meaning(node) is words.at:
            self.of.fail('write at.round or at("round")', node)
        return None

    def classes(self, node: ast.expr) -> tuple[str, ...]:
        """``gate1 | reset``."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return self.classes(node.left) + self.classes(node.right)
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            self.of.fail("write gate1 | reset for both", node)
        value = self.of.meaning(node)
        name = {id(words.R): "R", id(float): "R"}.get(id(value), "")
        if isinstance(value, Letters):
            name = str(value.tree)
        elif isinstance(value, Thing):
            name = value.name
        if (found := syntax.operation(name) if name else None) is None:
            self.of.fail(
                f"{ast.unparse(node)!r} is no place: write {', '.join(c.translate(_DIGITS) for c in syntax.CLASSES)}, idle, wait, "
                "at.round, or a name of Stim such as CX",
                node,
            )
        return (found,)

    # -------- what happens there

    def sides(self, rule: Rule, node: ast.expr) -> None:
        """The noise of an operation is before or after it."""
        nodes = node.elts if isinstance(node, (ast.List, ast.Tuple)) else [node]
        for happens, of in zip(rule.channels, nodes):
            result = isinstance(happens, Channel) and happens.kind in RESULTS
            if rule.where.kind == "operation" and not (rule.where.beside or happens.side or result):
                self.of.fail(f"write after({ast.unparse(of)}), or before(...)", of)

    def channels(self, node: ast.expr) -> tuple[Happens, ...]:
        """``nothing``, one channel, or a list of them."""
        if self.of.meaning(node) is words.nothing:
            return ()
        if isinstance(node, (ast.List, ast.Tuple)):
            if not node.elts:
                self.of.fail("write nothing", node)
            return tuple(map(self.channel, node.elts))
        return (self.channel(node),)

    def channel(self, node: ast.expr) -> Happens:
        """``after(depolarize(p))``."""
        place = self.of.place(node)
        for word, side in ((words.before, "before"), (words.after, "after")):
            if (inner := self.of.argument(node, word)) is not None:
                made = self.channel(inner)
                if made.side:
                    self.of.fail("write [before(...), after(...)] for both", node)
                return replace(made, side=side, place=place)
        if isinstance(node, ast.Dict):
            return self.choice(node)
        if not isinstance(node, ast.Call):
            self.of.fail(
                f"write what happens, such as after(depolarize(p)), {{X: p}} or nothing, not {self.of.text(node)}",
                node,
            )
        tag = ""
        for k in node.keywords:
            if k.arg != "tag" or not (
                isinstance(k.value, ast.Constant) and isinstance(k.value.value, str)
            ):
                self.of.fail('a channel has one number, and perhaps tag="gates"', node)
            tag = k.value.value
        called, plain = (
            self.of.called(node),
            ast.copy_location(ast.Call(node.func, node.args, []), node),
        )
        if called is builder.pauli:
            inside = self.values(plain, 1, "{X: p}")[0]
            if not isinstance(inside, ast.Dict):
                self.of.fail("write {X: p, Z: q}", node)
            return replace(self.choice(inside), tag=tag, place=place)
        if (kind := CHANNELS.get(id(called))) is None:
            names = "depolarize(p), depolarize2(p), flip(p), flip_result(p), uniform(p), erase(p) and {X: p}"
            self.of.fail(f"the channels are {names}", node)
        return Channel(kind, self.read(self.values(plain, 1, "p")[0]), tag=tag, place=place)

    def choice(self, node: ast.Dict) -> Choice:
        """``{X: p, others: q}``."""
        parts, late = list[tuple[Expression, Expression]](), dict[Any, Expression]()
        for key, value in zip(node.keys, node.values):
            if key is None:
                self.of.fail("write each operator of its own", value)
            word, rate = self.of.meaning(key), self.read(value)
            if among(word, words.others, words.erased):
                if word in late:
                    self.of.fail(f"{word} is there already", key)
                late[word] = rate
            else:
                parts.append((self.read(key), rate))
        return Choice(
            tuple(parts),
            late.get(words.others),
            erased=late.get(words.erased),
            place=self.of.place(node),
        )


_DIGITS = {v: chr(k) for k, v in LOWERED.items()}

__all__ = ["NoiseReader"]
