"""Writes noise models as Python functions."""

from __future__ import annotations

import ast
from collections.abc import Collection, Iterable, Mapping
from functools import reduce
from typing import Any

from ...language.expressions import (
    Apply,
    Binary,
    Name,
    Promise,
)
from ...language.python_text import call, function, line, raw
from ...language.reader import SUBSCRIPTS
from .._noise_syntax import Channel, Choice, Equal, Happens, Ideal, NoiseDef, Pair, Rule, Where
from .._syntax import (
    CodeDef,
    Def,
)
from .text import CodeWriter, ProgramWriter, Writer, _said, identifier


class NoiseWriter(Writer):
    """Writes a noise model."""

    division, exact = ast.Div, True

    def write(self, of: NoiseDef, doc: str = "") -> str:
        """The function."""
        parameters = [
            (line(self.name(n)), self.table(t.type.name)) for t in of.parameters for n in t.names
        ]
        first = 0
        while first < len(of.promises) and _is_range(of.promises[first]):
            first += 1
        required = [self.promise(p) for p in of.promises[:first]]
        ensured = _said("ensures", [self.promise(p) for p in of.promises[first:]])
        lets = [ast.Assign([self.name(x.name)], self.expression(x.value)) for x in of.lets]
        keys, values = list[ast.expr | None](), list[ast.expr]()
        for rule in of.rules:
            keys.append(self.place(rule.where))
            values.append(self.happens(rule))
        named = dict.fromkeys(q for r in of.rules for q in _qubits(r.where))
        early = dict.fromkeys(
            q for p in of.promises if isinstance(p.of, Equal) for q in p.of.qubits
        )
        names = [self.name(q) for q in {**named, **early}]
        body = _said("requires", required)
        if names:
            to = names[0] if len(names) == 1 else ast.Tuple([*names])
            body.append(ast.Assign([to], self.word("qubits", raw(str(len(names))))))
        body += [*lets, *ensured] if early else [*lets]
        body = body if early else [*body[: bool(required)], *ensured, *body[bool(required) :]]
        body.append(ast.Return(ast.Dict(keys, values)))
        self.done()
        return function("noise", identifier(of.name), parameters, body, doc)

    @staticmethod
    def table(name: str) -> str:
        """The type of a parameter."""
        return {
            "𝒬 → ℝ": "Callable[[𝒬], ℝ]",
            "𝒬 × 𝒬 → ℝ": "Callable[[𝒬, 𝒬], ℝ]",
            "𝒬 → 𝒬": "Callable[[𝒬], 𝒬]",
            "Set 𝒬": "set[𝒬]",
            "Set (𝒬 × 𝒬)": "set[tuple[𝒬, 𝒬]]",
        }.get(name, name)

    def expression(self, e: Any) -> ast.expr:
        """Also ``(a, b)``."""
        return (
            ast.Tuple([*map(self.expression, e.parts)])
            if isinstance(e, Pair)
            else super().expression(e)
        )

    def is_operator(self, text: str) -> bool:
        """Whether this is I, X, Y or Z."""
        return text in tuple("IXYZ")

    def operator(self, head: Name) -> ast.expr:
        """A letter."""
        return self.plain(head.text)

    def named(self, e: Name) -> ast.expr:
        """A name, or w."""
        return self.plain("w") if e.text == "w" else super().named(e)

    def applied(self, e: Apply) -> ast.expr:
        """``g(a, b)`` for a table, ``exp(x)``, or ``Z(a)``."""
        text = str(e.head)
        if text in ("exp", "max", "min", "√") or self.is_operator(text):
            return super().applied(e)
        self.names.add(identifier(text))
        return call(identifier(text), *map(self.expression, e.arguments))

    # -------- places

    def operations(self, names: Iterable[str]) -> ast.expr:
        """``gate1 | reset``."""
        return reduce(
            lambda a, b: ast.BinOp(a, ast.BitOr(), b),
            [self.plain(n.translate(SUBSCRIPTS)) for n in names],
        )

    def place(self, w: Where) -> ast.expr:
        """``gate2(a, b, when=(a, b) in near)``."""
        named = dict[str, ast.expr]()
        if w.kind == "operation":
            of = self.operations(w.names)
        elif w.kind == "at":
            of = ast.Attribute(self.plain("at"), identifier(w.names[0]))
        else:
            of = self.plain(w.kind)
            if w.names:
                named["during"] = self.operations(w.names)
        if w.beside:
            other, qubits = w.beside
            named["beside"] = ast.Call(self.operations([other]), [*map(self.name, qubits)], [])
        if w.condition is not None:
            named["when"] = self.expression(w.condition)
        if not w.qubits and not named:
            return of
        keywords = [ast.keyword(k, v) for k, v in named.items()]
        return ast.Call(of, [*map(self.name, w.qubits)], keywords)

    # -------- what happens there

    def happens(self, rule: Rule) -> ast.expr:
        """``after(depolarize(p))``, ``nothing``, or a list."""
        found = [*map(self.channel, rule.channels)]
        if not found:
            return self.plain("nothing")
        return found[0] if len(found) == 1 else ast.List(found)

    def channel(self, c: Happens) -> ast.expr:
        """One channel."""
        tag = {"tag": ast.Constant(c.tag)} if c.tag else {}
        if isinstance(c, Channel):
            word = {"wrong": "flip_result"}.get(c.kind, c.kind.translate(SUBSCRIPTS))
            made: ast.expr = self.word(word, self.expression(c.rate), **tag)
        else:
            made = self.choice(c)
            if tag:
                made = self.word("pauli", made, **tag)
        return self.word(c.side, made) if c.side else made

    def choice(self, c: Choice) -> ast.expr:
        """``{X: p, others: q}``."""
        keys, values = list[ast.expr | None](), list[ast.expr]()
        if c.erased is not None:
            keys.append(self.plain("erased"))
            values.append(self.expression(c.erased))
        for operator, rate in c.parts:
            keys.append(self.expression(operator))
            values.append(self.expression(rate))
        if c.others is not None:
            keys.append(self.plain("others"))
            values.append(self.expression(c.others))
        return ast.Dict(keys, values)

    # -------- promises

    def promise(self, p: Promise) -> ast.expr:
        """``each <= 5 * p``."""
        of: Any = p.of
        if isinstance(of, Equal):
            first, *others = [self.place(x) for x in of.parts]
            left = ast.BinOp(first, ast.BitAnd(), others[0]) if others else first
            made: ast.expr = ast.Compare(left, [ast.Eq()], [self.expression(of.right)])
        elif isinstance(of, Ideal):
            made = self.word("implies", self.expression(of.when), self.plain("ideal"))
        elif isinstance(of, Name):
            made = self.plain(of.text)
        elif isinstance(of.parts[0], Name) and of.parts[0].text in ("each", "unreported", "total"):
            right = self.expression(of.parts[1])
            made = ast.Compare(self.plain(of.parts[0].text), [ast.LtE()], [right])
        else:
            made = self.expression(of)
        return self.word("assume", made) if p.assumed else made


def _is_range(p: Promise) -> bool:
    """Whether this is about the numbers that go in, such as ``p ≤ 1/2``."""
    of = p.of
    return isinstance(of, Binary) and str(of.parts[0]) not in ("each", "unreported", "total")


def _qubits(w: Where) -> tuple[str, ...]:
    return (*w.qubits, *(w.beside[1] if w.beside else ()))


def in_python(
    of: Any, library: Mapping[str, Any] | None = None, doc: str = "", said: Collection[str] = ()
) -> str:
    """A code, a program or a noise model as a function.

    Raises:
        ValueError: if one of its names cannot be a name in Python.
    """
    if isinstance(of, Def):
        return ProgramWriter(library).write(of, doc, said)
    return (
        CodeWriter(library).write(of, doc)
        if isinstance(of, CodeDef)
        else NoiseWriter().write(of, doc)
    )


__all__ = ["NoiseWriter", "in_python"]
