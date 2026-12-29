"""Writes codes, programs and noise models as Python functions, see :mod:`scalerqec.logicalq._python`."""

from __future__ import annotations

import ast
import keyword
import unicodedata
from collections.abc import Collection, Iterable, Mapping, Sequence
from fractions import Fraction
from functools import reduce
from typing import Any

from ...language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Product,
    Promise,
    Range,
    Type,
    Typed,
    Unary,
    Within,
)
from ...language.python_text import call, function, line, raw
from ...language.reader import SUBSCRIPTS
from ...language.shown import listed
from .. import _matrices as matrices
from .._syntax import (
    LIMITS,
    Bind,
    CodeDef,
    Def,
    Do,
    Each,
    Flow,
    For,
    If,
    Inside,
    Match,
    Return,
    Step,
    Stop,
    While,
    every,
)
from .expressions import one_less, one_more
from .programs import kinds

_PLAIN: dict[str, type[ast.operator]] = {
    "+": ast.Add,
    "−": ast.Sub,
    "·": ast.Mult,
    "/": ast.FloorDiv,
    "%": ast.Mod,
    "^": ast.Pow,
    "⊕": ast.BitXor,
}
_COMPARED: dict[str, type[ast.cmpop]] = {
    "=": ast.Eq,
    "≠": ast.NotEq,
    "≤": ast.LtE,
    "≥": ast.GtE,
    "∈": ast.In,
    "∉": ast.NotIn,
}
_STATES = {"|0⟩": "zero", "|1⟩": "one", "|+⟩": "plus", "|−⟩": "minus"}
_CALLED = {"M": "measure", "√": "sqrt"}
_TYPES = "ℝ𝔹ℕ𝒬"
LETTERS = ("X", "Y", "Z", "X̄", "Ȳ", "Z̄", "S")
"""The operators that have a word of their own."""


def identifier(text: str) -> str:
    """A name in Python. ``T₁`` is ``T1`` there.

    Raises:
        ValueError: if it cannot be one.
    """
    name = text.translate(SUBSCRIPTS)
    if (
        not name.isidentifier()
        or keyword.iskeyword(name)
        or unicodedata.normalize("NFKC", name) != name
        and name not in LETTERS
    ):
        raise ValueError(
            f"{text} cannot be a name in Python, so there is no function for this text"
        )
    return name


class Writer:
    """Writes expressions.

    Attributes:
        library: The programs and codes that the text names.
        words: The words of the language that were written. No name can be one of them.
        names: The names that were written.
    """

    division: type[ast.operator] = ast.FloorDiv
    exact = False
    """Whether numbers are not only whole, so that ``a < b`` is not ``a ≤ b − 1``."""

    def __init__(self, library: Mapping[str, Any] | None = None):
        self.library = library or {}
        self.words, self.names = set[str](), set[str]()
        self.over: str | None = None

    def word(self, name: str, *given: ast.expr, **named: ast.expr) -> ast.Call:
        """``name(value)`` with a word of the language."""
        self.words.add(name)
        return call(name, *given, **named)

    def plain(self, name: str) -> ast.expr:
        """A word of the language that is not called."""
        self.words.add(name)
        return raw(name)

    def name(self, text: str) -> ast.expr:
        """A name of this program."""
        name = identifier(text)
        self.names.add(name)
        return raw(name)

    def done(self, names: Iterable[str] = ()) -> None:
        """An error if a name of the program is a word of the language, too."""
        if both := (self.names | {*map(identifier, names)}) & self.words:
            raise ValueError(
                f"{min(both)} is a name in this text and a word in Python, so there is no function for this text"
            )

    # -------- expressions

    def expression(self, e: Expression) -> ast.expr:
        """A number, a bit or an operator."""
        if isinstance(e, Number):
            return self.number(e)
        if isinstance(e, Name):
            return self.named(e)
        if isinstance(e, Index):
            of = self.operator(e.of) if e.of.text in LETTERS else self.name(e.of.text)
            at = [self.expression(x) for x in (e.at, e.then) if x is not None]
            return ast.Subscript(of, at[0] if len(at) == 1 else ast.Tuple(at))
        if isinstance(e, Apply):
            return self.applied(e)
        if isinstance(e, Within):
            head = e.of.head
            name = head.of.text if isinstance(head, Index) else head.text
            func: ast.expr = ast.Attribute(self.type(e.code), name)
            if isinstance(head, Index):
                func = ast.Subscript(func, self.expression(head.at))
            return ast.Call(func, [*map(self.expression, e.of.arguments)], [])
        if isinstance(e, Unary):
            op = ast.Not() if e.sign == "¬" else ast.USub()
            return ast.UnaryOp(op, self.expression(e.of))
        if isinstance(e, Product):
            over, inner = [e.over], e.of
            while isinstance(inner, Product):
                over.append(inner.over)
                inner = inner.of
            return self.word("prod", ast.GeneratorExp(self.expression(inner), self.over_all(over)))
        assert isinstance(e, Binary)
        return self.binary(e)

    def number(self, e: Number) -> ast.expr:
        """``3`` or ``0.001``."""
        if e.value < 0:
            return ast.UnaryOp(ast.USub(), self.number(Number(-e.value)))
        return raw(str(e) if isinstance(e.value, Fraction) else str(int(e.value)))

    def named(self, e: Name) -> ast.expr:
        """A name, or a letter such as X."""
        if e.text == self.over:
            return ast.BinOp(self.name(e.text), ast.Sub(), raw("1"))
        return self.operator(e) if self.is_operator(e.text) else self.name(e.text)

    def is_operator(self, text: str) -> bool:
        """Whether these are letters of a Pauli operator, or X̄, Ȳ, Z̄ or S."""
        return text not in self.library and (text in LETTERS or not set(text) - set("IXYZ"))

    def operator(self, head: Name) -> ast.expr:
        """``X``, or ``Letters("XX")``."""
        if head.text in LETTERS:
            return self.plain(head.text)
        return self.word("Letters", ast.Constant(head.text))

    def applied(self, e: Apply) -> ast.expr:
        """``X(a)``, ``X̄[1](a)``, ``min(a, b)`` or ``Check(q)``."""
        given = [*map(self.expression, e.arguments)]
        if isinstance(e.head, Index):
            return ast.Call(self.expression(e.head), given, [])
        text = e.head.text
        if self.is_operator(text):
            return ast.Call(self.operator(e.head), given, [])
        known = getattr(self.library.get(text), "definition", None) is not None
        return (
            call(identifier(text), *given) if known else self.word(_CALLED.get(text, text), *given)
        )

    def binary(self, e: Binary) -> ast.expr:
        """Values with a sign between them."""
        if (
            self.over
            and e.sign == "+"
            and e.parts[0] == Name(self.over)
            and e.parts[1] == Number(1)
        ):
            first: ast.expr = self.name(self.over)
            return self.together("+", [first, *map(self.expression, e.parts[2:])])
        if e.sign in _COMPARED:
            return self.comparison(e)
        return self.together(e.sign, [*map(self.expression, e.parts)])

    def together(self, sign: str, parts: Sequence[ast.expr]) -> ast.expr:
        """``a + b + c``."""
        if sign in "∧∨":
            return ast.BoolOp(ast.And() if sign == "∧" else ast.Or(), [*parts])
        op = self.division if sign == "/" else _PLAIN[sign]
        return reduce(lambda a, b: ast.BinOp(a, op(), b), parts)

    def comparison(self, e: Binary) -> ast.expr:
        """``0 ≤ i ≤ d − 1`` is ``0 <= i < d``."""
        first, *others = e.parts
        ops, right = [_COMPARED[e.sign]() for _ in others], [*others]
        last = others[-1]
        if (
            e.sign == "≤"
            and not self.exact
            and isinstance(last, Binary)
            and last.sign == "−"
            and last.parts[-1] == Number(1)
            and one_less(more := one_more(last)) == last
        ):
            ops[-1], right[-1] = ast.Lt(), more
        return ast.Compare(self.expression(first), ops, [*map(self.expression, right)])

    # -------- for ... in range(...)

    def span(self, r: Range) -> ast.expr:
        """``range(a, b)``."""
        first = [] if r.first == Number(0) else [self.expression(r.first)]
        return self.word("range", *first, self.expression(one_more(r.last)))

    def over_all(self, ranges: Iterable[Range]) -> list[ast.comprehension]:
        """``for i in range(n) if i % 2 == 0``."""
        return [
            ast.comprehension(
                self.name(r.name), self.span(r), [self.expression(r.where)] if r.where else [], 0
            )
            for r in ranges
        ]

    def row(self, of: Expression) -> ast.expr:
        """An entry of a list."""
        return self.expression(of)

    def family(self, given: Sequence[Each]) -> ast.expr:
        """``[P, Q] + [R for i in range(n)]``."""
        lists, plain = list[ast.expr](), list[ast.expr]()
        for e in given:
            if not e.over:
                plain.append(self.row(e.of))
                continue
            if plain:
                lists.append(ast.List(plain))
                plain = []
            lists.append(ast.ListComp(self.row(e.of), self.over_all(e.over)))
        if plain or not lists:
            lists.append(ast.List(plain))
        return self.together("+", lists)

    # -------- types

    def type(self, t: Type) -> ast.expr:
        """``𝒬``, ``𝔹**n``, ``𝔹 ** (n, m)``, ``Surface(d)`` or ``Rep3[s]``."""
        found: ast.expr = self.plain(t.name) if t.name in _TYPES else raw(identifier(t.name))
        if t.arguments:
            found = ast.Call(found, [*map(self.expression, t.arguments)], [])
        if t.signs:
            found = ast.Subscript(found, raw("...") if t.signs == "?" else self.name(t.signs))
        if t.size is None:
            return found
        size = self.expression(t.size)
        if t.columns is not None:
            size = ast.Tuple([size, self.expression(t.columns)])
        return ast.BinOp(found, ast.Pow(), size)

    def types(self, typed: Iterable[Typed]) -> tuple[list[tuple[str, str]], list[ast.expr]]:
        """The parameters, and what ``requires`` says about those whose type has the name of another one."""
        found, required = list[tuple[str, str]](), list[ast.expr]()
        for t in typed:
            written = self.type(t.type)
            named = any(isinstance(x, Name) for a in t.type.arguments for x in _parts(a))
            late = named or t.type.size or t.type.signs not in ("", "?")
            if late:
                self.words.add(unicodedata.normalize("NFKC", t.type.name))
            for name in t.names:
                found.append((line(self.name(name)), "" if late else line(written)))
                if late:
                    required.append(ast.Compare(raw(identifier(name)), [ast.In()], [written]))
        return found, required


def _parts(e: Any) -> Iterable[Any]:
    """All parts of an expression."""
    yield e
    for x in getattr(e, "__dict__", {}).values():
        for y in x if isinstance(x, tuple) else [x]:
            if hasattr(y, "place"):
                yield from _parts(y)


def _said(word: str, given: Sequence[ast.expr]) -> list[ast.stmt]:
    """``requires(...)``, if there is something."""
    return [ast.Expr(call(word, *given))] if given else []


# ---------------------------------------------------------------- programs


class ProgramWriter(Writer):
    """Writes a program."""

    def write(self, of: Def, doc: str = "", said: Collection[str] = ()) -> str:
        """The function.

        Args:
            of: The program.
            doc: Its docstring.
            said: The names of results whose type is written although it follows from the program.
        """
        parameters, required = self.types(of.parameters)
        steps, results = of.steps, of.outputs
        last = of.body[-1] if of.body else None
        if isinstance(last, Return) and [n.text for n in last.names] != [
            t.names[0] for t in results
        ]:
            raise ValueError(
                f"the results of {of.name} have other names in its type than after return, and a function has one name for each"
            )
        have = {t.names[0]: t.type for t in results}
        declared = self.declared(of, have)
        body = _said("requires", required)
        for name, t in declared.items():
            sized = name in have and have[name] == t and t.size
            sizes = (
                [self.expression(x) for x in (t.size, t.columns) if x is not None] if sized else []
            )
            word = "bits" if t.name == "𝔹" else "qubits"
            body.append(ast.Assign([self.name(name)], self.word(word, *sizes)))
        body += self.steps(steps)
        (known, _), told = kinds(of.parameters, steps, self.library, of.name), list[ast.expr]()
        for name, t in have.items():
            if name in declared and declared[name] == t and t.size:
                continue
            if known.get(name) != t or name in declared or name in said:
                told.append(ast.Compare(self.name(name), [ast.In()], [self.type(t)]))
        lines = [*map(self.flow, of.flows), *map(self.expression, of.bounds)]
        body += _said("ensures", [*told, *lines])
        if have:
            names = [self.name(n) for n in have]
            body.append(ast.Return(names[0] if len(names) == 1 else ast.Tuple(names)))
        self.done()
        return function(f"program{self.limit(of)}", identifier(of.name), parameters, body, doc)

    def limit(self, of: Def) -> str:
        """``(most=3)``, if there is a loop with ``while``."""
        limits = {(str(s.most), s.then) for s in every(of.body) if isinstance(s, While)}
        if not limits:
            return ""
        (most, then), *others = sorted(limits)
        if others or not most.isdigit():
            raise ValueError(
                f"the loops of {of.name} have the limits {listed(sorted(m for m, _ in limits))}, and a function has one number for all"
            )
        return f"(most={most})" if then == LIMITS[0] else f'(most={most}, then="{then}")'

    def declared(self, of: Def, results: Mapping[str, Type]) -> dict[str, Type]:
        """The names of tables, of which only parts get a value: ``d = bits(2)``."""
        whole = {n for t in of.parameters for n in t.names}
        found = dict[str, Type]()

        def look(steps: Iterable[Step]) -> None:
            for step in steps:
                if isinstance(step, If):
                    look((*step.yes, *step.no))
                elif isinstance(step, (For, While)):
                    look(step.body)
                elif isinstance(step, Match):
                    look((*step.zero, *step.more))
                elif isinstance(step, Bind):
                    for i, name in enumerate(step.names):
                        if isinstance(name, Name):
                            whole.add(name.text)
                        elif name.of.text not in {*whole, *found}:
                            found[name.of.text] = self.part_of(step, i)

        look(of.steps)
        for name, t in found.items():
            have = results.get(name)
            if have and have.name == t.name and have.size:
                found[name] = have
        return found

    def part_of(self, step: Bind, i: int) -> Type:
        """The type of a table that has the name number i of this step as a part."""
        if isinstance(step.value, str):
            return Type("𝒬")
        head = step.value.head if isinstance(step.value, Apply) else step.value
        other = getattr(self.library.get(str(head)), "definition", None)
        if isinstance(other, Def) and i < len(other.outputs) and other.outputs[i].type.name != "𝔹":
            return Type("𝒬")
        return Type("𝔹")

    def flow(self, f: Flow) -> ast.expr:
        """``P >> Q``, or ``all(P >> Q for i in range(n))``."""
        both = ast.BinOp(self.expression(f.before), ast.RShift(), self.expression(f.after))
        return self.word("all", ast.GeneratorExp(both, self.over_all(f.over))) if f.over else both

    def steps(self, steps: Iterable[Step]) -> list[ast.stmt]:
        """Statements."""
        return [self.step(s) for s in steps]

    def step(self, s: Step) -> ast.stmt:
        """One statement."""
        if isinstance(s, Stop):
            return ast.Expr(self.word(s.word))
        if isinstance(s, If):
            yes = self.steps(s.yes) or [ast.Pass()]
            return ast.If(self.expression(s.condition), yes, self.steps(s.no))
        if isinstance(s, For):
            made: list[ast.stmt] = self.steps(s.body) or [ast.Pass()]
            for r in reversed(s.over):
                if r.where:
                    made = [ast.If(self.expression(r.where), made, [])]
                made = [ast.For(self.name(r.name), self.span(r), made, [])]
            return made[0]
        if isinstance(s, While):
            test, one = s.condition, Number(1)
            if isinstance(test, Binary) and test.sign == "=" and test.parts[1:] == (one,):
                test = test.parts[0]
            return ast.While(self.expression(test), self.steps(s.body) or [ast.Pass()], [])
        if isinstance(s, Match):
            return self.match(s)
        if isinstance(s, Do):
            return ast.Expr(self.does(s.what))
        assert isinstance(s, Bind)
        names = [self.expression(n) for n in s.names]
        to = names[0] if len(names) == 1 else ast.Tuple(names)
        if isinstance(s.value, str):
            value: ast.expr = self.word(_STATES[s.value])
        elif isinstance(s.value, tuple):
            value = self.family(s.value)
        else:
            value = self.effect(s.value)
        return ast.Assign([to], value)

    def effect(self, e: Expression) -> ast.expr:
        """``Zero()`` for a program without inputs."""
        known = getattr(self.library.get(str(e)), "definition", None)
        return call(identifier(str(e))) if isinstance(e, Name) and known else self.expression(e)

    def does(self, e: Expression) -> ast.expr:
        """``H(a)``, ``X(b, when=z)`` or ``apply(P)``."""
        late = dict[str, ast.expr]()
        if isinstance(e, Binary) and e.sign == "^":
            late["when"] = self.expression(e.parts[1])
            e = e.parts[0]
        made = self.effect(e)
        if not isinstance(e, (Apply, Name)) or not isinstance(made, ast.Call):
            return self.word("apply", made, **late)
        made.keywords = [ast.keyword(k, v) for k, v in late.items()]
        return made

    def match(self, s: Match) -> ast.stmt:
        """``match n:``."""
        subject, zero = self.name(s.of), self.steps(s.zero) or [ast.Pass()]
        kept, self.over = self.over, s.of
        more = self.steps(s.more) or [ast.Pass()]
        self.over = kept
        return ast.Match(
            subject,
            [
                ast.match_case(ast.MatchValue(ast.Constant(0)), None, zero),
                ast.match_case(ast.MatchAs(), None, more),
            ],
        )


# ---------------------------------------------------------------- codes


class CodeWriter(Writer):
    """Writes a code."""

    def write(self, of: CodeDef, doc: str = "") -> str:
        """The function."""
        parameters, required = self.types(of.parameters)
        body = [*_said("requires", required), *_said("ensures", self.claims(of))]
        for w in of.where:
            if isinstance(w, matrices.Where):
                body.append(ast.Assign([self.name(w.name)], self.matrix(w.of)))
                continue
            names = [self.name(n) for n in w.names]
            to = names[0] if len(names) == 1 else ast.Tuple(names)
            body.append(ast.Assign([to], self.word("cyclic", *map(self.expression, w.sizes))))
        checks = of.checks
        if isinstance(checks, Inside):
            both = ast.BinOp(self.type(checks.outer), ast.MatMult(), self.type(checks.inner))
            body.append(ast.Return(both))
        elif of.matrices:
            keys = [self.plain(r.letter) for r in of.matrices]
            body.append(ast.Return(ast.Dict([*keys], [self.matrix(r.of) for r in of.matrices])))
        else:
            made = self.family([e for e in checks if isinstance(e, Each)])
            if isinstance(made, ast.List) and len(made.elts) > 1:
                made = ast.Tuple(made.elts)
            body.append(ast.Return(made))
        self.done()
        return function("code", identifier(of.name), parameters, body, doc)

    def row(self, of: Expression) -> ast.expr:
        """``"XZZXI"`` can stand for itself."""
        letters = isinstance(of, Name) and self.is_operator(of.text) and of.text not in LETTERS
        return ast.Constant(str(of)) if letters else self.expression(of)

    def claims(self, of: CodeDef) -> list[ast.expr]:
        """What ``ensures`` says."""
        size, claims = of.claims.size, of.claims
        given = [self.expression(size.n), self.expression(size.k)]
        if size.d is not None:
            d = self.expression(size.d)
            word = {"≥": "at_least", "≤": "at_most"}.get(size.sign)
            given.append(self.word(word, d) if word else d)
        found: list[ast.expr] = [self.word("parameters", *given)]
        for bar, row in (("X̄", claims.x), ("Z̄", claims.z)):
            if row is not None:
                one = len(row) == 1 and not row[0].over
                right = self.row(row[0].of) if one else self.family(row)
                found.append(ast.Compare(self.plain(bar), [ast.Eq()], [right]))
        return [*found, *map(self.promise, claims.promises)]

    def promise(self, p: Promise) -> ast.expr:
        """``weight <= 4``."""
        if isinstance(p.of, Binary):
            word, right = p.of.parts
            of: ast.expr = ast.Compare(
                self.plain(str(word)), [_COMPARED[p.of.sign]()], [self.expression(right)]
            )
        else:
            of = self.plain(str(p.of))
        return self.word("assume", of) if p.assumed else of

    def matrix(self, m: matrices.Matrix) -> ast.expr:
        """A matrix."""
        if isinstance(m, Name):
            return self.name(m.text)
        if isinstance(m, matrices.Bits):
            return ast.List([ast.List([raw(b) for b in row]) for row in m.rows])
        if isinstance(m, matrices.One):
            return raw("1") if m.size is None else self.word("identity", self.expression(m.size))
        if isinstance(m, matrices.Turned):
            return ast.Attribute(self.matrix(m.of), "T")
        if isinstance(m, matrices.Power):
            return ast.BinOp(self.matrix(m.of), ast.Pow(), self.expression(m.times))
        if isinstance(m, matrices.Kron):
            return self.word("kron", *map(self.matrix, m.parts))
        if isinstance(m, (matrices.Beside, matrices.Above)):
            rows = m.parts if isinstance(m, matrices.Above) else (m,)
            parts = [r.parts if isinstance(r, matrices.Beside) else (r,) for r in rows]
            return self.word("block", ast.List([ast.List([*map(self.matrix, r)]) for r in parts]))
        op = ast.Add if isinstance(m, matrices.Plus) else ast.MatMult
        return reduce(lambda a, b: ast.BinOp(a, op(), b), map(self.matrix, m.parts))


__all__ = ["CodeWriter", "ProgramWriter", "Writer", "identifier"]
