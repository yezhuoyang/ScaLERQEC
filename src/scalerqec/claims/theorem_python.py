"""A theorem as a Python function, which is read and not called::

    @theorem
    def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
        requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
        with Flip(p):
            q, d = Wait(q)
        c = Majority(d)
        ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)

``Rep3``, ``Flip``, ``Wait`` and ``Majority`` are the objects with these names, wherever they come from. An assignment such as
``E = Z̄(q) != (-1) ** (x ^ c)`` is a short name for an event, and is ``let E ≔ …`` in the text. ``with Flip(p).on(q[0], q[1]):`` is noise on
these qubits only. The tree is the same as the one of the text, so the theorem is the same, with the same proof. :mod:`scalerqec.language.python` says how such functions are read.

Several programs stand one after the other, each below its noise or below ``with nothing:``. A loop runs them again, and ``bits`` says how
many results it keeps::

        a = bits(3, 2)
        for t in range(3):
            with Flip(p):
                q, a[t] = Wait(q)
        with nothing:
            q, d = Checks(q, a)
        c = Fewest(d)

The sets of qubits of a noise model stand above it: ``left = {q[i] for i in range(36)}`` or ``left = {q[0], q[2]}``, and ``with IdleOnce(p, left):``.

``all(Z̄[i](q) == 1 for i in range(12))`` is ``∀ i ∈ {0..11}, Z̄[i](q) = 1``, and ``any(...)`` is ``∃ i ∈ {0..11}, …``.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from fractions import Fraction
from typing import Any, ClassVar, NoReturn

from ..decoder_language import WrittenDecoder
from ..language import python_text as text
from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Quantified,
    Range,
    Type,
    Typed,
    Unary,
)
from ..language.python import Function
from ..language.python import Reader as Expressions
from ..language.python_back import Normal, compare
from ..language.words import spelled
from ..logicalq import Code, Letters, Noise, P, bits, nothing
from ..logicalq import Program as Specified
from .assertion import LATER, NOTHING, Assertion, Loop, Run, Runs, finished
from .each import Members

EACH = {"∀": "all", "∃": "any"}
NUMBERS = {"ℝ": ("float", "R"), "𝔹": ("bool", "B"), "𝒬": ("Q",)}


class Reader(Expressions[Expression]):
    """Reads the rates, the operators and the events of a theorem."""

    operations: ClassVar[Mapping[type, str]] = {
        ast.Add: "+",
        ast.Sub: "−",
        ast.Mult: "·",
        ast.Div: "/",
        ast.Pow: "^",
        ast.BitXor: "⊕",
    }
    comparisons: ClassVar[Mapping[type, str]] = {
        ast.Eq: "=",
        ast.NotEq: "≠",
        ast.LtE: "≤",
        ast.GtE: "≥",
    }

    def number(self, value: int | Fraction, node: ast.expr) -> Expression:
        """A number. 1/3 from outside is written as a quotient."""
        place = self.of.place(node)
        size, twos = value.denominator, 0
        while size % 10 == 0:
            size //= 10
        for prime in (2, 5):
            while size % prime == 0:
                size, twos = size // prime, twos + 1
        if size > 1:
            parts = (Number(value.numerator), Number(value.denominator))
            return Binary("/", parts, place=place)
        return Number(value, place=place)

    def name(self, name: str, node: ast.expr) -> Expression:
        """A register, a bit, or the parameter of the noise."""
        return Name(name, place=self.of.place(node))

    def unary(self, sign: str, of: Expression, node: ast.expr) -> Expression:
        """``−A`` and ``¬E``."""
        return Unary(sign, of, place=self.of.place(node))

    def binary(self, sign: str, left: Expression, right: Expression, node: ast.expr) -> Expression:
        """``a·b·c`` has three parts, as in a text."""
        first = left.parts if isinstance(left, Binary) and left.sign == sign != "^" else (left,)
        return Binary(sign, (*first, right), place=self.of.place(node))

    def call(self, called: Any, node: ast.Call) -> Expression:
        """``Z̄(q)``, ``X̄[0](q)`` and ``X(q[1])``."""
        if called is P:
            self.of.fail("ℙ(...) stands in ensures(...), alone on its side of the comparison", node)
        if called is all or called is any:
            return self._each("∀" if called is all else "∃", node)
        sub = node.func if isinstance(node.func, ast.Subscript) else None
        head = sub.value if sub else node.func
        name = letter(self.of.meaning(head))
        if name is None:
            self.refuse(node)
        if node.keywords or not node.args:
            self.of.fail(f"write what {name} is about, as in {name}(q)", node)
        place = self.of.place(node)
        made = Name(name, place=place)
        return Apply(
            Index(made, self.read(sub.slice), place=place) if sub else made,
            tuple(map(self.read, node.args)),
            place=place,
        )

    def _each(self, sign: str, node: ast.Call) -> Expression:
        """``any(Z̄[i](q) != (-1) ** c[i] for i in range(12))``"""
        of = node.args[0] if len(node.args) == 1 else None
        if not isinstance(of, ast.GeneratorExp):
            self.of.fail(f"write {EACH[sign]}(... for i in range(12))", node)
        return Quantified(sign, *self._each_one(of), place=self.of.place(node))

    def _each_one(self, of: ast.GeneratorExp | ast.SetComp) -> tuple[Range, Expression]:
        """``… for i in range(12)``"""
        first, *more = of.generators
        if more or first.ifs or not isinstance(first.target, ast.Name):
            self.of.fail("write one for with one name, and no if", of)
        over, kept = self._range(first.target.id, first.iter), self.bound
        self.bound = (*kept, over.name)
        try:
            return over, self.read(of.elt)
        finally:
            self.bound = kept

    def other(self, node: ast.expr) -> Expression:
        """``c[0]``"""
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, (ast.Slice, ast.Tuple)):
            of = self.read(node.value)
            if isinstance(of, Name):
                return Index(of, self.read(node.slice), place=self.of.place(node))
        self.refuse(node)

    def from_outside(self, value: Any, node: ast.expr) -> Expression:
        """Nothing but numbers."""
        self.of.fail(f"{ast.unparse(node)} is from outside, and it is no number", node)

    # The parts of a theorem

    def parts(self) -> tuple[Assertion, dict[str, Any]]:
        """The tree, and what the names of its parts mean."""
        of = self.of
        self.names: dict[str, Any] = {}
        self.tables: dict[str, tuple[int, ...]] = {}
        if of.result is not None:
            of.fail("a theorem returns nothing: ensures(...) is its last line", of.result)
        numbers: list[Typed] = []
        inputs: list[Typed] = []
        for given in of.parameters:
            typed = self._typed(given.name, given.type, given.node)
            if inputs and str(typed.type) == "ℝ":
                of.fail(f"write {given.name}: ℝ before the registers", given.node)
            (inputs if inputs or typed.type.name not in ("ℝ", "𝔹") else numbers).append(typed)
        ranges: list[Expression] = []
        known: list[Expression] = []
        for condition in of.requires:
            says = self._condition(condition)
            (ranges if says.sign in ("≤", "≥") else known).append(says)
        lets: list[tuple[str, Expression]] = []
        sets: list[tuple[str, Members]] = []
        runs: list[Runs] = []
        decoded: tuple[str, Apply] | None = None
        for node in of.body:
            if isinstance(node, (ast.With, ast.For)):
                if decoded:
                    of.fail(f"a program after the decoder: {LATER}", node)
                runs.append(self._runs(node))
                continue
            if (found := of.assigned(node)) is None:
                of.refuse(node)
            to, value = found
            called = of.called(value)
            if called is bits and not runs:
                self._table(to, value)
                continue
            if isinstance(value, (ast.Set, ast.SetComp)) or called is set:
                if runs:
                    of.fail("write the sets of qubits above the first with", node)
                sets.append((self._one_name(to, "a set of qubits"), self._members(value)))
                continue
            if not runs:
                break
            if decoded is None:
                name = self._one_name(to, "the answer of the decoder")
                decoded = name, self._called(value, WrittenDecoder, "a decoder")
            elif isinstance(called, WrittenDecoder):
                of.fail(f"a second decoder: {LATER}", node)
            else:
                lets.append((self._one_name(to, "an event or a number"), self.read(value)))
        if not runs:
            at = of.body[0] if of.body else of.tree
            of.fail(
                "begin with the noise and the program: with Flip(p): and below it q, d = Wait(q)",
                at,
            )
        if decoded is None:
            of.fail("write the decoder with the bits that it gets, as in c = Majority(d)", of.tree)
        return (
            Assertion(
                of.name,
                tuple(numbers),
                tuple(ranges),
                tuple(lets),
                tuple(inputs),
                tuple(known),
                *self._ensured(),
                tuple(runs),
                *decoded,
                tuple(sets),
                place=of.place(of.tree),
            ),
            self.names,
        )

    def _members(self, node: ast.expr) -> Members:
        """``{q[0], q[2]}``, ``{q[i] for i in range(36)}`` or ``set()``"""
        place = self.of.place(node)
        if isinstance(node, ast.Set):
            return Members(tuple(map(self.read, node.elts)), place=place)
        if isinstance(node, ast.Call):
            if node.args or node.keywords:
                self.of.fail("write set(), {q[0], q[2]} or {q[i] for i in range(36)}", node)
            return Members((), place=place)
        assert isinstance(node, ast.SetComp)
        over, of = self._each_one(node)
        return Members((of,), over, place=place)

    def _typed(self, name: str, node: ast.expr | None, at: ast.AST) -> Typed:
        """``p: ℝ``, ``x: 𝔹``, ``x: 𝔹**12``, ``r: 𝒬`` or ``q: Rep3``."""
        of = self.of
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            one = self._typed(name, node.left, at)
            return replace(one, type=replace(one.type, size=Number(self._whole(node.right))))
        if node is None:
            of.fail(f"write what {name} is, as in {name}: ℝ, {name}: 𝔹 or {name}: Rep3", at)
        place, given = of.place(node), [*node.args] if isinstance(node, ast.Call) else []
        value = self._object(node) if isinstance(node, ast.Call) else of.meaning(node)
        if isinstance(value, Code):
            sizes = tuple(Number(self._whole(a), place=of.place(a)) for a in given)
            return Typed(
                (name,), Type(self._known(value, node), arguments=sizes, place=place), place=place
            )
        said = spelled(value) or getattr(value, "__name__", "")
        kind = next((sign for sign, names in NUMBERS.items() if said in names), None)
        if kind is None or given:
            of.fail(f"{ast.unparse(node)} is no type here: write ℝ, 𝔹, 𝒬 or a code", node)
        return Typed((name,), Type(kind, place=place), place=place)

    def _whole(self, node: ast.expr) -> int:
        found = self.read(node)
        if not (isinstance(found, Number) and isinstance(found.value, int)):
            self.of.fail("the size of a type is a whole number", node)
        return found.value

    def _condition(self, node: ast.expr) -> Binary | Quantified:
        """``p <= 1 / 2`` and ``0 <= p <= 1 / 2``, or ``Z̄(q) == (-1) ** x``, also in ``all(...)``."""
        if (
            isinstance(node, ast.Compare)
            and len({*map(type, node.ops)}) == 1
            and len(node.ops) == 2
        ):
            sign = self.comparisons.get(type(node.ops[0]), "")
            if sign in ("≤", "≥"):
                sides = tuple(map(self.read, (node.left, *node.comparators)))
                return Binary(sign, sides, place=self.of.place(node))
        found = self.read(node)
        if not (isinstance(found, (Binary, Quantified)) and found.sign in ("=", "≤", "≥", "∀")):
            self.of.fail(
                "write p <= 1/2, or what holds at the beginning, as in Z̄(q) == (-1) ** x", node
            )
        return found

    def _table(self, to: ast.expr, value: ast.expr) -> None:
        """``a = bits(3, 2)``: the results of a program that runs three times and returns two bits."""
        name, sizes = self._one_name(to, "the results of a loop"), []
        assert isinstance(value, ast.Call)
        for x in [] if value.keywords else value.args:
            size = self.read(x)
            if not (isinstance(size, Number) and isinstance(size.value, int)):
                self.of.fail("write whole numbers, as in a = bits(3, 2)", x)
            sizes.append(size.value)
        if len(sizes) not in (1, 2) or name in self.tables:
            self.of.fail(f"write {name} = bits(3, 2) once, for 3 turns with 2 bits each", value)
        self.tables[name] = tuple(sizes)

    def _runs(self, node: ast.stmt) -> Runs:
        """``with Flip(p):`` with a program below it, or a loop with several of them."""
        if isinstance(node, ast.With):
            return self._run(node)
        if not isinstance(node, ast.For):
            self.of.fail(
                "in a loop stand programs, each below its noise, as in with Flip(p):", node
            )
        over: list[Range] = []
        place = self.of.place(node)
        body: list[ast.stmt] = [node]
        while len(body) == 1 and isinstance(node := body[0], ast.For):
            if node.orelse:
                self.of.fail("a loop has no else here", node)
            if not isinstance(node.target, ast.Name):
                self.of.fail("after for stands one name, and each has its own for", node.target)
            over.append(self._range(node.target.id, node.iter))
            body = node.body
        return Loop(tuple(over), tuple(map(self._runs, body)), place=place)

    def _range(self, name: str, node: ast.expr) -> Range:
        """``t in range(3)`` is ``t ∈ {0..2}``."""
        if self.of.called(node) is not range:
            self.of.fail("write for t in range(3), or range(1, 3)", node)
        assert isinstance(node, ast.Call)
        ends = [*map(self.read, node.args)]
        if len(ends) not in (1, 2) or any(
            not (isinstance(x, Number) and isinstance(x.value, int)) for x in ends
        ):
            self.of.fail("write range(3) or range(1, 3), with whole numbers", node)
        place, last = self.of.place(node), ends[-1]
        assert isinstance(last, Number)
        first = ends[0] if len(ends) == 2 else Number(0, place=place)
        return Range(name, first, Number(last.value - 1, place=place), place=place)

    def _run(self, node: ast.With) -> Run:
        """``with Flip(p):`` and ``q, d = Wait(q)``."""
        of = self.of
        if len(node.items) != 1 or node.items[0].optional_vars is not None:
            of.fail("write one noise model, as in with Flip(p):", node)
        if len(node.body) != 1 or (found := of.assigned(node.body[0])) is None:
            of.fail("under with stands one program, as in q, d = Wait(q)", node.body[0])
        to, value = found
        names = to.elts if isinstance(to, (ast.Tuple, ast.List)) else [to]
        results = tuple(map(self._result, names))
        program = self._called(value, Specified, "a program")
        noise, on = self._places(node.items[0].context_expr)
        return Run(results, program, self._noise(noise, on), on, place=of.place(node))

    def _noise(self, node: ast.expr, on: tuple[Expression, ...]) -> Expression | None:
        """``Flip(p)``, or None for ``nothing``."""
        of = self.of
        if isinstance(node, ast.Call):
            return self._called(node, Noise, "a noise model")
        if (value := of.meaning(node)) is nothing and not on:
            return None
        return Name(self._known(self._is(value, Noise, "a noise model", node), node))

    def _result(self, node: ast.expr) -> Name | Index:
        """``q``, or ``a[t]`` in a loop."""
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            name = node.value.id
            if name not in self.tables:
                self.of.fail(f"say first what {name} is, as in {name} = bits(3, 2)", node)
            found = self.other(node)
            assert isinstance(found, Index)
            return found
        return Name(self._one_name(node, "a result of the program"), place=self.of.place(node))

    def _places(self, node: ast.expr) -> tuple[ast.expr, tuple[Expression, ...]]:
        """``Flip(p).on(q[0], q[1])``: the noise, and the qubits that have it."""
        if not (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "on"
        ):
            return node, ()
        if not node.args or node.keywords:
            self.of.fail("write the qubits with this noise, as in Flip(p).on(q[0], q[1])", node)
        return node.func.value, tuple(map(self.read, node.args))

    def _one_name(self, node: ast.expr | None, what: str) -> str:
        if not isinstance(node, ast.Name):
            self.of.fail(f"write one name for {what}", node or self.of.tree)
        return node.id

    def _object(self, node: ast.Call) -> Any:
        """What is called, from outside or by a name that the function uses again."""
        return self.of.called(node)

    def _is(self, value: Any, kind: type, what: str, node: ast.AST) -> Any:
        if not isinstance(value, kind):
            name = ast.unparse(node.func if isinstance(node, ast.Call) else node)
            self.of.fail(f"{name} is not {what} with a specification", node)
        return value

    def _called(self, node: ast.expr, kind: type, what: str) -> Apply:
        """``Wait(q)``"""
        if not isinstance(node, ast.Call) or node.keywords:
            self.of.fail(f"write {what} with what goes in, without names", node)
        value = self._is(self._object(node), kind, what, node)
        place = self.of.place(node)
        head = Name(self._known(value, node), place=place)
        return Apply(head, tuple(map(self.read, node.args)), place=place)

    def _known(self, value: Any, node: ast.AST) -> str:
        """The name that an object has in its own text."""
        name = named(value)
        if self.names.setdefault(name, value) != value:
            self.of.fail(f"two different parts of this theorem have the name {name}", node)
        return name

    def _ensured(
        self,
    ) -> tuple[Expression, Expression | None, Expression | None, Expression | None]:
        """The event, and the ends of its probability."""
        of = self.of
        if len(of.ensures) != 1 or of.ensures[0].when is not None:
            where = of.ensures[1].of if len(of.ensures) > 1 else of.tree
            of.fail("write one assertion, as in ensures(ℙ(E) <= 3 * p**2)", where)
        node = of.ensures[0].of
        signs = (
            [self.comparisons.get(type(op)) for op in node.ops]
            if isinstance(node, ast.Compare)
            else []
        )
        sides = [node.left, *node.comparators] if isinstance(node, ast.Compare) else [node]
        at = [i for i, side in enumerate(sides) if of.called(side) is P]
        if len(at) != 1 or not signs or len({*signs}) > 1 or signs[0] in ("≠", None):
            of.fail("write ensures(ℙ(E) == q), ensures(ℙ(E) <= q) or ensures(q <= ℙ(E) <= r)", node)
        (i,), sign = at, signs[0]
        if sign == "≥":
            sides, i, sign = sides[::-1], len(sides) - 1 - i, "≤"
        asked = of.argument(sides[i], P)
        assert asked is not None
        event, ends = (
            self.read(asked),
            [None if k == i else self.read(x) for k, x in enumerate(sides)],
        )
        if sign == "=":
            if len(sides) != 2:
                of.fail("write ensures(ℙ(E) == q)", node)
            return event, None, ends[1 - i], None
        if len(sides) == 3 and i != 1:
            of.fail("write ensures(q <= ℙ(E) <= r)", node)
        return event, ends[0] if i else None, None, ends[-1] if i < len(sides) - 1 else None

    def refuse(self, node: ast.AST) -> NoReturn:
        """What a theorem does not have."""
        called = self.of.called(node) if isinstance(node, ast.Call) else ...
        if isinstance(called, (WrittenDecoder, Specified, Noise)):
            self.of.fail("a program, a noise model or a decoder stands alone on its line", node)
        super().refuse(node)


def letter(value: Any) -> str | None:
    """``X`` or ``Z̄``, if this is one of the letters of LogicalQ."""
    own = value.tree if type(value) is Letters else None
    return own.text if isinstance(own, Name) else None


def named(value: Any) -> str:
    """The name of an object in its own text."""
    return str(value.definition.name if isinstance(value, (Specified, Noise)) else value.name)


class _Normal(Normal):
    """The names of the parts are those of their texts."""

    def spelled(self, value: Any) -> str | None:
        """``Wait``, whatever its name is in Python."""
        if isinstance(value, (Specified, Noise, WrittenDecoder, Code)):
            return named(value)
        return letter(value) or super().spelled(value)


# Written as Python


def _node(e: Expression) -> ast.expr:
    """An expression as Python."""
    if isinstance(e, Number):
        value = text.raw(str(abs(e.value) if e.value < 0 else e).strip("()"))
        return ast.UnaryOp(ast.USub(), value) if e.value < 0 else value
    if isinstance(e, Name):
        return text.raw(e.text)
    if isinstance(e, Index):
        return ast.Subscript(_node(e.of), _node(e.at), ast.Load())
    if isinstance(e, Apply):
        return ast.Call(_node(e.head), [*map(_node, e.arguments)], [])
    if isinstance(e, Unary):
        return ast.UnaryOp(ast.Not() if e.sign == "¬" else ast.USub(), _node(e.of))
    if isinstance(e, Quantified):
        over = ast.comprehension(text.raw(e.over.name), _over(e.over), [], 0)
        return text.call(EACH[e.sign], ast.GeneratorExp(_node(e.of), [over]))
    assert isinstance(e, Binary)
    first, *others = map(_node, e.parts)
    if e.sign in ("∧", "∨"):
        return ast.BoolOp(ast.And() if e.sign == "∧" else ast.Or(), [first, *others])
    if kind := next((k for k, sign in Reader.comparisons.items() if sign == e.sign), None):
        return ast.Compare(first, [kind() for _ in others], others)
    operation = next(k for k, sign in Reader.operations.items() if sign == e.sign)
    for other in others:
        first = ast.BinOp(first, operation(), other)
    return first


def _over(r: Range) -> ast.expr:
    """``range(12)``"""
    assert isinstance(r.last, Number)
    ends = [r.first] * (r.first != Number(0)) + [Number(r.last.value + 1)]
    return text.call("range", *map(_node, ends))


def _set(of: Members) -> ast.expr:
    """``{q[0], q[2]}``, ``{q[i] for i in range(36)}`` or ``set()``"""
    parts = [*map(_node, of.parts)]
    if of.over:
        return ast.SetComp(
            parts[0], [ast.comprehension(text.raw(of.over.name), _over(of.over), [], 0)]
        )
    return ast.Set(parts) if parts else text.call("set")


def _assign(names: Iterator[str] | tuple[str, ...], value: ast.expr) -> ast.stmt:
    to = [text.raw(n) for n in names]
    return ast.Assign([to[0] if len(to) == 1 else ast.Tuple([*to], ast.Store())], value)


def _runs(runs: Sequence[Runs]) -> list[ast.stmt]:
    """The programs, each below its noise."""
    made: list[ast.stmt] = []
    for one in runs:
        if isinstance(one, Loop):
            inside = _runs(one.body)
            for r in reversed(one.over):
                inside = [ast.For(text.raw(r.name), _over(r), inside, [])]
            made += inside
        else:
            noise = _node(one.noise) if one.noise else text.raw(NOTHING)
            if one.on:
                noise = ast.Call(ast.Attribute(noise, "on", ast.Load()), [*map(_node, one.on)], [])
            results = [*map(_node, one.results)]
            to = results[0] if len(results) == 1 else ast.Tuple(results, ast.Store())
            body: list[ast.stmt] = [ast.Assign([to], _node(one.program))]
            made.append(ast.With([ast.withitem(noise)], body))
    return made


def as_python(tree: Assertion, tables: Mapping[str, Sequence[int]] | None = None) -> str:
    """The theorem as a function.

    Args:
        tree: The theorem.
        tables: The results of a loop that have numbers, such as ``a[t]``: how many turns there are, and how many bits in each.
    """
    of = text.call("ℙ", _node(tree.event))
    if tree.value is not None:
        says: ast.expr = ast.Compare(of, [ast.Eq()], [_node(tree.value)])
    elif tree.low is None:
        assert tree.high is not None
        says = ast.Compare(of, [ast.LtE()], [_node(tree.high)])
    elif tree.high is None:
        says = ast.Compare(of, [ast.GtE()], [_node(tree.low)])
    else:
        says = ast.Compare(_node(tree.low), [ast.LtE(), ast.LtE()], [of, _node(tree.high)])
    before = [*map(_node, (*tree.range, *tree.known))]
    body: list[ast.stmt] = [ast.Expr(text.call("requires", *before))] if before else []
    body += [
        *(
            _assign((name,), text.call("bits", *(text.raw(str(n)) for n in sizes)))
            for name, sizes in (tables or {}).items()
        ),
        *(_assign((name,), _set(of)) for name, of in tree.sets),
        *_runs(tree.runs),
        _assign((tree.answer,), _node(tree.decoder)),
        *(_assign((name,), _node(event)) for name, event in tree.lets),
        ast.Expr(text.call("ensures", says)),
    ]
    given = [
        (n, str(t.type).replace("^", "**"))
        for t in (*tree.parameters, *tree.inputs)
        for n in t.names
    ]
    return text.function("theorem", tree.name, given, body)


def of_function(
    function: Callable[..., Any],
) -> tuple[Assertion, dict[str, Any], dict[str, tuple[int, ...]]]:
    """The tree of a function, what the names of its parts mean, and the sizes that it gives.

    Raises:
        LanguageError: If there is a mistake. The message has the line in the file.
        ValueError: If there is no source.
    """
    of = Function(function)
    reader = Reader(of)
    tree, names = reader.parts()
    compare(of, as_python(tree, reader.tables), _Normal)
    return finished(tree), names, reader.tables


__all__ = ["P", "as_python", "of_function"]
