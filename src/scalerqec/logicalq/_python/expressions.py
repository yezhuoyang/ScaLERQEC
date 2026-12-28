"""Numbers, bits, operators, ranges and types in codes, programs and noise models that are Python functions."""

from __future__ import annotations

import ast
from collections.abc import Callable, Iterable, Mapping
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise
from typing import Any, ClassVar, TypeVar

from ...language.expressions import (
    Apply,
    Binary,
    Expression,
    Index,
    Name,
    Number,
    Product,
    Range,
    Type,
    Typed,
    Unary,
    Within,
)
from ...language.python import INSTEAD, Function, Reader
from ...language.shown import listed
from ...language.source import LanguageError, Node
from ...language.words import (
    Thing,
)
from .._built import Builder, Letters
from .._meaning import COMPARED, is_code
from .._syntax import (
    CodeDef,
    Def,
    Each,
    parse,
)
from . import words

T = TypeVar("T")

PLAIN = {
    **{id(t): "ℝ" for t in (words.R, float)},
    **{id(t): "𝔹" for t in (words.B, bool)},
    **{id(t): "ℕ" for t in (words.N, int)},
    id(words.Q): "𝒬",
}
"""The types that are no codes."""

# ---------------------------------------------------------------- numbers: ``range(n)`` is ``{0..n − 1}``


def one_less(e: Expression) -> Expression:
    """``e − 1``, in the way a person writes it: d for ``d + 1``, and ``d − 3`` for ``d − 2``."""
    if isinstance(e, Number):
        return _number(int(e.value) - 1, e)
    if isinstance(e, Unary) and e.sign == "−" and isinstance(e.of, Number):
        return _number(-int(e.of.value) - 1, e)
    return _shifted(e, "+", "−")


def one_more(e: Expression) -> Expression:
    """``e + 1``, so that `one_less` gives `e` back."""
    if isinstance(e, Number):
        made: Expression = _number(int(e.value) + 1, e)
    elif isinstance(e, Unary) and e.sign == "−" and isinstance(e.of, Number):
        made = _number(-int(e.of.value) + 1, e)
    else:
        made = _shifted(e, "−", "+")
    return made if one_less(made) == e else _joined("+", e, Number(1))


def _shifted(e: Expression, against: str, along: str) -> Expression:
    last = e.parts[-1] if isinstance(e, Binary) and e.sign in (against, along) else None
    if isinstance(e, Binary) and isinstance(last, Number):
        k = int(last.value) + (1 if e.sign == along else -1)
        if k > 0:
            return replace(e, parts=(*e.parts[:-1], Number(k)))
        if k == 0:
            return replace(e, parts=e.parts[:-1]) if len(e.parts) > 2 else e.parts[0]
    return _joined(along, e, Number(1))


def _number(n: int, like: Node) -> Expression:
    at = like.place
    return Number(n, place=at) if n >= 0 else Unary("−", Number(-n, place=at), place=at)


def _joined(sign: str, left: Expression, right: Expression) -> Binary:
    """``left + right``. ``a + b + c`` is one sum."""
    if isinstance(left, Binary) and left.sign == sign and sign not in ("^", *COMPARED):
        return replace(left, parts=(*left.parts, right))
    return Binary(sign, (left, right), place=left.place)


def among(value: Any, *things: Any) -> bool:
    """Whether the value is one of these. ``==`` has another meaning for letters, matrices and words."""
    return any(value is x for x in things)


# ---------------------------------------------------------------- expressions


class Expressions(Reader[Expression]):
    """What codes, programs and noise models have in common.

    Attributes:
        library: The codes and programs from outside that the function names.
    """

    operations: ClassVar[Mapping[type, str]] = {
        **Reader.operations,
        ast.FloorDiv: "/",
        ast.Mod: "%",
        ast.BitXor: "⊕",
    }
    instead: ClassVar[Mapping[type, str]] = {
        **INSTEAD,
        ast.Div: "write a // b, which has to be a whole number",
        ast.BitAnd: "write a and b",
        ast.BitOr: "write a or b",
        ast.Invert: "write not a",
        ast.While: "there is no while: a program ends for every n. Write for i in range(n), or match n",
    }

    def __init__(self, of: Function):
        super().__init__(of)
        self.library: dict[str, Any] = {}
        self.over: str | None = None  # inside of `case _` its number: n − 1 there is n in the text
        self.annotated = False  # in p: ℝ, the ℝ is from outside, also if there is a parameter R

    def number(self, value: int | Fraction, node: ast.expr) -> Expression:
        """Only whole numbers."""
        if isinstance(value, Fraction):
            self.of.fail("only whole numbers can stand here", node)
        return replace(_number(value, Node(place=self.of.place(node))))

    def name(self, name: str, node: ast.expr) -> Expression:
        """A name of the function."""
        found = Name(name, place=self.of.place(node))
        return _joined("+", found, Number(1)) if name == self.over else found

    def read(self, node: ast.expr) -> Expression:
        """An expression."""
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.left, ast.Name)
            and node.left.id == self.over
            and isinstance(node.right, ast.Constant)
            and node.right.value == 1
        ):
            return Name(node.left.id, place=self.of.place(node))
        return super().read(node)

    def unary(self, sign: str, of: Expression, node: ast.expr) -> Expression:
        """``¬ a`` or ``− a``."""
        return Unary(sign, of, place=self.of.place(node))

    def binary(self, sign: str, left: Expression, right: Expression, node: ast.expr) -> Expression:
        """Two values with a sign between them."""
        return replace(_joined(sign, left, right), place=self.of.place(node))

    def _comparison(self, node: ast.Compare) -> Expression:
        """``0 <= i < d`` is ``0 ≤ i ≤ d − 1``."""
        found: list[Expression] = []
        for op, (left, right) in zip(node.ops, pairwise([node.left, *node.comparators])):
            new = self.compared(op, left, right, node)
            old = found[-1] if found else None
            if (
                isinstance(new, Binary)
                and isinstance(old, Binary)
                and old.sign == new.sign != "≠"
                and old.parts[-1] == new.parts[0]
            ):
                found[-1] = replace(old, parts=(*old.parts, *new.parts[1:]))
            else:
                found.append(new)
        return self.joined("∧", found, node)

    def compared(
        self, op: ast.cmpop, left: ast.expr, right: ast.expr, node: ast.expr
    ) -> Expression:
        """One comparison. ``a < b`` is ``a ≤ b − 1``, because these are whole numbers."""
        if not isinstance(op, (ast.Lt, ast.Gt)):
            return super().compared(op, left, right, node)
        a, b = self.read(left), self.read(right)
        if isinstance(op, ast.Gt):
            b = one_more(b)
        elif isinstance(a, Number):
            a = one_more(a)
        else:
            b = one_less(b)
        return self.binary("≤" if isinstance(op, ast.Lt) else "≥", a, b, node)

    def from_outside(self, value: Any, node: ast.expr) -> Expression:
        """The letters X, Y and Z are from outside."""
        if isinstance(value, Letters) and not hasattr(value, "code"):
            return Name(str(value.tree), place=self.of.place(node))
        if isinstance(value, Thing):
            self.of.fail(f"{value.name} cannot stand here", node)
        return super().from_outside(value, node)

    def other(self, node: ast.expr) -> Expression:
        """``q[i]``, ``x[r, c]``, and ``X[3]`` in a code."""
        if not isinstance(node, ast.Subscript):
            return self.refuse(node)
        of = self.read(node.value) if isinstance(node.value, ast.Name) else None
        if not isinstance(of, Name):
            self.of.fail(
                "a part of something is q[i] or x[r, c], with a name before the brackets", node
            )
        two = isinstance(node.slice, ast.Tuple)
        each = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        if two and len(each) != 2 or any(isinstance(x, (ast.Slice, ast.Starred)) for x in each):
            self.of.fail("write q[i] or x[r, c], with one or two numbers", node)
        first, *more = map(self.read, each)
        return Index(of, first, *more, place=self.of.place(node))

    def given(self, node: ast.Call) -> tuple[Expression, ...]:
        """The values of a call, without names for them."""
        if node.keywords or any(isinstance(a, ast.Starred) for a in node.args):
            self.of.fail("give the values without their names", node)
        return tuple(map(self.read, node.args))

    def call(self, called: Any, node: ast.Call) -> Expression:
        """An operator such as ``X(a)``, ``S[i](q)`` or ``Letters("XZZXI")``, a product, or the smallest and the largest number."""
        if among(called, min, max):
            return Apply(Name(called.__name__), self.given(node), place=self.of.place(node))
        if called is words.prod:
            return self.product(node)
        if called is Letters:
            return Name(self.letters(*self.values(node, 1, '"XZZXI"')), place=self.of.place(node))
        if operator := self.operator(node):
            return operator
        if among(called, *words.DOING) or isinstance(called, Builder):
            self.of.fail(
                f"{ast.unparse(node.func)}(...) does something, so it stands alone right of =", node
            )
        return super().call(called, node)

    def operator(self, node: ast.Call) -> Expression | None:
        """``X(a)``, ``X̄[1](a)``, ``Letters("XX")(a, b)`` or ``Surface(3).S[0](m)``, or None if this is something else."""
        called = node.func
        at = [called.slice] if isinstance(called, ast.Subscript) else []
        func = called.value if isinstance(called, ast.Subscript) else called
        head, code = None, None
        if isinstance(func, ast.Attribute) and (code := self.code(func.value)):
            bars = {"S": "S", "X̄": "X̄", "Z̄": "Z̄", "Xbar": "X̄", "Zbar": "Z̄"}
            if func.attr not in bars:
                self.of.fail(f"a code has S[i], X̄ and Z̄, and no {func.attr}", node)
            head = Name(bars[func.attr], place=self.of.place(func))
        elif isinstance(func, ast.Call) and self.of.meaning(func.func) is Letters:
            head = Name(
                self.letters(func.args[0] if func.args else func), place=self.of.place(func)
            )
        elif isinstance(value := self.of.meaning(func), Letters):
            head = Name(str(value.tree), place=self.of.place(func))
        if head is None:
            return None
        whole = Index(head, self.read(at[0]), place=head.place) if at else head
        made = Apply(whole, self.given(node), place=self.of.place(node))
        return Within(code, made, place=made.place) if code else made

    def letters(self, node: ast.expr) -> str:
        """``"XZZXI"``."""
        text = node.value if isinstance(node, ast.Constant) else None
        if not isinstance(text, str) or not text or set(text) - set("IXYZ"):
            self.of.fail('write the letters I, X, Y and Z of an operator, such as "XZZXI"', node)
        return text

    # -------- for ... in range(...)

    def ranges(
        self, over: Iterable[ast.comprehension], then: Callable[[], T]
    ) -> tuple[tuple[Range, ...], T]:
        """The ranges after ``for``, and what `then` reads with their names."""
        kept, found = self.bound, list[Range]()
        try:
            for g in over:
                name = self.new(g.target)
                first, last = self.span(g.iter)
                self.bound = (*self.bound, name)
                where = None
                for condition in map(self.read, g.ifs):
                    where = condition if where is None else _joined("∧", where, condition)
                found.append(Range(name, first, last, where, place=self.of.place(g.target)))
            return tuple(found), then()
        finally:
            self.bound = kept

    def new(self, node: ast.expr) -> str:
        """The name after ``for``."""
        if not isinstance(node, ast.Name):
            self.of.fail("after for stands one name, and each has its own for", node)
        return node.id

    def span(self, node: ast.expr) -> tuple[Expression, Expression]:
        """The first and the last number of ``range(a, b)``."""
        if self.of.called(node) is not range:
            self.of.fail("write for i in range(n), or range(a, b)", node)
        assert isinstance(node, ast.Call)
        ends = self.given(node)
        if len(ends) > 2:
            self.of.fail("write range(a, b), and then if i % 2 == 0", node)
        if not ends:
            self.of.fail("write range(n), or range(a, b)", node)
        zero: Expression = Number(0, place=self.of.place(node))
        first, end = ends if len(ends) == 2 else (zero, ends[0])
        return first, one_less(end)

    def product(self, node: ast.Call) -> Expression:
        """``prod(P for i in range(n))``. Several ``for`` are products inside of each other."""
        if len(node.args) != 1 or node.keywords or not isinstance(node.args[0], ast.GeneratorExp):
            self.of.fail("write prod(P for i in range(n))", node)
        over = node.args[0]
        ranges, made = self.ranges(over.generators, lambda: self.read(over.elt))
        for r in reversed(ranges):
            made = Product(r, made, place=self.of.place(node))
        return made

    # -------- types

    def meaning(self, node: ast.expr) -> Any:
        """What the name of a type means."""
        outer = self.annotated and isinstance(node, ast.Name)
        return (
            self.of.outer(node) if outer and isinstance(node, ast.Name) else self.of.meaning(node)
        )

    def annotation(self, node: ast.expr, read: Callable[[ast.expr], T]) -> T:
        """What `read` makes of the type after a colon."""
        self.annotated = True
        try:
            return read(node)
        finally:
            self.annotated = False

    def code(self, node: ast.expr) -> Type | None:
        """``Rep3`` or ``Surface(d)``, or None if this is no code."""
        called = isinstance(node, ast.Call)
        value = self.meaning(node.func if isinstance(node, ast.Call) else node)
        if value is ... or not is_code(value):
            return None
        if value.numbers and called:
            self.of.fail(f"{value.name} has its numbers already", node)
        self.use(value, node)
        if value.numbers or not called:
            if value.missing:
                self.of.fail(
                    f"{value.title} needs {listed(value.missing)}, as in {value.title}(3)", node
                )
            return replace(value.type, place=self.of.place(node))
        assert isinstance(node, ast.Call)
        return Type(value.title, None, self.given(node), place=self.of.place(node))

    def use(self, value: Any, node: ast.AST) -> None:
        """A code or a program from outside. What is changed in it later changes nothing here."""
        new, have = value._with({}), self.library.get(value.title)
        if have is not None and have != new:
            self.of.fail(f"there is another {value.title} in this function", node)
        self.library[value.title] = new

    def type(self, node: ast.expr) -> Type:
        """``𝒬``, ``𝔹**n``, ``𝔹 ** (n, m)``, ``Rep3``, ``Surface(d)`` or ``Rep3[s]``."""
        place = self.of.place(node)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            table = isinstance(node.right, ast.Tuple)
            sizes = node.right.elts if isinstance(node.right, ast.Tuple) else [node.right]
            if table and len(sizes) != 2:
                self.of.fail("a table has two sizes: 𝔹 ** (n, m)", node)
            size, *columns = map(self.read, sizes)
            return replace(
                self.type(node.left),
                size=size,
                columns=columns[0] if columns else None,
                place=place,
            )
        if isinstance(node, ast.Subscript):
            of, signs = self.type(node.value), node.slice
            if isinstance(signs, ast.Constant) and signs.value is ...:
                return replace(of, signs="?", place=place)
            if not isinstance(signs, ast.Name):
                self.of.fail("write Rep3[s] with the name of the bits, or Rep3[...]", node)
            return replace(of, signs=signs.id, place=place)
        if code := self.code(node):
            return code
        if (plain := PLAIN.get(id(self.meaning(node)))) is None:
            self.of.fail(f"{self.of.text(node)!r} is no type: write 𝒬, 𝔹, ℕ, 𝔹**n, or a code", node)
        return Type(plain, place=place)

    def typed(self, node: ast.expr) -> tuple[str, Type] | None:
        """``q in Surface(d)``, or None if this is something else."""
        if not (
            isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.In)
        ):
            return None
        if not isinstance(node.left, ast.Name):
            self.of.fail("write q in Surface(d), with a name", node)
        return node.left.id, self.type(node.comparators[0])

    def parameters(self, plain: str = "") -> dict[str, Typed]:
        """The parameters with their types. Those without a type are `plain`."""
        found = dict[str, Typed]()
        for p in self.of.parameters:
            if p.type is not None:
                own = self.annotation(p.type, self.type)
                found[p.name] = Typed((p.name,), own, place=self.of.place(p.node))
        names = [p.name for p in self.of.parameters]
        for node in self.of.requires:
            new = self.typed(node)
            if new is None or new[0] not in names:
                self.of.fail(
                    "requires(...) says what the parameters are, such as q in Surface(d)", node
                )
            if new[0] in found:
                self.of.fail(f"{new[0]} has a type already", node)
            found[new[0]] = Typed((new[0],), new[1], place=self.of.place(node))
        for p in self.of.parameters:
            if p.name not in found and not plain:
                self.of.fail(
                    f"say what {p.name} is, such as {p.name}: 𝒬, or requires({p.name} in Surface(3))",
                    p.node,
                )
            found.setdefault(p.name, Typed((p.name,), Type(plain), place=self.of.place(p.node)))
        return {n: found[n] for n in names}

    # -------- lists of operators

    def family(self, node: ast.expr, one: Callable[[ast.expr], Expression]) -> tuple[Each, ...]:
        """``[P, Q]``, ``[P for i in range(n)]``, or a sum of such lists."""
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return self.family(node.left, one) + self.family(node.right, one)
        if isinstance(node, ast.ListComp):
            over, made = self.ranges(node.generators, lambda: one(node.elt))
            return (Each(made, over, place=self.of.place(node)),)
        if isinstance(node, (ast.List, ast.Tuple)):
            return tuple(Each(one(x), place=self.of.place(x)) for x in node.elts)
        return (Each(one(node), place=self.of.place(node)),)


def again(found: Def | CodeDef, of: Function) -> None:
    """The text of the tree has to give the same tree."""
    try:
        same = parse(str(found)) == (found,)
    except LanguageError as error:
        raise LanguageError(
            f"{error.reason}. This is the text:\n{found}", of.place(of.tree)
        ) from None
    if not same:
        of.fail(
            f"the text gives another tree. This is a mistake in ScaLERQEC, please report it:\n{found}",
            of.tree,
        )


__all__ = ["Expressions", "again", "among", "one_less", "one_more"]
