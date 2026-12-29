"""There and back: a tree is written as Python again, and compared with the function that it was read from.

`Normal` brings both into one spelling, and `compare` names the first part that differs. `matches` finds an expression with a given form.
"""

from __future__ import annotations

import ast
from collections.abc import Iterator, Mapping
from fractions import Fraction
from typing import Any

from .python import Function, Keywords, decimal, is_helper, loaded
from .words import spelled


class Normal(ast.NodeTransformer):
    """Brings a function into one spelling. It knows no language: only which ways to write something are the same in Python.

    ======================================  =====================================================
    ``x += y``                              ``x = x + y``
    ``a < b < c``                           ``a < b and b < c``
    ``(a and b) and c``                     ``a and b and c``
    ``x is None``                           ``x == None``
    ``range(0, n)``                         ``range(n)``
    ``all(b for i in r if a)``              ``all(implies(a, b) for i in r)``
    ``any(b for i in r if a)``              ``any(a and b for i in r)``
    ``all(a for i in r for j in q)``        ``all(all(a for j in q) for i in r)``, also for any, sum and xor
    ``ℝ``, ``𝔹``, ``ℕ``                     ``float``, ``bool``, ``int``, as the type of a parameter
    a number from outside                   its value
    a function that is only ``return``      what it returns
    ``requires(a)``, ``ensures(b, c)``      ``requires(a)``, ``ensures(b)``, ``ensures(c)``, at the top
    ======================================  =====================================================

    Comments, docstrings, ``pass`` and ``print(...)`` are left out.
    """

    ALIASES: Mapping[str, str] = {"R": "float", "B": "bool", "N": "int"}

    def __init__(
        self,
        of: Function | None = None,
        source: str = "",
        helpers: Mapping[str, ast.FunctionDef] | None = None,
    ):
        """What is brought into one spelling.

        Args:
            of: A function of a person. Its names from outside get their value.
            source: The text, if it was written from a tree.
            helpers: The other functions in it.
        """
        self.of, self.helpers = of, helpers or {}
        self.source = source if of is None else of.source
        self.bound: tuple[str, ...] = ()
        self.given: dict[str, ast.expr] = {}

    def spelled(self, value: Any) -> str | None:
        """The name of something from outside. A layer adds its codes, programs and so on."""
        if name := spelled(value):
            return name
        own = getattr(value, "__name__", None)
        known = isinstance(value, type) or getattr(value, "__module__", "") == "builtins"
        return own if known and isinstance(own, str) else None

    def function(self, tree: ast.FunctionDef) -> ast.FunctionDef:
        """The whole function."""
        body, first, last = [*tree.body], [], []
        if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            del body[0]
        kept: list[ast.stmt] = []
        for node in map(self.visit, body):
            if node is None:
                continue
            call = node.value if isinstance(node, ast.Expr) else None
            called = (
                call.func.id
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                else ""
            )
            if called == "requires":
                first.append(node)
            elif called == "ensures":
                assert isinstance(call, ast.Call)
                last += [
                    ast.Expr(ast.copy_location(ast.Call(call.func, [p], call.keywords), p))
                    for p in call.args
                ]
            else:
                kept.append(node)
        for a in tree.args.args:
            if a.annotation is not None:
                a.annotation = self._type(self.visit(a.annotation))
        tree.body, tree.decorator_list, tree.returns = [*first, *last, *kept], [], None
        return tree

    def _type(self, node: ast.expr) -> ast.expr:
        for part in ast.walk(node):
            if isinstance(part, ast.Name):
                part.id = self.ALIASES.get(part.id, part.id)
        return node

    # -------- names

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """A name from outside gets its value or its first name."""
        if node.id in self.bound or not isinstance(node.ctx, ast.Load):
            return node
        if node.id in self.given:
            return self.given[node.id]
        return self._outer(node) if self.of and node.id not in self.of.local else node

    def visit_Attribute(self, node: ast.Attribute) -> ast.expr:
        """``module.name``, too."""
        if self.of is not None and self.of.meaning(node) is not ...:
            return self._outer(node)
        return self._parts(node)

    def _parts(self, node: Any) -> Any:
        return super().generic_visit(node)

    def _outer(self, node: ast.expr) -> ast.expr:
        assert self.of is not None
        value = self.of.meaning(node)
        if isinstance(value, (float, Fraction)):
            return _at(_number(Fraction(str(value))), node)
        try:
            return _at(ast.Constant(int(value.__index__())), node)
        except (AttributeError, TypeError):
            name = self.spelled(value)
        return _at(ast.Name(name, ast.Load()), node) if name else node

    def visit_Constant(self, node: ast.Constant) -> ast.expr:
        """``True`` is 1, and ``0.10`` is ``0.1``."""
        if isinstance(node.value, bool):
            return _at(ast.Constant(int(node.value)), node)
        if isinstance(node.value, float):
            return _at(_number(decimal(node, self.source)), node)
        return node

    # -------- statements

    def visit_Pass(self, node: ast.Pass) -> None:
        """Nothing."""
        return None

    def visit_Expr(self, node: ast.Expr) -> ast.stmt | None:
        """``print(...)`` is nothing."""
        whole = self._parts(node)
        call = whole.value
        if isinstance(call, ast.Call) and isinstance(call.func, ast.Name):
            return None if call.func.id == "print" else whole
        return whole

    def _block(self, node: Any) -> Any:
        """A block of which nothing is left is ``pass``."""
        whole = self._parts(node)
        whole.body = whole.body or [_at(ast.Pass(), node)]
        return whole

    visit_If = visit_For = visit_With = _block

    def visit_While(self, node: ast.While) -> ast.stmt:
        """``while again == 1`` is ``while again``."""
        whole: ast.While = self._block(node)
        test = whole.test
        if isinstance(test, ast.Compare) and isinstance(test.ops[0], ast.Eq):
            one = test.comparators[0]
            if isinstance(one, ast.Constant) and one.value == 1:
                whole.test = test.left
        return whole

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.stmt:
        """``x += y``."""
        whole = _at(ast.BinOp(loaded(node.target), node.op, node.value), node)
        return self.visit(_at(ast.Assign([node.target], whole), node))

    def visit_AnnAssign(self, node: ast.AnnAssign) -> ast.stmt:
        """``x: int = y``."""
        assert node.value is not None
        return self.visit(_at(ast.Assign([node.target], node.value), node))

    # -------- expressions

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        """``a < b < c``, and ``is``."""
        sides = [node.left, *node.comparators]
        same = {ast.Is: ast.Eq, ast.IsNot: ast.NotEq}
        each: list[ast.expr] = [
            _at(ast.Compare(self.visit(a), [same.get(type(op), type(op))()], [self.visit(b)]), a)
            for op, a, b in zip(node.ops, sides, sides[1:])
        ]
        return each[0] if len(each) == 1 else _at(ast.BoolOp(ast.And(), each), node)

    def visit_BoolOp(self, node: ast.BoolOp) -> ast.expr:
        """``(a and b) and c``."""
        whole = self._parts(node)
        first = whole.values[0]
        if isinstance(first, ast.BoolOp) and type(first.op) is type(whole.op):
            whole.values = [*first.values, *whole.values[1:]]
        return whole

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """A function that is only ``return``, ``all(...)`` and so on, and ``range``."""
        if (inside := self._helper(node)) is not None:
            return inside
        if len(node.args) == 1 and isinstance(node.args[0], ast.GeneratorExp):
            return self._big(node, node.args[0])
        whole = self._parts(node)
        if (
            isinstance(whole.func, ast.Name)
            and whole.func.id == "range"
            and len(whole.args) == 2
            and isinstance(whole.args[0], ast.Constant)
            and whole.args[0].value == 0
        ):
            del whole.args[0]
        return whole

    def _big(self, node: ast.Call, of: ast.GeneratorExp) -> ast.expr:
        """``all(a for i in r for j in q if c)`` as calls with one ``for`` each."""
        kept, self.bound = self.bound, self.bound + tuple(_stored_in(of))
        try:
            over = [self._parts(g) for g in of.generators]
            inner = self.visit(of.elt)
            func = self.visit(node.func)
        finally:
            self.bound = kept
        name = func.id if isinstance(func, ast.Name) else ""
        for g in reversed(over):
            if g.ifs and name in ("all", "any"):
                when = g.ifs[0] if len(g.ifs) == 1 else _at(ast.BoolOp(ast.And(), g.ifs), of)
                if name == "all":
                    inner = _at(ast.Call(ast.Name("implies", ast.Load()), [when, inner], []), of)
                else:
                    inner = self.visit_BoolOp(_at(ast.BoolOp(ast.And(), [when, inner]), of))
                g.ifs = []
            inner = _at(ast.Call(func, [_at(ast.GeneratorExp(inner, [g]), of)], []), node)
        return inner

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> ast.expr:
        """The names after ``for`` belong to it."""
        kept, self.bound = self.bound, self.bound + tuple(_stored_in(node))
        try:
            return self._parts(node)
        finally:
            self.bound = kept

    def visit_ListComp(self, node: ast.ListComp) -> ast.expr:
        """The same for a list."""
        kept, self.bound = self.bound, self.bound + tuple(_stored_in(node))
        try:
            return self._parts(node)
        finally:
            self.bound = kept

    def _helper(self, node: ast.Call) -> ast.expr | None:
        """What a function returns that is only ``return``, with the values for its parameters."""
        inner, of = None, None
        if self.of is not None:
            called = self.of.called(node)
            if is_helper(called):
                of = Function(called)
                inner = of.tree
        elif isinstance(node.func, ast.Name):
            inner = self.helpers.get(node.func.id)
        if inner is None or not isinstance(inner.body[-1], ast.Return):
            return None
        same = type(self)(of, self.source, self.helpers)
        same.given = {a.arg: self.visit(v) for a, v in zip(inner.args.args, node.args)}
        result = inner.body[-1].value
        return None if result is None else _at(same.visit(result), node)


def _stored_in(of: ast.GeneratorExp | ast.ListComp) -> Iterator[str]:
    """The names after ``for`` in a comprehension."""
    for g in of.generators:
        yield from (n.id for n in ast.walk(g.target) if isinstance(n, ast.Name))


def _number(value: Fraction) -> ast.expr:
    """A number that is not whole, in one spelling."""
    return ast.Name(str(value), ast.Load())


def _at(new: Any, node: ast.AST) -> Any:
    """A new node at the place of another one."""
    return ast.copy_location(new, node)


def matches(form: str, node: ast.expr) -> dict[str, ast.expr] | None:
    """Whether an expression in the spelling of `Normal` has this form. Names with ``_`` before them stand for anything.

    Returns:
        What each of these names stands for, or None.
    """
    found: dict[str, ast.expr] = {}

    def same(a: Any, b: Any) -> bool:
        if isinstance(a, ast.Name) and a.id.startswith("_") and isinstance(b, ast.expr):
            return _first(found.setdefault(a.id, b), b) is None
        if isinstance(a, ast.AST):
            names = [n for n in a._fields if n not in _UNSEEN]
            return type(a) is type(b) and all(
                same(getattr(a, n, None), getattr(b, n, None)) for n in names
            )
        if isinstance(a, list):
            return len(a) == len(b) and all(map(same, a, b))
        return bool(a == b)

    whole = Normal().visit(ast.parse(form, mode="eval").body)
    return found if same(whole, node) else None


def filled(form: str, given: Mapping[str, ast.expr]) -> ast.expr:
    """The expression in a text, with these parts in the place of names."""

    class Put(ast.NodeTransformer):
        def visit_Name(self, node: ast.Name) -> ast.expr:
            return given.get(node.id, node)

    found: ast.expr = Put().visit(ast.parse(form, mode="eval").body)
    return found


_UNSEEN = ("ctx", "type_comment", "kind", "type_params")
"""The parts of a tree of Python that say nothing here."""


def compare(of: Function, written: str, normal: type[Normal] = Normal) -> None:
    """There and back: `written` is the tree of the function, written as Python again. Both have to be the same but for
    spelling.

    Raises:
        LanguageError: if they are not. The message has the first part that differs, as it stands in both.
    """
    *helpers, back = Keywords().visit(ast.parse(written)).body
    assert isinstance(back, ast.FunctionDef)
    known = {h.name: h for h in helpers if isinstance(h, ast.FunctionDef)}
    own = normal(of).function(of.parsed())
    different = _first(own, normal(None, written, known).function(back))
    if different is None:
        return
    here, there = (_said(x) for x in different)
    of.fail(
        f"ScaLERQEC reads {here!r} here and would write {there!r}. Write it in this way. If both mean something different, "
        "this is a mistake in ScaLERQEC, please report it",
        next((x for x in different if hasattr(x, "lineno")), of.tree),
    )


def _said(node: Any) -> str:
    if node is None:
        return "nothing"
    return ast.unparse(node).splitlines()[0] if isinstance(node, ast.AST) else repr(node)


_READABLE = (ast.Compare, ast.Call, ast.BinOp, ast.BoolOp, ast.stmt)
"""What says enough in a message. A name or a number alone does not."""


def _first(a: Any, b: Any) -> tuple[Any, Any] | None:
    """The smallest first parts in which two trees differ."""
    if type(a) is not type(b):
        return a, b
    if isinstance(a, ast.AST):
        for name in a._fields:
            if name in _UNSEEN:
                continue
            x, y = getattr(a, name, None), getattr(b, name, None)
            if (found := _first(x, y)) is not None:
                small = not any(isinstance(q, _READABLE) for q in found)
                return (a, b) if small and not isinstance(a, ast.FunctionDef) else found
        return None
    if isinstance(a, list):
        for x, y in zip(a, b):
            if (found := _first(x, y)) is not None:
                return found
        if len(a) != len(b):
            k = min(len(a), len(b))
            return (a[k] if k < len(a) else None), (b[k] if k < len(b) else None)
        return None
    return None if a == b else (a, b)


__all__ = ["Normal", "compare", "filled", "matches"]
