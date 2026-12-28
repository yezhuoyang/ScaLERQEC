"""Codes, programs and noise models as Python functions: there and back, see :mod:`scalerqec.language.python_back`."""

from __future__ import annotations

import ast
import unicodedata
from collections.abc import Collection
from fractions import Fraction
from typing import Any

import numpy as np

from ...language.checked import Numbered
from ...language.python_back import Normal
from ...language.python_text import raw
from .._built import Letters
from .._meaning import is_code
from .text import LETTERS


class LogicalNormal(Normal):
    """What several ways to write a code or a program have in common.

    ======================================  =====================================================
    ``range(a, b)``, ``i < n``              with the last number: ``i <= n - 1``. Numbers that are added stand right
    ``*(P >> Q for i in range(n))``         ``all(P >> Q for i in range(n))``
    ``q: Rep3``, ``requires(q in Rep3)``    a list of all types at the top. ``d = bits(2)`` and ``ensures(d in 𝔹**2)`` stand there, too
    ``apply(X(b), when=z)``                 ``X(b, when=z)``
    ``Rep3.S[0](q)``, if q is such a block  ``S[0](q)``
    ``return [P, Q]``                       ``return P, Q``
    a matrix from outside                   an assignment below ``ensures``
    ======================================  =====================================================
    """

    whole = True
    """Whether all numbers that are compared are whole numbers."""
    plain = ""
    """The type of a parameter without one."""
    blocks: Collection[str] = ()
    """The names of blocks, of which the reader knows the code."""

    def __init__(self, *given: Any, **named: Any):
        super().__init__(*given, **named)
        self.types: dict[str, ast.expr] = {}
        self.tables: dict[str, ast.expr] = {}

    def spelled(self, value: Any) -> str | None:
        """The names of codes, programs and letters."""
        if isinstance(value, Letters):
            name = str(value.tree)
        elif isinstance(value, Numbered):
            name = value.title
        else:
            return super().spelled(value)
        return unicodedata.normalize("NFKC", name)

    def _outer(self, node: ast.expr) -> ast.expr:
        assert self.of is not None
        value, name = self.of.meaning(node), None
        if isinstance(value, Letters) and str(value.tree) not in LETTERS:
            return _call("Letters", ast.Constant(str(value.tree)))
        if is_code(value) and value.numbers:
            return _call(value.title, *(ast.Constant(n) for n in value.numbers.values()))
        if isinstance(value, Fraction) and set(_primes(value.denominator)) - {2, 5}:
            return ast.BinOp(
                ast.Constant(value.numerator), ast.Div(), ast.Constant(value.denominator)
            )
        if isinstance(node, ast.Name) and _is_table(value):
            name, rows = node.id, value.toarray() if hasattr(value, "toarray") else value
            self.tables[name] = ast.List(
                [
                    ast.List([ast.Constant(int(x)) for x in row], ast.Load())
                    for row in np.asarray(rows)
                ],
                ast.Load(),
            )
            return node
        return super()._outer(node)

    def function(self, tree: ast.FunctionDef) -> ast.FunctionDef:
        """The whole function. The types stand at the top, in the order of their names."""
        tree = super().function(tree)
        for a in tree.args.args:
            if a.annotation is not None:
                self.types[a.arg] = a.annotation
                a.annotation = None
        body = list[ast.stmt]()
        for node in tree.body:
            call = node.value if isinstance(node, ast.Expr) else None
            word = (
                call.func.id
                if isinstance(call, ast.Call) and isinstance(call.func, ast.Name)
                else ""
            )
            if isinstance(call, ast.Call) and word in ("requires", "ensures"):
                call.args = [x for x in call.args if not self._typed(x)]
                if not call.args:
                    continue
            if not self._declared(node):
                body.append(node)
        if isinstance(last := body[-1] if body else None, ast.Return):
            if last.value is None:
                body.pop()
            last.value = _alone(last.value)
            if isinstance(last.value, ast.List):
                last.value = ast.copy_location(ast.Tuple(last.value.elts, ast.Load()), last.value)
        for a in tree.args.args if self.plain else ():
            self.types.setdefault(a.arg, raw(self.plain))
        first: list[ast.stmt] = [
            ast.Expr(ast.Compare(raw(name), [ast.In()], [self._type(self.types[name])]))
            for name in sorted(self.types)
        ]
        tables: list[ast.stmt] = [ast.Assign([raw(n)], t) for n, t in self.tables.items()]
        for node in [*first, *tables]:
            ast.fix_missing_locations(ast.copy_location(node, tree))
        said = next((i for i, x in enumerate(body) if not isinstance(x, ast.Expr)), len(body))
        tree.body = [*first, *body[:said], *tables, *body[said:]]
        return tree

    def _typed(self, node: ast.expr) -> bool:
        """Whether this is ``q in Rep3``. Then it is remembered."""
        if not (
            isinstance(node, ast.Compare)
            and isinstance(node.ops[0], ast.In)
            and isinstance(node.left, ast.Name)
        ):
            return False
        self.types[node.left.id] = node.comparators[0]
        return True

    def _declared(self, node: ast.stmt) -> bool:
        """Whether this is ``d = bits(2)``. Then its size is remembered."""
        if not (isinstance(node, ast.Assign) and isinstance(node.value, ast.Call)):
            return False
        func, to, given = node.value.func, node.targets[0], node.value.args
        if not (
            isinstance(func, ast.Name)
            and func.id in ("bits", "qubits")
            and isinstance(to, ast.Name)
        ):
            return False
        if given:
            size = given[0] if len(given) == 1 else ast.Tuple(given, ast.Load())
            self.types[to.id] = ast.BinOp(raw("B" if func.id == "bits" else "Q"), ast.Pow(), size)
        return True

    # -------- expressions

    def visit_Starred(self, node: ast.Starred) -> ast.expr:
        """``*(P for i in r)`` is ``all(P for i in r)``."""
        if isinstance(node.value, ast.GeneratorExp):
            return self.visit(ast.copy_location(_call("all", node.value), node))
        return self._parts(node)

    def visit_Compare(self, node: ast.Compare) -> ast.expr:
        """``a < b`` is ``a <= b - 1``."""
        found = super().visit_Compare(node)
        for one in found.values if isinstance(found, ast.BoolOp) else [found]:
            if self.whole and isinstance(one, ast.Compare):
                _moved(one)
                one.comparators = [_alone(one.comparators[0])]
        return found

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        """``[P] + [Q]`` is ``[P, Q]``."""
        found = self._parts(node)
        left, right = found.left, found.right
        if isinstance(found.op, ast.Add) and isinstance(right, ast.List):
            if isinstance(left, ast.List):
                return ast.copy_location(ast.List([*left.elts, *right.elts], ast.Load()), node)
            if isinstance(left, ast.BinOp) and isinstance(left.right, ast.List):
                left.right.elts += right.elts
                return left
        return found

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """``range(a, b)`` has its last number, and ``apply(X(b))`` is ``X(b)``."""
        found = super().visit_Call(node)
        if isinstance(found, ast.Call) and found.args and isinstance(found.args[0], ast.Name):
            head = found.func.value if isinstance(found.func, ast.Subscript) else found.func
            if isinstance(head, ast.Attribute):
                head.attr = _BARS.get(head.attr, head.attr)
                if found.args[0].id in self.blocks:
                    plain = ast.copy_location(ast.Name(head.attr, ast.Load()), head)
                    if isinstance(found.func, ast.Subscript):
                        found.func.value = plain
                    else:
                        found.func = plain
        name = (
            found.func.id
            if isinstance(found, ast.Call) and isinstance(found.func, ast.Name)
            else ""
        )
        if isinstance(found, ast.Call) and name == "range":
            first, last = found.args if len(found.args) == 2 else (ast.Constant(0), found.args[0])
            found.args = [first, _plus(*_split(last, -1))]
        elif (
            isinstance(found, ast.Call)
            and name == "apply"
            and len(found.args) == 1
            and isinstance(of := found.args[0], ast.Call)
        ):
            of.keywords += found.keywords
            return of
        return found


class CodeNormal(LogicalNormal):
    """The same for a code. ``def Surface(d)`` is ``def Surface(d: ℕ)``."""

    plain = "int"


class NoiseNormal(LogicalNormal):
    """The same for a noise model.

    ======================================  =====================================================
    ``requires(p <= 1 / 2)``                ``ensures(p <= 1 / 2)``
    ``at("round")``                         ``at.round``
    ``return {gate1: [flip(p)]}``           ``return {gate1: flip(p)}``
    ``a, b = qubits(2)``                    nothing
    ======================================  =====================================================
    """

    whole = False

    def function(self, tree: ast.FunctionDef) -> ast.FunctionDef:
        """The whole function."""
        tree = super().function(tree)
        said, body = list[ast.stmt](), list[ast.stmt]()
        for node in tree.body:
            call = node.value if isinstance(node, ast.Expr) else None
            if isinstance(call, ast.Call):  # requires(...) or ensures(...)
                said += [ast.copy_location(ast.Expr(x), x) for x in call.args]
            else:
                body.append(node)
        tree.body = [*said, *body]
        return tree

    def _declared(self, node: ast.stmt) -> bool:
        """Names for qubits say nothing."""
        value = node.value if isinstance(node, ast.Assign) else None
        return (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Name)
            and value.func.id == "qubits"
        )

    def visit_Call(self, node: ast.Call) -> ast.expr:
        """``at("round")``."""
        found = super().visit_Call(node)
        if (
            isinstance(found, ast.Call)
            and isinstance(found.func, ast.Name)
            and found.func.id == "at"
            and isinstance(name := found.args[0], ast.Constant)
        ):
            return ast.copy_location(ast.Attribute(found.func, str(name.value), ast.Load()), found)
        return found

    def visit_Dict(self, node: ast.Dict) -> ast.expr:
        """A list with one channel."""
        node.values = [
            v.elts[0] if isinstance(v, ast.List) and len(v.elts) == 1 else v for v in node.values
        ]
        return self._parts(node)


_BARS = {"Xbar": "X̄", "Zbar": "Z̄"}


def _alone(node: Any) -> Any:
    """``P`` for ``[P]``."""
    return node.elts[0] if isinstance(node, (ast.List, ast.Tuple)) and len(node.elts) == 1 else node


def _call(name: str, *given: ast.expr) -> ast.Call:
    return ast.Call(raw(name), [*given], [])


def _primes(n: int) -> list[int]:
    found, p = [], 2
    while n > 1:
        while n % p == 0:
            found.append(p)
            n //= p
        p += 1
    return found


def _is_table(value: Any) -> bool:
    """Whether this is a matrix from outside."""
    return hasattr(value, "toarray") or isinstance(value, (list, tuple, np.ndarray))


def _split(node: ast.expr, k: int = 0) -> tuple[ast.expr | None, int]:
    """``x + 2`` as x and 2, and a number alone as None and this number, and all of it with `k` more."""
    while isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
        if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int)):
            break
        k += node.right.value if isinstance(node.op, ast.Add) else -node.right.value
        node = node.left
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return None, k + node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return None, k - node.operand.value
    return node, k


def _plus(of: ast.expr | None, k: int) -> ast.expr:
    number = ast.Constant(k)
    return number if of is None else ast.BinOp(of, ast.Add(), number)


def _moved(node: ast.Compare) -> None:
    """``a + 1 <= b`` as ``a <= b - 1``, and the same for ``<``, ``>`` and ``>=``."""
    kinds = {
        ast.Lt: (ast.LtE, -1),
        ast.LtE: (ast.LtE, 0),
        ast.Gt: (ast.GtE, 1),
        ast.GtE: (ast.GtE, 0),
    }
    if type(node.ops[0]) not in kinds:
        return
    op, more = kinds[type(node.ops[0])]
    (left, j), (right, k) = _split(node.left), _split(node.comparators[0])
    node.ops = [op()]
    node.left = left or ast.Constant(0)
    node.comparators = [_plus(right, k - j + more)]


__all__ = ["CodeNormal", "LogicalNormal", "NoiseNormal"]
