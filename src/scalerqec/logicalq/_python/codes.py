"""Codes as Python functions: how they are read."""

from __future__ import annotations

import ast
from dataclasses import replace
from typing import Any

import numpy as np

from ...language.expressions import (
    Binary,
    Expression,
    Name,
    Promise,
)
from ...language.python import Function
from ...language.shown import many
from ...language.words import (
    assume,
    at_most,
    weight,
)
from .. import _matrices as matrices
from .._built import Xbar, Zbar
from .._syntax import (
    Claims,
    CodeDef,
    Each,
    Inside,
    Size,
    grouped,
)
from . import words
from .expressions import Expressions, among


class CodeReader(Expressions):
    """Reads a function with ``@code``."""

    def __init__(self, of: Function):
        super().__init__(of)
        self.tables: dict[str, matrices.Where] = {}  # the matrices from outside

    def definition(self) -> CodeDef:
        """The whole code."""
        of, place = self.of, self.of.place(self.of.tree)
        parameters = self.parameters(plain="ℕ")
        claimed = self.claims()
        node = of.result
        if node is None:
            of.fail("a code returns its checks: return [P, Q], or return {X: A, Z: B}", of.tree)
        where = tuple(map(self.where, of.body))
        checks: tuple[Each, ...] | tuple[matrices.Rows, ...] | Inside
        if isinstance(node, ast.Dict):
            checks = self.rows(node)
        elif of.body:
            of.fail("a code has ensures(...) and return, and names only for matrices", of.body[0])
        elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.MatMult):
            outer, inner = self.code(node.left), self.code(node.right)
            if outer is None or inner is None:
                of.fail("write Outer(m) @ Inner(d), with two codes", node)
            checks = Inside(outer, inner, place=of.place(node))
        else:
            checks = self.family(node, self.row)
        return CodeDef(
            of.name,
            grouped(parameters.values()),
            claimed,
            checks,
            (*self.tables.values(), *where),
            place=place,
        )

    def row(self, node: ast.expr) -> Expression:
        """An operator, or ``"XZZXI"``."""
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return Name(self.letters(node), place=self.of.place(node))
        return self.read(node)

    # -------- the specification

    def claims(self) -> Claims:
        """``parameters(n, k, d)``, ``X̄ == P``, ``Z̄ == Q`` and promises."""
        size, bars, promises = None, dict[str, tuple[Each, ...]](), list[Promise]()
        for promise in self.of.ensures:
            node = promise.of
            if promise.when is not None:
                self.of.fail("a code has no when= here", promise.when)
            if self.of.called(node) is words.parameters:
                if size:
                    self.of.fail("parameters(...) stands here once", node)
                assert isinstance(node, ast.Call)
                size = self.size(node)
            elif bar := self.bar(node):
                assert isinstance(node, ast.Compare)
                if bar in bars:
                    self.of.fail(f"{bar} is there already", node)
                bars[bar] = self.family(node.comparators[0], self.row)
            else:
                promises.append(self.promise(node))
        if size is None:
            self.of.fail(
                "say how many qubits the code has: ensures(parameters(n, k, d))", self.of.tree
            )
        if len(bars) == 1:
            self.of.fail("X̄ and Z̄ are given both, or none of them", self.of.tree)
        return Claims(size, bars.get("X̄"), bars.get("Z̄"), tuple(promises), place=size.place)

    def bar(self, node: ast.expr) -> str:
        """X̄ or Z̄, if this is ``X̄ == ...``."""
        if not (
            isinstance(node, ast.Compare) and len(node.ops) == 1 and isinstance(node.ops[0], ast.Eq)
        ):
            return ""
        return {id(Xbar): "X̄", id(Zbar): "Z̄"}.get(id(self.of.meaning(node.left)), "")

    def size(self, node: ast.Call) -> Size:
        """``parameters(n, k, at_least(d))``."""
        if node.keywords or len(node.args) not in (2, 3):
            self.of.fail("write parameters(n, k) or parameters(n, k, d)", node)
        n, k = map(self.read, node.args[:2])
        if len(node.args) == 2:
            return Size(n, k, place=self.of.place(node))
        last, sign = node.args[2], ""
        for word, s in ((words.at_least, "≥"), (at_most, "≤")):
            if (inner := self.of.argument(last, word)) is not None:
                last, sign = inner, s
        return Size(n, k, self.read(last), sign, place=self.of.place(node))

    def promise(self, node: ast.expr) -> Promise:
        """``weight <= 4``, ``distance >= d``, ``CSS`` or ``assume(...)``."""
        place = self.of.place(node)
        if (inner := self.of.argument(node, assume)) is not None:
            return replace(self.promise(inner), assumed=True, place=place)
        if self.of.meaning(node) is words.CSS:
            return Promise(Name("CSS", place=place), place=place)
        signs = {id(words.distance): "≥≤=", id(weight): "≤", id(words.degree): "≤"}
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left, sign = self.of.meaning(node.left), self.comparisons.get(type(node.ops[0]))
            if sign and sign in signs.get(id(left), ""):
                right = self.read(node.comparators[0])
                return Promise(
                    Binary(sign, (Name(left.name, place=place), right), place=place), place=place
                )
        self.of.fail(
            "a code can promise parameters(n, k, d), X̄ == P, Z̄ == Q, distance >= d, weight <= w, degree <= w and CSS",
            node,
        )

    # -------- matrices

    def rows(self, node: ast.Dict) -> tuple[matrices.Rows, ...]:
        """``{X: A, Z: B}``."""
        found = []
        for key, value in zip(node.keys, node.values):
            letter = self.of.meaning(key) if key is not None else None
            if not among(letter, words.X, words.Z):
                self.of.fail("write {X: A, Z: B} with a matrix for X and one for Z", key or node)
            found.append(matrices.Rows(str(letter), self.matrix(value), place=self.of.place(value)))
        return tuple(found)

    def where(self, node: ast.stmt) -> matrices.Where | matrices.Generators:
        """``h = [[1, 0], [0, 1]]`` or ``x, y = cyclic(12, 6)``."""
        both, place = self.of.assigned(node), self.of.place(node)
        if both is None:
            return self.refuse(node)
        to, value = both
        names = [*to.elts] if isinstance(to, (ast.Tuple, ast.List)) else [to]
        for name in names:
            if not isinstance(name, ast.Name):
                self.of.fail("left of = stand names of matrices", name)
        texts = tuple(n.id for n in names if isinstance(n, ast.Name))
        if self.of.called(value) is words.cyclic:
            assert isinstance(value, ast.Call)
            sizes = self.given(value)
            if len(sizes) != len(names):
                self.of.fail(f"{many(len(sizes), 'size')} and {many(len(names), 'name')}", node)
            return matrices.Generators(texts, sizes, place=place)
        if len(names) > 1:
            self.of.fail("write one assignment for each name", node)
        return matrices.Where(texts[0], self.matrix(value), place=place)

    def matrix(self, node: ast.expr) -> matrices.Matrix:
        """A matrix."""
        place, called = self.of.place(node), self.of.called(node)
        if isinstance(node, ast.Name) and node.id in self.of.local:
            return Name(node.id, place=place)
        if isinstance(node, ast.Name):
            return self.table(node)
        if isinstance(node, ast.Constant) and node.value == 1 and isinstance(node.value, int):
            return matrices.One(None, place=place)
        if isinstance(node, ast.List):
            return self.bits(node, node)
        if isinstance(node, ast.Attribute) and node.attr == "T":
            return matrices.Turned(self.matrix(node.value), place=place)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return matrices.Power(self.matrix(node.left), self.read(node.right), place=place)
        if isinstance(node, ast.BinOp) and type(node.op) in (ast.Add, ast.MatMult):
            kind = matrices.Plus if isinstance(node.op, ast.Add) else matrices.Times
            left, right = self.matrix(node.left), self.matrix(node.right)
            first = left.parts if isinstance(left, kind) else (left,)
            return kind((*first, right), place=place)
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Mult):
            self.of.fail("the product of two matrices is A @ B", node)
        if called is words.identity:
            assert isinstance(node, ast.Call)
            return matrices.One(self.read(self.values(node, 1, "n")[0]), place=place)
        if called is words.kron:
            assert isinstance(node, ast.Call)
            if len(node.args) < 2 or node.keywords:
                self.of.fail("write kron(A, B)", node)
            return matrices.Kron(tuple(map(self.matrix, node.args)), place=place)
        if called is words.block:
            assert isinstance(node, ast.Call)
            return self.blocks(self.values(node, 1, "[[A, B], [C, D]]")[0])
        self.of.fail(
            "a matrix is a name, [[1, 0], [0, 1]], identity(n), A.T, A + B, A @ B, kron(A, B) or block(...)",
            node,
        )

    def blocks(self, node: ast.expr) -> matrices.Matrix:
        """``[[A, B], [C, D]]`` in ``block(...)``."""
        rows = (
            [x.elts for x in node.elts if isinstance(x, ast.List)]
            if isinstance(node, ast.List)
            else []
        )
        if (
            not isinstance(node, ast.List)
            or not rows
            or len(rows) < len(node.elts)
            or not all(rows)
        ):
            self.of.fail("write block([[A, B], [C, D]])", node)
        if len(rows) == len(rows[0]) == 1:
            self.of.fail("this is one matrix only, and needs no block(...)", node)
        place, made = self.of.place(node), list[matrices.Matrix]()
        for row in rows:
            parts = tuple(map(self.matrix, row))
            made.append(matrices.Beside(parts, place=place) if len(parts) > 1 else parts[0])
        return matrices.Above(tuple(made), place=place) if len(made) > 1 else made[0]

    def bits(self, node: ast.AST, given: Any) -> matrices.Bits:
        """The rows of a matrix, from a list in the source or from outside."""
        if isinstance(given, ast.List):
            try:
                given = ast.literal_eval(given)
            except ValueError:
                self.of.fail(
                    "a matrix has rows of 0 and 1: [[1, 0], [0, 1]]. Matrices of matrices are block([[A, B]])",
                    node,
                )
        given = given.toarray() if hasattr(given, "toarray") else given  # a sparse matrix of SciPy
        try:
            table = np.asarray(given)
        except ValueError:
            table = np.zeros(0)
        if table.ndim != 2 or not table.size or not np.isin(table, (0, 1)).all():
            self.of.fail(
                "a matrix has rows of the same length with 0 and 1, such as [[1, 0], [0, 1]]", node
            )
        rows = ("".join(str(int(v)) for v in row) for row in table)
        return matrices.Bits(tuple(rows), place=self.of.place(node))

    def table(self, node: ast.Name) -> Name:
        """A matrix from outside: it becomes a part of the text."""
        if node.id not in self.tables:
            place = self.of.place(node)
            self.tables[node.id] = matrices.Where(
                node.id, self.bits(node, self.of.meaning(node)), place=place
            )
        return Name(node.id, place=self.of.place(node))


__all__ = ["CodeReader"]
