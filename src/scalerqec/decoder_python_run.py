"""Runs a decoder that is a Python function in Python, with words of 32 bits and the limits of the machine code.

``print`` and a debugger work there. Tests compare the answers with those of the machine code.
"""

from __future__ import annotations

import ast
import math
from collections.abc import Callable, Sequence
from typing import Any

from . import decoder_names as names
from .decoder_words import invariant
from .language import python as p
from .language.words import at_most, ensures, requires, spelled

_WORD = 0xFFFFFFFF


class _NoAnswer(Exception):
    """What ends a run without an answer."""


class _Row:
    """Numbers with places from 0 on. At any other place there is no answer."""

    def __init__(
        self, numbers: Sequence[Any], one_bit: bool = False, ghostly: bool = False, width: int = 0
    ):
        self.numbers, self.one_bit, self.ghostly = list(numbers), one_bit, ghostly
        self.width = width

    def _place(self, at: int | tuple[int, int]) -> int:
        """The rows stand one after the other."""
        return (at[0] * self.width + at[1]) & _WORD if isinstance(at, tuple) else at

    def __getitem__(self, at: int | tuple[int, int]) -> Any:
        at = self._place(at)
        if at < len(self.numbers):
            return self.numbers[at]
        if self.ghostly:
            return 0
        raise _NoAnswer

    def __setitem__(self, at: int | tuple[int, int], value: int) -> None:
        at = self._place(at)
        if at < len(self.numbers):
            self.numbers[at] = value & 1 if self.one_bit else value
        elif not self.ghostly:
            raise _NoAnswer

    def __repr__(self) -> str:
        return repr(self.numbers)


class _GraphOf:
    """The graph as the function sees it."""

    def __init__(self, g: names.Graph):
        self.detectors, self.edges, self.observables = g.detectors, len(g.edges), g.observables
        self.ends, self.near = _Row(g.lists("ends")), _Row(g.near)
        self.flips, self.weight = _Row([e[1] for e in g.edges]), _Row([e[2] for e in g.edges])
        self.chance = (
            self.weight
        )  # a decoder has one of them, and its graph has the numbers for this one


class _Run:
    """What the words of a decoder do in Python."""

    def __init__(self, turns: int):
        self.left = turns

    def turn(self) -> None:
        """One turn of a loop. All loops together have a limit."""
        if not self.left:
            raise _NoAnswer
        self.left -= 1

    @staticmethod
    def require(condition: Any) -> None:
        if not condition:
            raise _NoAnswer

    @staticmethod
    def array(*size: int) -> _Row:
        return _Row([0] * math.prod(size), width=size[-1])

    @staticmethod
    def bits(*size: int) -> _Row:
        return _Row([0] * math.prod(size), one_bit=True, width=size[-1])

    @staticmethod
    def ghost(value: Any) -> Any:
        if isinstance(value, _Row):
            value.ghostly = True
        return value

    @staticmethod
    def signed(word: int) -> int:
        return (word ^ 1 << 31) - (1 << 31)


class _Put(ast.NodeTransformer):
    """Puts expressions in the place of names."""

    def __init__(self, parts: dict[str, ast.expr]):
        self.parts = parts

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return self.parts.get(node.id, node)


def _new(text: str, at: ast.AST, **parts: ast.expr) -> Any:
    """The statement in a text, for the line of another one, with `parts` for its names."""
    made = ast.parse(text).body[0]
    for node in ast.walk(made):
        ast.copy_location(node, at)
    return _Put(parts).visit(made)


def _value(text: str, at: ast.AST, **parts: ast.expr) -> ast.expr:
    """The same for an expression."""
    return _new(text, at, **parts).value


def leading(
    of: p.Function, body: Sequence[ast.stmt]
) -> tuple[ast.expr | None, list[ast.expr], list[ast.stmt]]:
    """What stands in the first lines of a loop: the value of ``at_most``, those of ``invariant``, and the other lines."""
    left, facts = [*body], list[ast.expr]()

    def taken(what: Callable[..., Any]) -> ast.expr | None:
        first = left[0].value if left and isinstance(left[0], ast.Expr) else None
        found = None if first is None else of.argument(first, what)
        if found is not None:
            del left[0]
        return found

    limit = taken(at_most)
    while (fact := taken(invariant)) is not None:
        facts.append(fact)
    return limit, facts, left


class InPython(ast.NodeTransformer):
    """Changes a function so that Python computes with words of 32 bits and counts the turns of the loops. Every line
    stays where it is, for a debugger.
    """

    def __init__(self, of: p.Function):
        self.of, self.loops = of, 0
        self.outside: dict[str, Any] = {}
        tree = of.parsed()
        tree.decorator_list, tree.returns = [], None
        tree.args.args = tree.args.args[:2] if of.ensures else tree.args.args
        for argument in tree.args.args:
            argument.annotation = None
        tree.body = [
            node
            for node in tree.body
            if not isinstance(node, ast.Expr) or of.called(node.value) not in (requires, ensures)
        ]
        if of.result is None:
            tree.body.append(ast.copy_location(ast.Return(ast.Constant(0)), tree.body[-1]))
        made = ast.fix_missing_locations(ast.Module([self.visit(tree)], []))
        self.code = compile(ast.increment_lineno(made, of.line - 1), of.file, "exec")

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
        """The result has 32 bits."""
        left, right = self.visit(node.left), self.visit(node.right)
        if isinstance(node.op, (ast.LShift, ast.RShift)):
            right = _value("n & 31", node, n=right)
        whole = ast.copy_location(ast.BinOp(left, node.op, right), node)
        return _value(f"x & {_WORD}", node, x=whole)

    def _truth(self, node: ast.expr) -> ast.expr:
        whole = self.generic_visit(node)
        assert isinstance(whole, ast.expr)
        return _value("1 if x else 0", node, x=whole)

    visit_BoolOp = visit_Compare = visit_UnaryOp = _truth

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.stmt:
        """``x = x + y``, which has 32 bits, too."""
        to, value = self.of.assigned(node) or (node.target, node.value)
        return self.visit(ast.copy_location(ast.Assign([to], value), node))

    def visit_Name(self, node: ast.Name) -> ast.expr:
        """A name from outside gets its value now."""
        return node if node.id in self.of.local else self._outer(node, node.id)

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        """``module.name``, too."""
        if self.of.meaning(node) is ...:
            return self.generic_visit(node)
        return self._outer(node, f" {ast.unparse(node)}")

    def _outer(self, node: ast.expr, name: str) -> ast.expr:
        """Something from outside: a function, or a number."""
        found = self.of.meaning(node)
        if callable(found):
            self.outside[name] = found
            return ast.copy_location(ast.Name(name, ast.Load()), node)
        return ast.copy_location(ast.Constant(int(found.__index__())), node)

    def _loop(self, node: ast.While | ast.For) -> list[ast.stmt]:
        run = ast.Name(" run", ast.Load())
        before, each = [], [_new("run.turn()", node, run=run)]
        most, _, body = leading(self.of, node.body)
        if most is not None:
            self.loops += 1
            name = f" limit {self.loops}"  # no name of the function can be this one
            kept, new = ast.Name(name, ast.Load()), ast.Name(name, ast.Store())
            before.append(_new("n = most", most, n=new, most=self.visit(most)))
            each.append(_new("run.require(n)", most, run=run, n=kept))
            each.append(_new("n = left - 1", most, n=new, left=kept))
        node.body = body
        self.generic_visit(node)
        node.body = [*each, *node.body]
        return [*before, node]

    visit_While = visit_For = _loop

    def function(self, run: _Run) -> Callable[..., Any]:
        """The function for one run."""
        found: dict[str, Any] = {" run": run}
        for name, value in self.outside.items():
            own = spelled(value)
            found[name] = getattr(run, own) if own and hasattr(run, own) else value
            if isinstance(inside := getattr(value, "words", None), InPython):
                found[name] = inside.function(run)
        exec(self.code, found)
        made: Callable[..., Any] = found[self.of.name]
        return made

    def run(self, turns: int, g: names.Graph, s: Sequence[int]) -> int | None:
        """The answer of a decoder for this graph and this syndrome, or None."""
        try:
            answer = self.function(_Run(turns))(_GraphOf(g), _Row(s, one_bit=True))
        except _NoAnswer:
            return None
        return int(answer) & ((1 << g.observables) - 1)


__all__ = ["InPython", "leading"]
