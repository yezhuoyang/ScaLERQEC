"""A decoder that is written as a Python function.

It is the same language as in :mod:`scalerqec.decoder_language`, with the words of Python::

    from scalerqec.decoder_python import at_most, decoder, require

    @decoder("total, steps ≤ 100·g.edges²")
    def greedy(g, s):
        out = left = 0
        for d in range(g.detectors):
            left += s[d]
        while left > 0:
            at_most(g.detectors)                    # one edge in each turn
            best, pick = 0xffffffff, 0
            for e in range(g.edges):
                odd = 0
                for d in g.ends[e]:
                    odd += s[d]
                if odd > 0 and g.weight[e] < best:
                    best, pick = g.weight[e], e
            require(best < 0xffffffff)
            for d in g.ends[pick]:
                left = (left + 1) - 2 * s[d]
                s[d] ^= 1
            out ^= g.flips[pick]
        return out

    print(greedy)                                   # the text of the language
    logical_error_rate(circuit, decoder=greedy)

The function is read, not called: its source becomes a program, and the program is compiled and proved. So only what
the language has can stand in it, and an error names the line of the function. ``greedy.python(g, s)`` runs the function
itself in Python, with words of 32 bits and the same limits, and has the same answers as the compiled program. There
``print`` and a debugger work. In the program ``print`` is left out.

Lean checks that the compiled program is the one that ``print(greedy)`` shows, and that it keeps its promises. Until
then all functions refuse the decoder. ``greedy.compile(unproved=True)`` is for the time before: it is the same decoder,
and every result says that it is not proved.

=============================  ================================================================
in Python                      in the text
=============================  ================================================================
``x = y``, ``x += y``          ``x ← y``, ``x ← x + y``
``* ^ ==``, ``and or not``     ``· ⊕ =``, ``∧ ∨ ¬``
``range(n)``, ``range(a, b)``  ``i < n``, ``a ≤ i < b``
``at_most(n)``                 ``max n``, as the first line of a loop. Every ``while`` needs it
``array(n)``, ``bits(n)``      ``array a[n]``, ``bits b[n]``: all zero at the start
``require(c)``                 ``require c``: no answer if ``c`` is false
``signed(a) < signed(b)``      ``a <± b``: read as numbers with a sign. Also ``signed(a) >> b``
``invariant("…")``             ``invariant …``, after ``at_most``. The formula is a text
``ghost(bits(n))``             ``ghost bits x[n]``: only for the proof
``@part``                      ``def``: a function that is called as ``x = f(y, z)``, or alone
=============================  ================================================================

A number from outside of the function gets the value that it has when the function is read.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import textwrap
from collections.abc import Callable, Iterable, Iterator, Sequence
from pathlib import Path
from types import FunctionType
from typing import Any, NoReturn, TypeVar

from . import decoder_tree as t
from .decoder_language import WrittenDecoder, check_names
from .decoder_names import Graph
from .language.reader import tokens
from .language.shown import Text
from .language.source import LanguageError, PythonPlace, placed

_WORD = 0xFFFFFFFF
T = TypeVar("T")


# ---------------------------------------------------------------- the words of a decoder


def _outside(what: str) -> NoReturn:
    raise ValueError(f"{what} can only stand in a function with @decoder or @part")


def array(size: int) -> Any:
    """Many words of 32 bits, all 0 at the start.

    Example: ``parent = array(g.detectors + 1)``
    """
    _outside("array(n)")


def bits(size: int) -> Any:
    """The same with one bit for each entry."""
    _outside("bits(n)")


def ghost(value: Any) -> Any:
    """An array or a number that is only for the proof.

    Example: ``x = ghost(bits(g.edges))``
    """
    _outside("ghost(...)")


def at_most(turns: int) -> None:
    """How many turns a loop has at most, as its first line. After them there is no answer."""
    _outside("at_most(n)")


def invariant(formula: str) -> None:
    """What is true before every turn of a loop, and after the last."""
    _outside("invariant(...)")


def require(condition: Any) -> None:
    """There is no answer if the condition is false."""
    _outside("require(c)")


def signed(word: int) -> Any:
    """The word as a number with a sign, for a comparison of two such numbers or for ``signed(x) >> n``."""
    _outside("signed(x)")


_WORDS = {f: f.__name__ for f in (array, bits, ghost, at_most, invariant, require, signed)}


# ---------------------------------------------------------------- from Python to the tree

_OPERATIONS: dict[type, str] = {
    ast.Add: "+",
    ast.Sub: "−",
    ast.Mult: "·",
    ast.BitAnd: "&",
    ast.BitOr: "|",
    ast.BitXor: "⊕",
    ast.LShift: "<<",
    ast.RShift: ">>",
}
_COMPARED: dict[type, str] = {
    ast.Lt: "<",
    ast.LtE: "≤",
    ast.Gt: ">",
    ast.GtE: "≥",
    ast.Eq: "=",
    ast.NotEq: "≠",
}
_INSTEAD: dict[type, str] = {
    ast.Div: "there is no division: x >> 3 divides by 8",
    ast.FloorDiv: "there is no division: x >> 3 divides by 8",
    ast.Mod: "there is no remainder: x & 7 is the one after a division by 8",
    ast.USub: "words have no sign: write 0xffffffff for the largest one, and a - b for a difference",
    ast.Invert: "write x ^ 0xffffffff",
    ast.Break: "there is no break: put what ends the loop into the condition of a while",
    ast.Continue: "there is no continue: write an if around the rest of the turn",
    ast.Assert: "write require(...): then there is no answer if this is false",
    ast.IfExp: "write if and else as statements",
    ast.NamedExpr: "write the assignment as a statement of its own",
    ast.List: "there are no lists: array(n) has n words, and bits(n) has n bits",
    ast.ListComp: "there are no lists: array(n) has n words, and bits(n) has n bits",
    ast.Slice: "there are no slices: go through the entries with a loop",
    ast.Return: "return is the last statement of the function: write require(...) to end without an answer",
    ast.FunctionDef: "write this function outside, with @part",
    ast.Try: "nothing can be caught: after require(...) there is no answer",
}


_ABOVE = "@decoder and @part stand directly above def, and nothing else with @ stands there"


class _Function:
    """The source of a function, and what the names in it mean."""

    def __init__(self, function: Callable, silent: bool = False):
        """With `silent`, a function without ``return`` has the value 0."""
        if not isinstance(function, FunctionType):
            raise ValueError(_ABOVE)
        self.function = function
        name = function.__name__
        try:
            lines, self.line = inspect.getsourcelines(function)
        except (OSError, TypeError) as error:
            raise ValueError(
                f"the source of {name} is not known: write the function in a file or in a notebook, or use the text "
                "of the language, as in scalerqec.decoder_language"
            ) from error
        self.source = textwrap.dedent("".join(lines))
        self.file = inspect.getsourcefile(function) or function.__code__.co_filename
        self.silent = silent
        self.tree = self.parsed()
        if len(self.tree.decorator_list) > 1:
            self.fail(_ABOVE, self.tree)
        code = function.__code__
        self.local = {*code.co_varnames, *code.co_cellvars}
        self.cells = dict(zip(code.co_freevars, function.__closure__ or (), strict=True))

    def parsed(self) -> ast.FunctionDef:
        """A new tree of the source."""
        tree = ast.parse(self.source).body[0]
        if not isinstance(tree, ast.FunctionDef):
            raise ValueError(f"{self.function.__name__} has to be a function that begins with def")
        if self.silent and not isinstance(tree.body[-1], ast.Return):
            tree.body.append(_new("return 0", tree.body[-1]))
        return tree

    def place(self, node: ast.AST) -> PythonPlace:
        """The line in the file."""
        return PythonPlace(self.line + getattr(node, "lineno", 1) - 1, Path(self.file).name)

    def fail(self, reason: str, node: ast.AST) -> NoReturn:
        raise LanguageError(reason, self.place(node))

    def outer(self, node: ast.Name) -> Any:
        """What a name outside of the function means now."""
        name = node.id
        if name in self.cells:
            return self.cells[name].cell_contents
        if name in self.function.__globals__:
            return self.function.__globals__[name]
        if hasattr(builtins, name):
            return getattr(builtins, name)
        self.fail(f"{name!r} has no value", node)

    def number(self, node: ast.Name) -> int:
        """A number from outside."""
        found = self.outer(node)
        try:
            number = found.__index__()
        except (AttributeError, TypeError):
            self.fail(
                f"{node.id!r} is not from this function. From outside there can be whole numbers and functions with "
                "@part",
                node,
            )
        if number < 0:
            self.fail(f"{node.id!r} is {number}, and words have no sign", node)
        return int(number)

    def called(self, node: ast.AST) -> Any:
        """What is called here, or None if this is no call."""
        if not isinstance(node, ast.Call):
            return None
        if isinstance(node.func, ast.Name) and node.func.id not in self.local:
            return self.outer(node.func)
        self.fail("only functions that are imported by their name can be called here", node)

    def inside(self, node: ast.AST, word: Callable) -> ast.expr | None:
        """The value in a call of one of the words above, or None if this is something else."""
        if self.called(node) is not word:
            return None
        assert isinstance(node, ast.Call)
        if len(node.args) != 1 or node.keywords:
            self.fail(f"{word.__name__} needs one value, without a name", node)
        return node.args[0]

    def leading(self, body: list[ast.stmt], word: Callable) -> ast.expr | None:
        """The value in the first line of a loop, if it is a call of this word. Then the line is taken away."""
        found = self.inside(body[0].value, word) if body and isinstance(body[0], ast.Expr) else None
        if found is not None:
            del body[0]
        return found


def _names(node: ast.AST) -> set[str]:
    """All names that are read in a part of the source."""
    return {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}


def _reads_array(node: ast.AST) -> bool:
    """Whether an entry of an array is read here. The tables of the graph never change."""
    return any(
        isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) for n in ast.walk(node)
    )


def _base(to: ast.expr) -> str:
    """The variable or the array that an assignment changes."""
    name = to.value if isinstance(to, ast.Subscript) else to
    return name.id if isinstance(name, ast.Name) else ""


def _is_name(text: str) -> bool:
    """Whether this can be a name in the language, too. There ``max`` and ``xor`` are no names."""
    try:
        first, *others = tokens(text, t.Trees.signs)
    except LanguageError:
        return False
    return len(others) == 1 and (first.kind, first.text) == ("word", text)


class _Reader:
    """Makes the tree of a function."""

    def __init__(self, of: _Function, parts: dict[str, Part]):
        self.of, self.parts = of, parts
        self.ghosts: set[str] = set()
        self.arrays: set[str] = set()
        for node in ast.walk(of.tree):
            name = (
                getattr(node, "arg", None)
                or getattr(node, "id", None)
                or getattr(node, "name", None)
            )
            if name in {*of.local, of.tree.name} and not _is_name(name):
                of.fail(f"{name!r} is a word of the language and no name", node)

    def inputs(self) -> tuple[str, ...]:
        """The names of the inputs."""
        given = self.of.tree.args
        names = tuple(a.arg for a in given.args)
        if given.posonlyargs or given.kwonlyargs or given.vararg or given.kwarg or given.defaults:
            self.of.fail("the inputs of a function are names, without * and =", self.of.tree)
        return names

    # -------- statements

    def whole(self) -> tuple[t.Steps, t.Value]:
        """The body of the function, and what it returns."""
        *body, last = self.of.tree.body
        if not isinstance(last, ast.Return) or last.value is None:
            self.of.fail("the last statement of the function has to be: return x", last)
        return self.steps(body), self.value(last.value)

    def steps(self, body: Iterable[ast.stmt]) -> t.Steps:
        return tuple(step for node in body for step in self.statement(node))

    def statement(self, node: ast.stmt) -> Iterator[t.Step]:
        """What a statement is in the text. ``a = b = 0`` is two."""
        place = self.of.place(node)
        if isinstance(node, ast.Pass) or (
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant)
        ):
            return
        if isinstance(node, ast.Expr):
            yield from self.command(node.value, place)
        elif isinstance(node, ast.Assign):
            if len(node.targets) > 1 and not isinstance(node.value, ast.Constant):
                self.of.fail(  # Python reads the value once, and the program would read it for each name
                    "only a number can go to several places at once: write one assignment for each",
                    node.value,
                )
            for target in node.targets:
                yield from self.assigned(target, node.value, place)
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            yield from self.assigned(node.target, node.value, place)
        elif isinstance(node, ast.AugAssign):
            to, sign = self.target(node.target), self.sign(node.op, node)
            value = t.Binary(sign, self.value(node.target), self.value(node.value), place=place)
            yield t.Assign(to, value, self.is_ghost(node.target), place=place)
        elif isinstance(node, ast.If):
            then, other = self.steps(node.body), self.steps(node.orelse)
            yield t.Choice(self.value(node.test), then, other, place=place)
        elif isinstance(node, ast.While):
            most, facts, body = self.head(node)
            if most is None:
                self.of.fail(
                    "a while needs a limit: write at_most(n) as its first line. After n turns there is no answer",
                    node,
                )
            yield t.Repeat(self.value(node.test), most, self.steps(body), facts, place=place)
        elif isinstance(node, ast.For):
            most, facts, body = self.head(node)
            yield t.Count(self.range(node), self.steps(body), most, facts, place=place)
        else:
            self.refuse(node)

    def command(self, node: ast.expr, place: PythonPlace) -> Iterator[t.Step]:
        """A call that stands alone."""
        called = self.of.called(node)
        if called is print:
            return
        if (condition := self.of.inside(node, require)) is not None:
            yield t.Require(self.value(condition), place=place)
        elif isinstance(called, Part):
            yield self.call(node, called)
        elif called in (at_most, invariant):
            self.of.fail(f"{called.__name__}(...) stands in the first lines of a loop", node)
        else:
            self.of.fail("this statement does nothing in a decoder", node)

    def assigned(self, to: ast.expr, value: ast.expr, place: PythonPlace) -> Iterator[t.Step]:
        """``x = y``."""
        if isinstance(to, (ast.Tuple, ast.List)):
            if not isinstance(value, (ast.Tuple, ast.List)) or len(value.elts) != len(to.elts):
                self.of.fail("write one assignment for each name", to)
            for k, (one, given) in enumerate(zip(to.elts, value.elts, strict=True)):
                changed = {_base(earlier) for earlier in to.elts[:k]}
                read = _names(given) | (_names(one) - {_base(one)})
                if changed & read:
                    self.of.fail(
                        "write one assignment after the other: here a value is needed after it has changed",
                        to,
                    )
                yield from self.assigned(one, given, place)
            return
        if (hidden := self.of.inside(value, ghost)) is not None:
            value = hidden
            self.ghosts.add(_base(to))
        for word in (array, bits):
            if (size := self.of.inside(value, word)) is not None:
                if not isinstance(to, ast.Name):
                    self.of.fail(f"write name = {word.__name__}(n)", to)
                self.arrays.add(to.id)
                yield t.Array(
                    word.__name__, to.id, self.value(size), hidden is not None, place=place
                )
                return
        if isinstance(value, ast.Name) and value.id in self.arrays:
            self.of.fail(f"{value.id} is an array, and an array has one name", value)
        called = self.of.called(value)
        if isinstance(called, Part) and isinstance(to, ast.Subscript) and _reads_array(to.slice):
            self.of.fail(  # Python reads the place after the call, and the program before it
                f"write x = {called.name}(...) first: the call can change what the place depends on",
                to,
            )
        right = self.call(value, called) if isinstance(called, Part) else self.value(value)
        yield t.Assign(self.target(to), right, self.is_ghost(to), place=place)

    def is_ghost(self, to: ast.expr) -> bool:
        """Whether this is a ghost, or an entry of one."""
        return _base(to) in self.ghosts

    def head(
        self, node: ast.While | ast.For
    ) -> tuple[t.Value | None, tuple[t.Value, ...], list[ast.stmt]]:
        """The first lines of a loop: its limit and its invariants. And the others."""
        if node.orelse:
            self.of.fail("a loop has no else here", node.orelse[0])
        body, facts = [*node.body], []
        limit = self.of.leading(body, at_most)
        most = None if limit is None else self.value(limit)
        while fact := self.of.leading(body, invariant):
            facts.append(self.formula(fact))
        return most, tuple(facts), body

    def formula(self, node: ast.expr) -> t.Value:
        """The formula in ``invariant("…")``."""
        if not isinstance(node, ast.Constant) or not isinstance(node.value, str):
            self.of.fail('a formula is a text: invariant("left = 0")', node)
        try:
            return placed(t.formula(node.value), self.of.place(node))
        except LanguageError as error:
            self.of.fail(f"in the formula, {error}", node)

    def range(self, node: ast.For) -> t.Range:
        """What a ``for`` goes through."""
        if not isinstance(node.target, ast.Name):
            self.of.fail("a loop has one variable", node.target)
        name, over, place = node.target.id, node.iter, self.of.place(node)
        if self.of.called(over) is range:
            assert isinstance(over, ast.Call)
            if over.keywords or not 1 <= len(over.args) <= 2:
                self.of.fail("write range(n) or range(a, b)", over)
            first = self.value(over.args[0]) if len(over.args) == 2 else t.Number(0)
            return t.Below(name, first, self.value(over.args[-1]), place=place)
        if isinstance(over, ast.Subscript) and isinstance(over.value, ast.Attribute):
            found = self.value(over)
            if isinstance(found, t.Field) and found.what in t.LISTS:
                return t.Among(name, found, place=place)
        self.of.fail("a loop goes through range(n), range(a, b), g.ends[e] or g.near[d]", over)

    def call(self, node: ast.expr, part: Part) -> t.Call:
        """A function with ``@part``."""
        assert isinstance(node, ast.Call)
        if node.keywords:
            self.of.fail("give the values without their names", node)
        self.add(part, node)
        return t.Call(part.name, tuple(map(self.value, node.args)), place=self.of.place(node))

    def add(self, part: Part, node: ast.AST) -> None:
        """Remember a part, and before it those that it uses."""
        for one in (*part.parts.values(), part):
            if self.parts.setdefault(one.name, one) is not one:
                self.of.fail(f"two parts have the name {one.name!r}", node)

    def target(self, node: ast.expr) -> t.Name | t.Item | t.Field:
        """The left side of an assignment."""
        found = self.value(node)
        if not isinstance(found, (t.Name, t.Item, t.Field)):
            self.of.fail("write x = ... or a[i] = ...", node)
        return found

    # -------- values

    def sign(self, op: ast.AST, node: ast.AST) -> str:
        if type(op) in _OPERATIONS:
            return _OPERATIONS[type(op)]
        self.of.fail(_INSTEAD.get(type(op), "this operation does not exist here"), node)

    def value(self, node: ast.expr) -> t.Value:
        """A value."""
        place = self.of.place(node)
        if isinstance(node, ast.Constant):
            if not isinstance(node.value, int):
                self.of.fail(f"{node.value!r} is no whole number", node)
            if node.value > _WORD:
                self.of.fail(f"{node.value} is too large for a word of 32 bits", node)
            return t.Number(int(node.value), place=place)
        if isinstance(node, ast.Name):
            if node.id in self.of.local:
                return t.Name(node.id, place=place)
            return t.Number(self.of.number(node), place=place)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return t.Field(node.value.id, node.attr, place=place)
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, (ast.Slice, ast.Tuple)):
            of, at = node.value, self.value(node.slice)
            if isinstance(of, ast.Name):
                return t.Item(of.id, at, place=place)
            if isinstance(of, ast.Attribute) and isinstance(of.value, ast.Name):
                return t.Field(of.value.id, of.attr, at, place=place)
        if isinstance(node, ast.BinOp):
            return self.operation(node, place)
        if isinstance(node, ast.BoolOp):
            sign = "∧" if isinstance(node.op, ast.And) else "∨"
            first, *others = map(self.value, node.values)
            for other in others:
                first = t.Binary(sign, first, other, place=place)
            return first
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return t.Not(self.value(node.operand), place=place)
        if isinstance(node, ast.Compare):
            return self.comparison(node, place)
        self.refuse(
            node.slice if isinstance(node, ast.Subscript) else getattr(node, "op", node), node
        )

    def operation(self, node: ast.BinOp, place: PythonPlace) -> t.Value:
        """``x + y``."""
        if isinstance(node.op, ast.Pow):
            power = self.value(node.right)
            if not isinstance(power, t.Number):
                self.of.fail("a power is a number, as in g.edges**2", node)
            return t.Power(self.value(node.left), power.value, place=place)
        sign, left = self.sign(node.op, node), node.left
        if sign == ">>" and (word := self.of.inside(left, signed)) is not None:
            sign, left = ">>±", word
        return t.Binary(sign, self.value(left), self.value(node.right), place=place)

    def comparison(self, node: ast.Compare, place: PythonPlace) -> t.Value:
        """``a < b``. ``a <= i < b`` is ``a ≤ i ∧ i < b``."""
        sides, found = [node.left, *node.comparators], None
        for op, left, right in zip(node.ops, sides, sides[1:]):
            sign = _COMPARED.get(type(op)) or self.of.fail(
                "compare with <, <=, >, >=, == or !=", node
            )
            a, b = self.of.inside(left, signed), self.of.inside(right, signed)
            if a or b:
                if a is None or b is None or sign in "=≠":
                    self.of.fail("write signed(a) < signed(b), and == without signed", node)
                sign, left, right = f"{sign}±", a, b
            one = t.Binary(sign, self.value(left), self.value(right), place=place)
            found = one if found is None else t.Binary("∧", found, one, place=place)
        assert found is not None
        return found

    def refuse(self, what: ast.AST, node: ast.AST | None = None) -> NoReturn:
        """What the language does not have."""
        node = node or what
        if isinstance(node, ast.Call):
            called = self.of.called(node)
            if isinstance(called, Part):
                self.of.fail(f"a call stands alone: x = {called.name}(...)", node)
            if called in _WORDS:
                self.of.fail(f"{_WORDS[called]}(...) cannot stand here", node)
            self.of.fail(
                f"{ast.unparse(node.func)} cannot be called here: a function needs @part", node
            )
        instead = _INSTEAD.get(type(what))
        if instead is None:
            instead = f"{ast.unparse(node).splitlines()[0]!r} is not in the language for decoders"
        self.of.fail(instead, node)


# ---------------------------------------------------------------- the same function in Python


class _NoAnswer(Exception):
    """What ends a run without an answer."""


class _Row:
    """Numbers with places from 0 on. At any other place there is no answer."""

    def __init__(self, numbers: Sequence[Any], one_bit: bool = False, ghostly: bool = False):
        self.numbers, self.one_bit, self.ghostly = list(numbers), one_bit, ghostly

    def __getitem__(self, at: int) -> Any:
        if at < len(self.numbers):
            return self.numbers[at]
        if self.ghostly:
            return 0
        raise _NoAnswer

    def __setitem__(self, at: int, value: int) -> None:
        if at < len(self.numbers):
            self.numbers[at] = value & 1 if self.one_bit else value
        elif not self.ghostly:
            raise _NoAnswer

    def __repr__(self) -> str:
        return repr(self.numbers)


class _GraphOf:
    """The graph as the function sees it."""

    def __init__(self, g: Graph):
        self.detectors, self.edges, self.observables = g.detectors, len(g.edges), g.observables
        self.ends, self.near = _Row(g.lists("ends")), _Row(g.near)
        self.flips, self.weight = _Row([e[1] for e in g.edges]), _Row([e[2] for e in g.edges])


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
    def array(size: int) -> _Row:
        return _Row([0] * size)

    @staticmethod
    def bits(size: int) -> _Row:
        return _Row([0] * size, one_bit=True)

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


class _Words(ast.NodeTransformer):
    """Changes a function so that Python computes with words of 32 bits and counts the turns of the loops. Every line
    stays where it is, for a debugger.
    """

    def __init__(self, of: _Function):
        self.of, self.loops = of, 0
        self.outside: dict[str, Any] = {}
        tree = of.parsed()
        tree.decorator_list, tree.returns = [], None
        for argument in tree.args.args:
            argument.annotation = None
        made = ast.fix_missing_locations(ast.Module([self.visit(tree)], []))
        self.code = compile(ast.increment_lineno(made, of.line - 1), of.file, "exec")

    def visit_BinOp(self, node: ast.BinOp) -> ast.expr:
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
        same = ast.parse(ast.unparse(node.target), mode="eval").body
        for part in ast.walk(same):
            ast.copy_location(part, node)
        whole = ast.copy_location(ast.BinOp(same, node.op, node.value), node)
        return self.visit(ast.copy_location(ast.Assign([node.target], whole), node))

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if node.id in self.of.local:
            return node
        found = self.of.outer(node)
        if callable(found):
            self.outside[node.id] = found
            return node
        return ast.copy_location(ast.Constant(self.of.number(node)), node)

    def _loop(self, node: ast.While | ast.For) -> list[ast.stmt]:
        run = ast.Name(" run", ast.Load())
        before, each = [], [_new("run.turn()", node, run=run)]
        body = [*node.body]
        if most := self.of.leading(body, at_most):
            self.loops += 1
            name = f" limit {self.loops}"  # no name of the function can be this one
            kept, new = ast.Name(name, ast.Load()), ast.Name(name, ast.Store())
            before.append(_new("n = most", most, n=new, most=self.visit(most)))
            each.append(_new("run.require(n)", most, run=run, n=kept))
            each.append(_new("n = left - 1", most, n=new, left=kept))
        while self.of.leading(body, invariant):
            pass
        node.body = body
        self.generic_visit(node)
        node.body = [*each, *node.body]
        return [*before, node]

    visit_While = visit_For = _loop

    def function(self, run: _Run) -> Callable:
        """The function for one run."""
        names: dict[str, Any] = {" run": run}
        for name, found in self.outside.items():
            word = _WORDS.get(found) if found in _WORDS else None
            names[name] = getattr(run, word) if word else found
            if isinstance(found, Part):
                names[name] = found.words.function(run)
        exec(self.code, names)
        return names[self.of.function.__name__]


# ---------------------------------------------------------------- decoders


class Part:
    """A function that decoders call, see :func:`part`.

    Attributes:
        name: Its name.
        tree: What it is in the language.
        parts: The other parts that it calls.
        words: The same in Python.
    """

    def __init__(self, function: Callable):
        of = _Function(function, silent=True)
        self.name = of.tree.name
        self.parts: dict[str, Part] = {}
        reader = _Reader(of, self.parts)
        body, answer = reader.whole()
        self.tree = t.Part(self.name, reader.inputs(), body, answer, place=of.place(of.tree))
        self.words = _Words(of)

    def __call__(self, *values: Any) -> Any:
        """Only a decoder can do this."""
        raise ValueError(f"{self.name} is a part of a decoder, and only a decoder can call it")

    def __repr__(self) -> str:
        return str(self.tree)


def _short(make: Callable[..., T], *given: Any) -> T:
    """What `make` makes. An error has only this line, and not all the functions that read the source."""
    try:
        return make(*given)
    except LanguageError as error:
        raise error.with_traceback(None) from None


def part(function: Callable) -> Part:
    """Marks a function that a decoder calls, as ``x = least(a, b)`` or as ``fill(a, b)`` alone. It gets words and
    arrays. An array is the one of the decoder, and the function can change it. ``return`` can only be its last
    statement, and without it the value is 0.
    """
    return _short(Part, function)


class PythonDecoder(WrittenDecoder):
    """A decoder that was written as a Python function, see :func:`decoder`. It has all that a decoder from a text
    has, and two things more.
    """

    def __init__(self, function: Callable, promises: str):
        of = _Function(function)
        parts: dict[str, Part] = {}
        reader = _Reader(of, parts)
        inputs = reader.inputs()
        if len(inputs) != 2:
            of.fail("a decoder has two inputs, the graph and the syndrome: def name(g, s)", of.tree)
        self.source = Text(of.source)
        """The function."""
        name, (g, s) = of.tree.name, inputs
        head = f"decoder {name} ({g} : Graph, {s} : Syndrome)" + (
            f" ⊨ {promises}" if promises else ""
        )
        try:
            found = t.tree(f"{head} ≔ {{ return 0 }}").promises
        except LanguageError as error:
            of.fail(error.reason, of.tree)
        body, answer = reader.whole()
        trees = tuple(p.tree for p in parts.values())
        tree = t.Program(name, g, s, found, trees, body, answer, place=of.place(of.tree))
        try:
            check_names(tree)  # an error names the line of the function, and not that of the text
        except LanguageError as error:
            limit = "at_most(n) as the first line of the loop"
            raise LanguageError(error.reason.replace("'max n'", limit), error.place) from None
        about = inspect.getdoc(function)
        comment = "".join(f"-- {line}\n" for line in about.splitlines()) if about else ""
        super().__init__(f"{comment}{tree}")
        self._words = _Words(of)

    @property
    def opens(self) -> Iterable[str]:
        """What the specification leaves open."""
        yield (
            "that the program is the Python function. print(...) shows the program, and .python(g, s) runs the "
            "function, to compare the answers"
        )
        yield from super().opens

    @property
    def _kind(self) -> type:
        """It is equal to the decoder with its text."""
        return WrittenDecoder

    def python(self, g: Graph, s: Iterable[int]) -> int | None:
        """Run the function in Python, with words of 32 bits and the limits of the program.

        Args:
            g: The graph.
            s: The syndrome, with 1 for each detector that fired.

        Returns:
            The answer, with a bit for each observable, or None if there is none.

        Raises:
            ValueError: if the program is not possible for this graph.
        """
        self.tables(g)
        fired = [int(bool(bit)) for bit in s]
        if len(fired) != g.detectors:
            raise ValueError(
                f"the graph has {g.detectors} detectors, and the syndrome {len(fired)}"
            )
        run = _Run(self.turns(g))
        try:
            answer = self._words.function(run)(_GraphOf(g), _Row(fired, one_bit=True))
        except _NoAnswer:
            return None
        return answer & ((1 << g.observables) - 1)


def decoder(promises: str = "") -> Callable[[Callable], PythonDecoder]:
    """Marks a function that is a decoder.

    Args:
        promises: What stands after ⊨ in the text, such as ``"total, steps ≤ 100·g.edges²"``.

    Raises:
        ValueError: if there is something in the function that the language does not have. The message names the line.
    """
    if not isinstance(promises, str):
        raise TypeError('write @decoder("total") above the function, with what it promises')
    return lambda function: _short(PythonDecoder, function, promises)


__all__ = [
    "Part",
    "PythonDecoder",
    "array",
    "at_most",
    "bits",
    "decoder",
    "ghost",
    "invariant",
    "part",
    "require",
    "signed",
]
