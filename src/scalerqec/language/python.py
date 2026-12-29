"""Programs, codes, noise models and decoders as Python functions: what the readers of all layers have in common.

A function with a decorator is **read, not called**: its source becomes the tree of the language, the same one as from a
text. So ``for``, ``if`` and ``==`` mean what the language means, a loop stays a loop, and a mistake names the line in the
file of the person who wrote it::

    @decoder
    def Majority(g: Graph, s: Syndrome, T: Errors):
        requires(s == boundary(T), 2 * size(T) < g.edges, G(g))      # what holds before, or the first { }
        ensures(total, answer == L(T))                               # what holds after it, or the second { }
        ...
        return w > g.detectors - w

A layer needs five things, and each one has a module or a class here:

======================================  ==================================================================
`Function`                              the source: parameters, ``requires``, ``ensures``, the statements,
                                        ``return``, the place of each part, and what a name from outside
                                        of the function means
`Reader`                                expressions. A layer has a subclass, which says what it makes of a
                                        name, of a sum or of a call
:mod:`scalerqec.language.words`         words that are only read, such as ``requires``
:mod:`scalerqec.language.python_text`   writes a tree as Python again, with lines that are not too long
:mod:`scalerqec.language.python_back`   there and back: the function and what is written from its tree
                                        have to be the same but for spelling
======================================  ==================================================================

**What can stand in a function** is a list, and everything else is an error with a line and with what to write instead:

1. A statement has at most one effect: one assignment to one target, or one call. ``q, s = Check(q)`` is one call.
2. A call that does something stands alone or right of ``=``.
3. All other expressions only read, so their order does not matter.
4. ``a = b = 0``, ``x, y = 1, 2``, ``x if c else y`` and ``:=`` are not possible.

So Python and the language cannot differ in the order in which things happen. That they do not differ in anything else is
compared and tested, and not proved: Python has no formal definition.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import itertools
import keyword
import linecache
import math
import textwrap
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass
from fractions import Fraction
from types import FunctionType, ModuleType
from typing import Any, ClassVar, Generic, NoReturn, TypeVar

from .shown import many
from .source import LanguageError, PythonPlace
from .words import _WORDS, ensures, requires, spelled

E = TypeVar("E")
F = TypeVar("F", bound=Callable[..., Any])

# ---------------------------------------------------------------- the source of a function

_ABOVE = "the decorator stands directly above def, and nothing else with @ stands there"
INSTEAD: dict[type, str] = {
    ast.IfExp: "write if and else as statements",
    ast.NamedExpr: "write the assignment as a statement of its own",
    ast.Lambda: "write this function outside",
    ast.JoinedStr: "there are no texts: write the formula itself",
    ast.Await: "there is no await",
    ast.Yield: "there is no yield",
    ast.YieldFrom: "there is no yield",
    ast.Starred: "write each value of its own",
    ast.Break: "there is no break: put what ends the loop into the condition of a while",
    ast.Continue: "there is no continue: write an if around the rest of the turn",
    ast.Return: "return is the last statement of the function",
    ast.FunctionDef: "write this function outside",
    ast.ClassDef: "write this class outside",
    ast.Try: "nothing can be caught here",
    ast.Delete: "nothing can be deleted here",
    ast.Global: "a function cannot change what is outside of it",
    ast.Nonlocal: "a function cannot change what is outside of it",
}
"""What to write in the place of something that no language has."""


@dataclass(frozen=True)
class Parameter:
    """A parameter of a function, with the expression after the colon."""

    name: str
    type: ast.expr | None
    node: ast.arg


@dataclass(frozen=True)
class Ensured:
    """One promise of ``ensures``, and what stands after ``when=``."""

    of: ast.expr
    when: ast.expr | None


class Keywords(ast.NodeTransformer):
    """``from`` is a name in the texts and no name in Python, where it is written ``from_``. This is the way to the texts, and
    with ``back`` the way to Python.
    """

    def __init__(self, back: bool = False):
        self.back = back

    def name(self, name: str) -> str:
        """This name on the other side."""
        if self.back:
            return f"{name}_" if keyword.iskeyword(name) and name not in _VALUES else name
        return name[:-1] if name[-1:] == "_" and keyword.iskeyword(name[:-1]) else name

    def visit_Name(self, node: ast.Name) -> ast.Name:
        return ast.copy_location(ast.Name(self.name(node.id), node.ctx), node)

    def visit_arg(self, node: ast.arg) -> ast.arg:
        return ast.copy_location(ast.arg(self.name(node.arg), node.annotation), node)


class _OneName(ast.NodeTransformer):
    """``rounds, again = 0, 1`` is ``rounds = 0`` and ``again = 1``. With names on the right side the order would matter, so this is only
    for numbers.
    """

    def visit_Assign(self, node: ast.Assign) -> ast.stmt | list[ast.stmt]:
        to, value = node.targets[0], node.value
        if not (
            isinstance(to, (ast.Tuple, ast.List))
            and isinstance(value, (ast.Tuple, ast.List))
            and len(node.targets) == 1
            and len(to.elts) == len(value.elts)
            and all(isinstance(x, ast.Constant) for x in value.elts)
        ):
            return node
        return [
            ast.copy_location(ast.Assign([a], b), node)
            for a, b in zip(to.elts, value.elts, strict=True)
        ]


_VALUES = ("None", "True", "False")


class Function:
    """The source of a function, and what the names in it mean.

    Attributes:
        name: Its name.
        doc: Its docstring, or "".
        parameters: Its `Parameter`.
        requires: The conditions in ``requires(...)``.
        ensures: The promises in ``ensures(...)``, one by one.
        body: The other statements, without ``return``.
        result: What stands after ``return``, or None.
        local: The names that get a value in the function.
        recursive: Whether its own name means the function itself, and nothing from outside.
        source: The text.
    """

    def __init__(self, function: Callable[..., Any]):
        """Read the source.

        Raises:
            ValueError: if there is none.
            LanguageError: if this is no function with ``def``, or if ``requires`` and ``ensures`` stand in a wrong place.
        """
        if not isinstance(function, FunctionType):
            raise ValueError(_ABOVE)
        self.function, self.name = function, function.__name__
        self.recursive = False
        try:
            lines, self.line = inspect.getsourcelines(function)
        except (OSError, TypeError) as error:
            raise ValueError(
                f"the source of {self.name} is not known: write the function in a file or in a notebook, or give the text "
                "of the language"
            ) from error
        self.source = textwrap.dedent("".join(lines))
        self.indent = len(lines[0]) - len(lines[0].lstrip())
        self.file = inspect.getsourcefile(function) or function.__code__.co_filename
        self.tree = self.parsed()
        if len(self.tree.decorator_list) > 1:
            self.fail(_ABOVE, self.tree)
        self.doc = inspect.getdoc(function) or ""
        self.parameters = self._parameters()
        self.local = {p.name for p in self.parameters} | {*_stored(self.tree.body)}
        code = function.__code__
        self.cells = dict(zip(code.co_freevars, function.__closure__ or (), strict=True))
        self.requires: tuple[ast.expr, ...] = ()
        self.ensures: tuple[Ensured, ...] = ()
        self.body, self.result = self._parts()

    def parsed(self) -> ast.FunctionDef:
        """A new tree of the source."""
        found = [*_OneName().visit(Keywords().visit(ast.parse(self.source))).body]
        if len(found) != 1 or not isinstance(found[0], ast.FunctionDef):
            raise ValueError(f"{self.name} has to be a function that begins with def")
        return found[0]

    def place(self, node: ast.AST) -> PythonPlace:
        """Where this stands in the file."""
        line = self.line + getattr(node, "lineno", 1) - 1
        column = self.indent + getattr(node, "col_offset", 0) + 1
        return PythonPlace(line, self.file, column)

    def fail(self, reason: str, node: ast.AST) -> NoReturn:
        """An error that names the line of `node`."""
        raise LanguageError(reason, self.place(node))

    def text(self, node: ast.AST) -> str:
        """The first line of this part, as it stands in the source."""
        whole = ast.get_source_segment(self.source, node) or ast.unparse(node)
        first, *more = whole.strip().splitlines()
        return first + " …" * bool(more)

    def _parameters(self) -> tuple[Parameter, ...]:
        given = self.tree.args
        others = (given.posonlyargs, given.kwonlyargs, given.vararg, given.kwarg, given.defaults)
        if any(others):
            self.fail("the parameters of a function are names, without * and =", self.tree)
        return tuple(Parameter(a.arg, a.annotation, a) for a in given.args)

    def _parts(self) -> tuple[tuple[ast.stmt, ...], ast.expr | None]:
        """The statements without the docstring, ``requires``, ``ensures`` and ``return``."""
        body, result = [*self.tree.body], None
        if isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
            del body[0]
        if body and isinstance(body[-1], ast.Return):
            result = body[-1].value
            del body[-1]
        while body and self._said(body[0]):
            del body[0]
        late: list[ast.stmt] = []
        while body and self._is(body[-1], ensures):
            late.insert(0, body.pop())
        for node in late:
            self._said(node)
        return tuple(body), result

    def _is(self, node: ast.stmt, what: Callable[..., Any]) -> bool:
        return isinstance(node, ast.Expr) and self.called(node.value) is what

    def _said(self, node: ast.stmt) -> bool:
        """Whether this is ``requires(...)`` or ``ensures(...)``. Then it is remembered."""
        first = self._is(node, requires)
        if not first and not self._is(node, ensures):
            return False
        assert isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        call, when = node.value, None
        for key in call.keywords:
            if first or key.arg != "when":
                self.fail(f"write {'requires(a, b)' if first else 'ensures(a, b, when=c)'}", node)
            when = key.value
        if first and (self.requires or self.ensures):
            self.fail("requires(...) is the first statement, and there is one", node)
        if first:
            self.requires = tuple(call.args)
        else:
            self.ensures += tuple(Ensured(p, when) for p in call.args)
        return True

    # -------- names from outside

    def outer(self, node: ast.Name) -> Any:
        """What a name from outside means now.

        Raises:
            LanguageError: if it has no value.
        """
        name = node.id
        if name in self.cells:
            try:
                return self.cells[name].cell_contents
            except ValueError:
                pass
        elif name in self.function.__globals__:
            return self.function.__globals__[name]
        elif hasattr(builtins, name):
            return getattr(builtins, name)
        self.fail(f"{name!r} has no value", node)

    def meaning(self, node: ast.AST) -> Any:
        """What a name from outside means, or ``module.name``. ``...`` if this is something else."""
        if isinstance(node, ast.Name) and node.id not in self.local:
            return ... if self.recursive and node.id == self.name else self.outer(node)
        if isinstance(node, ast.Attribute):
            of = self.meaning(node.value)
            if isinstance(of, ModuleType):
                if not hasattr(of, node.attr):
                    self.fail(f"{ast.unparse(node)!r} has no value", node)
                return getattr(of, node.attr)
        return ...

    def called(self, node: ast.AST) -> Any:
        """What is called here, if it is from outside, and otherwise ``...``."""
        return self.meaning(node.func) if isinstance(node, ast.Call) else ...

    # -------- for the readers of statements

    def assigned(self, node: ast.stmt) -> tuple[ast.expr, ast.expr] | None:
        """The left and the right side of an assignment to one target, which can be ``q, s`` for a call. None if this is no
        assignment. ``x += y`` is ``x = x + y``.
        """
        if isinstance(node, ast.Assign):
            if len(node.targets) > 1:
                self.fail("write one assignment for each name", node)
            to, value = node.targets[0], node.value
            if isinstance(to, (ast.Tuple, ast.List)) and not isinstance(value, ast.Call):
                self.fail("write one assignment for each name", node)
            return to, value
        if isinstance(node, ast.AnnAssign):
            if node.value is None:
                self.fail("write the value, too", node)
            return node.target, node.value
        if isinstance(node, ast.AugAssign):
            whole = ast.BinOp(loaded(node.target), node.op, node.value)
            return node.target, ast.copy_location(whole, node)
        return None

    def argument(self, node: ast.AST, what: Callable[..., Any]) -> ast.expr | None:
        """The value in a call of a word with one value, or None if this is something else."""
        if self.called(node) is not what:
            return None
        assert isinstance(node, ast.Call)
        if len(node.args) != 1 or node.keywords or isinstance(node.args[0], ast.Starred):
            self.fail(f"{what.__name__} needs one value, without a name", node)
        return node.args[0]

    def refuse(self, node: ast.AST, instead: Mapping[type, str] = INSTEAD) -> NoReturn:
        """An error for something that a language does not have."""
        kind = type(getattr(node, "op", node))
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            self.fail("there are no texts: write the formula itself", node)
        if kind in instead:
            self.fail(instead[kind], node)
        called = self.called(node) if isinstance(node, ast.Call) else None
        if name := spelled(called):
            if called in (requires, ensures):
                self.fail(
                    f"{name}(...) stands at the top of the function"
                    + ", or directly above return" * (called is ensures),
                    node,
                )
            self.fail(f"{name}(...) cannot stand here", node)
        self.fail(f"{self.text(node)!r} is not in the language", node)


def _stored(body: Iterable[ast.stmt]) -> Iterator[str]:
    """The names that get a value in these statements, without those of comprehensions."""
    left: list[ast.AST] = [*body]
    while left:
        node = left.pop()
        if isinstance(node, ast.comprehension):
            left += [node.iter, *node.ifs]
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            yield node.id
        left += ast.iter_child_nodes(node)


def loaded(node: ast.expr) -> ast.expr:
    """The same place, to read it."""
    same = ast.parse(ast.unparse(node), mode="eval").body
    for part in ast.walk(same):
        ast.copy_location(part, node)
    return same


def decimal(node: ast.Constant, source: str) -> Fraction:
    """The number that stands in the source: 0.1 is 1/10, and not the float next to it."""
    text = ast.get_source_segment(source, node) if source else None
    return Fraction((text or repr(node.value)).replace("_", ""))


def is_helper(value: Any) -> bool:
    """Whether this is a function of a person, and no word of a language."""
    return isinstance(value, FunctionType) and id(value) not in _WORDS


def quietly(make: Callable[..., E], *given: Any) -> E:
    """What `make` makes. An error has only its own line, and not all the functions that read the source."""
    try:
        return make(*given)
    except LanguageError as error:
        raise error.with_traceback(None) from None


SPELLED: dict[type, str] = {
    ast.Lt: "<",
    ast.LtE: "<=",
    ast.Gt: ">",
    ast.GtE: ">=",
    ast.Eq: "==",
    ast.NotEq: "!=",
    ast.In: "in",
    ast.NotIn: "not in",
    ast.Is: "is",
    ast.IsNot: "is not",
}
"""How Python writes a comparison."""

# ---------------------------------------------------------------- expressions


class Reader(Generic[E]):
    """Reads the expressions of a function. A layer says what it makes of a number, a name, an operation and a call.

    Attributes:
        of: The function.
        bound: The names that belong to a ``for`` inside of a formula.
    """

    operations: ClassVar[Mapping[type, str]] = {
        ast.Add: "+",
        ast.Sub: "−",
        ast.Mult: "·",
        ast.Pow: "^",
    }
    """The operations of the language, each with its sign in a text."""
    comparisons: ClassVar[Mapping[type, str]] = {
        ast.Lt: "<",
        ast.LtE: "≤",
        ast.Gt: ">",
        ast.GtE: "≥",
        ast.Eq: "=",
        ast.NotEq: "≠",
    }
    instead: ClassVar[Mapping[type, str]] = INSTEAD
    chained = True
    """Whether ``a <= i < b`` is possible."""

    def __init__(self, of: Function):
        self.of = of
        self.bound: tuple[str, ...] = ()
        self._given: dict[str, E] = {}
        self._deep = 0

    # -------- what a layer says

    def number(self, value: int | Fraction, node: ast.expr) -> E:
        """A number in the source, or one from outside. 0.1 is exactly 1/10."""
        raise NotImplementedError

    def name(self, name: str, node: ast.expr) -> E:
        """A name of the function."""
        raise NotImplementedError

    def unary(self, sign: str, of: E, node: ast.expr) -> E:
        """``¬ a`` or ``− a``."""
        self.refuse(node)

    def binary(self, sign: str, left: E, right: E, node: ast.expr) -> E:
        """Two values with an operation, a comparison, ``∧`` or ``∨`` between them."""
        raise NotImplementedError

    def from_outside(self, value: Any, node: ast.expr) -> E:
        """Something from outside that is no number."""
        self.of.fail(
            f"{ast.unparse(node)!r} is not from this function. From outside there can be numbers and functions",
            node,
        )

    def call(self, called: Any, node: ast.Call) -> E:
        """A call of a word, or of something from outside. ``...`` is something inside, as in ``x.f(3)``."""
        self.refuse(node)

    def other(self, node: ast.expr) -> E:
        """An attribute, an entry ``a[i]``, a set, a list or a text."""
        self.refuse(node)

    def refuse(self, node: ast.AST) -> NoReturn:
        """What the language does not have."""
        self.of.refuse(node, self.instead)

    # -------- reading

    def read(self, node: ast.expr) -> E:
        """An expression."""
        if isinstance(node, ast.Constant):
            if isinstance(node.value, int):
                return self.number(int(node.value), node)
            if isinstance(node.value, float):
                return self.number(decimal(node, self.of.source), node)
            return self.other(node)
        if isinstance(node, ast.Name):
            if node.id in self.bound:
                return self.name(node.id, node)
            if node.id in self._given:
                return self._given[node.id]
            if node.id in self.of.local:
                return self.name(node.id, node)
        if isinstance(node, (ast.Name, ast.Attribute)):
            value = self.of.meaning(node)
            return self.other(node) if value is ... else self._outside(value, node)
        if isinstance(node, ast.UnaryOp):
            return self._unary(node)
        if isinstance(node, ast.BinOp) and type(node.op) in self.operations:
            sign = self.operations[type(node.op)]
            return self.binary(sign, self.read(node.left), self.read(node.right), node)
        if isinstance(node, ast.BoolOp):
            sign = "∧" if isinstance(node.op, ast.And) else "∨"
            return self.joined(sign, map(self.read, node.values), node)
        if isinstance(node, ast.Compare):
            return self._comparison(node)
        if isinstance(node, ast.Call):
            called = self.of.called(node)
            return self._told(called, node) if is_helper(called) else self.call(called, node)
        return self.refuse(node) if type(node) in self.instead else self.other(node)

    def joined(self, sign: str, parts: Iterable[E], node: ast.expr) -> E:
        """``a ∧ b ∧ c``."""
        first, *others = parts
        for other in others:
            first = self.binary(sign, first, other, node)
        return first

    def _outside(self, value: Any, node: ast.expr) -> E:
        if isinstance(value, (float, Fraction)):
            if value != value or value in (math.inf, -math.inf):
                self.of.fail(f"{ast.unparse(node)!r} is {value}", node)
            return self.number(Fraction(str(value)), node)  # a float has its shortest decimal form
        try:
            number = value.__index__()
        except (AttributeError, TypeError):
            return self.from_outside(value, node)
        return self.number(int(number), node)

    def _unary(self, node: ast.UnaryOp) -> E:
        if isinstance(node.op, ast.Not):
            return self.unary("¬", self.read(node.operand), node)
        if not isinstance(node.op, ast.USub):
            self.refuse(node)
        inner = node.operand
        if (
            isinstance(inner, ast.BinOp)
            and isinstance(inner.op, ast.Pow)
            and isinstance(inner.left, ast.Constant)
        ):
            base, power = ast.unparse(inner.left), ast.unparse(inner.right)
            self.of.fail(  # in Python the power binds first
                f"write (-{base}) ** {power}: -{base} ** {power} is -({base} ** {power})", node
            )
        return self.unary("−", self.read(inner), node)

    def _comparison(self, node: ast.Compare) -> E:
        """``a < b``. ``a <= i < b`` is ``a ≤ i ∧ i < b``."""
        if len(node.ops) > 1 and not self.chained:
            self.of.fail("write a < b and b < c: a comparison has two sides here", node)
        sides, found = [node.left, *node.comparators], []
        for op, left, right in zip(node.ops, sides, sides[1:]):
            found.append(self.compared(op, left, right, node))
        return self.joined("∧", found, node)

    def compared(self, op: ast.cmpop, left: ast.expr, right: ast.expr, node: ast.expr) -> E:
        """One comparison."""
        if type(op) not in self.comparisons:
            self.of.fail(f"compare with {', '.join(SPELLED[c] for c in self.comparisons)}", node)
        return self.binary(self.comparisons[type(op)], self.read(left), self.read(right), node)

    def _told(self, helper: FunctionType, node: ast.Call) -> E:
        """A call of a function that is only a ``return``: what it returns, with these values for its parameters."""
        if node.keywords:
            self.of.fail("give the values without their names", node)
        inner = Function(helper)
        if inner.body or inner.result is None or inner.requires or inner.ensures:
            self.no_helper(node)
        if len(inner.parameters) != len(node.args):
            needs = many(len(inner.parameters), "value")
            self.of.fail(f"{inner.name} needs {needs}, not {len(node.args)}", node)
        if self._deep > 20:
            self.of.fail(f"{inner.name} calls itself", node)
        given = {p.name: self.read(a) for p, a in zip(inner.parameters, node.args)}
        kept = self.of, self._given, self.bound
        self.of, self._given, self.bound, self._deep = inner, given, (), self._deep + 1
        try:
            return self.read(inner.result)
        finally:
            (self.of, self._given, self.bound), self._deep = kept, self._deep - 1

    def no_helper(self, node: ast.Call) -> NoReturn:
        """A function was called that is more than a ``return``."""
        self.of.fail(
            f"{ast.unparse(node.func)} cannot be called here: only a function that is nothing but return ... can",
            node,
        )

    # -------- for the subclasses

    def one(self, node: ast.Call) -> ast.expr:
        """The value in a call with one value."""
        found = self.of.argument(node, self.of.called(node))
        assert found is not None
        return found

    def values(self, node: ast.Call, number: int, *names: str) -> list[ast.expr]:
        """The values of a call that needs `number` of them."""
        if len(node.args) != number or node.keywords:
            what = ", ".join(names) or f"{number} values"
            self.of.fail(f"write {ast.unparse(node.func)}({what})", node)
        return node.args

    def within(self, node: ast.expr, *names: str) -> E:
        """An expression in which these names belong to a ``for``."""
        kept, self.bound = self.bound, (*self.bound, *names)
        try:
            return self.read(node)
        finally:
            self.bound = kept


_FILES = itertools.count(1)


def run(text: str, title: str, names: dict[str, Any]) -> None:
    """Runs a text of Python, as ``exec`` does. Functions in it can be read, as in a notebook.

    Args:
        text: The text, such as a block of a page.
        title: Its name in errors.
        names: What is there already. New names are added.
    """
    file = f"<{title} {next(_FILES)}>"
    linecache.cache[file] = len(text), None, text.splitlines(keepends=True), file
    exec(compile(text, file, "exec"), names)


__all__ = [
    "INSTEAD",
    "SPELLED",
    "Ensured",
    "Function",
    "Parameter",
    "Reader",
    "decimal",
    "is_helper",
    "loaded",
    "quietly",
    "run",
]
