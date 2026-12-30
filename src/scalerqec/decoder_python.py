"""A decoder as a Python function: its words, how it is read, how a tree is written as Python, and how it runs there.

The user of the package finds all of it in :mod:`scalerqec.decoder_language`::

    from scalerqec.decoder_language import *

    def G(g):                                           # a function that is only a return can stand in a formula
        return (
            g.edges == g.detectors + 1
            and all(g.near[d] == {d, d + 1} for d in range(g.detectors))
            and all(g.flips[e] == (e == 0) for e in range(g.edges))
        )

    @decoder
    def Majority(g: Graph, s: Syndrome, T: Errors):     # T is no input: the promise is for every such T
        requires(s == boundary(T), 2 * size(T) < g.edges, G(g))
        ensures(total, answer == L(T))
        x = 0
        w = 0
        for d in range(g.detectors):
            invariant(x == T[0] ^ T[d])
            invariant(w == sum(T[0] ^ T[i] for i in range(1, d + 1)))
            x ^= s[d]
            w += x
        return w > g.detectors - w

    print(Majority)                                     # the text of the language, which Lean checks
    logical_error_rate(circuit, decoder=Majority)

The function is read, not called, see :mod:`scalerqec.language.python`. ``Majority.run_in_python(g, s)`` runs it.

=====================================  ==============================================================
in Python                              in the text
=====================================  ==============================================================
``x = y``, ``x += y``                  ``x ← y``, ``x ← x + y``
``* ^ == !=``, ``and or not``          ``· ⊕ = ≠``, ``∧ ∨ ¬``
``2**n``                               ``2^n``
``range(n)``, ``range(a, b)``          ``i < n``, ``a ≤ i < b``
``at_most(n)``                         ``max n``, as the first line of a loop. Every ``while`` needs it
``array(n)``, ``bits(n)``              ``array a[n]``, ``bits b[n]``: all zero at the start
``require(c)``                         ``require c``: no answer if ``c`` is false
``signed(a) < signed(b)``              ``a <± b``: read as numbers with a sign. Also ``signed(a) >> b``
``invariant(φ)``                       ``invariant φ``, in the first lines of a loop
``ghost(bits(n))``                     ``ghost bits x[n]``: only for the proof
``@part``                              ``def``: a function that is called as ``x = f(y, z)``, or alone
``requires(s == boundary(T), φ)``      ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``
with ``ensures(answer == L(T))``
``ensures(answer == L(T), when=...)``  the same, if there are several promises with different conditions
``all any sum xor``, ``implies``       ``∀ ∃ Σ ⊕``, ``→``. ``all(b for i in r if a)`` is ``∀ i ∈ r, a → b``
``size(T)``, ``weight(T)``             ``|T|``, ``weight(T)``
``a = bits(n, m)``, ``a[i, j]``        ``bits a[n × m]``, ``a[i, j]``: n rows with m entries. The same with ``array``
``{a, b}``, ``set()``                  ``{a, b}``, ``∅``
``answer is None``                     ``c = ⊥``
``requires(s == boundary(T), φ)``      ``∀ T, φ: { s = ∂T } ↦ { c ≠ ⊥ }``
with ``ensures(answer is not None)``
``ℙ(... for T in Errors)``             ``ℙ[…]``, in ``all(... for o in ℕ)``, which is ``∀ o, …``
=====================================  ==============================================================
"""

from __future__ import annotations

import ast
import copy
from collections.abc import Callable, Iterable, Mapping, Sequence
from fractions import Fraction
from functools import reduce
from typing import Any, ClassVar, NoReturn

from . import decoder_names as names
from . import decoder_tree as t
from .decoder_python_run import InPython, leading
from .decoder_python_text import FORMS, in_python, part_in_python
from .decoder_words import (
    Errors,
    Graph,
    Graph2,
    L,
    P,
    Syndrome,
    array,
    bits,
    boundary,
    ghost,
    invariant,
    old,
    require,
    rest,
    signed,
    size,
    steps,
    weight,
)
from .language import python as p
from .language.python_back import Normal, compare, matches
from .language.python_text import raw
from .language.reader import tokens
from .language.source import LanguageError
from .language.words import assume, at_most, ensures, implies, requires, spelled, xor
from .promises import TAKEN, Promise, Said

_WORD = 0xFFFFFFFF

# ---------------------------------------------------------------- from Python to the tree

_INSTEAD = {
    **p.INSTEAD,
    ast.Div: "there is no division: x >> 3 divides by 8",
    ast.FloorDiv: "there is no division: x >> 3 divides by 8",
    ast.Mod: "there is no remainder: x & 7 is the one after a division by 8",
    ast.USub: "words have no sign: write 0xffffffff for the largest one, and a - b for a difference",
    ast.Invert: "write x ^ 0xffffffff",
    ast.Assert: "write require(...): then there is no answer if this is false",
    ast.List: "there are no lists: array(n) has n words, and bits(n) has n bits",
    ast.ListComp: "there are no lists: array(n) has n words, and bits(n) has n bits",
    ast.Slice: "there are no slices: go through the entries with a loop",
    ast.Return: "return is the last statement of the function: write require(...) to end without an answer",
    ast.FunctionDef: "write this function outside, with @part",
    ast.Try: "nothing can be caught: after require(...) there is no answer",
    ast.GeneratorExp: "this can only stand in a formula, in all(...), any(...), sum(...) or xor(...)",
}
_BIG: dict[Any, str] = {all: "∀", any: "∃", sum: "Σ", xor: "⊕"}
_ABOUT_T = ("answer == L(", "answer != None", "assume(answer == L(", "assume(answer != None")
"""How the promises about a set ``T`` begin, in the spelling of `Normal`."""
_POSSIBLE = """there are no proof rules for this promise. There are rules for
  total
  steps <= 100 * g.edges
  answer == L(T), and answer is not None, if s == boundary(T) and more is required
  answer is None or any(boundary(C) == s and answer == L(C) for C in Errors)
  the same with a third part: all(weight(C) <= weight(T) for T in Errors if boundary(T) == s)
  or: all(any(g.weight[e] <= g.weight[i] for i in T) for T in Errors if boundary(T) == s for e in C)
  answer is None or all(P(boundary(T) == s and L(T) == o for T in Errors)
    <= P(boundary(T) == s and L(T) == answer for T in Errors) + g.edges / 2**30 for o in N)"""


def _is_name(text: str) -> bool:
    """Whether this can be a name in the language, too. There ``max`` and ``xor`` are no names."""
    try:
        first, *others = tokens(text, t.Trees.signs)
    except LanguageError:
        return False
    return len(others) == 1 and (first.kind, first.text) == ("word", text)


class _Reader(p.Reader[t.Value]):
    """Makes the tree of a function."""

    operations: ClassVar[Mapping[type, str]] = {
        ast.Add: "+",
        ast.Sub: "−",
        ast.Mult: "·",
        ast.BitAnd: "&",
        ast.BitOr: "|",
        ast.BitXor: "⊕",
        ast.LShift: "<<",
        ast.RShift: ">>",
        ast.Pow: "^",
    }
    instead = _INSTEAD
    formula = False
    """Whether a formula is read, which can have more than the values of a program."""
    condition = False
    """Whether this is a condition of a promise, which speaks of sets."""

    def __init__(self, of: p.Function, parts: dict[str, Part]):
        super().__init__(of)
        self.parts = parts
        self.ghosts: set[str] = set()
        self.arrays: set[str] = set()
        for node in ast.walk(of.tree):
            name = getattr(node, "arg", None) or getattr(node, "id", None)
            if name in of.local and not _is_name(name):
                of.fail(f"{name!r} is a word of the language and no name", node)
        if not _is_name(of.name):
            of.fail(f"{of.name!r} is a word of the language and no name", of.tree)

    # -------- values

    @property
    def chained(self) -> bool:  # type: ignore[override]
        """``a <= i < b`` is only for formulas."""
        return self.formula

    def number(self, value: int | Fraction, node: ast.expr) -> t.Value:
        if isinstance(value, Fraction):
            self.of.fail(f"{ast.unparse(node)} is no whole number", node)
        if value < 0:
            self.of.fail(f"{ast.unparse(node)!r} is {value}, and words have no sign", node)
        if value > _WORD:
            self.of.fail(f"{value} is too large for a word of 32 bits", node)
        return t.Number(value, place=self.of.place(node))

    def name(self, name: str, node: ast.expr) -> t.Value:
        return t.Name(name, place=self.of.place(node))

    def unary(self, sign: str, of: t.Value, node: ast.expr) -> t.Value:
        return t.Not(of, place=self.of.place(node)) if sign == "¬" else self.refuse(node)

    def binary(self, sign: str, left: t.Value, right: t.Value, node: ast.expr) -> t.Value:
        if sign == "^" and isinstance(right, t.Number):
            return t.Power(left, right.value, place=self.of.place(node))
        return t.Binary(sign, left, right, place=self.of.place(node))

    def from_outside(self, value: Any, node: ast.expr) -> t.Value:
        if value is rest and self.formula:
            return t.Name("rest", place=self.of.place(node))
        if name := spelled(value):
            self.of.fail(f"{name} cannot stand here", node)
        self.of.fail(
            f"{ast.unparse(node)!r} is not from this function. From outside there can be whole numbers and functions "
            "with @part",
            node,
        )

    def read(self, node: ast.expr) -> t.Value:
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.RShift)
            and (left := self.of.argument(node.left, signed)) is not None
        ):
            return self.binary(">>±", self.read(left), self.read(node.right), node)
        return super().read(node)

    def compared(self, op: ast.cmpop, left: ast.expr, right: ast.expr, node: ast.expr) -> t.Value:
        a, b = self.of.argument(left, signed), self.of.argument(right, signed)
        if a is None and b is None:
            return super().compared(op, left, right, node)
        if a is None or b is None or isinstance(op, (ast.Eq, ast.NotEq)):
            self.of.fail("write signed(a) < signed(b), and == without signed", node)
        found = super().compared(op, a, b, node)
        assert isinstance(found, t.Binary)
        return t.Binary(f"{found.sign}±", found.left, found.right, place=found.place)

    def other(self, node: ast.expr) -> t.Value:
        place = self.of.place(node)
        if isinstance(node, ast.Attribute) and isinstance(of := self.read(node.value), t.Name):
            return t.Field(of.text, node.attr, place=place)
        if isinstance(node, ast.Subscript) and not isinstance(node.slice, ast.Slice):
            places = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
            of, at = self.read(node.value), [*map(self.read, places)]
            if isinstance(of, t.Name) and len(at) <= 2:
                return t.Item(of.text, at[-1], at[0] if len(at) == 2 else None, place=place)
            if isinstance(of, t.Field) and of.at is None and len(at) == 1:
                return t.Field(of.graph, of.what, at[0], place=place)
        if isinstance(node, ast.Set) and self.condition:
            return t.Braces(tuple(map(self.read, node.elts)), place=place)
        self.refuse(node.slice if isinstance(node, ast.Subscript) else node)

    def call(self, called: Any, node: ast.Call) -> t.Value:
        place = self.of.place(node)
        if isinstance(called, Part):
            self.of.fail(f"a call stands alone: x = {called.name}(...)", node)
        if self.formula and called in _BIG:
            return self.big(_BIG[called], node)
        if self.formula and called is implies:
            a, b = map(self.read, self.values(node, 2, "a", "b"))
            return t.Binary("→", a, b, place=place)
        if self.formula and called is old:
            return t.Old(self.read(self.one(node)), place=place)
        if self.formula and called is min:
            a, b = map(self.read, self.values(node, 2, "a", "b"))
            return t.Binary("min", a, b, place=place)
        if self.condition and called in (size, weight):
            of = self.one(node)
            fired = self.of.argument(of, boundary) if called is size else None
            if fired is not None:
                return t.Length(t.Flipped(self.read(fired), place=self.of.place(of)), place=place)
            return (t.Length if called is size else t.Weight)(self.read(of), place=place)
        if self.condition and called is set and not node.args:
            return t.Braces(place=place)
        if called in _BIG or called in (implies, min, old, size, weight, boundary, L, P):
            self.of.fail(f"{ast.unparse(node.func)}(...) can only stand in a formula", node)
        if spelled(called) and called in (
            array,
            bits,
            ghost,
            at_most,
            invariant,
            require,
            signed,
        ):
            self.of.fail(f"{called.__name__}(...) cannot stand here", node)
        if called in (requires, ensures, assume):
            self.refuse(node)
        self.no_helper(node)

    def no_helper(self, node: ast.Call) -> NoReturn:
        what = ast.unparse(node.func)
        self.of.fail(f"{what} cannot be called here: a function needs @part", node)

    def _told(self, helper: Any, node: ast.Call) -> t.Value:
        return super()._told(helper, node) if self.formula else self.no_helper(node)

    def big(self, sign: str, node: ast.Call) -> t.Value:
        """``all(a for i in r)``."""
        inside = node.args[0] if len(node.args) == 1 else None
        if not isinstance(inside, ast.GeneratorExp):
            self.of.fail(f"write {ast.unparse(node.func)}(... for i in range(n))", node)
        kept, overs = self.bound, []
        for g in inside.generators:
            overs.append((self.range(g.target, g.iter), [*g.ifs]))
            self.bound = (*self.bound, overs[-1][0].name)
        found = self.read(inside.elt)
        for over, ifs in reversed(overs):
            if ifs and sign in "Σ⊕":
                self.of.fail("a sum has no if: write c * x in the place of x if c", ifs[0])
            if ifs:
                when = self.joined("∧", map(self.read, ifs), ifs[0])
                found = t.Binary("→" if sign == "∀" else "∧", when, found, place=when.place)
            self.bound = self.bound[:-1]
            found = t.Big(sign, over, found, place=self.of.place(node))
        self.bound = kept
        return found

    def said(self, node: ast.expr, condition: bool = False) -> t.Value:
        """A formula."""
        self.formula, self.condition = True, condition
        try:
            return self.read(node)
        finally:
            self.formula = self.condition = False

    def range(self, to: ast.expr, over: ast.expr) -> t.Range:
        """What a ``for`` goes through."""
        if not isinstance(to, ast.Name):
            self.of.fail("a loop has one variable", to)
        place = self.of.place(to)
        if self.of.called(over) is range:
            assert isinstance(over, ast.Call)
            if over.keywords or not 1 <= len(over.args) <= 2:
                self.of.fail("write range(n) or range(a, b)", over)
            first = self.read(over.args[0]) if len(over.args) == 2 else t.Number(0)
            return t.Below(to.id, first, self.read(over.args[-1]), place=place)
        if isinstance(over, (ast.Subscript, ast.Name)):
            found = self.read(over)
            if isinstance(found, t.Field) and found.what in t.LISTS and found.at is not None:
                return t.Among(to.id, found, place=place)
            if self.formula and found == t.Name("rest"):
                return t.Among(to.id, t.Name("rest"), place=place)
        self.of.fail("a loop goes through range(n), range(a, b), g.ends[e] or g.near[d]", over)

    # -------- statements

    def whole(self) -> tuple[t.Steps, t.Value]:
        """The body of the function, and what it returns."""
        body = self.steps(self.of.body)
        return body, t.Number(0) if self.of.result is None else self.read(self.of.result)

    def steps(self, body: Iterable[ast.stmt]) -> t.Steps:
        """The statements of a block."""
        return tuple(step for node in body if (step := self.statement(node)) is not None)

    def statement(self, node: ast.stmt) -> t.Step | None:
        """What a statement is in the text, or None if it does nothing."""
        place = self.of.place(node)
        if isinstance(node, ast.Pass):
            return None
        if isinstance(node, ast.Expr):
            return self.command(node.value)
        if (both := self.of.assigned(node)) is not None:
            return self.assigned(*both, node)
        if isinstance(node, ast.If):
            then, other = self.steps(node.body), self.steps(node.orelse)
            return t.Choice(self.read(node.test), then, other, place=place)
        if isinstance(node, ast.While):
            most, facts, body = self.head(node)
            if most is None:
                self.of.fail(
                    "a while needs a limit: write at_most(n) as its first line. After n turns there is no answer",
                    node,
                )
            return t.Repeat(self.read(node.test), most, self.steps(body), facts, place=place)
        if isinstance(node, ast.For):
            over = self.range(node.target, node.iter)
            most, facts, body = self.head(node)
            return t.Count(over, self.steps(body), most, facts, place=place)
        self.refuse(node)

    def command(self, node: ast.expr) -> t.Step | None:
        """A call that stands alone."""
        called = self.of.called(node)
        if called is print or isinstance(node, ast.Constant):
            return None
        if (condition := self.of.argument(node, require)) is not None:
            return t.Require(self.read(condition), place=self.of.place(node))
        if isinstance(called, Part):
            return self.given(node, called)
        if called in (at_most, invariant):
            self.of.fail(f"{called.__name__}(...) stands in the first lines of a loop", node)
        if isinstance(node, ast.Call):
            self.call(called, node)
        self.of.fail("this statement does nothing in a decoder", node)

    def assigned(self, to: ast.expr, value: ast.expr, node: ast.stmt) -> t.Step:
        """``x = y``."""
        place = self.of.place(node)
        if isinstance(to, (ast.Tuple, ast.List)):
            self.of.fail("write one assignment for each name", to)
        if (hidden := self.of.argument(value, ghost)) is not None:
            value = hidden
            self.ghosts.add(_base(to))
        for what in (array, bits):
            if self.of.called(value) is what:
                assert isinstance(value, ast.Call)
                name = what.__name__
                if not isinstance(to, ast.Name):
                    self.of.fail(f"write name = {name}(n)", to)
                if not 1 <= len(value.args) <= 2 or value.keywords:
                    self.of.fail(
                        f"write {name}(n), or {name}(n, m) for n rows with m entries", value
                    )
                self.arrays.add(to.id)
                length, *width = map(self.read, value.args)
                if width:
                    length = t.Binary("×", length, *width, place=length.place)
                return t.Array(name, to.id, length, hidden is not None, place=place)
        if isinstance(value, ast.Name) and value.id in self.arrays:
            self.of.fail(f"{value.id} is an array, and an array has one name", value)
        called = self.of.called(value)
        if isinstance(called, Part) and isinstance(to, ast.Subscript) and _reads_array(to.slice):
            self.of.fail(  # Python reads the place after the call, and the program before it
                f"write x = {called.name}(...) first: the call can change what the place depends on",
                to,
            )
        right = self.given(value, called) if isinstance(called, Part) else self.read(value)
        target = self.read(to)
        if not isinstance(target, (t.Name, t.Item, t.Field)):
            self.of.fail("write x = ... or a[i] = ...", to)
        return t.Assign(target, right, _base(to) in self.ghosts, place=place)

    def given(self, node: ast.expr, part: Part) -> t.Call:
        """A call of a function with ``@part``."""
        assert isinstance(node, ast.Call)
        if node.keywords:
            self.of.fail("give the values without their names", node)
        for one in (*part.parts.values(), part):
            if self.parts.setdefault(one.name, one) is not one:
                self.of.fail(f"two parts have the name {one.name!r}", node)
        return t.Call(part.name, tuple(map(self.read, node.args)), place=self.of.place(node))

    def head(
        self, node: ast.While | ast.For
    ) -> tuple[t.Value | None, tuple[t.Value, ...], list[ast.stmt]]:
        """The first lines of a loop: its limit and its invariants. And the others."""
        if node.orelse:
            self.of.fail("a loop has no else here", node.orelse[0])
        limit, facts, body = leading(self.of, node.body)
        most = None if limit is None else self.read(limit)
        return most, tuple(map(self.said, facts)), body

    # -------- the specification

    def promises(self, graph: str, syndrome: str, sets: Sequence[str]) -> tuple[Promise, ...]:
        """What stands in ``requires`` and ``ensures``."""
        found, spoken = [], False
        for one in self.of.ensures:
            node, assumed = one.of, False
            if (inside := self.of.argument(node, assume)) is not None:
                node, assumed = inside, True
            place = self.of.place(node)
            said = self.promise(node, graph, syndrome)
            if said.name in FORMS and self.of.requires:
                self.of.fail(
                    "this promise is for every syndrome, and requires(...) is about all promises: write "
                    f"ensures(answer == L(T), when={syndrome} == boundary(T) and ...) and no requires(...)",
                    node,
                )
            if said.name in ("corrects", "answers"):
                spoken = True
                given = [*self.of.requires, *([one.when] if one.when is not None else [])]
                errors, about = self.sets(node, given, said.errors, syndrome)
                said = Said(said.name, about, errors, syndrome, graph, place=place)
            elif one.when is not None:
                self.of.fail("this promise is for every syndrome, without when=", one.when)
            found.append(Promise(said, assumed, place=place))  # type: ignore[arg-type]
        if self.of.requires and not spoken:
            self.of.fail(
                "requires(...) is about a promise such as ensures(answer == L(T))",
                self.of.requires[0],
            )
        for name in sets:
            if name not in {q.errors for q in found}:
                self.of.fail(f"no promise speaks of {name}", self.of.tree)
        return tuple(found)

    def promise(self, node: ast.expr, graph: str, syndrome: str) -> Said:
        """One promise. The condition of ``answer == L(T)`` is not known yet."""
        whole, place = self.normal(node), self.of.place(node)
        if matches("total", whole) is not None:
            return Said("total", None, "", syndrome, graph, place=place)
        if (
            isinstance(node, ast.Compare)
            and self.of.meaning(node.left) is steps
            and isinstance(node.ops[0], ast.LtE)
            and len(node.ops) == 1
        ):
            return Said("steps", self.read(node.comparators[0]), "", syndrome, graph, place=place)
        if matches("answer is not None", whole) is not None:
            return Said("answers", None, "", syndrome, graph, place=place)
        if (known := matches("answer == L(_T)", whole)) is not None:
            of = known["_T"]
            if not isinstance(of, ast.Name) or of.id not in self.of.local:
                self.of.fail("write a parameter such as T: Errors, and then L(T)", node)
            return Said("corrects", None, of.id, syndrome, graph, place=place)
        for name, form in FORMS.items():
            known = matches(form, whole)
            if (
                known is not None
                and ast.unparse(known["_s"]) == syndrome
                and ("_g" not in known or ast.unparse(known["_g"]) == graph)
            ):
                more = known.get("_k")
                if name == "likeliest" and more is not None:
                    return Said(name, self.read(more), "", syndrome, graph, place=place)
                loud = None if more is None else matches("dB(_k)", more)
                last = more if loud is None else loud["_k"]
                number = None if last is None else ast.unparse(last)
                if number is not None and not number.isdecimal():
                    self.of.fail("write a whole number after weight(T) +", node)
                least = f"{number} dB" if loud else number and int(number)
                return Said(name, least, "", syndrome, graph, place=place)
        self.of.fail(_POSSIBLE, node)

    def normal(self, node: ast.expr) -> ast.expr:
        """A copy of an expression in the spelling of `Normal`."""
        return _Normal(self.of).visit(copy.deepcopy(node))

    def sets(
        self, node: ast.expr, given: Iterable[ast.expr], errors: str, syndrome: str
    ) -> tuple[str, t.Value]:
        """The name of the sets ``T`` that are meant, and the condition about them: all but ``s == boundary(T)``, which is
        the first part. Not every promise says the name.
        """
        each = [q for g in given for q in _ands(g)]
        if not errors:
            first = matches(f"{syndrome} == boundary(_T)", self.normal(each[0])) if each else None
            errors = next(
                (
                    q.name
                    for q in self.of.parameters
                    if first and q.name == ast.unparse(first["_T"])
                ),
                "T",
            )
        form = f"{syndrome} == boundary({errors})"
        if not each or matches(form, self.normal(each[0])) is None:
            self.of.fail(
                f"the first condition for this promise is {form}", each[0] if each else node
            )
        if len(each) == 1:
            self.of.fail(
                f"say for which sets this is promised, such as size({errors}) <= 1", each[0]
            )
        found = [q for e in each[1:] for q in t.parts(self.said(e, condition=True))]
        return errors, reduce(lambda a, b: t.Binary("∧", a, b, place=a.place), found)


def _ands(node: ast.expr) -> list[ast.expr]:
    """The parts with ``and`` between them."""
    if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
        return [q for value in node.values for q in _ands(value)]
    return [node]


def _reads_array(node: ast.AST) -> bool:
    """Whether an entry of an array is read here. The tables of the graph never change."""
    return any(
        isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name) for n in ast.walk(node)
    )


def _base(to: ast.expr) -> str:
    """The variable or the array that an assignment changes."""
    name = to.value if isinstance(to, ast.Subscript) else to
    return name.id if isinstance(name, ast.Name) else ""


# ---------------------------------------------------------------- there and back


class _Normal(Normal):
    """The spelling of decoders. All conditions stand in ``when=``."""

    part = False

    def spelled(self, value: Any) -> str | None:
        return value.name if isinstance(value, Part) else super().spelled(value)

    def function(self, tree: ast.FunctionDef) -> ast.FunctionDef:
        """Also with the types of the first two parameters, and with ``return 0`` in a part without ``return``."""
        whole = super().function(tree)
        for a, kind in zip(whole.args.args, ("Graph", "Syndrome")):
            if a.annotation is None and not self.part:
                a.annotation = raw(kind)
        first, body = list[ast.expr](), list[ast.stmt]()
        for node in whole.body:
            call = node.value if isinstance(node, ast.Expr) else None
            name = getattr(getattr(call, "func", None), "id", "")
            if name == "requires":
                assert isinstance(call, ast.Call)
                first = call.args
                continue
            if name == "ensures":
                assert isinstance(call, ast.Call)
                own = [k.value for k in call.keywords]
                about = any(ast.unparse(call.args[0]).startswith(x) for x in _ABOUT_T)
                each = [q for g in (*first, *own) for q in _ands(g)]
                call.keywords = [ast.keyword("when", ast.Tuple(each, ast.Load()))] * about
            body.append(node)
        if self.part and not isinstance(body[-1], ast.Return):
            body.append(ast.Return(ast.Constant(0)))
        whole.body = body
        return whole


class _NormalPart(_Normal):
    part = True


# ---------------------------------------------------------------- functions


class Part:
    """A function that decoders call, see :func:`part`.

    Attributes:
        name: Its name.
        tree: What it is in the language.
        parts: The other parts that it calls.
        words: The same in Python.
    """

    def __init__(self, function: Callable[..., Any]):
        of = p.Function(function)
        self.name = of.name
        if of.requires or of.ensures:
            of.fail(
                "a part has no requires(...) and ensures(...): write an invariant where it is called",
                of.tree,
            )
        self.parts: dict[str, Part] = {}
        body, answer = _Reader(of, self.parts).whole()
        parameters = tuple(q.name for q in of.parameters)
        self.tree = t.Part(self.name, parameters, body, answer, place=of.place(of.tree))
        compare(of, self.python, _NormalPart)
        self.words = InPython(of)

    @property
    def python(self) -> str:
        """The function, written from its tree."""
        return part_in_python(self.tree)

    def __call__(self, *values: Any) -> Any:
        """Only a decoder can do this."""
        raise ValueError(f"{self.name} is a part of a decoder, and only a decoder can call it")

    def __repr__(self) -> str:
        return str(self.tree)


def part(function: Callable[..., Any]) -> Part:
    """Marks a function that a decoder calls, as ``x = least(a, b)`` or as ``fill(a, b)`` alone. It gets words and
    arrays. An array is the one of the decoder, and the function can change it. ``return`` can only be its last
    statement, and without it the value is 0.
    """
    return p.quietly(Part, function)


class Read:
    """A decoder that was read from a function.

    Attributes:
        tree: Its tree. The places in it are lines of the file.
        source: The function.
        doc: Its docstring.
    """

    def __init__(self, function: Callable[..., Any]):
        of = p.Function(function)
        parts: dict[str, Part] = {}
        reader = _Reader(of, parts)
        g, s, sets, pairs = self._inputs(of)
        promises = reader.promises(g, s, sets)
        body, answer = reader.whole()
        inside = tuple(q.tree for q in parts.values())
        self.tree = t.Program(
            of.name, g, s, promises, inside, body, answer, pairs, place=of.place(of.tree)
        )
        self.source, self.doc = of.source, of.doc
        compare(of, in_python(self.tree), _Normal)
        self.words = InPython(of)

    @staticmethod
    def _inputs(of: p.Function) -> tuple[str, str, list[str], bool]:
        """The names of the graph, of the syndrome and of the sets of errors, and whether this is a ``Graph2``."""
        if len(of.parameters) < 2:
            of.fail(
                "a decoder has two inputs, the graph and the syndrome: def Name(g: Graph, s: Syndrome)",
                of.tree,
            )
        kinds = [None if q.type is None else of.meaning(q.type) for q in of.parameters]
        first, second, *others = of.parameters
        if kinds[0] not in (None, Graph, Graph2):
            of.fail("the first input is the graph: g: Graph, or g: Graph2 for matching", first.node)
        if kinds[1] not in (None, Syndrome):
            of.fail("the second input is the syndrome: s: Syndrome", second.node)
        for one, kind in zip(others, kinds[2:]):
            if kind is not Errors:
                of.fail(
                    "a decoder gets the graph and the syndrome. Another parameter is a set of errors in its promise, "
                    f"{one.name}: Errors",
                    one.node,
                )
            if one.name in ("c", "L"):
                of.fail(f"{one.name!r} has a meaning in the promises", one.node)
        for one in (first, second):
            if one.name in TAKEN:
                of.fail(f"{one.name!r} has a meaning in the promises", one.node)
        return first.name, second.name, [q.name for q in others], kinds[0] is Graph2

    def run(self, turns: int, g: names.Graph, s: Sequence[int]) -> int | None:
        """Run the function."""
        return self.words.run(turns, g, s)


__all__ = ["Part", "Read", "part"]
