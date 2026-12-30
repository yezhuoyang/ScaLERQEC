"""A language in which everybody can write a decoder of their own.

:func:`decoder` reads a Python function, see :mod:`scalerqec.decoder_python`, or a text, and compiles it to machine code for
the processor RV32IM, which the C++ engine executes. ``print`` shows the text, and ``.python`` the function::

    greedy = decoder('''
    decoder Greedy (g : Graph₂, s : Syndrome) ⊨ total, steps ≤ 100·g.edges² ≔ {
      out ← 0 ; left ← 0 ;
      for d < g.detectors { left ← left + s[d] } ;
      while left > 0 max g.detectors {              -- one edge in each turn
        best ← 0xffffffff ; pick ← 0 ;
        for e < g.edges {
          odd ← 0 ;
          for d ∈ g.ends[e] { odd ← odd + s[d] } ;
          if odd > 0 ∧ g.weight[e] < best { best ← g.weight[e] ; pick ← e }
        } ;
        require best < 0xffffffff ;
        for d ∈ g.ends[pick] {
          left ← (left + 1) - (2·s[d]) ;
          s[d] ← s[d] ⊕ 1
        } ;
        out ← out ⊕ g.flips[pick]
      } ;
      return out
    }
    ''')
    logical_error_rate(circuit, decoder=greedy)

A decoder that Lean has not checked is refused, unless it is ``greedy.compile(unproved=True)``: see
:meth:`scalerqec.specified.Specified.compile`.

**Values** are words of 32 bits. ``array a[n]`` has ``n`` words and ``bits b[n]`` has ``n`` bits,
and both are zero at the start. A name belongs to the block in which it gets its first value. What
depends only on the graph, such as ``2·g.edges - 1``, is computed before the program starts. It
must not be negative.

**The graph** ``g`` has ``g.detectors``, ``g.edges`` and ``g.observables``, which are numbers. The
edge ``e`` is an error of the circuit: ``g.ends[e]`` are the detectors that it flips, ``g.flips[e]``
are the observables that it flips, as bits, and ``g.weight[e]`` is larger the less likely it is.
``g.near[d]`` are the edges at the detector ``d``. One program serves all graphs. The first line says
which graph the decoder gets for a circuit: ``g : Graph`` has each error as one edge, with any number of
detectors. In ``g : Graph₂`` (or ``Graph2``) each edge has at most two detectors, as for matching: larger
errors are split as Stim splits them, and an error that it cannot split is refused.

**Loops** are ``for i < n { ... }``, ``for a ≤ i < b { ... }`` and, for a list of the graph, ``for d ∈
g.ends[e] { ... }``. If the ends are not known from the graph, ``max n`` says how many turns there can
be, as after ``while``, which always needs it.

**The syndrome** ``s`` has one bit for each detector. The answer is a word with one bit for each
observable.

**No answer**: ``require`` ends the program without an answer if its condition is zero. The same
happens if ``max`` is reached, or if a place in an array does not exist. A shot without an answer
counts as a logical error, and every method warns if there are any.

**Operations** are ``+ - * & | ⊕ << >>``, the comparisons ``< ≤ > ≥ = ≠``, and ``∧ ∨ ¬``, which
compute their right side only if it matters. ``>>±``, ``<±``, ``≤±``, ``>±`` and ``≥±`` read words
as numbers with a sign. Every symbol has a second spelling in ASCII: ``<-``, ``:=``, ``|=``, ``in``,
``<=``, ``>=``, ``!=``, ``xor``, ``and``, ``or``, ``not``, and ``<~`` for ``<±``. Operations come before
comparisons, then ``¬``, ``∧`` and ``∨``. Two different operations, such as ``+`` and ``·``, need
parentheses. :mod:`scalerqec.decoder_tree` has the tree of a program and all rules of this kind.

**Parts of a program** can be definitions, which come first: ``def least(a, b) ≔ { ... return c }``.
A call stands alone: ``x ← least(y, z)``. In ``t[i] ← least(y, z)`` the place ``i`` is read before
the call.

After ``⊨`` there are **promises**, which are what a person should read. ``c`` is what the program returns, ``∂T`` is the
syndrome of a set ``T`` of edges, and ``L(T)`` are the observables that it flips:

* ``total``: the program ends for every graph and every syndrome. This holds for all programs.
* ``steps ≤ n``: it ends after at most ``n`` instructions, and ``n`` can depend on the graph. This
  is made true: a program that would need more returns nothing.
* ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``, for a condition ``φ`` such as ``|T| ≤ 1``: if just the edges in ``T`` have happened, the
  program returns what they flip. This is proved if the text has invariants that speak of ``T``, and for ``union_find()``.
  Otherwise all these sets are tried when the decoder is made for a circuit, which is no proof.
* ``{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }``, perhaps with ``∧ ∀ T, ∂T = s → weight(C) ≤ weight(T)``: there is a set
  ``C`` behind each answer. This is checked in every shot, unless the text has a proof of it.

:mod:`scalerqec.promises` has all of them, and a short word for each: a text can say ``corrects(1)`` or ``explains``,
and ``print`` shows the formula. ``total`` and ``steps`` are proved in Lean for every graph.

**A proof of** ``∃ C, ∂C = s ∧ c = L(C)`` needs two more words, which add nothing to the machine code::

    ghost bits x[g.edges] ;                                    -- the correction
    for d < g.detectors
        invariant out = ⊕ e < g.edges, x[e]·g.flips[e]
        invariant ∀ v < g.detectors, s[v] ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v]) {
      ...
      out ← out ⊕ g.flips[e] ; ghost x[e] ← x[e] ⊕ 1 ;
      ...

An ``invariant`` is a formula that is true before a loop and after each turn. A ``ghost`` is an array
or a variable that only ghosts and invariants can read. ``old(x)`` is the value at the start of the
decoder, and ``rest`` is what is left of the list of a loop. In the invariants of ``while c max n`` it is the
number of turns that are left. ``print(d.derived)`` shows which rule of Hoare logic each part of the text
takes, see :mod:`scalerqec.decoder_proof`, and ``d.check()`` lets Lean check it, for every graph.

**A proof of** ``c = L(T)`` has invariants that speak of ``T[e]``, which is 1 if the edge ``e`` is one of the errors
that have happened::

    decoder Majority (g : Graph, s : Syndrome) ⊨ total, ∀ T, 2·|T| < g.edges ∧ …: { s = ∂T } ↦ { c = L(T) } ≔ {
      x ← 0 ; w ← 0 ;
      for d < g.detectors
          invariant x = T[0] ⊕ T[d]
          invariant w = Σ 1 ≤ i < d + 1, (T[0] ⊕ T[i]) {
      ...

What is known at the start is what the errors do to the syndrome, ``s[v] = ⊕ e ∈ g.near[v], T[e]``, and the
condition of the promise. The loops of such a program are ``for`` loops whose ends follow from the graph, so
Lean can also prove that they end. The whole example is in docs/decoders.md.
"""

from __future__ import annotations

import itertools
import math
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from functools import cache, cached_property, partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
import stim

from . import decoder_fewest, decoder_library
from . import decoder_ir as ir
from . import decoder_names as names
from . import decoder_tree as t
from .bp_osd import add_error, bases, by_detectors, heralds, split_by_basis
from .certified import CompiledDecoder, connected
from .corrects import Corrects
from .decoder_lines import lines
from .decoder_names import (
    ANSWER,
    BOUNDS,
    ONE,
    SCALE,
    SYNDROME,
    ZERO,
    Check,
    Column,
    Each,
    Entry,
    Exp,
    Fact,
    Ghost,
    If,
    Known,
    Loop,
    Num,
    Op,
    Put,
    PutBit,
    Set,
    Size,
    Stmt,
    Var,
    chance_of,
    parts_of,
    weight_of,
)
from .decoder_proof import Proof, derive, mentions, number, surely, turns, without
from .decoder_python import Read, part
from .decoder_python_text import in_python, part_in_python
from .decoder_shown import Derivation, certainty, derivation, proved
from .decoder_words import (
    Errors,
    Graph,
    Graph2,
    L,
    N,
    P,
    Syndrome,
    answer,
    array,
    bits,
    boundary,
    comes_before,
    dB,
    ghost,
    invariant,
    old,
    require,
    rest,
    signed,
    size,
    steps,
    total,
    weight,
)
from .language.python import quietly
from .language.reader import RAISED
from .language.shown import Text, listed, many
from .language.source import NOWHERE, LanguageError, Place
from .language.words import assume, at_most, ensures, implies, requires, xor
from .promises import Promise, written_out
from .specified import EVERY_GRAPH, LOGIC, Compiled, Rule, Specified, rule

if TYPE_CHECKING:
    from .decoder_lean import CircuitProof

T = TypeVar("T")
_TURNS, _TOTAL = 0, 2  # cells for `ir.sandbox`; the number of turns has two of them
_UNION_FIND = Path(__file__).with_name("written") / "union_find.decoder"
_BLOSSOM = Path(__file__).with_name("written") / "blossom.decoder"
MOST = range(2, 1025, 2)
"""How many detectors may fire for :func:`blossom`, with a boundary for an odd number of them."""


# ---------------------------------------------------------------- from the tree to names and DecoderIR


@dataclass
class _Name:
    """What a name stands for."""

    place: Place
    kind: str  # "variable", "array", "bits", "graph", or "table" for a table of the graph
    number: int = 0  # of the variable or array
    size: Size | None = None  # the length, or a number that the variable is always below
    fixed: bool = False  # it counts the turns of a `for`
    column: str = ""  # which table
    used: bool = False
    ghost: bool = False
    bound: bool = False  # it belongs to a quantifier or to a sum
    rows: Size | None = None  # how many rows, if it is an array with rows
    width: Size | None = None  # how many entries each row has


@dataclass
class _Value:
    """A value, and what has to be done before it can be computed."""

    exp: Exp
    before: list[Stmt] = field(default_factory=list)
    truth: bool = False  # it is 0 or 1
    size: Size | None = None
    below: Size | None = None


class _Translator:
    """Translates the tree of a decoder. A definition is translated again for each call."""

    def __init__(self, program: t.Program):
        self.arrays = [(True, Size(name="detectors"))]  # whether these are bits, and how many
        self.definitions: dict[str, t.Part] = {}
        self.scopes: list[dict[str, _Name]] = [{}]
        self.turns = [ZERO]  # of the loops in each block that is open
        self.loops: list[tuple[Size, str]] = []  # the limit of each loop, and its first line
        self.top = True  # not inside of a loop, a branch or a definition
        self.variables = itertools.count(ANSWER + 1)
        real = [s for s in program.body if isinstance(s, t.Array) and not s.ghost]
        self.ghosts = itertools.count(len(self.arrays) + len(real))  # the numbers of their arrays
        self.ghost = False  # whether a ghost or a formula is read
        self.weighs = ""  # "weight" or "chance", if the text has one of them
        self.correction: int | None = None  # the last ghost with one bit for each edge
        # in a formula: what is below which number, the table of the loop, and whether this is in old(…)
        self.sure: list[tuple[Fact, Size]] = []
        self.listed, self.past = "", False
        self.whiles = False  # in the invariants of a `while`: there `rest` is the number of turns that are left
        # the names of the sets of errors in the promises, and the one of which the invariants speak
        self.happened = {p.errors for p in program.promises if p.errors}
        self.speaks = ""
        for one in program.parts:
            self.new(one.name, one.place)
            self.definitions[one.name] = one
        self.declare(program.graph, _Name(program.place, "graph", used=True))
        bits = _Name(program.place, "bits", SYNDROME, self.arrays[SYNDROME][1])
        self.declare(program.syndrome, bits)
        self.promises = tuple(map(self.promise, program.promises))
        self.steps: Size | None = next((p.number for p in self.promises if p.name == "steps"), None)
        self.corrects = tuple(
            Corrects(p, program.graph) for p in self.promises if p.errors and not p.assumed
        )
        self.noise = {T: self.fired(T, program) for T in self.happened}
        body, answer = self.whole(program)
        if not self.speaks:  # the condition can speak of the errors, too, as in T[2] = 0
            self.speaks = next((w.promise.errors for w in self.corrects if w.fixed), "")
        self.named = names.without_repetition((*body, *answer.before, Set(ANSWER, answer.exp)))
        self.program, self.plan = names.allocate(self.named, tuple(self.arrays))

    def fired(self, errors: str, program: t.Program) -> tuple[str, Fact]:
        """What the errors do to the syndrome: a detector fires if an odd number of them is at it."""
        s, variables = self.scopes[0][program.syndrome], self.variables
        self.variables = itertools.count(1 << 32)  # `Meant.lean` counts only the names of the text
        g, used = program.graph, s.used
        v, e = (
            next(x for x in names if x not in self.happened | {g, program.syndrome})
            for names in ("vwab", "eijk")
        )
        text = (
            f"∀ {v} < {g}.detectors, {program.syndrome}[{v}] = ⊕ {e} ∈ {g}.near[{v}], {errors}[{e}]"
        )
        found = self.formula(t.formula(text))
        s.used, self.variables, self.speaks = used, variables, ""
        return text, found

    def promise(self, p: Promise) -> Promise:
        """A promise whose number can be computed for a graph."""
        if p.name not in ("steps", "likeliest"):
            return p
        number = self.size(p.number, "the number in a promise")
        return replace(p, of=replace(p.of, number=number))  # type: ignore[arg-type]

    # -------- names

    def new(self, name: str, place: Place) -> None:
        """An error if a name has a meaning already."""
        if (
            name in self.happened
            or any(name in scope for scope in self.scopes)
            or name in self.definitions
        ):
            raise LanguageError(f"{name!r} has a meaning here already", place)

    def declare(self, name: str, meaning: _Name) -> _Name:
        """A new name in this block."""
        self.new(name, meaning.place)
        self.scopes[-1][name] = meaning
        return meaning

    def find(self, name: str) -> _Name | None:
        return next((scope[name] for scope in self.scopes[::-1] if name in scope), None)

    def known(self, name: str, place: Place) -> _Name:
        found = self.find(name)
        if found is None:
            raise LanguageError(f"{name!r} has no value here", place)
        return found

    def close(self) -> None:
        """Leave a block. A name that nobody reads is likely a slip."""
        for text, name in self.scopes.pop().items():
            if not name.used and text[0] != "_":
                raise LanguageError(f"the value of {text!r} is never used", name.place)

    def fresh(self) -> Var:
        return Var(next(self.variables))

    # -------- statements

    def whole(self, of: t.Program | t.Part) -> tuple[list[Stmt], _Value]:
        """The block of a decoder or of a definition, and the answer after it."""
        out = [s for step in of.body for s in self.statement(step)]
        answer = self.value(of.answer)
        self.close()
        return out, answer

    def block(self, steps: t.Steps) -> tuple[list[Stmt], Size]:
        """A block, and how many turns its loops take at most."""
        top, self.top = self.top, False
        self.scopes.append({})
        self.turns.append(ZERO)
        known = len(self.sure)
        out = [s for step in steps for s in self.statement(step)]
        del self.sure[known:]
        self.close()
        self.top = top
        return out, self.turns.pop()

    def statement(self, s: t.Step) -> list[Stmt]:
        """The statements for one step of the text. Each one knows where this step stands."""
        return [replace(q, where=q.where if q.where.line else s.place) for q in self._one(s)]

    def _one(self, s: t.Step) -> list[Stmt]:
        if isinstance(s, t.Array):
            if not self.top:
                raise LanguageError(f"write '{s.kind} ...' at the start of the decoder", s.place)
            size = self.size(s.size, "a length")
            number = next(self.ghosts) if s.ghost else len(self.arrays)
            rows = width = None
            if isinstance(s.size, t.Binary) and s.size.sign == "×":
                rows, width = (self.size(x, "a length") for x in (s.size.left, s.size.right))
            name = _Name(
                s.place, s.kind, number, size, ghost=s.ghost, used=s.ghost, rows=rows, width=width
            )
            self.declare(s.name, name)
            if not s.ghost:
                self.arrays.append((s.kind == "bits", size))
            elif s.kind == "bits" and size == Size(name="edges"):
                self.correction = number
            return []
        if isinstance(s, t.Choice):
            condition, known = self.value(s.condition), len(self.sure)
            self.learn(s.condition, names=True)
            then, turns = self.block(s.then)
            del self.sure[known:]
            other, more = self.block(s.other)
            self.turns[-1] = self.turns[-1].then("+", turns.then("+", more))
            return [*condition.before, If(condition.exp, tuple(then), tuple(other))]
        if isinstance(s, t.Repeat):
            return self.repeat(s)
        if isinstance(s, t.Count):
            return self.count(s)
        if isinstance(s, t.Require):
            condition = self.value(s.condition)
            return [*condition.before, Check(condition.exp)]
        if isinstance(s, t.Call):
            out, value = self.call(s)
            return out + value.before
        if not s.ghost:
            return self.assignment(s)
        if isinstance(s.value, t.Call):
            raise LanguageError("a ghost gets a value, and no call", s.place)
        self.ghost = True
        *checks, last = self.assignment(s)
        self.ghost = False
        if not all(isinstance(check, Check) for check in checks):
            raise LanguageError(f"'{s}' takes several steps: use one ghost for each", s.place)
        assert isinstance(last, (Set, Put, PutBit))
        return [*checks, Ghost(last)]

    def assignment(self, s: t.Assign) -> list[Stmt]:
        to = s.to
        name = self.find(
            to.graph if isinstance(to, t.Field) else to.text if isinstance(to, t.Name) else to.of
        )
        if name is None and isinstance(to, t.Name):
            self.new(to.text, to.place)
            out, value = self.given(s.value)
            number = self.fresh().number
            meaning = _Name(to.place, "variable", number, ghost=s.ghost, used=s.ghost)
            self.declare(to.text, meaning)
            return [*out, Set(number, value.exp)]
        if name is not None and name.ghost != s.ghost and name.kind != "graph":
            other = f"write 'ghost {s}'" if name.ghost else "write it without 'ghost'"
            raise LanguageError(f"{to} is {'a' if name.ghost else 'no'} ghost: {other}", to.place)
        if isinstance(to, t.Name):
            assert name is not None
            if name.kind == "graph":
                raise LanguageError("a decoder cannot change the graph", to.place)
            if name.kind != "variable":
                raise LanguageError(
                    f"{to} is an array: write {to}[...] for one of its values", to.place
                )
            if name.fixed:
                raise LanguageError(
                    f"{to.text!r} counts the turns of a loop, which only the loop changes", to.place
                )
            out, value = self.given(s.value)
            self.forget(name.number)
            return [*out, Set(name.number, value.exp)]
        if isinstance(to, t.Field):
            raise LanguageError("a decoder cannot change the graph", to.place)
        name = self.array(to)
        place = self.index(name, to.at, to.row)
        out, value = self.given(s.value)
        out = [*place.before, *out]
        if name.kind == "array":
            return [*out, Put(name.number, place.exp, value.exp)]
        if not isinstance(place.exp, (Var, Num)):
            out.append(Set((at := self.fresh()).number, place.exp))
            place = _Value(at)
        address, old = self.fresh().number, self.fresh().number
        return [*out, PutBit(address, old, name.number, place.exp, value.exp)]

    def given(self, right: t.Value | t.Call) -> tuple[list[Stmt], _Value]:
        """The right side of ``←``."""
        if isinstance(right, t.Call):
            out, value = self.call(right)
            return out + value.before, value
        value = self.value(right)
        return value.before, value

    def call(self, s: t.Call) -> tuple[list[Stmt], _Value]:
        """The statements of a definition, with names of their own."""
        part = self.definitions.get(s.name)
        if part is None:
            raise LanguageError(
                f"{s.name!r} is no definition that stands before this place", s.place
            )
        if len(s.given) != len(part.parameters):
            needed = many(len(part.parameters), "value")
            raise LanguageError(f"{s.name} needs {needed}, not {len(s.given)}", s.place)
        given: list[_Name | _Value] = []
        for v in s.given:
            whole = self.find(v.text) if isinstance(v, t.Name) else None
            if whole is not None and whole.kind != "variable":  # an array, or the graph
                whole.used = True
                given.append(whole)
            else:
                given.append(self.value(v))
        scope: dict[str, _Name] = {}
        out: list[Stmt] = []
        for parameter, one in zip(part.parameters, given):
            if parameter in scope:
                raise LanguageError(f"{parameter!r} is a parameter already", part.place)
            if isinstance(one, _Name):
                scope[parameter] = replace(one, place=part.place)
            else:  # `Meant.lean` gives the numbers in this order, too
                variable = self.fresh().number
                out += [*one.before, Set(variable, one.exp)]
                scope[parameter] = _Name(part.place, "variable", variable)
        scopes, top, definitions = self.scopes, self.top, self.definitions
        # inside, only its own names count, and the definitions before it
        self.scopes, self.top = [scope], False
        self.definitions = dict(itertools.takewhile(lambda d: d[0] != s.name, definitions.items()))
        body, answer = self.whole(part)
        self.scopes, self.top, self.definitions = scopes, top, definitions
        return out + body, answer

    def loop(self, s: t.Repeat | t.Count, most: Size, turns: Size) -> None:
        """Count the turns of a loop, and of the loops in its body."""
        self.loops.append((most, s.head))
        self.turns[-1] = self.turns[-1].then("+", most.then("·", turns.then("+", ONE)))

    def limit(self, most: Size) -> tuple[Set, list[Stmt]]:
        """What refuses after so many turns: before the loop, and in each turn."""
        left = self.fresh()
        return (
            Set(left.number, self.exp_of(most)),
            [Check(left), Set(left.number, Op("sub", left, Num(1)))],
        )

    def repeat(self, s: t.Repeat) -> list[Stmt]:
        condition = self.value(s.condition)
        most, known = self.size(s.most, "a number of turns"), len(self.sure)
        self.whiles = True
        facts = self.facts(s)
        self.whiles = False
        body, turns = self.block(s.body)
        del self.sure[known:]
        self.loop(s, most, turns)
        first, each = self.limit(most)
        counted = tuple(f.put(_LEFT, Fact("var", (first.variable,))) for f in facts)
        left = None if counted == facts else first.variable
        if not condition.before:
            return [first, Loop(condition.exp, (*each, *body), counted, s.place, left)]
        again = self.fresh()
        ask = [*condition.before, Set(again.number, condition.exp)]
        return [first, *ask, Loop(again, (*each, *body, *ask), counted, s.place, left)]

    def each(self, s: t.Count, of: t.Field) -> list[Stmt]:
        """``for d ∈ g.ends[e]``"""
        assert of.at is not None
        self.graph(of)
        if s.most is not None:
            raise LanguageError("this loop needs no 'max': the list has an end", s.place)
        at = self.index(self.table(of.what), of.at)
        if not isinstance(at.exp, (Var, Num)):
            at.before.append(Set((name := self.fresh()).number, at.exp))
            at.exp = name
        variable, place, last = (self.fresh().number for _ in range(3))
        self.listed = of.what
        known = len(self.sure)
        facts = self.facts(s)
        self.listed = ""
        body, _ = self.turned(s, variable, BOUNDS[of.what], Size(name=of.what))
        del self.sure[known:]
        found = Each(place, last, variable, of.what, at.exp, tuple(body), facts, s.place)
        return [*at.before, found]

    def count(self, s: t.Count) -> list[Stmt]:
        over = s.over
        self.new(over.name, over.place)
        if isinstance(over, t.Among):
            assert isinstance(over.of, t.Field)  # `rest` is only in formulas
            return self.each(s, over.of)
        variable = self.fresh()
        low, high = self.value(over.first), self.value(over.end)
        first: list[Stmt] = [*low.before, *high.before]
        each: list[Stmt] = []
        end: Exp
        if high.size is None:
            end = self.fresh()
            first.append(Set(end.number, high.exp))
        else:
            end = self.exp_of(high.size)
        first.append(Set(variable.number, low.exp))
        if s.most is not None:
            most = self.size(s.most, "a number of turns")
            before, each = self.limit(most)
            first.append(before)
        elif low.size is None or high.size is None:
            raise LanguageError(
                "the turns of this loop do not follow from the graph: add 'max n'", s.place
            )
        else:
            most = high.size  # `Cmd.turning` in Lean counts so, too: a loop from 1 may take as many turns as one from 0
            if low.size.name:
                most = most.then("over", low.size)
        body, facts = self.turned(s, variable.number, high.size, most)
        step = Set(variable.number, Op("add", variable, Num(1)))
        return [*first, Loop(Op("ltu", variable, end), (*each, *body, step), facts, s.place)]

    def turned(
        self, s: t.Count, variable: int, below: Size | None, most: Size
    ) -> tuple[list[Stmt], tuple[Fact, ...]]:
        """The body of a `for` whose variable is always below a number, and which has at most ``most``
        turns. If this is no loop over a list, also its invariants, which can have the variable.
        """
        name = _Name(s.over.place, "variable", variable, below, True)
        self.scopes.append({s.over.name: name})
        listed = isinstance(s.over, t.Among)
        known = len(self.sure)
        if below is not None:  # also after the last turn
            self.sure.append((Fact("var", (variable,)), below.then("+", ONE)))
        facts = () if listed else self.facts(s)
        if below is not None:  # the invariants in the body can use it
            self.sure.append((Fact("var", (variable,)), below))
        body, turns = self.block(s.body)
        del self.sure[known:]
        self.close()
        self.loop(s, most, turns)
        return body, facts

    # -------- expressions

    def exp_of(self, size: Size) -> Exp:
        """The value of a size. Its cell cannot have a number with more than 32 bits, so that
        :meth:`WrittenDecoder.tables` refuses it.
        """
        return Num(size.number) if not size.name and size.number < ir.SIZE else Known(size)

    def size(self, e: t.Value, what: str) -> Size:
        found = self.value(e).size
        if found is None:
            raise LanguageError(f"{what} can only depend on numbers and on the graph", e.place)
        return found

    def value(self, e: t.Value) -> _Value:
        if isinstance(e, t.Number):
            return _Value(Num(e.value), [], e.value < 2, Size(e.value))
        if isinstance(e, t.Name):
            name = self.known(e.text, e.place)
            self.real(name, e)
            name.used = True
            if name.kind == "variable":
                return _Value(Var(name.number), below=name.size)
            if name.kind == "graph":
                raise LanguageError(
                    f"{e} is the graph: write {e}.edges, {e}.weight[...] and so on", e.place
                )
            raise LanguageError(
                f"{e.text!r} is an array: write {e}[...] for one of its values", e.place
            )
        if isinstance(e, t.Item):
            array = self.array(e)
            self.real(array, e)
            array.used = True
            return self.entry(array, e.at, e.row)
        if isinstance(e, t.Field):
            return self.field(e)
        if isinstance(e, t.Binary) and e.sign == "^":
            size = self.size(e.left, "a power").then("^", self.size(e.right, "a power"))
            return _Value(self.exp_of(size), size=size)
        if isinstance(e, t.Binary):
            return self.joined(e.sign, self.value(e.left), self.value(e.right))
        if isinstance(e, t.Not):
            inner = self.value(e.of)
            return _Value(Op("ltu", inner.exp, Num(1)), inner.before, True)
        if isinstance(e, t.Power):
            found = self.value(e.of).size
            if found is None:
                raise LanguageError("powers are only for numbers and sizes of the graph", e.place)
            size = found.then("^", Size(e.to))
            return _Value(self.exp_of(size), size=size)
        raise LanguageError(f"{e} can only stand in a formula about a program", e.place)

    def real(self, name: _Name, e: t.Name | t.Item) -> None:
        """An error if the program would read a ghost."""
        if name.ghost and not self.ghost:
            raise LanguageError(f"{e} is a ghost: only ghosts and invariants can read it", e.place)

    def joined(self, symbol: str, a: _Value, b: _Value) -> _Value:
        """An operation on two values."""
        if symbol in "∧∨":
            both = symbol == "∧"
            a, b = self.true(a), self.true(b)
            if not b.before:  # nothing can go wrong on the right side
                return _Value(Op("and" if both else "or", a.exp, b.exp), a.before, True)
            found = self.fresh()
            right = (*b.before, Set(found.number, b.exp))
            choice = If(found, right) if both else If(found, (), right)
            return _Value(found, [*a.before, Set(found.number, a.exp), choice], True)
        before = a.before + b.before
        symbol = "·" if symbol == "×" else symbol
        if symbol in "+−·" and a.size is not None and b.size is not None:
            if a.size.name or b.size.name:
                size = a.size.then(symbol, b.size)
                return _Value(self.exp_of(size), before, size=size)
            x, y = a.size.number, b.size.number
            exact = x + y if symbol == "+" else x - y if symbol == "−" else x * y
            # as a value it is a word, and as a size it is the number itself
            itself = Size(exact) if exact >= 0 else None
            return _Value(Num(exact % ir.SIZE), before, exact in (0, 1), itself)
        if symbol in t.COMPARISONS:
            less = "lt" if symbol[-1] == "±" else "ltu"
            one, two = a.exp, b.exp
            kind = symbol[0]
            if kind in "=≠":
                same = Op("xor", one, two) if two != Num(0) else one
                exp = Op("ltu", same, Num(1)) if kind == "=" else Op("ltu", Num(0), same)
            elif kind in "<>":
                exp = Op(less, one, two) if kind == "<" else Op(less, two, one)
            else:
                opposite = Op(less, two, one) if kind == "≤" else Op(less, one, two)
                exp = Op("xor", opposite, Num(1))
            return _Value(exp, before, True)
        truth = a.truth and b.truth and symbol in "&|⊕"
        return _Value(Op(ir.SYMBOLS[symbol], a.exp, b.exp), before, truth)

    @staticmethod
    def true(a: _Value) -> _Value:
        """1 if the value is not zero."""
        return a if a.truth else _Value(Op("ltu", Num(0), a.exp), a.before, True)

    def graph(self, e: t.Field) -> None:
        """An error if this is not the graph."""
        if self.known(e.graph, e.place).kind != "graph":
            raise LanguageError(f"only the graph has a property {e.what!r}, not {e.graph}", e.place)

    def field(self, e: t.Field) -> _Value:
        """``g.edges`` or ``g.weight[e]``."""
        self.graph(e)
        if e.what in t.SIZES and e.at is None:
            size = Size(name=e.what)
            return _Value(self.exp_of(size), size=size)
        if e.what in t.TABLES and e.at is not None:
            return self.entry(self.table(self.column(e)), e.at)
        if e.what in t.LISTS and e.at is not None:
            raise LanguageError(f"write 'for x ∈ {e}' to go through this list", e.place)
        raise LanguageError(
            "a graph has edges, detectors, observables, ends[e], near[d], weight[e], chance[e] and flips[e], "
            f"but no {str(e).partition('.')[2]!r}",
            e.place,
        )

    def column(self, e: t.Field) -> str:
        """The table of the graph that is meant. A decoder gets one number for how likely each edge is: its weight, or
        its chance.
        """
        if e.what not in ("weight", "chance"):
            return e.what
        if self.weighs not in ("", e.what):
            raise LanguageError(
                f"a decoder has either weight[e] or chance[e], and this one has {self.weighs}[e] already",
                e.place,
            )
        self.weighs = e.what
        return "weight"

    def array(self, e: t.Item) -> _Name:
        """The array of an entry."""
        name = self.known(e.of, e.place)
        if name.kind not in ("array", "bits"):
            raise LanguageError(f"{e.of!r} is no array", e.place)
        return name

    def entry(self, name: _Name, at: t.Value, row: t.Value | None = None) -> _Value:
        """The value of an entry."""
        place = self.index(name, at, row)
        if name.kind == "table":
            return _Value(Column(name.column, place.exp), place.before)
        bits = name.kind == "bits"
        return _Value(Entry(name.number, place.exp, bits), place.before, bits)

    def table(self, name: str) -> _Name:
        """A table of the graph."""
        length = Size(name=(t.LISTS | t.TABLES)[name])
        return _Name(NOWHERE, "table", size=length, column=name)

    def index(self, array: _Name, at: t.Value, row: t.Value | None = None) -> _Value:
        """The number of an entry. It is checked, unless a loop makes clear that the entry exists."""
        length = array.size
        assert length is not None
        if row is None:
            place = self.value(at)
        else:
            width = self.width(array, row)
            start = self.joined("·", self.value(row), _Value(self.exp_of(width), size=width))
            place = self.joined("+", start, self.value(at))
        known = place.below == length or (
            place.size is not None
            and not place.size.name
            and not length.name
            and place.size.number < length.number
        )
        if known:
            return place
        before = place.before
        if not isinstance(place.exp, (Var, Num)):
            found = self.fresh()
            before = [*before, Set(found.number, place.exp)]
            place = _Value(found)
        check = Check(
            Op("ltu", place.exp, self.exp_of(length)), ghost=at.place if self.ghost else None
        )
        if isinstance(place.exp, Var) and not self.ghost:  # from here on, invariants can use it
            self.sure.append((Fact("var", (place.exp.number,)), length))
        return _Value(place.exp, [*before, check])

    @staticmethod
    def width(array: _Name, row: t.Value) -> Size:
        """How many entries each row of an array has."""
        if array.width is None:
            raise LanguageError(
                "this array has no rows: only 'array a[n × m]' has entries a[r, i]", row.place
            )
        return array.width

    # -------- formulas, node by node

    def formula(self, e: t.Value) -> Fact:
        """What stands after ``invariant``."""
        if isinstance(e, t.Binary) and e.sign in t.COMPARISONS:
            if e.sign not in _RELATIONS:
                raise LanguageError(
                    f"numbers in a formula have no sign: {e.sign[0]} is enough", e.place
                )
            name, turn = _RELATIONS[e.sign]
            a, b = self.term(e.left), self.term(e.right)
            found = Fact(name, (b, a) if turn else (a, b))
            return Fact("not", (found,)) if e.sign == "≠" else found
        if isinstance(e, t.Binary) and e.sign in _JOINED:
            left, known = self.formula(e.left), len(self.sure)
            if e.sign != "∨":  # what the left side says holds on the right side
                self.learn(e.left)
            right = self.formula(e.right)
            del self.sure[known:]
            return Fact(_JOINED[e.sign], (left, right))
        if isinstance(e, t.Not):
            if self.is_formula(e.of):
                return Fact("not", (self.formula(e.of),))
            return Fact("eq", (self.term(e.of), _NOTHING))
        if isinstance(e, t.Big) and e.sign in "∀∃":
            return self.big(e, self.formula)
        return Fact("not", (Fact("eq", (self.term(e), _NOTHING)),))

    def facts(self, s: t.Repeat | t.Count) -> tuple[Fact, ...]:
        """The invariants of a loop. Each one, and the body, can use what the ones before it say."""
        for name in filter(
            None, map(self.find, t.changed(s.body))
        ):  # they may have other values after a turn
            if name.kind == "variable":
                self.forget(name.number)
        found = []
        for e in s.invariants:
            found.append(self.formula(e))
            self.learn(e, names=True)
        return tuple(found)

    @staticmethod
    def is_formula(e: t.Value) -> bool:
        """Whether this says something, and is no number."""
        if isinstance(e, t.Binary):
            return e.sign in t.COMPARISONS or e.sign in _JOINED
        return isinstance(e, t.Not) or (isinstance(e, t.Big) and e.sign in "∀∃")

    def learn(self, e: t.Value, names: bool = False) -> None:
        """Remember which places exist if this formula is true. With ``names`` only what it says about
        variables: they keep their values until :meth:`forget`.
        """
        if isinstance(e, t.Binary) and e.sign == "∧":
            self.learn(e.left, names)
            self.learn(e.right, names)
        elif isinstance(e, t.Binary) and e.sign == "<":
            most = self.most(e.right) if not names or isinstance(e.left, t.Name) else None
            if most is not None:
                self.sure.append((self.term(e.left), most))

    def forget(self, variable: int) -> None:
        """This variable gets another value."""
        now = Fact("var", (variable,))
        self.sure = [(_NOTHING if p == now else p, most) for p, most in self.sure]

    def is_rest(self, e: t.Value) -> bool:
        """Whether this is the number of turns that are left."""
        return e == t.Name("rest") and self.whiles and self.find("rest") is None

    def most(self, e: t.Value) -> Size | None:
        """A number that depends only on the graph and that is never smaller."""
        if isinstance(e, t.Name) and not self.is_rest(e):
            name = self.known(e.text, e.place)
            if name.fixed:
                return name.size  # also after the last turn
            return next(iter(self.limits(Fact("var", (name.number,)))), None)  # ∀ d < n, ∀ r < d
        try:
            return self.value(e).size
        except LanguageError:
            return None

    def big(self, e: t.Big, inside: Callable[[t.Value], Fact]) -> Fact:
        """What a quantifier or a sum says about each number of its range."""
        over, sign = e.over, e.sign
        among = isinstance(over, t.Among)
        limits: tuple[Fact | bool | None, ...]
        most: Size | None
        if isinstance(over, t.Below):
            limits, most = (self.term(over.first), self.term(over.end)), self.most(over.end)
        elif isinstance(over.of, t.Name):
            if not self.listed:
                raise LanguageError("only the invariant of 'for x ∈ g...' has a rest", over.place)
            limits, most = (None, _NOTHING), BOUNDS[self.listed]
        else:
            if self.table(over.of.what).column not in BOUNDS or over.of.at is None:
                raise LanguageError(f"{over.of} is no list", over.place)
            self.graph(over.of)
            length = self.table(over.of.what).size
            assert length is not None
            limits = (over.of.what == "near", self.at(over.of.at, length))
            most = BOUNDS[over.of.what]
        self.new(over.name, over.place)
        number = self.fresh().number
        self.scopes.append(
            {over.name: _Name(over.place, "variable", number, bound=True, used=True)}
        )
        known = len(self.sure)
        if most is not None:
            self.sure.append((Fact("var", (number,)), most))
        of = inside(e.of)
        del self.sure[known:]
        self.scopes.pop()
        return Fact(_BIG[sign][among], (number, *limits, of))

    def at(self, e: t.Value, length: Size) -> Fact:
        """The number of an entry, which has to exist."""
        place = self.term(e)
        if not any(_fits(most, length) for most in self.limits(place)):
            raise LanguageError(
                f"the formula has to say that {e} is less than {length}, such as {e} < {length} → …",
                e.place,
            )
        return place

    def limits(self, place: Fact) -> list[Size]:
        """Sizes that a term is clearly below."""
        found = [most for p, most in self.sure if p == place]
        if place.name == "num":
            found.append(Size(place.parts[0] + 1))  # type: ignore[operator]
        if place.name == "size":
            found.append(place.parts[0].then("+", ONE))  # type: ignore[union-attr]
        if place.name == "add":
            a, b = place.parts
            assert isinstance(a, Fact) and isinstance(b, Fact)
            if b.name == "num":
                more = Size(b.parts[0])  # type: ignore[arg-type]
                found += [most.then("+", more) for most in self.limits(a)]
            if a.name == "size":
                found += [a.parts[0].then("+", most) for most in self.limits(b)]  # type: ignore[union-attr]
        if place.name == "xor":
            a, b = place.parts
            assert isinstance(a, Fact) and isinstance(b, Fact)
            both = [most for most in self.limits(a) if most in self.limits(b)]
            found += [most for most in both if most.name == "^" and most.parts[0] == Size(2)]
        return found

    def term(self, e: t.Value) -> Fact:
        """A number in a formula."""
        if isinstance(e, t.Number):
            return Fact("num", (e.value,))
        if self.is_rest(e):
            return _LEFT
        if isinstance(e, t.Name):
            name = self.known(e.text, e.place)
            if name.kind != "variable":
                self.value(e)  # it has the right message
            if self.past and not name.bound:
                raise LanguageError(f"{e} has no value at the start, only the arrays have", e.place)
            name.used = True
            return Fact("var", (name.number,))
        if isinstance(e, t.Item) and e.of in self.happened:
            if self.speaks not in ("", e.of):
                raise LanguageError(f"the invariants speak of {self.speaks} already", e.place)
            self.speaks = e.of
            return Fact("did", (self.term(e.at),))
        if isinstance(e, t.Item):
            array = self.array(e)
            array.used = True
            assert array.size is not None
            kind = "bit" if array.kind == "bits" else "word"
            if e.row is None:
                return Fact(kind, (array.number, self.at(e.at, array.size)))
            width = self.width(array, e.row)
            assert array.rows is not None
            start = Fact("mul", (self.at(e.row, array.rows), Fact("size", (width,))))
            return Fact(kind, (array.number, Fact("add", (start, self.at(e.at, width)))))
        if isinstance(e, t.Field):
            if e.what in t.TABLES and e.at is not None:
                self.graph(e)
                return Fact(self.column(e), (self.at(e.at, Size(name="edges")),))
            size = self.field(e).size
            assert size is not None
            return Fact("size", (size,))
        if isinstance(e, t.Power) or (isinstance(e, t.Binary) and e.sign == "^"):
            return Fact("size", (self.size(e, "a power"),))
        if isinstance(e, t.Old):
            self.past, before = True, self.past
            found = Fact("old", (self.term(e.of),))
            self.past = before
            return found
        if isinstance(e, t.Not):
            return Fact("same", (self.term(e.of), _NOTHING))
        if isinstance(e, t.Big) and e.sign in "Σ⊕":
            return self.big(e, self.term)
        if isinstance(e, t.Binary) and e.sign in _TERMS:
            how, turn = _TERMS[e.sign]
            a, b = self.term(e.left), self.term(e.right)
            return Fact(how, (b, a) if turn else (a, b))
        if isinstance(e, t.Binary) and e.sign == "−":
            raise LanguageError("formulas have no −: write a + c = b and not a = b − c", e.place)
        raise LanguageError(f"{e} cannot be a number in a formula", e.place)


_NOTHING = Fact("num", (0,))
_LEFT = Fact("var", (-1,))
"""The variable that counts the turns of a `while`. It gets its number after the body, as in ``Meant.lean``."""
_RELATIONS = {"=": ("eq", False), "≠": ("eq", False), "<": ("lt", False), "≤": ("le", False)}
_RELATIONS |= {">": ("lt", True), "≥": ("le", True)}
"""The name in Lean, and whether the two sides change their places."""
_JOINED = {"∧": "and", "∨": "or", "→": "imp"}
_TERMS = {"+": ("add", False), "·": ("mul", False), "⊕": ("xor", False), "&": ("and", False)}
_TERMS |= {
    "min": ("min", False),
    ">>": ("shr", False),
    "<<": ("shl", False),
    "=": ("same", False),
    "<": ("less", False),
    ">": ("less", True),
}
_BIG = {
    "∀": ("all", "allIn"),
    "∃": ("ex", "exIn"),
    "Σ": ("sum", "sumIn"),
    "⊕": ("xorTo", "xorIn"),
}


def _fits(a: Size, b: Size) -> bool:
    """Whether clearly a ≤ b for every graph."""
    if a == b or (not a.name and not b.name and a.number <= b.number):
        return True
    if a == ONE and b.name in ("·", "^"):  # no factor is 0
        return all(_fits(ONE, part) for part in (b.parts[:1] if b.name == "^" else b.parts))
    if a.name == b.name and a.name in ("+", "·") and a.parts[1] == b.parts[1]:
        return _fits(a.parts[0], b.parts[0])
    if b.name == "·" and _fits(a, b.parts[1]):
        return _fits(ONE, b.parts[0])
    return b.name == "+" and any(_fits(a, part) for part in b.parts)


# ---------------------------------------------------------------- decoders

_IN_PYTHON = {
    "'max n'": "at_most(n) as its first line",
    "'max'": "at_most(n)",
    "'array ...'": "x = array(n)",
    "'bits ...'": "x = bits(n)",
    "for x ∈": "for x in",
}
"""What an error calls something in a text, and in a function."""


def _in_python(make: Callable[..., T], *given: Any) -> T:
    """What `make` makes. An error speaks of the words of a Python function."""
    try:
        return make(*given)
    except LanguageError as error:
        reason = error.reason
        for text, python in _IN_PYTHON.items():
            reason = reason.replace(text, python)
        raise LanguageError(reason, error.place) from None


@cache
def _shipped(path: Path) -> t.Program:
    """The program in a file of the package."""
    return t.tree(path.read_text(encoding="utf-8"))


def longest(most: int) -> int:
    """The length that the paths of :func:`blossom` may not reach, if ``most`` detectors may fire. It is the largest power of two for
    which all numbers of the program are smaller than ``2^32``: twice the cost of each pair, and what is added in ``most`` rounds.
    """
    return 1 << ((ir.SIZE - 1) // (4 * most + 2)).bit_length() - 1


def _blossom_text(most: int) -> str:
    """The text of :func:`blossom` for at most so many detectors that fire."""
    text = _BLOSSOM.read_text(encoding="utf-8")
    if most == 64:
        return text
    if most not in MOST:
        raise ValueError(f"most has to be an even number from {MOST[0]} to {MOST[-1]}, not {most}")
    head, program = text.split("def shortest", 1)
    about = head.rindex("-- A path is shorter than")
    long = power(longest(most))
    program = re.sub(
        r"(?<!\d)6[45](?!\d)", lambda m: str(most + int(m[0]) - 64), program.replace("2²³", long)
    )
    return f"{head[:about]}-- A path is shorter than {long}.\ndef shortest{program}"


def power(n: int) -> str:
    """A power of two as one."""
    return f"2{str(n.bit_length() - 1).translate(RAISED)}"


@cache
def _blossom(most: int) -> t.Program:
    """The program of :func:`blossom` for this limit."""
    return t.tree(_blossom_text(most))


class WrittenDecoder(Specified):
    """A decoder from a text. Call it with a detector error model to get the decoder for a circuit.

    :mod:`scalerqec.specified` says what else it has: ``.spec``, ``.review``, ``.program``, which is
    the text, ``.proof``, ``.compiled`` and others.

    Attributes:
        name: Its name.
        promises: What it promises.
        tree: The tree of its text, see :mod:`scalerqec.decoder_tree`.
        pairs: Whether the text says ``Graph₂``: then each edge has at most two detectors.
        named: The program with names, before its variables get registers and its arrays addresses.
        plan: The registers and addresses, see :mod:`scalerqec.decoder_names`.
        correction: The number of the ghost with one bit for each edge, if it has one. A proof of
            ``∃ C, ∂C = s ∧ c = L(C)`` is about these edges.
        ir: The program in DecoderIR.
        sandbox: The same program with the checks that make it stop always. This is what runs.
        code: Its machine code.
        pace: How long it takes at most.
        corrects: The sets ``T`` of edges for which it promises ``c = L(T)``.
        turning: How many turns the limits of its loops allow together, for a graph.
        loops: For each loop how many turns it may take each time, for a graph, and its first line.
        promised: How many steps it promises at most, for a graph, if it does.
        addresses: How many words the numbers and addresses at the start of its memory take.
        source: The function that it was read from, or "".
        one_basis: Whether it gets only the detectors that the graph connects with an observable.
        scale: An edge with the probability ``p`` weighs ``round(scale·ln((1 - p)/p))``, and at least 1.
    """

    TURNS, TOTAL = _TURNS, _TOTAL
    one_basis = False
    scale = SCALE
    _read: Read | None = None

    def __init__(self, text: str):
        """Read and compile a decoder.

        Raises:
            ValueError: if there is an error in the text. The message has the line and the column.
        """
        read = t.Trees(text)
        tree = read.program()
        made = _Translator(tree)
        self._take(tree, made.promises)
        self.ir: ir.Block = made.program
        self.named, self.plan, self.correction = made.named, made.plan, made.correction
        self.sandbox = ir.sandbox(self.ir, len(self.plan.keys), _TURNS, _TOTAL)
        self.code = ir.compile_program(self.sandbox)
        self.pace = ir.pace(self.sandbox)
        self.corrects, self.addresses = made.corrects, len(self.plan.keys)
        self.promised, self.turning, self.loops = made.steps, made.turns[0], tuple(made.loops)
        self.speaks, self.noise, self.weighs = made.speaks, made.noise, made.weighs
        self._text = written_out(text, read, map(self.said, self.promises), self.where)

    @classmethod
    def of(cls, function: Callable[..., Any]) -> WrittenDecoder:
        """The decoder that a Python function describes, see :mod:`scalerqec.decoder_python`. It is the one of the text
        that ``print`` shows.
        """
        read = Read(function)
        try:
            made = cls(cls._written(read.tree, read.doc))
        except LanguageError as error:
            _in_python(_Translator, read.tree)  # the same error, with the line of the function
            raise LanguageError(error.reason, read.tree.place) from None
        made._read = read
        return made

    @classmethod
    def _written(cls, tree: t.Program, about: str) -> str:
        """The text of a tree, as people write it, with comments above it."""
        plain = cls.__new__(cls)
        plain._take(tree, tree.promises)
        text = t.together(tree.under(plain._first))
        comment = "".join(f"-- {line}".rstrip() + "\n" for line in about.splitlines())
        return comment + (text if t.tree(text) == tree else str(tree))

    def _take(self, tree: t.Program, promises: tuple[Promise, ...]) -> None:
        """What the first line says."""
        self.tree, self.name, self.promises = tree, tree.name, promises
        self.graph_name, self.inputs, self.pairs = tree.graph, tree.inputs, tree.pairs

    def _proved(self, make: Callable[[tuple[Stmt, ...]], T]) -> T:
        """What `make` makes of the program with names. An error has the place in the text, or in the function."""
        try:
            return make(self.named)
        except LanguageError:
            if self._read is None:
                raise
            return _in_python(make, _Translator(self._read.tree).named)

    def __reduce__(self) -> tuple:
        others = {"doubt": self.doubt, "one_basis": self.one_basis, "scale": self.scale}
        return type(self), (self._text,), others

    @property
    def program(self) -> Text:
        """The whole program, as it was written."""
        return Text(self._text)

    @property
    def _what(self) -> object:
        """The tree: parentheses that change nothing do not matter, either. And the scale of its weights."""
        return self.tree if self.scale == SCALE else (self.tree, self.scale)

    @property
    def source(self) -> Text:
        """The function that it was read from, or "" for a text. :attr:`python` is always there."""
        return Text(self._read.source if self._read else "")

    @property
    def python(self) -> Text:
        """The same decoder as a Python function with ``@decoder``, written from its tree."""
        lines = itertools.takewhile(lambda x: x.startswith("--"), self._text.split("\n"))
        doc = "\n".join(x.removeprefix("--").removeprefix(" ") for x in lines)
        parts = map(part_in_python, self.tree.parts)
        return Text("\n\n".join([*parts, in_python(self.tree, doc)]))

    def run_in_python(self, g: Graph, s: Iterable[int]) -> int | None:
        """Run the function in Python, with words of 32 bits and the limits of the program. ``print`` and a debugger work there.
        The machine code has the same answers. This is tested, and not proved.

        Args:
            g: The graph.
            s: The syndrome, with 1 for each detector that fired.

        Returns:
            The answer, with a bit for each observable, or None if there is none.

        Raises:
            ValueError: if the program is not possible for this graph, or if the decoder comes from a text: ``.python`` is a
                function that you can put into a file.
        """
        if self._read is None:
            raise ValueError(
                f"{self.name} was written as a text. print({self.name}.python) shows the function: put it into a file"
            )
        self.tables(g)
        fired = [int(bool(bit)) for bit in s]
        if len(fired) != g.detectors:
            raise ValueError(
                f"the graph has {g.detectors} detectors, and the syndrome {len(fired)}"
            )
        return self._read.run(self.turns(g), g, fired)

    @property
    def compiled(self) -> Compiled:
        """The machine code."""
        return Compiled(
            self.name,
            self.sandbox,
            self.code,
            "Compiled from the text, and each step is proved: .lean has the text node by node, what it means as a "
            "program with names, this program in registers and memory, and this code. Lean prints the text "
            "again and compares it",
        )

    @cached_property
    def derivation(self) -> Proof | None:
        """The derivation of ``∃ C, ∂C = s ∧ c = L(C)``, if the text has a ghost for the correction and the invariants
        that this needs.

        Raises:
            LanguageError: if a loop needs an invariant and has none.
        """
        explains = any(p.name == "explains" and not p.assumed for p in self.promises)
        if self.correction is None or not explains:
            return None
        return self._proved(
            lambda named: derive(
                without(named, lambda f: mentions(f, "did")), frozenset([("var", ANSWER)])
            )
        )

    @cached_property
    def right(self) -> Proof | None:
        """The derivation of ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``, if the invariants speak of the errors ``T``.

        Raises:
            LanguageError: if it is not known how many turns a loop takes.
        """
        if self.certain is None or self.by_hand is not None:
            return None
        known = (self.noise[self.speaks][1],)
        return self._proved(lambda named: surely(named, known))

    @cached_property
    def by_hand(self) -> decoder_library.ByHand | None:
        """The program of :mod:`scalerqec.decoder_library` that this one is: for its promises people wrote a derivation in Lean."""
        return decoder_library.of(self.tree)

    def theorem(self, promise: Promise) -> decoder_library.Theorem | None:
        """What `by_hand` proves about a promise, or None."""
        return None if self.by_hand is None else self.by_hand.theorem(promise)

    @property
    def certain(self) -> Promise | None:
        """The promise about ``T`` that `right` is about: the first one with this name."""
        found = (p for p in self.promises if p.name == "corrects" and p.errors == self.speaks)
        return next((p for p in found if not p.assumed), None)

    def enough(self, g: Graph) -> bool:
        """Whether the loops may take as many turns as they need, for the promises with a derivation. Only a promise about
        the steps can forbid this.
        """
        if self.by_hand is not None or self.matched:
            return self.turning(g) <= self.turns(g)
        needed = None if self.right is None else turns(self.named)
        return needed is None or number(needed, g) <= min(self.turns(g), ir.SIZE - 1)

    @property
    def derived(self) -> Text:
        """The derivation as people read it: ``{ before } command { after } by H-rule`` for each part of the
        text, see :mod:`scalerqec.decoder_shown`. There can be one for ``∃ C, …`` and one for ``∀ T, …``.
        Empty if there is none.
        """
        found = self.derivations
        return found[0] if len(found) == 1 else Text("\n\n".join(map(str.__str__, found)))

    @property
    def derivations(self) -> list[Derivation]:
        """The same, one by one."""
        found: list[Derivation] = []
        if self.by_hand is not None:
            lines = decoder_library.outline(self.named, self.correction)
            found.append(proved(self.tree, lines, self.by_hand.goal, self._edges))
        if self.derivation is not None:
            found.append(derivation(self.tree, self.derivation, self._edges))
        if self.right is not None:
            which = next(w for w in self.corrects if w.promise == self.certain)
            found.append(
                certainty(self.tree, self.right, which, self.noise[self.speaks], self.where)
            )
        if self.matched:
            found.append(self._matching)
        return found

    @property
    def _matching(self) -> Derivation:
        """The derivation of :func:`blossom`, from the file with its proof."""
        g, s = self.tree.graph, self.tree.syndrome
        signs = {
            "∂T": f"(∂T)[v] = ⊕ e ∈ {g}.near[v], T[e]",
            "L(T)": f"⊕ e < {g}.edges, T[e]·{g}.flips[e]",
            "weight(T)": f"Σ e < {g}.edges, T[e]·{g}.weight[e]",
            "path": "a set of edges, with an odd number of them just at its two ends",
            "c": str(self.tree.answer),
        }
        most, long = self.limits or (0, 0)
        notes = (
            "A line has what its own commands need. What they do not write stays as it is (H-frame).",
            f"If |{s}| ≤ {most} and weight(T) < {power(long)} for some T with ∂T = {s}, each require holds and no loop reaches its limit,",
            "so c ≠ ⊥.",
            f"If also 2·weight(T) < {g}.distance, then c = L(T): C ⊕ T flips no detector and weighs at most 2·weight(T), so it",
            "flips no observable.",
        )
        numbers = {"cap": f"{most}", "2·long": power(2 * long), "long": power(long)}
        return lines(self.tree, "Blossom", signs, notes, numbers)

    @property
    def _edges(self) -> str:
        """The name of the array with one bit for each edge of the correction, or "". It is a ghost if the program does not need it."""
        bits = [s for s in self.tree.body if isinstance(s, t.Array) and s.kind == "bits"]
        edges = [s for s in bits if str(s.size) == f"{self.graph_name}.edges"]
        return next(
            (s.name for ghost in (True, False) for s in edges[::-1] if s.ghost == ghost), ""
        )

    @property
    def logic(self) -> str:
        """Whether something was proved about the answers."""
        if self.matched or any(self.theorem(p) for p in self.promises):
            return LOGIC
        if self.right is not None or self.half is not None:
            return LOGIC
        if self.derivation is not None:
            return (
                "Hoare logic on the program: each loop that can change the answer has an invariant"
            )
        return "Nothing is proved about its answers"

    def way(self, promise: Promise) -> str:
        """``total`` and ``steps`` hold for every program, because its loops have limits. ``∃ C, …`` has
        a proof if there is a `derivation`, and ``∀ T, …`` if there is one that is `right`, or `half`. Others have one if `by_hand`
        has it.
        """
        proved = (
            promise.name in ("total", "steps")
            or (promise.name == "explains" and self.derivation is not None)
            or promise == self.half
            or self.theorem(promise) is not None
            or (promise == self.certain and self.right is not None)
            or self.matches(promise)
        )
        return EVERY_GRAPH if proved and not promise.assumed else super().way(promise)

    @cached_property
    def half(self) -> Promise | None:
        """The promise of :func:`union_find` about errors below half of the distance, if this is the same
        program with the same promises. For this program there is a proof in Lean that was written by hand.
        """
        theirs = _shipped(_UNION_FIND)
        if not self._same(theirs) or not {*theirs.promises} <= {*self.tree.promises}:
            return None
        return next(p for p in theirs.promises if p.errors)

    @cached_property
    def limits(self) -> tuple[int, int] | None:
        """If this is the program of :func:`blossom`: how many detectors may fire, and which length its paths may not reach."""
        sizes = [str(s.size) for s in self.tree.body if isinstance(s, t.Array) and s.name == "node"]
        most = next((n for n in MOST if str(n) in sizes), 0) if self.pairs else 0
        return (most, longest(most)) if most and self._same(_blossom(most)) else None

    @property
    def matched(self) -> bool:
        """Whether this is the program of :func:`blossom`. For this program there is a proof in Lean that was written by hand:
        each answer belongs to a lightest set of errors with this syndrome.
        """
        return self.limits is not None

    def alike(self, g: Graph) -> tuple[int, int] | None:
        """For the program of :func:`blossom` and a graph whose edges all weigh the same: this weight, and for how many errors an
        answer is proved. A lightest set of edges has the fewest edges then.
        """
        weights = {w for _, _, w in g.edges}
        if not self.limits or len(weights) != 1 or not self.enough(g) or not (w := min(weights)):
            return None
        most, long = self.limits
        return w, min(most // 2, (long - 1) // w, len(g.edges))

    def matches(self, promise: Promise) -> bool:
        """Whether this is the program of :func:`blossom`, and the promise one of its promises, or ``explains``."""
        if not self.limits or promise.assumed:
            return False
        theirs = _blossom(self.limits[0]).promises
        return promise.name == "explains" or str(promise) in map(str, theirs)

    def _same(self, theirs: t.Program) -> bool:
        """Whether this is the same program, for the same graphs."""
        same = all(getattr(self.tree, x) == getattr(theirs, x) for x in ("parts", "body", "answer"))
        return same and self.pairs

    @property
    def rules(self) -> tuple[Rule, ...]:
        """The theorems that the proof uses."""
        found = [rule("Written", "Tabled.always"), rule("Tabled", "Tabled.in_time")]
        found += [rule("Meant", "wlp_plain"), rule("Simulated", "simulate")]
        if self.derivation is not None:
            found += [rule("Settled", "explains")]
        if self.right is not None:
            found += [rule("Corrected", "corrected")]
        if self.derivation is not None or self.right is not None:
            found += [rule("Derived", "Proof.right")]
        by_hand = [x for x in map(self.theorem, self.promises) if x is not None]
        if self.by_hand is not None and by_hand:
            found += [rule("AllSets", "every_set"), rule("AllSets", "sure_set")]
            found += [rule(self.by_hand.lean, x.name.removeprefix("Named.")) for x in by_hand]
        if self.half is not None:
            found += [
                rule("Grown", "right"),
                rule("UnionFind", "right"),
                rule("UnionFind", "corrects"),
            ]
        if self.matched:
            found += [
                rule("BlossomDerived", "derivation"),
                rule("BlossomTurns", "counted"),
                rule("Blossom", "lightest"),
                rule("Blossom", "answered"),
            ]
        return tuple(found)

    @property
    def lean(self) -> Text:
        """The program in DecoderIR, and what is proved about it for every graph."""
        from .decoder_lean import source

        return Text(source(self))

    @property
    def opens(self) -> Iterable[str]:
        """What the specification leaves open."""
        names = {p.name for p in self.promises}
        if not names & {
            *("explains", "lightest", "within"),
            *("fewest", "first", "lowest", "likeliest"),
        }:
            yield "whether c = L(C) for some set C of errors with ∂C = s, and how likely C is"
        if "answers" not in names:
            yield (
                "how often c = ⊥: after `require`, at the limit of a loop, or at a place that an array does not "
                "have. These shots count as logical errors, and every method says how many there are"
            )
        if self.limits:
            most, long = self.limits
            yield (
                f"how often more than {most} detectors fire, or errors happen that weigh {power(long)} or more together"
            )
        if "steps" in names:
            yield (
                f"the limit in Lean is {self.pace.turn} instructions for each turn that the loops may "
                f"take together, and {self.pace.first} others. How many turns that is for a graph is computed in "
                "Python, so that the promised number is enough"
            )
        yield (
            "that the tables in the memory are the graph of the circuit. This is tested, and "
            "decoder(model).proof.check() proves it for one circuit"
        )

    def turns(self, g: Graph) -> int:
        """How many turns all loops together may take for a graph. This is what the limits in the
        text allow, or less if this could take more steps than promised.

        Raises:
            ValueError: if the promised number of steps is too small even without any turn, or if the limits allow ``2^64`` turns
                or more.
        """
        turns = self.turning(g)
        if self.promised is not None:
            most = self.promised(g)
            if most < self.pace.first:
                raise ValueError(
                    f"{self.name} promises at most {most} steps for this graph, and without its "
                    f"loops it already needs {self.pace.first}"
                )
            turns = min(turns, (most - self.pace.first) // self.pace.turn)
        if turns >= ir.SIZE**2:
            most, loop = max(((most(g), loop) for most, loop in self.loops), key=lambda x: x[0])
            raise ValueError(
                f"the loops of {self.name} may take T = {turns} turns together for this graph, but T has to be less than 2^64. "
                f"The largest limit is {most}, for the loop '{loop}'"
            )
        return turns

    def steps(self, g: Graph) -> int:
        """How many instructions the program takes at most for a graph, whatever the syndrome is."""
        return self.pace.steps(self.turns(g))

    def tables(self, g: Graph) -> list[int]:
        """The memory before the syndrome: a cell for each number that the program needs, the tables
        of the graph, and its arrays.

        Raises:
            ValueError: if a number does not fit into a word.
        """
        lists: dict[str, Iterable[list[int]]] = {
            "ends": g.lists("ends"),
            "near": g.near,
        }
        columns = {"flips": [e[1] for e in g.edges], "weight": [e[2] for e in g.edges]}
        cells = [0] * len(self.plan.keys)
        rest: list[int] = []
        for at, (kind, *what) in enumerate(self.plan.keys):
            if kind == "size":
                cells[at] = what[0](g)
            elif kind in ("table", "array"):
                start = cells[at] = len(cells) + len(rest)
                if kind == "array":
                    bits, size = self.plan.arrays[what[0]]
                    rest += [0] * ((size(g) + 31) // 32 if bits else size(g))
                elif what[0] in columns:
                    rest += columns[what[0]]
                else:  # where each list begins and the last one ends, then the lists
                    rows = list(lists[what[0]])
                    rest += itertools.accumulate(map(len, rows), initial=start + len(rows) + 1)
                    rest += itertools.chain(*rows)
        syndrome = len(cells) + len(rest)
        if ("syndrome",) in self.plan.keys:
            cells[self.plan.keys.index(("syndrome",))] = syndrome
        cells[_TURNS + 1], cells[_TURNS] = divmod(self.turns(g), ir.SIZE)
        cells[_TOTAL] = syndrome + (g.detectors + 31) // 32
        memory = cells + rest
        if max(memory) >= ir.SIZE:
            raise ValueError(f"{self.name} needs numbers with more than 32 bits for this graph")
        return memory

    def graph(self, model: stim.DetectorErrorModel) -> Graph:
        """The graph that the text asks for. ``Graph`` has each error of the model as one edge, also if Stim
        has decomposed it. For ``Graph₂`` its parts are the edges. The edges are sorted by their detectors. Only for a decoder that
        promises ``first``, the first one of several smallest sets, they have the order of the errors in the model.

        Raises:
            ValueError: if the text says ``Graph₂``, and an edge has more than two detectors, or if the weights are too large for
                :func:`blossom`.
        """
        if not self.pairs:
            weigh = chance_of if self.weighs == "chance" else partial(weight_of, scale=self.scale)
            first = any(p.name == "first" for p in self.promises)
            return cast(Graph, Graph.whole(model, weigh, in_order=first))
        if self.weighs == "chance":
            raise ValueError(
                f"{self.name} has g.chance[e], and this is only possible for a Graph, not a Graph₂"
            )
        g = cast(Graph, Graph.of(model, self.scale))
        if large := next((ends for ends, _, _ in g.edges if len(ends) > 2), None):
            raise ValueError(
                f"{self.name} takes a Graph₂, where each edge has at most two detectors, but an error of this model "
                f"flips the detectors {listed(large)}. Write circuit.detector_error_model(decompose_errors=True), or, "
                "if Stim cannot split this error, take a decoder for a Graph"
            )
        self._room(model, g)
        return g

    def _room(self, model: stim.DetectorErrorModel, g: Graph) -> None:
        """For :func:`blossom`: whether ``most/2`` errors always weigh less than its paths may. More errors can flip more than
        ``most`` detectors.

        Raises:
            ValueError: if not. The message has the largest scale for which they do.
        """
        if self.limits is None or not g.edges:
            return
        most, long = self.limits
        errors, heavy = most // 2, max(w for _, _, w in g.edges)
        if errors * heavy < long:
            return

        def fits(scale: int) -> bool:
            return errors * max(w for _, _, w in Graph.of(model, scale).edges) < long

        scale = (long - 1) // errors * self.scale // (heavy + 1)
        while fits(scale + 1):
            scale += 1
        raise ValueError(
            f"with scale={self.scale} one error of this circuit weighs {heavy}, and {errors} errors, which can flip {most} detectors, "
            f"have to weigh less than {power(long)} together: take scale={scale} or less, or a smaller number for most"
        )

    def __call__(self, model: stim.DetectorErrorModel) -> WrittenProgram:
        """The decoder for a circuit, with the methods of ``pymatching.Matching``."""
        return (OneBasisProgram if self.one_basis else WrittenProgram)(self, self.graph(model))


_HALF = 0.5 - 1e-9  # the most that the probability of an error counts
_RARE = 2.0**-60  # and the least


def _heralds(model: stim.DetectorErrorModel, chosen: Any) -> set[int]:
    """The heralds that `HeraldedProgram` uses."""
    if callable(chosen):
        told = {d for d, at in model.get_detector_coordinates().items() if chosen(at)}
    elif chosen is not None:
        told = {*map(int, chosen)}
    elif not (
        told := {
            t.val
            for e in model.flattened()
            if e.type == "detector" and e.tag == "herald"
            for t in e.targets_copy()
        }
    ):
        parts = [part for e in model.flattened() if e.type == "error" for part in parts_of(e)]
        joined = {d for ends, flips in parts if flips or len(ends) > 1 for d in ends}
        told = {*heralds(model, {*range(model.num_detectors)} - joined)}
    if not told:
        raise ValueError(
            "no detector is a herald here. If there are some, give them the tag that says so, as in "
            "DETECTOR[herald] rec[-1], or use with_heralds(decoder, heralds=...)"
        )
    return told


class WrittenProgram(CompiledDecoder):
    """A decoder from a text, for one graph.

    Attributes:
        written: The decoder for all graphs.
        graph: The graph.
    """

    can_fail = True

    def __init__(self, written: WrittenDecoder, graph: Graph):
        """Fill the memory of the program with the tables of the graph.

        Raises:
            Unproved: if `written` is not proved, see `Specified.compile`.
        """
        written.demand()
        self.written, self.graph = written, graph
        super().__init__(
            written.code,
            graph.detectors,
            graph.observables,
            tables=written.tables(graph),
            name=written.name,
        )

    @property
    def specified(self) -> WrittenDecoder:
        """What it promises: `written`."""
        return self.written

    @cached_property
    def proof(self) -> CircuitProof:
        """What Lean can prove about it for this circuit: `scalerqec.decoder_lean.CircuitProof`."""
        from .decoder_lean import CircuitProof

        return CircuitProof(self)

    def __reduce__(self) -> tuple:
        return type(self), (self.written, self.graph)


class OneBasisProgram(WrittenProgram):
    """The same, but the program gets only the detectors that the graph connects with an observable. In a memory these are the
    detectors of one basis.
    """

    def __init__(self, written: WrittenDecoder, graph: Graph):
        super().__init__(written, graph)
        self.name += " on one basis"
        self.seen = connected(graph.detectors, ((ends, flips) for ends, flips, _ in graph.edges))

    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return super()._run(det & self.seen, threads)

    def _memory(self, det: np.ndarray) -> list[int]:
        return super()._memory(det & self.seen)

    def _refused(self, det: np.ndarray, shot: int) -> Exception:
        return super()._refused(det & self.seen, shot)


class HeraldedProgram(WrittenProgram):
    """A decoder from a text that uses heralds: detectors that say where an error is likely, as after
    an erasure (``HERALDED_ERASE`` in Stim).

    Every shot has weights of its own. An error with a herald counts only in the shots in which the
    herald fires, with its probability in these shots. After an erasure this is one half, so that
    its edges have the least weight. The program is the same, and what is proved about it holds for
    every graph, whatever the weights are. That the weights of a shot are the right ones is tested.
    """

    def __init__(
        self, written: WrittenDecoder, model: stim.DetectorErrorModel, heralds: Any = None
    ):
        """Find the edges of every herald.

        Args:
            written: The decoder.
            model: The errors.
            heralds: Which detectors are heralds: their numbers, or a function that says it for the
                coordinates of a detector. By default those with the tag ``herald``, or else those
                that have no neighbour in the graph and come with some other error in at least 0.4
                of the cases (`scalerqec.bp_osd.heralds`).

        Raises:
            ValueError: if there are none, if an error cannot be split into edges, or if the decoder
                does not read the weights.
        """
        if not written.pairs:
            raise ValueError(
                f"with heralds, errors are split into edges with at most two detectors: {written.name} needs "
                f"({written.graph_name} : Graph₂, ...) for this"
            )
        if ("table", "weight") not in written.plan.keys:
            raise ValueError(
                f"{written.name} does not read g.weight, and heralds change nothing but the weights"
            )
        self.model, self._asked = model, heralds
        told = _heralds(model, heralds)
        # without their heralds, errors are split as for matching
        errors = [
            (p, [d for d in ends if d in told], tuple(d for d in ends if d not in told), flips)
            for ends, found in by_detectors(model).items()
            for flips, p in found.items()
        ]
        others: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {}
        for p, _, ends, flips in errors:
            add_error(others, ends, flips, p)
        others.pop((), None)
        split = split_by_basis(others, bases(others, model.num_detectors))
        edges: dict[tuple[tuple[int, ...], int], float] = {}
        rows = []
        for p, mine, ends, flips in errors:
            parts = split(ends, flips) or ((ends, flips),) * bool(ends)
            if any(len(part) > 2 for part, _ in parts):
                raise ValueError(
                    f"the error with the detectors {ends} cannot be split into edges with at most two"
                )
            keys = [(part, sum(1 << k for k in some)) for part, some in parts]
            keys += [((h,), 0) for h in mine]
            for key in keys:
                edges[key] = edges.get(key, 0.0) * (1 - 2 * p) + p
            rows.append((p, mine, keys))
        number = {key: i for i, key in enumerate(sorted(edges))}
        graph = [(*key, weight_of(edges[key], written.scale)) for key in number]
        super().__init__(written, Graph(model.num_detectors, model.num_observables, graph))
        self.heralds = np.array(sorted(told))
        # log(1 - 2p) of every edge: for independent errors with this edge, these are added
        self._usual = np.zeros(len(number))
        # how often a herald fires, and how often together with an edge
        fires = dict.fromkeys(told, 0.0)
        both: dict[int, dict[int, float]] = {h: {} for h in told}
        for p, mine, keys in rows:
            here = [number[key] for key in keys]
            if not mine:
                self._usual[here] += math.log1p(-2 * min(p, _HALF))
            for h in mine:
                fires[h] += p - 2 * p * fires[h]
                for e in here:
                    both[h][e] = both[h].get(e, 0.0) * (1 - 2 * p) + p
        self._more = {
            h: (
                np.array([*known], int),
                np.log1p([-2 * min(p / fires[h], _HALF) for p in known.values()]),
            )
            for h, known in both.items()
        }
        self._place = int(self._start[written.plan.keys.index(("table", "weight"))])

    @property
    def proof(self) -> CircuitProof:
        """There is none for one circuit, because every shot has weights of its own.

        Raises:
            ValueError: always.
        """
        raise ValueError(
            "every shot has weights of its own: only what holds for every graph is proved"
        )

    def __reduce__(self) -> tuple:
        return type(self), (self.written, self.model, self._asked)

    def weights(self, fired: Iterable[int]) -> np.ndarray:
        """The weights of all edges in a shot in which these heralds fire, as `Graph` has them."""
        logs, scale = self._usual.copy(), self.written.scale
        for h in fired:
            edges, more = self._more[h]
            logs[edges] += more
        p = np.maximum(-np.expm1(logs) / 2, _RARE)
        weights: np.ndarray = np.maximum(1, np.round(scale * (np.log1p(-p) - np.log(p))))
        return weights.astype(np.uint32)

    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        h, count = self.heralds, self.num_observables
        fires = det[:, h >> 3] >> (h & 7).astype(np.uint8) & 1
        patterns, which = np.unique(fires, axis=0, return_inverse=True)
        predicted = np.zeros((len(det), (count + 7) // 8), np.uint8)
        verdict, steps = np.zeros(len(det), np.uint8), np.zeros(len(det), np.uint64)
        order = np.argsort(which, axis=None, kind="stable")
        rows = np.split(order, np.cumsum(np.bincount(which.ravel()))[:-1])
        memory = self._start.copy()
        for pattern, shots in zip(patterns, rows, strict=True):
            weights = self.weights(h[pattern == 1].tolist())
            memory[self._place : self._place + len(weights)] = weights
            predicted[shots], verdict[shots], steps[shots] = self._processor.decode(
                memory, len(self._tables), det[shots], count, threads
            )
        return predicted, verdict, steps

    def _memory(self, det: np.ndarray) -> list[int]:
        memory = super()._memory(det)
        fired = [h for h in self.heralds.tolist() if det[h >> 3] >> (h & 7) & 1]
        memory[self._place : self._place + len(self.graph.edges)] = self.weights(fired).tolist()
        return memory


def decoder(program: str | Callable[..., Any]) -> WrittenDecoder:
    """Read a decoder and compile it. It is a text in the language of this module, or a Python function::

        @decoder
        def First(g: Graph, s: Syndrome):
            ensures(total)
            return g.flips[0] * s[0]

    The function is read, not called: see :mod:`scalerqec.decoder_python`.

    Raises:
        ValueError: if there is an error in it. The message has the line.
    """
    return (
        WrittenDecoder(program) if isinstance(program, str) else quietly(WrittenDecoder.of, program)
    )


def blossom(one_basis: bool = False, most: int = 64, scale: int = SCALE) -> WrittenDecoder:
    """Minimum-weight perfect matching as one program: ``written/blossom.decoder``. It is proved for every graph that no correction is
    lighter than the one behind its answer. There is an answer if at most 64 detectors fired and the errors ``T`` weigh less than 2²³
    together, and it is ``L(T)`` if they also weigh less than half of the distance.

    PyMatching finds the same weight with another algorithm (sparse blossom, arXiv:2303.15933) and is far faster. Both come from the
    algorithm of Edmonds. `scalerqec.decoders.matching` is fast, too: there a program checks what a search from outside proposes.

    ``decoder="blossom"`` is the same. With ``one_basis``, or ``decoder="blossom on one basis"``, the program gets only the detectors
    that the graph connects with an observable, such as those of the Z checks for Z̄.

    ``most`` is how many detectors may fire, an even number up to 1024. If more of them fire, the answer is ⊥, and every method
    counts this as a logical error. One proof is for all these limits. The errors have to weigh less than `longest` together: 2²³ for
    64 detectors, and 2²¹ for 256.

    An error with the probability ``p`` weighs ``round(scale·ln((1 - p)/p))``. With a larger ``scale``, the correction is closer to the
    lightest one for the logarithms themselves. The program and its proof are the same: they hold for any weights.

    Raises:
        ValueError: if ``most`` or ``scale`` is no such number. The decoder for one circuit has the same error if the weights are too
            large for ``most`` detectors, with the largest scale that fits.
    """
    made = WrittenDecoder(_blossom_text(most))
    if scale < 1:
        raise ValueError(f"scale has to be a whole number from 1 on, not {scale}")
    made.one_basis, made.scale = one_basis, scale
    return made


def union_find() -> WrittenDecoder:
    """The union-find decoder with weights: ``written/union_find.decoder``. It is proved that it returns ``L(T)`` for all
    errors ``T`` that weigh less than half of the distance (:mod:`scalerqec.corrects`). It is far slower than
    :class:`scalerqec.certified.CertifiedMatching`.
    """
    return WrittenDecoder(_UNION_FIND.read_text(encoding="utf-8"))


def lightest() -> WrittenDecoder:
    """The decoder with a table for all syndromes: ``written/lightest.decoder``. It is proved that no set of errors with the
    syndrome is lighter than its correction, and that it returns ``L(T)`` for all errors ``T`` that weigh less than half of the
    distance, also if errors flip more than two detectors. The table has ``(g.edges + 1)·2^g.detectors`` numbers, so it is for
    small codes.
    """
    return WrittenDecoder(decoder_library.text("lightest"))


def likeliest() -> WrittenDecoder:
    """The decoder that adds up the probabilities of all sets of errors: ``written/likeliest.decoder``. It is proved that no
    answer is more likely for a syndrome than its answer by more than ``g.edges/2^30``. So its logical error rate says how good
    any decoder can be. The table has ``(g.edges + 1)·2^(g.detectors + g.observables)`` numbers, so it is for small codes.
    """
    return WrittenDecoder(decoder_library.text("likeliest"))


def elimination() -> WrittenDecoder:
    """Ordered statistics decoding of order 0, as BP+OSD ends, with the weights of the graph as the order:
    ``written/elimination.decoder``. It is proved that every other set of errors with the syndrome has an edge that weighs at
    least as much as the heaviest one of its correction.
    """
    return WrittenDecoder(decoder_library.text("elimination"))


def one_turn() -> WrittenDecoder:
    """BP+OSD with one turn of belief propagation: ``written/one_turn.decoder``. It takes all errors as equally likely. It is
    proved that it returns what the error flips if at most one has happened, for each graph where no two errors flip the same
    detectors. With more turns belief propagation fails less often, but this is not proved: ``bp_osd()`` has them.
    """
    return WrittenDecoder(decoder_library.text("one_turn"))


def one_turn_sweep() -> WrittenDecoder:
    """BP+OSD with one turn of belief propagation, and ordered statistics of order 1: ``written/one_turn_sweep.decoder``. It takes all
    errors as equally likely. It is proved for every graph that its correction has no more errors than those that happened, if at most
    one of them is outside of the basis that the elimination finds. For at most three errors this is so for the bicycle codes, because
    the errors come first in the order: more of their checks have fired. :func:`scalerqec.claims.no_more.ordered` finds out for how many
    errors the proof is, for a graph.
    """
    return WrittenDecoder(decoder_library.text("one_turn_sweep"))


def fewest(errors: int = 4, near: int = 8) -> WrittenDecoder:
    """The search for the fewest errors with the syndrome: :mod:`scalerqec.decoder_fewest`. It is proved that no other set of errors
    with the syndrome has fewer errors than its correction, for errors that flip any number of detectors. It is also proved
    that there is an answer if at most ``errors`` errors have happened, for each graph with at most ``near`` errors at each
    detector. There is one proof for all numbers.

    Args:
        errors: It gives up if every set with the syndrome has more errors.
        near: How many errors can flip one detector. It is rounded up to a power of two, from 4 on.

    Raises:
        ValueError: if a search could take more than 2^32 turns.
    """
    q = max(2, (near - 1).bit_length())
    if not decoder_fewest.proved(errors, q):
        turns = (
            "the search could take more than 2^32 turns" if errors >= 0 else "there is no such set"
        )
        raise ValueError(f"fewest(errors={errors}, near={near}): {turns}")
    return decoder(decoder_fewest.program(errors, q))


__all__ = [
    "Errors",
    "Graph",
    "Graph2",
    "HeraldedProgram",
    "L",
    "N",
    "P",
    "Syndrome",
    "WrittenDecoder",
    "WrittenProgram",
    "answer",
    "array",
    "assume",
    "at_most",
    "bits",
    "boundary",
    "comes_before",
    "dB",
    "decoder",
    "ensures",
    "ghost",
    "implies",
    "invariant",
    "old",
    "part",
    "require",
    "requires",
    "rest",
    "signed",
    "size",
    "steps",
    "total",
    "union_find",
    "weight",
    "xor",
]
