"""Derivations: which rule of Hoare logic each part of a decoder takes.

People write only the invariants of the loops that matter. :func:`derive` finds the rest: it goes through the
program with names, and gives each part to one of these, which are the constructors of ``Proof`` in
``written/lean/DecoderProof/Derived.lean``.

* :class:`Keep`: the part writes nothing that is needed after it. This is H-frame.
* :class:`Step`: a part without loops. These are H-assign, H-store and H-require, and H-if and H-seq.
* :class:`Branch`: H-if for branches with loops.
* :class:`Turns`: H-while and H-for, with the invariant of the loop.

What an invariant says stays true after its loop until something writes one of its names, and it can be
used in the loops that follow. A loop without an invariant that writes something that is needed takes what is
known before it as its invariant. :mod:`scalerqec.decoder_shown` prints a derivation.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from typing import Any

from . import decoder_names as n
from .decoder_names import Block, Exp, Fact
from .language.source import NOWHERE, LanguageError, Place

Name = tuple[str, int]
"""``("var", 3)``, ``("word", 2)`` or ``("bit", 0)``: a variable or an array."""


@dataclass(frozen=True)
class Step:
    """Statements without loops. What has to hold before them is computed."""

    of: Block


@dataclass(frozen=True)
class Keep:
    """Statements that write nothing that is needed after them."""

    of: Block


@dataclass(frozen=True)
class Branch:
    """``if`` with a derivation for each branch."""

    condition: Exp
    then: Proof
    other: Proof
    where: Place = field(default=NOWHERE, compare=False)


@dataclass(frozen=True)
class Turns:
    """A loop. Its invariant is ``own``, as it was written, together with what was ``known`` before."""

    loop: n.Loop | n.Each
    own: tuple[Fact, ...]
    known: tuple[Fact, ...]
    body: Proof

    @property
    def invariant(self) -> tuple[Fact, ...]:
        """All of it."""
        return self.own + self.known


Proof = tuple["Step | Keep | Branch | Turns", ...]


# ---------------------------------------------------------------- what is read and written


def reads(e: Exp | Fact) -> frozenset[Name]:
    """The names that a value or a formula reads."""
    if isinstance(e, Fact):
        if e.name == "old":
            return frozenset()
        own = {(e.name, p) for p in e.parts[:1] if isinstance(p, int)}
        within = [reads(p) for p in e.parts if isinstance(p, (Fact, *_VALUES))]
        return frozenset(own if e.name in ("var", "word", "bit") else ()).union(*within)
    if isinstance(e, n.Var):
        return frozenset([("var", e.number)])
    if isinstance(e, n.Entry):
        return reads(e.at) | {("bit" if e.bits else "word", e.array)}
    if isinstance(e, n.Column):
        return reads(e.at)
    return reads(e.left) | reads(e.right) if isinstance(e, n.Op) else frozenset()


_VALUES = (n.Num, n.Var, n.Known, n.Column, n.Entry, n.Op)


def writes(p: Block) -> frozenset[Name]:
    """The names that a program writes."""
    out: set[Name] = set()
    for s in p:
        if isinstance(s, n.Ghost):
            out |= writes((s.of,))
        elif isinstance(s, n.Set):
            out.add(("var", s.variable))
        elif isinstance(s, (n.Put, n.PutBit)):
            out.add(("bit" if isinstance(s, n.PutBit) else "word", s.array))
        elif isinstance(s, n.If):
            out |= writes(s.then) | writes(s.other)
        elif isinstance(s, (n.Loop, n.Each)):
            out |= writes(s.body) | ({("var", s.variable)} if isinstance(s, n.Each) else set())
    return frozenset(out)


def _loops(p: Block) -> bool:
    """Whether there is a loop in it."""
    return any(
        isinstance(s, (n.Loop, n.Each)) or (isinstance(s, n.If) and _loops(s.then + s.other))
        for s in p
    )


def _needed(p: Block, wanted: frozenset[Name]) -> frozenset[Name]:
    """The names whose values before the program matter if ``wanted`` matter after it."""
    for s in reversed(p):
        s = s.of if isinstance(s, n.Ghost) else s
        if isinstance(s, n.Check):
            condition = reads(s.condition)
            wanted |= condition if condition & wanted else frozenset()
        elif isinstance(s, (n.Loop, n.Each)):
            wanted = wanted.union(*map(reads, s.invariants))
        elif writes((s,)) & wanted:
            if isinstance(s, n.Set):
                wanted = wanted - {("var", s.variable)} | reads(s.value)
            elif isinstance(s, n.If):
                wanted = reads(s.condition) | _needed(s.then, wanted) | _needed(s.other, wanted)
            else:
                wanted |= reads(s.at) | reads(s.value)
    return wanted


def _about(facts: Iterable[Fact], wanted: frozenset[Name]) -> tuple[Fact, ...]:
    """The facts that say something about these names, also through other ones of the facts, or about the graph alone."""
    facts = list(facts)
    while more := [f for f in facts if reads(f) & wanted and not reads(f) <= wanted]:
        wanted = wanted.union(*map(reads, more))
    return tuple(f for f in facts if reads(f) & wanted or not reads(f))


def _rest(f: Fact) -> bool:
    """Whether it speaks of the rest of a list."""
    return None in f.parts or any(_rest(p) for p in f.parts if isinstance(p, Fact))


# ---------------------------------------------------------------- the derivation


def _counted(loop: n.Loop | n.Each, before: Block, always: bool = False) -> tuple[Fact, ...]:
    """``d ≤ n`` for ``for d < n``: it is true after the last turn, too."""
    c = loop.condition if isinstance(loop, n.Loop) else None
    if not (isinstance(c, n.Op) and c.name == "ltu" and isinstance(d := c.left, n.Var)):
        return ()
    if not (loop.body and before) or before[-1] != n.Set(d.number, n.Num(0)):
        return ()
    if loop.body[-1] != n.Set(d.number, n.Op("add", d, n.Num(1))):
        return ()
    if not always and not any(("var", d.number) in reads(f) for f in loop.invariants):
        return ()
    return (Fact("not", (Fact("given", (n.Op("ltu", c.right, d),)),)),)


def derive(
    p: Block,
    wanted: frozenset[Name],
    facts: tuple[Fact, ...] = (),
    always: tuple[Fact, ...] = (),
    left: int | None = None,
) -> Proof:
    """The derivation of a program with names.

    Args:
        p: The program.
        wanted: The names that what is claimed after the program reads.
        facts: What is known before it.
        always: What is true before every statement, because the program does not write these names.
            It stands in the invariants of the loops that need it.
        left: The variable that counts the turns of the loop whose body this is, if an invariant speaks of it.
            The body begins with ``left ← left − 1``, and what was known about ``left`` is true for ``left + 1`` after it.

    Raises:
        LanguageError: if a loop needs an invariant and has none.
    """
    after = [wanted]
    for s in reversed(p):
        after.append(_needed((s,), after[-1]))
    out: list[Step | Keep | Branch | Turns] = []
    for at, (s, wanted) in enumerate(zip(p, after[-2::-1])):
        changed = writes((s,))
        if isinstance(s, (n.Loop, n.Each)) and (s.invariants or changed & wanted):
            own = s.invariants + _counted(s, p[:at])
            if own:
                facts = tuple(f for f in facts if not reads(f) & changed)
            facts = _about(facts, wanted.union(*map(reads, own)))
            if not own and not facts:
                raise LanguageError(
                    "this loop needs an invariant: it changes something that is needed after it",
                    s.where,
                )
            every = own + facts
            names = frozenset().union(*map(reads, every))
            more = tuple(f for f in always if reads(f) & (_needed(s.body, names) | wanted))
            turn = (Fact("given", (s.condition,)),) if isinstance(s, n.Loop) else ()
            its = s.left if isinstance(s, n.Loop) else None
            body = derive(s.body, names.union(*map(reads, more)), every + more + turn, always, its)
            out.append(Turns(s, own, facts + more, body))
            end = tuple(Fact("not", (f,)) for f in turn)
            facts = tuple(f for f in every if not _rest(f)) + end
            continue
        if isinstance(s, n.If) and changed & wanted and _loops((s,)):
            given = Fact("given", (s.condition,))
            then = derive(s.then, wanted, (*facts, given), always)
            other = derive(s.other, wanted, (*facts, Fact("not", (given,))), always)
            out.append(Branch(s.condition, then, other, s.where))
        else:
            check = s.condition if isinstance(s, n.Check) and not s.known else None
            matters = changed if check is None else reads(check)
            kind = Step if matters & wanted or (check is not None and not matters) else Keep
            if out and type(out[-1]) is kind:
                out[-1] = kind(out[-1].of + (s,))
            else:
                out.append(kind((s,)))
        if left is not None and at < 2 and changed == {("var", left)}:
            keep = [f for f in facts if not (mentions(f, "given") and reads(f) & changed)]
            facts = tuple(one_more(f, left) for f in keep)
            continue
        facts = tuple(f for f in facts if not reads(f) & changed)
        if isinstance(s, n.Check) and not s.known:
            facts = (*facts, Fact("given", (s.condition,)))
    return tuple(out)


def one_more(f: Fact, variable: int) -> Fact:
    """The formula for a variable that is one more."""
    was = Fact("var", (variable,))
    return f.put(was, Fact("add", (was, _ONE)))


# ---------------------------------------------------------------- `c = L(T)`: the program also ends


def without(p: Block, drop: Callable[[Fact], bool]) -> Block:
    """The same program without some of its invariants."""

    def one(s: n.Stmt) -> n.Stmt:
        if isinstance(s, n.If):
            return replace(s, then=without(s.then, drop), other=without(s.other, drop))
        if isinstance(s, (n.Loop, n.Each)):
            facts = tuple(f for f in s.invariants if not drop(f))
            return replace(s, body=without(s.body, drop), invariants=facts)
        return s

    return tuple(map(one, p))


def mentions(f: Fact, name: str) -> bool:
    """Whether a formula has a term with this name."""
    return f.name == name or any(mentions(p, name) for p in f.parts if isinstance(p, Fact))


_ONE, _ZERO = Fact("num", (1,)), Fact("num", (0,))


def _plus(*terms: Fact | None) -> Fact | None:
    """The sum of those that are there."""
    out = None
    for x in terms:
        out = x if out is None else out if x is None else Fact("add", (out, x))
    return out


def _range(loop: n.Loop, before: Block) -> tuple[int, Fact, Fact]:
    """The variable of ``for d < n``, its first value and ``n``.

    Raises:
        LanguageError: if it is another loop.
    """
    c, last = loop.condition, before[-1] if before else None
    if isinstance(c, n.Op) and isinstance(d := c.left, n.Var) and isinstance(last, n.Set):
        up = n.Set(d.number, n.Op("add", d, n.Num(1)))
        size = c.right.size if isinstance(c.right, n.Known) else None
        size = n.Size(c.right.value) if isinstance(c.right, n.Num) else size
        first = last.value
        goes_up = c.name == "ltu" and loop.body[-1:] == (up,) and last.variable == d.number
        if size and goes_up and isinstance(first, n.Num):
            return d.number, Fact("num", (first.value,)), Fact("size", (size,))
    raise LanguageError(
        "`c = L(T)` needs a proof that the program returns something, and ScaLERQEC finds it only for loops such as "
        "'for d < g.detectors' and 'for d ∈ g.ends[e]'",
        loop.where,
    )


def turns(p: Block, inside: frozenset[int] = frozenset(), first: int = 0) -> Fact | None:
    """How many turns the loops of a program take from its statement ``first`` on, as a term. ``inside`` are the variables
    of the loops around it.

    Raises:
        LanguageError: if this is not known.
    """
    out: Fact | None = None
    for at, s in enumerate(p[first:], first):
        if isinstance(s, n.If):
            out = _plus(out, turns(s.then, inside), turns(s.other, inside))
        elif isinstance(s, n.Loop):
            d, low, end = _range(s, p[:at])
            each = _plus(_ONE, turns(s.body, inside | {d}))
            out = _plus(out, Fact("sum", (d, low, end, each)))
        elif isinstance(s, n.Each):
            if not (isinstance(s.at, n.Var) and s.at.number in inside):
                raise LanguageError(
                    "`c = L(T)` needs a proof that the program returns something, and here the length of the list is not "
                    "known before the program starts",
                    s.where,
                )
            each = _plus(_ONE, turns(s.body, inside | {s.variable}))
            of = (s.variable, s.table == "near", Fact("var", (s.at.number,)), each)
            out = _plus(out, Fact("sumIn", of))
    return out


def number(f: Fact, g: n.Graph, names: dict[int, int] | None = None) -> int:
    """What such a term is for a graph."""
    names = names or {}
    parts: Any = f.parts
    if f.name == "num":
        return int(parts[0])
    if f.name == "size":
        return int(parts[0](g))
    if f.name == "var":
        return names[parts[0]]
    if f.name == "add":
        return number(parts[0], g, names) + number(parts[1], g, names)
    x, *_, of = parts
    if f.name == "sum":
        over: Iterable[int] = range(number(parts[1], g, names), number(parts[2], g, names))
    else:
        assert f.name == "sumIn"
        over = g.lists("near" if parts[1] else "ends")[number(parts[2], g, names)]
    return sum(number(of, g, {**names, x: i}) for i in over)


def surely(
    p: Block,
    facts: tuple[Fact, ...],
    after: Fact | None = None,
    inside: frozenset[int] = frozenset(),
) -> Proof:
    """The derivation that a program ends with an answer, and with a right one. Every invariant is needed, and each
    loop has one more: so many turns are left as the program still takes.

    Args:
        p: The program.
        facts: What is known before it.
        after: How many turns are taken after it.
        inside: The variables of the loops around it.

    Raises:
        LanguageError: if it is not known how many turns a loop takes.
    """
    out: list[Step | Keep | Branch | Turns] = []
    for at, s in enumerate(p):
        changed = writes((s,))
        rest = _plus(turns(p, inside, at + 1), after)
        if isinstance(s, (n.Loop, n.Each)):
            facts = tuple(f for f in facts if not reads(f) & changed)
            own, then = s.invariants, None
            if isinstance(s, n.Loop):
                d, _, end = _range(s, p[:at])
                each = _plus(_ONE, turns(s.body, inside | {d}))
                own += _counted(s, p[:at], always=True)
                now = Fact("sum", (d, Fact("var", (d,)), end, each))
                then = Fact("sum", (d, Fact("add", (Fact("var", (d,)), _ONE)), end, each))
                turn: tuple[Fact, ...] = (Fact("given", (s.condition,)),)
            else:
                d = s.variable
                if any(isinstance(q, n.Each) for q in s.body):
                    raise LanguageError(
                        "`c = L(T)` is not proved for a list inside of a list", s.where
                    )
                now = then = Fact(
                    "sumIn", (d, None, _ZERO, _plus(_ONE, turns(s.body, inside | {d})))
                )
                turn = ()
            left = Fact("le", (_plus(now, rest), Fact("turns")))
            body = surely(s.body, own + facts + turn, _plus(then, rest), inside | {d})
            out.append(Turns(s, own, (left, *facts), body))
            end_ = tuple(Fact("not", (f,)) for f in turn)
            facts = tuple(f for f in own if not _rest(f)) + facts + end_
            continue
        if isinstance(s, n.If) and _loops((s,)):
            given = Fact("given", (s.condition,))
            then_ = surely(s.then, (*facts, given), rest, inside)
            other = surely(s.other, (*facts, Fact("not", (given,))), rest, inside)
            out.append(Branch(s.condition, then_, other, s.where))
        elif out and isinstance(out[-1], Step):
            out[-1] = Step(out[-1].of + (s,))
        else:
            out.append(Step((s,)))
        facts = tuple(f for f in facts if not reads(f) & changed)
        if isinstance(s, n.Check) and not s.known:
            facts = (*facts, Fact("given", (s.condition,)))
        if isinstance(s, n.Set) and isinstance(s.value, n.Num):
            facts = (
                *facts,
                Fact("eq", (Fact("var", (s.variable,)), Fact("num", (s.value.value,)))),
            )
    return tuple(out)


def program(p: Proof) -> Block:
    """The program that the derivation is about."""
    out: list[n.Stmt] = []
    for part in p:
        if isinstance(part, (Step, Keep)):
            out += part.of
        elif isinstance(part, Branch):
            out.append(n.If(part.condition, program(part.then), program(part.other)))
        else:
            out.append(part.loop)
    return tuple(out)


# ---------------------------------------------------------------- for Lean


def lean(p: Proof) -> str:
    """The derivation as a term of the type ``Named.Proof``."""

    def one(s: Step | Keep | Branch | Turns) -> str:
        if isinstance(s, (Step, Keep)):
            return f"(.{type(s).__name__.lower()} {n.lean(s.of)})"
        if isinstance(s, Branch):
            return f"(.ite {n.lean_exp(s.condition)} {lean(s.then)} {lean(s.other)})"
        *first, last = map(n.lean_fact, s.invariant)
        facts = "".join(f"(.and {f}\n" for f in first) + last + ")" * len(first)
        loop = s.loop
        if isinstance(loop, n.Loop):
            return f"(.loop {n.lean_exp(loop.condition)}\n{facts}\n{lean(s.body)})"
        near = str(loop.table == "near").lower()
        numbers = f"{loop.place} {loop.last} {loop.variable} {near} {n.lean_exp(loop.at)}"
        return f"(.each {numbers}\n{facts}\n{lean(s.body)})"

    if not p:
        return "(.step .skip)"
    return "".join(f"(.seq {one(s)}\n" for s in p[:-1]) + one(p[-1]) + ")" * (len(p) - 1)


__all__ = [
    "Branch",
    "Keep",
    "Name",
    "Proof",
    "Step",
    "Turns",
    "derive",
    "lean",
    "mentions",
    "number",
    "program",
    "reads",
    "surely",
    "turns",
    "without",
    "writes",
]
