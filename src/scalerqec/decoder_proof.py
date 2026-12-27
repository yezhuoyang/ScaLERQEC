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
known before it as its invariant.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace

from . import decoder_names as n
from . import decoder_tree as t
from .decoder_names import Block, Exp, Fact
from .language.shown import listed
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
    """The facts that say something about these names, also through other ones of the facts."""
    facts = list(facts)
    while more := [f for f in facts if reads(f) & wanted and not reads(f) <= wanted]:
        wanted = wanted.union(*map(reads, more))
    return tuple(f for f in facts if reads(f) & wanted)


def _rest(f: Fact) -> bool:
    """Whether it speaks of the rest of a list."""
    return None in f.parts or any(_rest(p) for p in f.parts if isinstance(p, Fact))


# ---------------------------------------------------------------- the derivation


def _counted(loop: n.Loop | n.Each, before: Block) -> tuple[Fact, ...]:
    """``d ≤ n`` for ``for d < n``: it is true after the last turn, too."""
    c = loop.condition if isinstance(loop, n.Loop) else None
    if not (isinstance(c, n.Op) and c.name == "ltu" and isinstance(d := c.left, n.Var)):
        return ()
    if not (loop.body and before) or before[-1] != n.Set(d.number, n.Num(0)):
        return ()
    if loop.body[-1] != n.Set(d.number, n.Op("add", d, n.Num(1))):
        return ()
    if not any(("var", d.number) in reads(f) for f in loop.invariants):
        return ()
    return (Fact("not", (Fact("given", (n.Op("ltu", c.right, d),)),)),)


def derive(p: Block, wanted: frozenset[Name], facts: tuple[Fact, ...] = ()) -> Proof:
    """The derivation of a program with names.

    Args:
        p: The program.
        wanted: The names that what is claimed after the program reads.
        facts: What is known before it.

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
            turn = (Fact("given", (s.condition,)),) if isinstance(s, n.Loop) else ()
            body = derive(s.body, frozenset().union(*map(reads, every)), every + turn)
            out.append(Turns(s, own, facts, body))
            end = tuple(Fact("not", (f,)) for f in turn)
            facts = tuple(f for f in every if not _rest(f)) + end
            continue
        if isinstance(s, n.If) and changed & wanted and _loops((s,)):
            given = Fact("given", (s.condition,))
            then = derive(s.then, wanted, (*facts, given))
            other = derive(s.other, wanted, (*facts, Fact("not", (given,))))
            out.append(Branch(s.condition, then, other, s.where))
        else:
            matters = reads(s.condition) if isinstance(s, n.Check) and not s.known else changed
            kind = Step if matters & wanted else Keep
            if out and type(out[-1]) is kind:
                out[-1] = kind(out[-1].of + (s,))
            else:
                out.append(kind((s,)))
        facts = tuple(f for f in facts if not reads(f) & changed)
        if isinstance(s, n.Check) and not s.known:
            facts = (*facts, Fact("given", (s.condition,)))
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


# ---------------------------------------------------------------- for people


@dataclass(frozen=True)
class Line:
    """A line of a printed derivation: its number, a part of the text, and the rule for it."""

    number: str
    text: str
    by: str
    depth: int = 0

    def text_in(self, first: int, width: int) -> str:
        """The line, with so much room for the number and for the text."""
        text = "  " * self.depth + self.text
        return f"  {self.number:<{first}}  {text:<{width}}  {self.by}".rstrip()


def _same(f: Fact, names: tuple[int, ...] = ()) -> Fact:
    """The formula with other numbers for the names that it binds. They depend only on where these names are."""
    first = f.parts[0] if f.parts else None
    if f.name == "var" and isinstance(first, int) and first in names:
        return Fact("bound", (names.index(first),))
    if f.name in _BINDS and isinstance(first, int):
        names = (first, *names)
        f = Fact(f.name, (0, *f.parts[1:]))
    return Fact(f.name, tuple(_same(p, names) if isinstance(p, Fact) else p for p in f.parts))


_BINDS = ("all", "allIn", "ex", "exIn", "sum", "sumIn", "xorTo", "xorIn")


def shown(program: t.Program, p: Proof) -> list[str]:
    """The derivation as people read it: the invariants with names, and then each part of the text with its rule."""
    named: dict[Fact, str] = {}
    facts: list[Line] = []

    def its(turns: Turns) -> str:
        """The names of its invariants."""
        return listed(sorted({named[f] for f in map(_same, turns.invariant) if f in named}))

    def loop(s: t.Repeat | t.Count, turns: Turns) -> str:
        """The rule for a loop, with its invariants."""
        for text, fact in zip(s.invariants, map(_same, turns.own), strict=False):
            if fact not in named:
                named[fact] = f"I{len(named) + 1}"
                facts.append(Line(named[fact], str(text), ""))
        more = " and what is required above" * any(_same(f) not in named for f in turns.known)
        return f"by {'H-for' if isinstance(s, t.Count) else 'H-while'}, with {its(turns)}{more}"

    def rule(s: t.Step, found: list[Step | Keep | Branch | Turns]) -> str:
        """The rule for a step without loops."""
        steps = [q for part in found if isinstance(part, Step) for q in part.of]
        if not isinstance(s, t.Require) and all(isinstance(q, n.Check) for q in steps):
            return "by H-require, this place exists"
        if isinstance(s, t.Assign) and not isinstance(s.value, t.Call):
            return "by H-assign" if isinstance(s.to, t.Name) else "by H-store"
        name = {t.Require: "H-require", t.Choice: "H-if"}.get(type(s), "H-seq")
        return f"by {name}"

    def head(s: t.Step) -> str:
        """The first line of a step, without its invariants."""
        if isinstance(s, (t.Repeat, t.Count)):
            s = replace(s, body=(), invariants=())
        return str(s).partition("\n")[0].removesuffix("{ }").removesuffix("{").rstrip()

    def block(steps: t.Steps, p: Proof, own: Place, front: str, depth: int) -> Iterator[Line]:
        """The lines for the statements in a block."""
        parts: dict[Place, list[Step | Keep | Branch | Turns]] = {s.place: [] for s in steps}
        now = None
        for part in p:
            for q in part.of if isinstance(part, (Step, Keep)) else [part]:
                where = _where(q)
                now = where if where in parts else None if where == own else now
                if now is not None:  # what the loop itself does has the rule of the loop
                    parts[now].append(type(part)((q,)) if isinstance(part, (Step, Keep)) else part)  # type: ignore[arg-type]
        number, kept = 0, []
        for s in [*steps, None]:
            found = parts[s.place] if s else []
            if s and all(isinstance(q, Keep) for q in found):
                kept += [head(s)] * bool(found)
                continue
            if kept:
                number += 1
                yield Line(f"{front}{number}", _short(kept), "by H-frame", depth)
                kept = []
            if s is None:
                break
            number += 1
            here = f"{front}{number}"
            turns = next((q for q in found if isinstance(q, Turns)), None)
            branch = next((q for q in found if isinstance(q, Branch)), None)
            if turns and isinstance(s, (t.Repeat, t.Count)):
                yield Line(here, head(s), loop(s, turns), depth)
                yield from block(s.body, turns.body, s.place, f"{here}.", depth + 1)
            elif branch and isinstance(s, t.Choice):
                yield Line(here, head(s), "by H-if", depth)
                yield from block(s.then, branch.then, s.place, f"{here}.", depth + 1)
                yield from block(s.other, branch.other, s.place, f"{here}.else.", depth + 1)
            else:
                yield Line(here, head(s), rule(s, found), depth)

    found = list(block(program.body, p, program.place, "", 0))
    first = max(len(x.number) for x in found)
    width = max(len("  " * x.depth + x.text) for x in found)
    last = [q for q in p if isinstance(q, Turns)][-1:]
    by = "by H-weaken" + "".join(f", from {its(q)}" for q in last)
    end = f"{by}, and H-seq, lines 1 to {found[-1].number.partition('.')[0]}"
    return [
        *(x.text_in(first, 0) for x in facts),
        "",
        *(x.text_in(first, width) for x in found),
        Line("∴", "explains", end).text_in(first, 0),
    ]


def _where(q: n.Stmt | Branch | Turns) -> Place:
    """Where the step of the text stands to which this belongs."""
    if isinstance(q, Turns):
        return q.loop.where
    return q.where


def _short(texts: list[str], most: int = 56) -> str:
    """Several statements in one line."""
    text = " ; ".join(texts)
    return text if len(text) <= most else f"{text[: most - 2].rstrip(' ;')} …"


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
    "program",
    "reads",
    "shown",
    "writes",
]
