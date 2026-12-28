"""How the derivation of a decoder looks: ``{ before } command { after } by H-rule``, with a number for each line.

What stands between the braces is what Lean uses. ``Proof.pre`` in ``written/lean/DecoderProof/Derived.lean`` says what
has to hold before each part of the program, and :func:`outline` goes the same way, from the end to the start:

* before a loop its invariant holds, and after it the invariant and that its condition is 0,
* before ``x ← e`` and ``a[i] ← e`` the same holds as after it, with ``e`` in the place of ``x`` or ``a[i]``,
* what writes nothing that is needed later changes nothing (H-frame).

If all formulas are short, they stand there with ``e`` in this place, and sums of numbers are computed. Otherwise each invariant has a
name, I1, I2 and so on, and this is written ``I1[x := e]``. If more is known than what has to hold, the rule H-weaken is named.

``{ s = ∂T }``, ``{ c = L(T) }`` and the names of the formulas are defined in the lines before it. :func:`certainty` is for the
promise ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``, and :func:`derivation` for ``∃ C, ∂C = s ∧ c = L(C)``: there ``C`` is the ghost with
the correction.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace

from . import decoder_names as n
from . import decoder_tree as t
from .corrects import Corrects
from .decoder_names import Fact
from .decoder_proof import Branch, Keep, Name, Proof, Step, Turns, _rest, one_more, reads, writes
from .language.shown import Text, listed, pieces
from .language.source import Place
from .language.view import Tree
from .logicalq._view import Shown as Row
from .logicalq._view import last, plain, steps


@dataclass(frozen=True)
class Claim:
    """One of the formulas between two braces: its name, and what was put into it.

    Attributes:
        name: ``I1``, or the text of a condition.
        reads: The names that it speaks of.
        rest: Whether it speaks of what is left of the list of a loop.
        puts: Such as ``x := e``, from the last command to the first.
        whole: The formula with all of them, or None if it cannot be written like that.
        own: Whether it is an invariant, which has a name of its own.
    """

    name: str
    reads: frozenset[Name] = frozenset()
    rest: bool = False
    puts: tuple[str, ...] = ()
    whole: t.Value | None = None
    own: bool = False

    def put(self, text: str, more: frozenset[Name] = frozenset()) -> Claim:
        """The same with this put into it."""
        return replace(self, puts=(*self.puts, text), reads=self.reads | more, whole=None)

    def turn(self, name: str, value: t.Value, more: frozenset[Name] = frozenset()) -> Claim:
        """The same with a value in the place of a name."""
        made = self.put(f"{name} := {value}", more)
        if self.whole is None:
            return made
        try:
            return replace(made, whole=t.put(self.whole, name, value))
        except ValueError:
            return made

    def __str__(self) -> str:
        whole = f"({self.name})" if self.puts and " " in self.name else self.name
        return whole + "".join(f"[{p}]" for p in self.puts)


LONG = 60
"""What is longer between two braces gets a name."""
WIDE = 96
"""If nothing is longer, the invariants themselves stand there, and not their names."""

Claims = tuple[Claim, ...]
Part = Step | Keep | Branch | Turns


def both(claims: Iterable[object]) -> str:
    """All of them, as they stand between two braces."""
    return " ∧ ".join(dict.fromkeys(map(str, claims))) or "1"


class _Long(Exception):
    """The invariants do not fit between the braces."""


@dataclass
class Unit:
    """A line of the derivation: commands of the text, and what the proof says about them."""

    kind: type
    steps: list[t.Step]
    parts: list[list[Part]]
    number: str = ""


def _where(q: n.Stmt | Branch | Turns) -> Place:
    """Where the step of the text stands to which this belongs."""
    return q.loop.where if isinstance(q, Turns) else q.where


def _units(steps: t.Steps, p: Proof, own: Place, front: str) -> list[Unit]:
    """The lines for the commands in a block. Commands without loops are one line if they are in one line of the text,
    and all commands that change nothing that matters are one line, too.
    """
    parts: dict[Place, list[Part]] = {s.place: [] for s in steps}
    now = None
    for part in p:
        for q in part.of if isinstance(part, (Step, Keep)) else [part]:
            where = _where(q)
            now = where if where in parts else None if where == own else now
            if now is not None:  # what the loop itself does belongs to the loop
                parts[now].append(type(part)((q,)) if isinstance(part, (Step, Keep)) else part)  # type: ignore[arg-type]
    out: list[Unit] = []
    for s in steps:
        found = parts[s.place]
        if not found:
            continue
        turns = any(isinstance(q, Turns) for q in found) and isinstance(s, (t.Repeat, t.Count))
        branch = any(isinstance(q, Branch) for q in found)
        kept = all(isinstance(q, Keep) for q in found)
        kind = Turns if turns else Branch if branch else Keep if kept else Step
        last = out[-1] if out else None
        near = last and {x.place.line for x in last.steps} == {s.place.line}
        if last and {kind, last.kind} <= {Step, Keep} and (near or kind is last.kind is Keep):
            last.steps.append(s)
            last.parts.append(found)
            last.kind = Keep if kind is last.kind is Keep else Step
        else:
            out.append(Unit(kind, [s], [found]))
    for i, u in enumerate(out, 1):
        u.number = f"{front}{i}"
    return out


@dataclass
class Outline:
    """The derivation of a decoder, line by line.

    Attributes:
        program: The text.
        names: The formulas that have a name.
        rows: The lines.
        whole: Whether the invariants stand between the braces, and not their names.
    """

    program: t.Program
    whole: bool = False
    names: dict[str, str] = field(default_factory=dict)
    rows: list[Row] = field(default_factory=list)
    _claims: dict[Fact, Claim] = field(default_factory=dict)
    _ends: dict[int, tuple[str, t.Value]] = field(
        default_factory=dict
    )  # what the variable of a loop is after it
    _around: dict[Place, frozenset[int]] = field(
        default_factory=dict
    )  # and those that count in a loop and around it

    # -------- formulas

    def name(
        self, steps: t.Steps, p: Proof, own: Place, around: frozenset[int] = frozenset()
    ) -> None:
        """Names for the invariants, in the order of the text. ``around`` are the variables of the loops around it."""
        for u in _units(steps, p, own, ""):
            s, part = (
                u.steps[0],
                next((q for q in u.parts[0] if isinstance(q, (Turns, Branch))), None),
            )
            if isinstance(part, Branch) and isinstance(s, t.Choice):
                self.name(s.then, part.then, s.place, around)
                self.name(s.other, part.other, s.place, around)
            for x, found in zip(u.steps, u.parts):
                if isinstance(x, t.Assign) and isinstance(
                    x.to, t.Name
                ):  # `out = 0` is known after `out ← 0`
                    for q in (q for part in found if isinstance(part, Step) for q in part.of):
                        if isinstance(q, n.Set) and isinstance(q.value, n.Num):
                            left, right = Fact("var", (q.variable,)), Fact("num", (q.value.value,))
                            self.know(Fact("eq", (left, right)), f"{x.to} = {x.value}")
            if not isinstance(part, Turns) or not isinstance(s, (t.Repeat, t.Count)):
                continue
            for text, fact in zip(s.invariants, part.own, strict=False):
                if _same(fact) not in self._claims:
                    name = f"I{sum(k.startswith('I') for k in self.names) + 1}"
                    self.names[name] = str(text)
                    claim = Claim(name, reads(fact), _rest(fact), whole=text, own=True)
                    self._claims[_same(fact)] = claim
                    if (its_turns := _left(part)) in claim.reads:  # in the loops of the body
                        self._claims[_same(one_more(fact, its_turns[1]))] = claim.turn(
                            "rest", _MORE
                        )
            c, its = part.loop.condition if isinstance(part.loop, n.Loop) else None, around
            if isinstance(s, t.Count) and isinstance(c, n.Op) and isinstance(c.left, n.Var):
                its |= {c.left.number}
                assert isinstance(s.over, t.Below)
                self._ends[c.left.number] = s.over.name, s.over.end
            self._around[s.place] = its
            self.name(s.body, part.body, s.place, its)

    def know(self, fact: Fact, text: str) -> Claim:
        """What can be known at some line. This is its name."""
        return self._claims.setdefault(_same(fact), Claim(text, reads(fact)))

    def _known(self, condition: n.Exp, text: str) -> Claim:
        """A condition that is known. In a formula it has its own text as a name."""
        return self.know(Fact("given", (condition,)), text)

    def _of(self, facts: Iterable[Fact], at: Place) -> Claims:
        """The claims for these facts in the loop ``at`` a place. That ``i`` is not above ``n`` in ``for i < n`` belongs
        to H-for, and that it is ``n`` after the loop is put into the claims.
        """
        found = [self._claims[f] for f in map(_same, facts) if f in self._claims]
        for v in self._ends.keys() - self._around[at]:
            found = [c.turn(*self._ends[v]) if ("var", v) in c.reads else c for c in found]
        order = [*self.names]
        return tuple(
            sorted(found, key=lambda c: order.index(c.name) if c.name in order else len(order))
        )

    # -------- what has to hold before a line

    def _loop(self, u: Unit) -> tuple[t.Repeat | t.Count, Turns]:
        s, turns = u.steps[0], next(q for q in u.parts[0] if isinstance(q, Turns))
        assert isinstance(s, (t.Repeat, t.Count))
        return s, turns

    def _at(self, u: Unit, when: str) -> Claims:
        """The invariant of a loop at its ``start``, before a turn (``first``), after it (``next``) and at the ``end``."""
        s, turns = self._loop(u)
        found = self._of(turns.invariant, s.place)
        if isinstance(s, t.Repeat):
            c = turns.loop.condition if isinstance(turns.loop, n.Loop) else n.Num(0)
            more = {
                "first": self._known(c, _side(s.condition)),
                "end": Claim(f"¬ {_side(s.condition, 9)}"),
            }
            turns_left = {"start": s.most, "first": _MORE}
            if when in turns_left:
                its = _left(turns)
                found = tuple(
                    c.turn("rest", turns_left[when]) if its in c.reads else c for c in found
                )
            return (*found, more[when]) if when in more else found
        name, over = s.over.name, s.over
        if isinstance(over, t.Among):
            puts = {
                "start": f"rest := {over.of}",
                "first": f"rest := {name}, rest",
                "end": "rest := ∅",
            }
            return tuple(c.put(puts[when]) if c.rest and when in puts else c for c in found)
        assert isinstance(turns.loop, n.Loop) and isinstance(turns.loop.condition, n.Op)
        own = turns.loop.condition.left
        assert isinstance(own, n.Var)
        its = ("var", own.number)
        ends = {
            "start": over.first,
            "next": t.Binary("+", t.Name(name), t.Number(1)),
            "end": over.end,
        }
        found = tuple(
            c.turn(name, ends[when]) if its in c.reads and when in ends else c for c in found
        )
        return (
            (*found, self._known(turns.loop.condition, f"{name} < {over.end}"))
            if when == "first"
            else found
        )

    def _pre(self, u: Unit, after: Claims) -> Claims:
        """What has to hold before the line so that this holds after it."""
        if u.kind is Turns:
            return self._at(u, "start")
        if u.kind is Branch:
            s, branch = u.steps[0], next(q for q in u.parts[0] if isinstance(q, Branch))
            assert isinstance(s, t.Choice)
            sides = [
                self._start(x, p, s.place, after)
                for x, p in ((s.then, branch.then), (s.other, branch.other))
            ]
            when = _side(s.condition, 4)
            only = [[c for c in a if c not in b] for a, b in (sides, sides[::-1])]
            return (
                *(c for c in sides[0] if c in sides[1]),
                *(
                    replace(c, name=f"({w} → {c})", puts=())
                    for w, cs in zip((when, f"¬ {_side(s.condition, 9)}"), only)
                    for c in cs
                ),
            )
        for s, found in zip(reversed(u.steps), reversed(u.parts)):
            changing = [q for part in found if isinstance(part, Step) for q in part.of]
            if isinstance(s, t.Require):
                when = _side(s.condition, 4)
                after = tuple(replace(c, name=f"({when} → {c})", puts=()) for c in after)
                continue
            changed, more = writes(tuple(changing)), _read(changing)
            text = f"{s.to} := {s.value}" if isinstance(s, t.Assign) else f"line {u.number}"
            if isinstance(s, t.Assign) and isinstance(s.to, t.Name) and not _calls(s):
                name, value = s.to.text, s.value
                after = tuple(c.turn(name, value, more) if c.reads & changed else c for c in after)  # type: ignore[arg-type]
            else:
                after = tuple(c.put(text, more) if c.reads & changed else c for c in after)
        return after

    def _start(self, steps: t.Steps, p: Proof, own: Place, after: Claims) -> Claims:
        """What has to hold before a block."""
        for u in reversed(_units(steps, p, own, "")):
            after = self._pre(u, after)
        return after

    # -------- the lines

    def block(
        self,
        steps: t.Steps,
        p: Proof,
        own: Place,
        front: str,
        depth: int,
        known: Claims,
        after: Claims | None,
    ) -> Iterator[Row]:
        """The lines for a block, if this is ``known`` before it. ``after`` is what has to hold after it, or None for
        the end of the program.
        """
        units = _units(steps, p, own, front)
        needs = [after or ()]
        for u in reversed(units):
            needs.append(self._pre(u, needs[-1]))
        needs.reverse()
        for i, u in enumerate(units):
            before, more = known, "" if _all(needs[i], known) else "H-weaken"
            last = i == len(units) - 1
            if u.kind is Turns:
                end = self._at(u, "end")
                known = after if last and after is not None else end
                more = more if _all(known, end) else "H-weaken"
            elif u.kind is Keep and not writes(_statements(u)) & frozenset().union(
                *(c.reads for c in before)
            ):
                known = after if last and after is not None else before
                more = "" if _all(known, before) else "H-weaken"
            else:
                known = needs[i + 1]
            if u.kind is Branch:  # what the branches need is in their lines
                more = "" if u.steps[0].other or _all(known, before) else "H-weaken"  # type: ignore[union-attr]
            yield from self._line(u, before, known, more, depth)

    def _line(self, u: Unit, before: Claims, after: Claims, more: str, depth: int) -> Iterator[Row]:
        """A line, and the lines of the blocks in it."""
        s, inside = u.steps[0], list[Row]()
        text = " ; ".join(_head(x) for x in u.steps)
        if u.kind is Turns:
            s, turns = self._loop(u)
            first, end = self._at(u, "first"), self._at(u, "next")
            inside = [
                *self.block(s.body, turns.body, s.place, f"{u.number}.", depth + 1, first, end)
            ]
            rules = ["H-for" if isinstance(s, t.Count) else "H-while"]
            if all(isinstance(q, Keep) for q in turns.body):
                inside, text = [], f"{text} {{ … }}"
                rules.append("H-frame")
        elif u.kind is Branch:
            assert isinstance(s, t.Choice)
            branch = next(q for q in u.parts[0] if isinstance(q, Branch))
            yes, no = (
                self._known(branch.condition, _side(s.condition, 4)),
                Claim(f"¬ {_side(s.condition, 9)}"),
            )
            inside = [
                *self.block(
                    s.then, branch.then, s.place, f"{u.number}.", depth + 1, (*before, yes), after
                )
            ]
            inside += self.block(
                s.other, branch.other, s.place, f"{u.number}.else.", depth + 1, (*before, no), after
            )
            rules = ["H-if"]
        elif u.kind is Keep:
            rules = ["H-frame"]
        else:
            rules = [
                *dict.fromkeys(r for x, found in zip(u.steps, u.parts) for r in _rules(x, found))
            ]
        by = f"by {listed([*rules, *([more] * bool(more))])}"
        if own := [r.number for r in inside if r.depth == depth + 1]:
            by += f", line {own[0]}" if len(own) == 1 else f", lines {own[0]} to {own[-1]}"
        yield Row(u.number, self._said(before), text, self._said(after), by, depth)
        yield from inside

    def _said(self, claims: Claims) -> str:
        """What stands between two braces. If it is long, it gets a name.

        Raises:
            _Long: if the invariants should stand there, and do not fit.
        """
        if self.whole:
            claims = tuple(sorted(claims, key=lambda c: c.own))
            if any(c.whole is None and (c.own or c.puts) for c in claims):
                raise _Long
            each = [c.whole or t.Name(c.name) for c in claims]
            if len(text := " ∧ ".join(dict.fromkeys(t.texts(each))) or "1") > WIDE:
                raise _Long
            return text
        text = both(claims)
        if len(text) <= LONG:
            return text
        name = next((k for k, v in self.names.items() if v == text), "")
        if not name:
            name = f"P{sum(k.startswith('P') for k in self.names) + 1}"
            self.names[name] = text
        return name


_MORE = t.Binary("+", t.Name("rest"), t.Number(1))


def _left(turns: Turns) -> Name:
    """The name of the variable that counts the turns that are left of a ``while``."""
    left = turns.loop.left if isinstance(turns.loop, n.Loop) else None
    return "var", -1 if left is None else left


def _all(claims: Claims, known: Claims) -> bool:
    """Whether each of these is known as it stands there."""
    return {*map(str, claims)} <= {*map(str, known)}


def _statements(u: Unit) -> n.Block:
    return tuple(
        q for found in u.parts for part in found if isinstance(part, (Step, Keep)) for q in part.of
    )


def _read(p: Iterable[n.Stmt]) -> frozenset[Name]:
    """The names in the values and places of these statements."""
    out: frozenset[Name] = frozenset()
    for s in p:
        s = s.of if isinstance(s, n.Ghost) else s
        if isinstance(s, (n.Set, n.Put, n.PutBit)):
            out |= reads(s.value) | (frozenset() if isinstance(s, n.Set) else reads(s.at))
    return out


def _calls(s: t.Assign) -> bool:
    """Whether the value comes from a definition."""
    return isinstance(s.value, t.Call)


def _rules(s: t.Step, found: Sequence[Part]) -> list[str]:
    """The rules for a command without loops."""
    steps = [q for part in found if isinstance(part, Step) for q in part.of]
    if not steps:
        return ["H-frame"]
    if isinstance(s, t.Assign) and not _calls(s):
        return ["H-assign" if isinstance(s.to, t.Name) else "H-store"]
    return [{t.Require: "H-require", t.Choice: "H-if"}.get(type(s), "H-seq")]


def _head(s: t.Step) -> str:
    """A command in one line. For a loop this is its first line, without its invariants."""
    if isinstance(s, (t.Repeat, t.Count)):
        s = replace(s, body=(), invariants=())
    return str(s).partition("\n")[0].removesuffix("{ }").removesuffix("{").rstrip()


def _side(e: t.Value, level: int = 3) -> str:
    """A condition as a part of a formula, with parentheses if it needs them."""
    return t._text(e, level, False)


def _short(row: Row, most: int = 48) -> Row:
    """The row, but of commands that change nothing that matters only the beginning."""
    if len(row.command) <= most or not re.match(r"by H-frame( and H-weaken)?$", row.by):
        return row
    return replace(row, command=f"{row.command[: most - 2].rstrip(' ;')} …")


_BINDS = ("all", "allIn", "ex", "exIn", "sum", "sumIn", "xorTo", "xorIn")


def _same(f: Fact, names: tuple[int, ...] = ()) -> Fact:
    """The formula with other numbers for the names that it binds. They depend only on where these names are."""
    first = f.parts[0] if f.parts else None
    if f.name == "var" and isinstance(first, int) and first in names:
        return Fact("bound", (names.index(first),))
    if f.name in _BINDS and isinstance(first, int):
        names = (first, *names)
        f = Fact(f.name, (0, *f.parts[1:]))
    return Fact(f.name, tuple(_same(p, names) if isinstance(p, Fact) else p for p in f.parts))


# ---------------------------------------------------------------- the whole


_COMMAND = re.compile(r"by [A-Z]-")
_ASSERTION = re.compile(r"↦|^\s*([\d.]+(else\.\d+)? +)?\{")


def colored(text: str) -> Iterator[tuple[str, str]]:
    """The parts of a proof with their colors, see `pieces`. Words of a sentence have none."""
    for line in text.splitlines(keepends=True):
        command = _COMMAND.search(line) is not None
        yield from pieces(line, prose=not (command or _ASSERTION.search(line)), program=command)


class Derivation(Text):
    """A derivation, with colors for the commands and the rules.

    Attributes:
        tree: Its lines.
    """

    tree: Tree

    def _pieces(self, text: str) -> Iterator[tuple[str, str]]:
        return colored(text)


def _lines(names: dict[str, str]) -> Iterator[tuple[str, str]]:
    """Each name with its formula. If this has several lines, the name stands before the first one."""
    for name, formula in names.items():
        for k, line in enumerate(formula.split("\n")):
            yield "" if k else name, line


def _derivation(
    outline: Outline,
    p: Proof,
    given: Sequence[tuple[str, str, Fact | None]],
    goal: str,
    signs: dict[str, str],
    always: Sequence[str] = (),
    notes: tuple[str, ...] = (),
) -> Derivation:
    """The lines of a derivation from what is ``given`` and what holds ``always`` to the ``goal``, with what its ``signs`` mean.
    Each formula that is given has a text, perhaps what this means, and the formula that the proof has for it.
    """
    program = outline.program
    outline.names = {k: says for k, says, _ in given if says}
    start = tuple(Claim(k) if of is None else outline.know(of, k) for k, _, of in given)
    outline.name(program.body, p, program.place)
    try:
        rows = [*outline.block(program.body, p, program.place, "", 0, start, None)]
    except _Long:
        return _derivation(Outline(program), p, given, goal, signs, always, notes)
    outer = [r.number for r in rows if not r.depth]
    lines = f"line{'s' * (len(outer) > 1)} {' to '.join(dict.fromkeys([*outer[:1], *outer[-1:]]))}"
    rules = f"H-seq, {lines}, and H-weaken" if outer else "H-weaken"  # else there is only a return
    end = f"∴  {{ {both([*start, *always])} }} {program.name} {{ {goal} }}   by {rules}"
    own = {c.name for c in outline._claims.values() if c.own and outline.whole}
    names = {**{k: v for k, v in outline.names.items() if k not in own}, **signs}
    wide = max(map(len, names))
    text = [f"  {k:<{wide}}  {v}" for k, v in _lines(names)]
    shown = [f"  {line}" for line in plain(tuple(map(_short, rows))).split("\n")]
    made = Derivation("\n".join([*text, "", *shown, *(f"  {line}" for line in (end, *notes))]))
    made.tree = Tree("", (*steps(rows), last(end, uses=tuple(outer))), names, notes=notes)
    return made


def derivation(program: t.Program, p: Proof, correction: str) -> Derivation:
    """The derivation of ``∃ C, ∂C = s ∧ c = L(C)`` as people read it.

    Args:
        program: The text.
        p: The derivation.
        correction: The name of the ghost with the edges of the correction.
    """
    g, s, x = program.graph, program.syndrome, correction
    signs = {
        f"∂{x}": f"(∂{x})[v] = ⊕ e ∈ {g}.near[v], {x}[e]",
        f"L({x})": f"⊕ e < {g}.edges, {x}[e]·{g}.flips[e]",
        "c": str(program.answer),
    }
    start = [(f"{x} = 0", "", None), (f"{s} = old({s})", "", None)]
    return _derivation(
        Outline(program, whole=True), p, start, f"∂{x} = old({s}) ∧ c = L({x})", signs
    )


def proved(program: t.Program, p: Proof, goal: str, correction: str) -> Derivation:
    """The derivation of a program of :mod:`scalerqec.decoder_library` as people read it.

    Args:
        program: The text.
        p: The program with its invariants.
        goal: What holds at the end, with ``#`` for the correction and ``{g}`` and ``{s}`` for the graph and the syndrome.
        correction: The name of the ghost with the edges of the correction, or "".
    """
    g, s, x = program.graph, program.syndrome, correction
    signs = {
        f"∂{x}": f"(∂{x})[v] = ⊕ e ∈ {g}.near[v], {x}[e]",
        f"L({x})": f"⊕ e < {g}.edges, {x}[e]·{g}.flips[e]",
        "c": str(program.answer),
    }
    signs = {k: v for k, v in signs.items() if x or k == "c"}
    start = [(f"{x} = 0", "", None)] * bool(x) + [(f"{s} = old({s})", "", None)]
    says = goal.replace("#", x).format(g=g, s=s)
    return _derivation(Outline(program, whole=True), p, start, says, signs)


def certainty(
    program: t.Program, p: Proof, which: Corrects, noise: tuple[str, Fact], where: str = ""
) -> Derivation:
    """The derivation of ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }`` as people read it.

    Args:
        program: The text.
        p: The derivation.
        which: The promise.
        noise: What the errors ``T`` do to the syndrome, as text and as a formula.
        where: The definition of the name for what the promise says about the graph, if it stands in the specification.
    """
    g, T = program.graph, which.promise.errors
    always = [which.few] * bool(which.few) + ([which.name] if where else [*map(str, which.about)])
    signs = {
        f"|{T}|": f"Σ e < {g}.edges, {T}[e]",
        f"weight({T})": f"Σ e < {g}.edges, {T}[e]·{g}.weight[e]",
        f"L({T})": f"⊕ e < {g}.edges, {T}[e]·{g}.flips[e]",
        "c": str(program.answer),
    }
    signs = {k: v for k, v in signs.items() if k[0] in "Lc" or k in which.few}
    notes = [
        f"{listed(always)} hold at every line: they say nothing about a variable of the program."
    ]
    if len(always) == 1:
        notes = [
            f"{always[0]} holds at every line: it says nothing about a variable of the program."
        ]
    if any(isinstance(q, Turns) for q in p):
        notes.append(
            "Each loop has one more invariant: enough turns are left for the rest of the program. So c ≠ ⊥."
        )
    start = [(f"{program.syndrome} = ∂{T}", *noise)]
    goal = f"c = L({T})"
    return _derivation(Outline(program, whole=True), p, start, goal, signs, always, tuple(notes))


__all__ = ["Claim", "Derivation", "Outline", "certainty", "colored", "derivation", "proved"]
