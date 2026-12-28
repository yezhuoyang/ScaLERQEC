"""The proof of a program as people read it: ``{ A } command { B } by H-rule``, with a number for every line.

It is made from what `scalerqec.logicalq._proof_text` has read in the text for Lean, and after `_check` has checked it
again. So what is shown here is what is proved there, and not what the search for the proof has found.
"""

from __future__ import annotations

import re
import textwrap
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from ..language import lines as views
from ..language.latex import tex
from ..language.view import Tree
from . import _algebra as algebra
from . import _check as rules
from . import _compiled
from . import _proof as search
from . import _proof_text as text
from . import _statement as statement
from ._meaning import Again, Line, Meaning, Row, commands, size, turned

WIDTH = 98
"""No line of a plain proof is longer, if there is a place to break it. Two more signs are before it."""


@dataclass(frozen=True)
class Shown:
    """A line of a printed proof.

    Attributes:
        number: Its number, such as 3, or 3.1 in a branch. Empty for a line that proves nothing, such as ``} else {``.
        before: What holds before the command.
        command: The command.
        after: What holds after it.
        by: The rule, and why it can be used, or what is wrong.
        depth: In how many branches it is.
        row: The line of the program.
    """

    number: str
    before: str
    command: str
    after: str
    by: str
    depth: int = 0
    row: Row | None = None


Part = str | tuple[Shown, ...]
"""A sentence, or lines that belong together."""


class View:
    """The proof of one program, or what was found of it. `made` has the names of the qubits and of the results."""

    def __init__(self, name: str, made: Meaning) -> None:
        self.name, self.made = name, made

    # Operators

    def op(self, p: text.Op) -> str:
        return self.made.words(_word(p))

    def holds(self, a: text.Assertion) -> str:
        """An assertion."""
        return self.made.shown(_assertion(a))

    def sums(self, when: Iterable[text.Known]) -> str:
        """``x = 1, y = 0``."""
        return ", ".join(f"{self.made.sum(k.of)} = {int(k.value)}" for k in reversed(tuple(when)))

    def used(self, which: int) -> str:
        """The checks of the input that are used, by name."""
        return "·".join(n for i, (n, _) in enumerate(self.made.given) if which >> i & 1)

    # Lines

    def rows(
        self, steps: Sequence[text.Step], rows: Sequence[Row], N: int, after: text.Assertion,
        front: str = "", depth: int = 0, first: int = 1, words: str = "",
    ) -> Iterator[Shown]:  # fmt: skip
        """The lines of a derivation. `rows` are the same lines of the program, and N results are there before.

        `words` is another way to say `after`.
        """
        for i, (s, row) in enumerate(zip(steps, rows, strict=True)):
            r, number = s.rule, f"{front}{first + i}"
            next_ = steps[i + 1].rule.before if i + 1 < len(steps) else after
            before, then = self.holds(r.before), self.holds(next_)
            then = words if words and next_ is after else then
            own = rules.item(s)
            wide = rules.results([own])
            if isinstance(row, Line):
                yield Shown(number, before, row.text, then, self.by(r, row, N, next_), depth, row)
            else:
                assert isinstance(r, text.HIf) and isinstance(own, text.Fork)
                n = len(r.yes) + len(r.no)
                last = f" {'to' if n > 2 else 'and'} {number}.{n}" * (n > 1)
                by = "by H-if" + f", line{'s' * (n > 1)} {number}.1{last}" * (n > 0)
                yield Shown(number, before, f"{row.text} {{", then, by, depth, row)
                start = 1
                easy = isinstance(r.on, (text.Sum, text.Back)) or not isinstance(next_, text.Is)
                for value, branch, items, inside in (
                    (True, r.yes, own.yes, row.yes),
                    (False, r.no, own.no, row.no),
                ):
                    if branch and not value:
                        yield Shown("", "", "} else {", "", "", depth)
                    k = rules.results(items)
                    here = rules.only(N, r.on if value else text.Negated(r.on), next_)
                    wanted = rules.padded(here, N + k, wide - k)
                    own_words = (
                        "" if easy else also(then, f"({row.text.partition('if ')[2]})", value)
                    )
                    yield from self.rows(
                        branch, inside, N, wanted, f"{number}.", depth + 1, start, own_words
                    )
                    start += len(branch)
                yield Shown("", "", "}", "", "", depth)
            N += wide

    def by(self, r: text.Rule, row: Line, N: int, after: text.Assertion) -> str:
        """The rule, and in a few words why it can be used."""
        if row.commands == (Again(),):
            return "by H-rec, the specification itself, for the number before"
        rule = f"by {RULES[type(r)]}"
        if isinstance(r, text.HSeq):
            if len(own := [NAMES[type(c)] for c in r.commands]) > 3:
                return f"{rule}, {len(own)} commands"
            return f"{rule}: {', '.join(own)}"
        if after == text.Anything() or not isinstance(r, (text.HMeas, text.HPauli)):
            return rule
        if r.before == after:
            return f"{rule}, {self.op(r.op)} commutes"
        if isinstance(r, text.HPauli):
            return f"{rule}, {self.op(r.op)} anticommutes"
        if isinstance(r.before, text.Is) and isinstance(after, text.Is):
            return f"{rule}, {self.op(r.op)} = {self.made.signed(algebra.Word(), 1 << N)}"
        return rule

    # Proofs of flows

    def flow(
        self,
        a: str,
        b: str,
        lines: Mapping[str, Sequence[text.Step]],
        proof: text.Tree,
        goal: rules.Goal,
    ) -> Iterator[Part]:
        """The parts of a proof, and what follows from them."""
        found = list(leaves(proof, goal.when))
        by = "H-cases" if len(found) > 1 else "H-seq"
        own = f"{self.op(goal.before)} ↦ {self.holds(goal.after)}"
        lines_ = any(isinstance(c, text.HLines) for c, _ in found)
        if (self.made.codes or self.made.known) and lines_ and own != f"{a} ↦ {b}":
            yield f"that is {own}"
        for c, when in found:
            case = f"for {self.sums(when)}"
            if isinstance(c, text.HNever):
                yield f"{self.sums(when)} never happens, by H-never"
            elif isinstance(c, text.HLines):
                rows = list(
                    self.rows(
                        lines[c.name],
                        self.made.rows,
                        self.made.free,
                        rules.within(goal.after, when),
                    )
                )
                if len(found) > 1:
                    yield f"{case}:"
                else:
                    first, last = int(not c.used), len(lines[c.name])
                    by += f", line{f's {first} to' * (first < last)} {last}" * bool(rows)
                yield (*self.given(goal.before, c), *rows)
            elif isinstance(c, text.HShort) and c.used:
                why = f"{self.used(c.used)} = 1 for this input"
                if len(found) > 1:
                    yield f"{case}: by H-weaken, {why}"
                else:
                    by += f" and H-weaken, {why}"
        yield f"∴  {{ {a} }} {self.name} {{ {b} }}   by {by}"

    def always(self, c: text.Certain) -> str:
        """A sum of results that always has the same value."""
        used = c.proof.used if isinstance(c.proof, text.HShort) else 0
        by = "H-seq" + f" and H-weaken, {self.used(used)} = 1 for this input" * bool(used)
        when = f", if {self.sums(c.when)}" * bool(c.when)
        return f"{self.sums([text.Known(c.of, c.value)])}{when}   by {by}"

    def given(self, before: text.Op, c: text.HLines) -> tuple[Shown, ...]:
        """H-weaken: A times some checks of the input."""
        why = f"by H-weaken, {self.used(c.used)} = 1 for this input"
        return (Shown("0", self.op(before), "", self.op(c.start), why),) if c.used else ()


RULES = {
    text.HInit: "H-init",
    text.HMeas: "H-meas",
    text.HGate: "H-gate",
    text.HPauli: "H-pauli",
    text.HAbort: "H-abort",
    text.HSkip: "H-skip",
    text.HSeq: "H-seq",
    text.HIf: "H-if",
}
NAMES = {
    text.Init: "H-init",
    text.Meas: "H-meas",
    text.Gate: "H-gate",
    text.Pauli: "H-gate",
    text.Fix: "H-pauli",
    text.Either: "H-if",
    text.Abort: "H-abort",
}
"""The rules, and those that belong to the commands inside of H-seq."""


def also(says: str, condition: str, value: bool) -> str:
    """An assertion where in addition this condition has this value."""
    two = says.startswith("if ")
    more = ", " if " where " in says and not two else " where "
    return f"{f'({says})' if two else says}{more}{condition} = {int(value)}"


def leaves(
    t: text.Tree, when: tuple[text.Known, ...]
) -> Iterator[tuple[text.Tree, tuple[text.Known, ...]]]:
    """All cases of a proof, with what is known in each of them."""
    if isinstance(t, text.HCases):
        for value, part in ((True, t.yes), (False, t.no)):
            yield from leaves(part, (text.Known(t.of, value), *when))
    else:
        yield t, when


def _word(p: text.Op) -> algebra.Word:
    return algebra.Word(p.a, p.x, p.z)


def _op(p: algebra.Word) -> text.Op:
    return text.Op(p.a, p.x, p.z)


def _assertion(a: text.Assertion) -> algebra.Assertion:
    if isinstance(a, text.Is):
        return algebra.Is(_word(a.op), a.sign)
    if isinstance(a, text.Cases):
        return algebra.split(a.of, _assertion(a.yes), _assertion(a.no))
    return algebra.ANY if isinstance(a, text.Anything) else algebra.Fail("")


# The whole proof


CHECKS = "The checks of the result are 1", "The checks of the result have the signs of its type"
BEFORE = "The lines with before: measure these checks. This gives the bits, and the state stays the same."


@dataclass(frozen=True)
class Section:
    """A flow, or something else with a title, and its proof."""

    title: str
    parts: tuple[Part, ...]


def proved(name: str, made: Sequence[Meaning], flows: Sequence[tuple[str, str]], number: str,
           proof: text.Proof, goals: Mapping[str, rules.Goal]) -> Iterator[Section]:  # fmt: skip
    """All proofs of a text that was checked. `flows` are the two sides of each line of the specification."""
    ones = [c for c in made[0].wanted if c.sign is None]
    every = [*flows, *(("1", c.name) for c in made[0].wanted)]
    views = [View(name, m) for m in made]
    some: list[tuple[str, Iterator[Part]]] = []
    if made[0].begin:
        yield Section("The bits that go in are the values of checks", (BEFORE,))
    if isinstance(proof, text.RecursiveProof):
        for t, (a, b) in zip(proof.theorems, every, strict=True):
            some.append((f"flow{t.k}", _turn(views, t, goals[f"flow{t.k}"], number, a, b)))
    elif isinstance(proof, text.SharedProof):
        yield from _shared(views[0], proof, goals, flows, every[len(flows) :], len(ones))
        return
    else:
        lines = {t.name: t.steps for t in proof.theorems if isinstance(t, text.Lines)}
        flow = {t.name: t for t in proof.theorems if isinstance(t, text.Flow)}
        for which, (a, b) in zip([*proof.flows, *proof.checks, *proof.signs], every, strict=True):
            parts = views[0].flow(a, b, lines, flow[which].proof, goals[which])
            some.append((which, parts))
    for (_, parts), (a, b) in zip(some[: len(flows)], flows):
        yield Section(f"{a} ↦ {b}", tuple(parts))
    yield from _checks([tuple(parts) for _, parts in some[len(flows) :]], len(ones))
    if isinstance(proof, text.ProgramProof):
        certain = [t for t in proof.theorems if isinstance(t, text.Certain)]
        if certain:
            yield Section("These results are certain", tuple(map(views[0].always, certain)))


def _checks(proofs: Sequence[tuple[Part, ...]], ones: int) -> Iterator[Section]:
    """The proofs for the checks of the result. The first ones are for those that are 1."""
    for title, some in zip(CHECKS, (proofs[:ones], proofs[ones:])):
        if some:
            yield Section(title, tuple(p for parts in some for p in parts))


def _shared(view: View, proof: text.SharedProof, goals: Mapping[str, rules.Goal],
            flows: Sequence[tuple[str, str]], checks: Sequence[tuple[str, str]], ones: int) -> Iterator[Section]:  # fmt: skip
    """Lines that go through the circuit together: what follows, without steps."""
    rows = {name: text.HShort(r.before, u) for name, r, u in zip(goals, proof.rows, proof.used)}
    names = sorted(goals, key=lambda name: not name.startswith("flow"))
    found = [
        next(view.flow(a, b, {}, rows[name], goals[name]))
        for name, (a, b) in zip(names, [*flows, *checks], strict=True)
    ]
    how = f"The lines go through the circuit together, {text.GROUP} at once. .line(i) shows the steps of one."
    yield Section("The specification", (how, *found[: len(flows)]))
    yield from _checks([(part,) for part in found[len(flows) :]], ones)


def alone(name: str, made: Meaning, proof: text.SharedProof, goals: Mapping[str, rules.Goal],
          number: int, flow: tuple[str, str], d: search.Derivation) -> Section:  # fmt: skip
    """The steps of one line of the specification that goes through the circuit with others. They are checked here.

    Raises:
        Refused: If they do not prove what Lean has proved in one step.
    """
    steps = text.forms(len(made.qubits)).steps.read(search.lines(made, d.steps, made.free))
    which, goal = [*goals].index(f"flow{number + 1}"), goals[f"flow{number + 1}"]
    own = text.HLines("own", proof.rows[which].before, proof.used[which])
    checker = rules.Checker(proof)
    checker.lines["own"] = text.Lines("own", steps)
    checker.tree(own, goal)
    a, b = flow
    return Section(f"{a} ↦ {b}", tuple(View(name, made).flow(a, b, {"own": steps}, own, goal)))


def _turn(
    views: Sequence[View], t: text.Turn, goal: rules.Goal, number: str, a: str, b: str
) -> Iterator[Part]:
    """H-rec: the lines for 0, and those for one turn."""
    zero, more = views
    yield f"for {number} = 0:"
    yield tuple(zero.rows(t.base, zero.made.rows, 0, goal.after))
    yield f"for {number} + 1, if it is right for {number}:"
    again = text.Step("", text.HSkip(text.Is(goal.before, 0)))
    last = more.made.rows[-1]
    steps = [*t.first, again]
    if not isinstance(last, Line):
        sides = (*t.more, again), t.rest
        yes, no = sides if _itself(last.yes) else sides[::-1]
        steps[-1] = text.Step(
            "", text.HIf(t.middle, t.on if _itself(last.yes) else text.Negated(t.on), yes, no)
        )
    yield tuple(more.rows(steps, more.made.rows, 0, goal.after))
    yield f"∴  {{ {a} }} {zero.name} {{ {b} }}   by H-rec"


def _itself(rows: Sequence[Row]) -> bool:
    return bool(rows) and isinstance(rows[-1], Line) and rows[-1].commands == (Again(),)


def tried(name: str, made: Meaning, d: search.Derivation) -> tuple[Shown, ...]:
    """The lines of a derivation that is not complete, from the one that cannot be right."""
    n = len(made.qubits)

    def known(steps: Sequence[search.Step]) -> tuple[search.Step, ...]:
        """Without the commands of the line in which the program calls itself: H-rec has no name for them."""
        found = []
        for s in steps:
            row = s.row
            if isinstance(row, Line) and _itself([row]):
                row = replace(row, commands=())
            found.append(replace(s, row=row, yes=known(s.yes), no=known(s.no)))
        return tuple(found)

    steps = text.forms(n).steps.read(search.lines(made, known(d.steps), made.free))
    rows = tuple(View(name, made).rows(steps, made.rows, made.free, _back(d.end)))
    why = f"✗ {d.wrong}"
    if d.place is None:
        needs = made.shown(d.steps[0].before if d.steps else d.end)
        return Shown("0", made.words(d.before), "", needs, why), *rows
    k = next(k for k, r in enumerate(rows) if r.row is d.place)
    return replace(rows[k], before="?", by=why), *rows[k + 1 :]


def _back(a: algebra.Assertion) -> text.Assertion:
    """The same assertion, as `_proof_text` has it."""
    if isinstance(a, algebra.Is):
        return text.Is(_op(a.word), a.sign)
    if isinstance(a, algebra.Cases):
        return text.Cases(a.of, _back(a.yes), _back(a.no))
    return text.Anything() if a == algebra.ANY else text.Fail()


def compare(
    proof: text.Proof, goals: Mapping[str, rules.Goal],
    made: Sequence[Meaning], flows: Sequence[tuple[algebra.Word, algebra.Assertion]],
) -> None:  # fmt: skip
    """Whether a proof that was read from a text is about this program, with these names, and this specification.

    Raises:
        Refused: If not.
    """
    zero, n = made[0], len(made[0].qubits)
    same = [View("", m) for m in made]

    def ask(right: bool, what: str) -> None:
        if not right:
            raise rules.Refused(f"the text for Lean has {what}")

    def circuit(rows: Sequence[Row], first: int = 0) -> object:
        return text.forms(n).circuit.read(statement.circuit(rows, first, n))

    def notes(view: View, steps: Sequence[text.Step], rows: Sequence[Row]) -> None:
        ask(len(steps) == len(rows), "other lines")
        for s, row in zip(steps, rows):
            ask(s.note == f"{{ {view.holds(s.rule.before)} }}  {row.text}", "another comment")
            if isinstance(s.rule, text.HIf) and not isinstance(row, Line):
                notes(view, s.rule.yes, row.yes)
                notes(view, s.rule.no, row.no)

    for k, (own_name, c) in enumerate(zero.codes.items(), 1):
        s = c.sheet
        some = (tuple(map(_op, x)) for x in (s.checks, s.X, s.Z))
        ask(text.CodeRows(own_name, k, s.name, s.n, *some) in proof.codes, "another code")
    ask(len(proof.codes) == len(zero.codes), "another code")
    ask({r.number: r.name for r in proof.results} == _compiled.names(zero), "other names")
    ask(isinstance(proof, text.RecursiveProof) == (len(made) == 2), "another circuit")
    if isinstance(proof, text.RecursiveProof):
        first, holds, more, rest = turned(made[1].rows, made[1].rows[-1])
        N = size(commands(first))
        ask(circuit(zero.rows) == proof.zero and circuit(first) == proof.first, "another circuit")
        ask(circuit(more, N) == proof.more and circuit(rest, N) == proof.rest, "another circuit")
        ask(text.condition.read(statement.condition(holds, N)) == proof.on, "another circuit")
        for t in proof.theorems:
            for view, steps, rows in ((same[0], t.base, zero.rows), (same[1], t.first, first)):
                notes(view, steps, rows)
            notes(same[1], t.more, more)
            notes(same[1], t.rest, rest)
        names = [f"flow{k + 1}" for k in range(len(goals))]
    else:
        ask(circuit(zero.own, zero.known) == proof.circuit, "another circuit")
        lines = _compiled.without_time(zero)
        ask(list(proof.reads) == lines, "another circuit")
        for each in proof.theorems if isinstance(proof, text.ProgramProof) else ():
            if isinstance(each, text.Lines):
                notes(same[0], each.steps, zero.rows)
        ask(
            [_back(algebra.Is(p)) for _, p in zero.given] == [text.Is(p, 0) for p in proof.given],
            "other checks",
        )
        if isinstance(proof, text.ProgramProof):
            names = [*proof.flows, *proof.checks, *proof.signs]
        else:
            names = sorted(goals, key=lambda name: not name.startswith("flow"))
    ask((list(proof.ins), list(proof.outs)) == statement.named(zero), "other names")
    ask(proof.known == zero.known, "other bits that go in")
    every = [*flows, *((algebra.Word(), c.after) for c in zero.wanted)]
    ask(len(every) == len(names), "another specification")
    for which, (a, b) in zip(names, every):
        goal = goals[which]
        ask(_word(goal.before) == a and rules.same(goal.after, _back(b)), "another specification")


# How it is laid out


def plain(part: Part) -> str:
    """For a terminal: one line for each command, or, if this is too wide, one below the other."""
    if isinstance(part, str):
        return part
    rows = []
    for r in part:
        before, after = (f"{{ {x} }}" if x else "" for x in (r.before, r.after))
        room = "  " * r.depth
        rows.append((r.number, room + before, room + r.command, after, r.by))
    wide = [max(map(len, column)) for column in zip(*rows)]
    if sum(wide) + 11 > WIDTH:
        return "\n".join(_stacked(part, wide[0]))
    lines = ("   ".join(f"{x:<{w}}" for x, w in zip(row[1:], wide[1:])) for row in rows)
    return "\n".join(f"{r.number:<{wide[0]}}  {line}".rstrip() for r, line in zip(part, lines))


def _stacked(part: Sequence[Shown], n: int) -> Iterator[str]:
    wide = max(len(r.command) + 2 * r.depth for r in part)
    ends: list[tuple[int, str]] = []  # what holds after the last line of every branch that is open

    def close(depth: int) -> Iterator[str]:
        while ends and ends[-1][0] >= depth:
            own, after = ends.pop()
            yield from _broken(f"{'':<{n + 2}}{'  ' * own}", f"{{ {after} }}")

    for r in part:
        yield from close(r.depth + 1)
        if ends and ends[-1][0] == r.depth and r.number:
            if {*ends[-1][1].split(" ∧ ")} <= {*r.before.split(" ∧ ")}:
                ends.pop()  # the next line says the same
            else:
                yield from close(r.depth)
        room = f"{'':<{n + 2}}{'  ' * r.depth}"
        if r.number:
            yield from _broken(f"{r.number:<{n}}  {'  ' * r.depth}", f"{{ {r.before} }}")
            ends.append((r.depth, r.after))
        command = f"{r.command:<{wide - 2 * r.depth}}   " if r.command else ""
        yield f"{room}    {command}{r.by}".rstrip()
    yield from close(0)


def _broken(front: str, line: str) -> Iterator[str]:
    """The line, broken between two operators or before an else if it is too long."""
    wide = WIDTH - len(front)
    marked = line.replace("·", "· ").replace(" else ", "  else ")
    rows = textwrap.wrap(marked, wide, break_long_words=False) if len(line) > wide else [line]
    for i, row in enumerate(rows):
        yield (front if not i else " " * (len(front) + 2)) + row.replace("· ", "·")


# For `scalerqec.language.view`

_LINES = re.compile(r", lines? (?:[\d.]|else)+(?: (?:to|and) (?:[\d.]|else)+)?")


def steps(rows: Sequence[Shown], front: str = "") -> tuple[views.Line, ...]:
    """The rows as lines, each with those of its body. `front` stands before their numbers."""
    out, over = list[views.Line](), min((r.depth for r in rows if r.number), default=0)
    at = [i for i, r in enumerate(rows) if r.number and r.depth == over]
    for i, j in zip(at, [*at[1:], len(rows)]):
        r, other = rows[i], i > 0 and rows[i - 1].command == "} else {"
        parts = r.before, r.command.removesuffix(" {"), r.after
        by, under = _LINES.sub(views.LINES, r.by, count=1), steps(rows[i + 1 : j], front)
        out.append(views.triple(f"{front}{r.number}", parts, by, under, "else" * other))
    return tuple(out)


def last(
    text: str, number: str = "∴", under: tuple[views.Line, ...] = (), uses: tuple[str, ...] = ()
) -> views.Line:
    """``∴  { A } program { B }   by H-seq, lines 1 to 2`` as a line, with the lines of the program in its body."""
    says, _, by = text.removeprefix("∴").strip().partition("   by ")
    return views.Line(
        number, (views.Row(says, f"by {_LINES.sub(views.LINES, by, count=1)}"),), uses, under
    )


def tree(sections: Iterable[Section], checks: Mapping[str, str]) -> Tree:
    """All lines of the proof of a program. `checks` has the checks of the input: the operator, and the name of each."""
    lines, names, notes = list[views.Line](), {**checks}, list[str]()
    for s in sections:
        under, sides = list[views.Line](), s.title.split(" ↦ ")
        for part in s.parts:
            number = str(len(lines) + 1)
            if not isinstance(part, str):  # the lines of a case belong to the sentence before them
                case = under.pop() if under else None
                own = steps(part, f"{case.number if case else number}.")
                under += [replace(case, under=own)] if case else own
            elif "   by " in part:
                lines.append(last(part, number, tuple(under)))
                under = []
            elif part.startswith("that is "):
                for says, name in zip(part.removeprefix("that is ").split(" ↦ "), sides):
                    names |= {} if says in ("1", name, *names) else {says: name}
            elif s.title in ("The specification", *CHECKS):
                notes.append(part)
            else:
                says, *by = re.split(r"[,:] (?=by H-)", part, maxsplit=1)
                row = views.Row(says, *by)
                under.append(views.Line(f"{number}.{len(under) + 1}", (row,)))
    return Tree("", tuple(lines), {}, names, tuple(notes))


def cells(part: Part, color: Callable[[str], str]) -> str:
    """For a page: a table, with a row for each line."""
    if isinstance(part, str):
        return f"<pre>{color(part)}</pre>"

    def cell(text: str, depth: int = 0) -> str:
        """Notebooks write the cells of a table at the right, if the cell itself does not say left."""
        indent = f";padding-left:{2 * depth}ch" if depth else ""
        return f'<td style="text-align:left{indent}">{text}</td>'

    out = []
    for r in part:
        sides = [color(f"{{ {x} }}") if x else "" for x in (r.before, r.after)]
        row = [
            cell(r.number),
            cell(sides[0], r.depth),
            cell(color(r.command), r.depth),
            cell(sides[1]),
            cell(color(r.by)),
        ]
        out.append(f"<tr>{''.join(row)}</tr>")
    return f"<table>{''.join(out)}</table>"


def written(sections: Iterable[Section]) -> str:
    """The plain text."""
    return "\n\n".join(
        textwrap.indent("\n".join([s.title, *map(plain, s.parts)]), "  ") for s in sections
    )


def latex(sections: Iterable[Section]) -> str:
    """For a paper: each sentence in a line of its own, and the lines of a derivation as an array."""
    out = []
    for s in sections:
        for p in (s.title, *s.parts):
            if isinstance(p, str):
                out.append(f"\\[ {tex(p)} \\]")
                continue
            rows = []
            for r in p:
                before, after = (tex(f"{{ {x} }}") if x else "" for x in (r.before, r.after))
                room = "\\quad " * r.depth
                rows.append(
                    " & ".join([r.number, room + before, room + tex(r.command), after, tex(r.by)])
                )
            out.append("\\[\\begin{array}{rllll}\n" + " \\\\\n".join(rows) + "\n\\end{array}\\]")
    return "\n".join(out)


__all__ = [
    "Part",
    "Section",
    "Shown",
    "View",
    "cells",
    "compare",
    "last",
    "latex",
    "plain",
    "proved",
    "steps",
    "tree",
    "tried",
    "written",
]
