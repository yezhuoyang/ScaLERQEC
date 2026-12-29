"""A memory experiment with any number of rounds: its proof has an invariant, and it is as long as the proof for one round.

.. code-block:: text

    q ← start(x) ; repeat n { q, s[r] ← round(q) } ; L, c ← read out(q)

    after k rounds:   Z̄(q) = (−1)^x   and   S[i](q) = (−1)^s[k − 1, i]

The preparation makes this true, every round keeps it, and the last measurements read it. So there is one proof for each of these three
parts, and the rule H-loop, ``LogicalQ/Memory.lean``, does the rest for every ``n ≥ 1``.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, replace
from functools import cached_property
from typing import TYPE_CHECKING, Any

from ..language.shown import Text, listed
from ._algebra import Condition, Not, Sum
from ._check import Refused
from ._compiled import names, with_time
from ._meaning import Block, Command, Decide, Pauli, Plus, Tick, commands, size
from ._program import Program, Proof
from ._recorded import instead
from ._statement import body, column, named, quoted, written
from ._syntax import Flow
from ._view import Section

if TYPE_CHECKING:
    from ._meaning import Meaning

_END = "\n#print axioms meets\nend LogicalQ.Checked\n"
_OPEN = "namespace LogicalQ.Checked\n"
GUARD = 2
"""For so many rounds Lean prints the program and its specification, and compares them with those that people get."""

TOGETHER = 60
"""So many commands of a time step stand in one part of the text."""

_TIME = """

/-- The same commands in time: `none` ends a time step -/
def time : List (Option (Circuit {n})) := {rows}
"""
_MEMORY = """
/-- The three parts, the logical qubits, the checks of the basis, and those that are compared from round to round -/
def memory : Memory {n} where
  start := Start.program
  round := Round.program
  finish := End.program
  X := {X}
  logical := {logical}
  basis := {basis}
  compared := {compared}
  startTime := Start.time
  roundTime := Round.time
  finishTime := End.time
  between := {between}

/-- The invariant is true after the preparation, every round keeps it, and the last measurements read it. -/
theorem begins : memory.start.Meets memory.begins := Start.meets.mono (by decide +kernel)
theorem keeps : memory.round.Meets memory.keeps := Round.meets.mono (by decide +kernel)
theorem ends : memory.finish.Meets memory.ends := End.meets.mono (by decide +kernel)

-- For two rounds, Lean prints the circuit with its time steps, its names and the specification. They are those that people get.
#guard memory.reads {guard} [{names}] {circuit}
#guard (memory.program {guard}).names [{names}] {ins} {outs} {known}
#guard (memory.program {guard}).says (memory.spec {guard}) = {says}

/-- **The memory with `n` rounds meets its specification, for every `n ≥ 1`.** -/
theorem meets (n : ℕ) (one : 0 < n) : (memory.program n).Meets (memory.spec n) :=
  Memory.meets begins keeps ends (by decide +kernel) one
/-- The time steps, one after the other, are the circuit. -/
theorem steps (n : ℕ) : (memory.steps n).flatMap Circuit.flat = (memory.program n).circuit.flat :=
  Memory.steps_right (by decide +kernel) n

#print axioms meets
#print axioms steps
end LogicalQ.Checked
"""


@dataclass(frozen=True)
class Parts:
    """What a memory is made of.

    Attributes:
        start: The preparation, with the bits that go into the code.
        round: One round, for a block about whose checks nothing is known.
        finish: The last measurements.
        X: Whether the logical operator is X̄, and not Z̄.
        every: Whether the results of all checks are compared from round to round, and not only those of the basis.
        between: Whether the ancillas are prepared for the next round in a time step of its own.
        rounds: The name of the number of rounds.
    """

    start: Program
    round: Program
    finish: Program
    X: bool
    every: bool
    between: bool
    rounds: str = "n"

    def at(self, numbers: Mapping[str, int]) -> tuple[Program, Program, Program]:
        """The three parts for this size, all with the qubits of the round, where the preparation puts the block."""
        start, round_, finish = (
            p._with({k: v for k, v in numbers.items() if k != self.rounds})
            for p in (self.start, self.round, self.finish)
        )
        every = round_.cases[0].qubits
        (block,) = (v for v in start.cases[0].outputs.values() if isinstance(v, Block))
        for p in (start, round_, finish):
            (own,) = p.cases
            if p is not start and block != (*range(len(block)),):
                own = own.moved([*block, *range(len(block), len(own.qubits))])
            p.__dict__["cases"] = (replace(own, qubits=[*own.qubits, *every[len(own.qubits) :]]),)
        return start, round_, finish


class Memory(Program):
    """A memory experiment. It is a program like all others, and its proof knows its parts."""

    def __init__(
        self,
        definition: Any,
        library: Mapping[str, Any] | None = None,
        numbers: Mapping[str, int] | None = None,
        *,
        parts: Parts | None = None,
    ) -> None:
        super().__init__(definition, library, numbers)
        self.parts = parts

    def _with(self, numbers: dict[str, int]) -> Memory:
        made = Memory(self.definition, self.library, numbers, parts=self.parts)
        made.ended = self.ended
        return made

    def _change(self, **parts: Any) -> None:
        super()._change(**parts)
        self.parts = None  # it is another program now

    @cached_property
    def found(self) -> Proof:
        """The proof with an invariant. If one of the parts has no proof, then the one for this number of rounds alone."""
        if self.parts and self.missing in ([], [self.parts.rounds]):
            proof = RoundsProof(self, self.parts)
            if self.missing or not proof._open:
                return proof
        return Proof(self)

    @property
    def _any(self) -> bool:
        """Whether only the number of rounds is open."""
        return self.parts is not None and self.missing == [self.parts.rounds]

    @property
    def _each(self) -> bool:
        return not self._any and super()._each

    @property
    def _status(self) -> str:
        if self.parts and self._each:
            some = ", ".join(f"{k}=3" for k in self.missing if k != self.parts.rounds)
            open_ = listed([k for k in self.missing if k != self.parts.rounds])
            return f"each {open_} has a proof of its own, for every {self.parts.rounds} ≥ 1, such as {self.title}({some}).proof"
        return super()._status

    def rounds(self, n: int) -> Program:
        """This experiment with n rounds."""
        assert self.parts
        return self._with({**self.numbers, self.parts.rounds: n})

    @cached_property
    def results(self) -> tuple[str, ...]:
        return self.rounds(GUARD).results if self._any else super().results


class RoundsProof(Proof):
    """The proof of a memory for every number of rounds, with an invariant."""

    def __init__(self, of: Memory, parts: Parts) -> None:
        super().__init__(of)
        self.parts = parts

    @cached_property
    def pieces(self) -> tuple[Program, Program, Program]:
        """The preparation, one round, and the last measurements."""
        return self.parts.at(self.of.numbers)

    @property
    def _open(self) -> str:
        if self.of.numbers.get(self.parts.rounds) == 0:
            return "a memory has one round or more"
        if any(_ticks(c) for p in self.pieces for c in commands(p.cases[0].timed)):
            return "a time step ends within a decision"
        return next((f"{p.name}: {why}" for p in self.pieces if (why := p.found._open)), "")

    @property
    def closed(self) -> str:
        return next((why for p in self.pieces if (why := p.found.closed)), "")

    @cached_property
    def wrong(self) -> None:
        return None

    @cached_property
    def instead(self) -> str:
        return instead(self.of._with(self._sizes))

    @property
    def _sizes(self) -> dict[str, int]:
        return {k: v for k, v in self.of.numbers.items() if k != self.parts.rounds}

    @property
    def assumed(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys(a for p in self.pieces for a in p.found.assumed))

    @cached_property
    def empty(self) -> bool:
        return any(p.found.empty for p in self.pieces)

    @property
    def theorems(self) -> int:
        return 2

    @property
    def certain(self) -> list[Any]:
        return [c for p in self.pieces for c in p.found.certain]

    @property
    def size(self) -> int:
        """That of the largest part, whatever the number of rounds is."""
        return max(len(p.cases[0].qubits) * len(p.instances) for p in self.pieces)

    # The text for Lean

    @cached_property
    def _checks(self) -> tuple[list[int], list[int], list[int]]:
        """The checks of the basis in the order of their last values, those that are known at the beginning, and those that are compared from round to round."""
        start, round_, finish = self.pieces
        known = [_number(f.after) for f in start.instances if _is_check(f.after)]
        basis = [_number(f.before) for f in finish.instances if _is_check(f.before)]
        many = sum(_is_check(f.before) for f in round_.instances)
        return basis, known, [*range(many)] if self.parts.every else basis

    @cached_property
    def _logical(self) -> int | None:
        """How many logical qubits there are. None for one without a number."""
        found = [f for f in self.pieces[0].instances if not _is_check(f.after)]
        return len(found) if "[" in str(found[0].after) else None

    @cached_property
    def _written(self) -> Text:
        heads, parts = [], []
        for name, p in zip(("Start", "Round", "End"), self.pieces, strict=True):
            head, own = p.found._written.text.split(_OPEN, 1)
            heads += re.findall(r"^import .*$", head, re.MULTILINE)
            assert own.endswith(_END)
            own = own[: -len(_END)].replace("open Circuit\n", "", 1).rstrip()
            made = p.cases[0]
            time = _TIME.format(n=len(made.qubits), rows=column(_time(made)))
            parts.append(f"namespace {name}\n{own}{time}end {name}\n")
        two: Meaning = (some := self.of.rounds(GUARD)).cases[0]  # type: ignore[attr-defined]
        basis, begins, compared = self._checks
        ins, outs = (f"[{', '.join(map(quoted, side))}]" for side in named(two))
        memory = _MEMORY.format(
            n=len(two.qubits),
            X=str(self.parts.X).lower(),
            logical="[none]"
            if self._logical is None
            else f"[{', '.join(f'some {i}' for i in range(self._logical))}]",
            basis=f"{basis}\n  known := {begins}" * (begins != basis) or basis,
            compared=compared,
            guard=GUARD,
            names=", ".join(f"({i}, {quoted(name)})" for i, name in names(two).items()),
            circuit=column(map(quoted, with_time(two))),
            between=str(self.parts.between).lower(),
            known=two.known,
            ins=ins,
            outs=outs,
            says=column(
                quoted(str(Flow(written(f.before, two.inputs), written(f.after, two.outputs))))
                for f in some.instances
            ),
        )
        first = "\n".join(dict.fromkeys(["import LogicalQ.Memory", *heads]))
        return Text(
            f"{first}\nset_option maxRecDepth 100000\n{_OPEN}open Circuit\n/-! {self._title} -/\n\n"
            + "\n".join(parts)
            + memory
        )

    @property
    def _title(self) -> str:
        own = [f"{k} = {v}" for k, v in self._sizes.items()]
        name = f"{self.of.title}({', '.join([*own, self.parts.rounds])})"
        return f"{name}, for every {self.parts.rounds} ≥ 1\n{self.of.definition.named().tall}"

    # The second checker

    @property
    def again(self) -> str:
        """Checks each part once more, and that the program with this number of rounds is made of them."""
        if self._open:
            return ""
        for p in self.pieces:
            if why := p.found.again:
                return f"{p.name}: {why}"
        n = self.of.numbers.get(self.parts.rounds, GUARD)
        try:
            self._same(self.of.rounds(n).cases[0], n)  # type: ignore[attr-defined]
        except Refused as error:
            return str(error)
        return ""

    def _same(self, whole: Meaning, n: int) -> None:
        """Whether the program with n rounds has exactly the commands and the time steps of its parts."""
        start, round_, finish = (p.cases[0] for p in self.pieces)
        own = [commands(m.timed) for m in (start, round_, finish)]
        begin, one = start.known + size(own[0]), size(own[1])
        parts = [*own[0]]
        for r in range(n):
            parts += [Tick()] * (self.parts.between and r > 0)
            parts += [_later(c, begin + r * one) for c in own[1]]
        parts += [_later(c, begin + n * one) for c in own[2]]
        if parts != [*commands(whole.timed)]:
            raise Refused(f"{self.of.name} is not made of its parts")
        if [len(whole.qubits), whole.known] != [len(round_.qubits), start.known]:
            raise Refused(f"{self.of.name} has other qubits than one round")

    # What people read

    @property
    def _numbers(self) -> str:
        own = [f"{k} = {v}" for k, v in self._sizes.items()]
        return f" for {listed([*own, f'every {self.parts.rounds} ≥ 1'])}"

    @cached_property
    def sections(self) -> tuple[Section, ...]:
        if self._open:
            return Proof(self.of).sections
        start, round_, finish = self.pieces
        found = [Section("The invariant", (self.invariant,)), Section("H-loop", (self._steps,))]
        for p in (start, round_, finish):
            found += [replace(s, title=f"{p.title}: {s.title}") for s in p.found.sections]
        return tuple(found)

    @property
    def invariant(self) -> str:
        """What holds after every round."""
        bar, x = self._bar
        return (
            f"After k rounds, {bar}(q) = (−1)^{x}, and S[i](q) = (−1)^s[k − 1, i] for every check i"
        )

    @property
    def _bar(self) -> tuple[str, str]:
        letter, some = "X̄" if self.parts.X else "Z̄", "" if self._logical is None else "[j]"
        return letter + some, f"x{some}"

    @property
    def _steps(self) -> str:
        """The derivation: one line for each promise of a part, and then what follows."""
        bar, x = self._bar
        start, round_, finish = (p.title for p in self.pieces)
        n, L = self.parts.rounds, x.replace("x", "L")
        basis, begins, _ = self._checks
        those = "of the basis" if begins == basis else "that are known"
        whole = f"{self.of.title}({n})"
        rows = [
            ("1", f"{{ (−1)^{x} }}", start, f"{{ {bar}(q) }}", ""),
            ("2", "{ 1 }", start, "{ S[i](q) }", f"for the checks i {those}"),
            ("3", f"{{ {bar}(q) }}", round_, f"{{ {bar}(q) }}", ""),
            ("4", "{ S[i](q) }", round_, "{ (−1)^s[i] }", "and then S[i](q) = (−1)^s[i]"),
            ("5", f"{{ {bar}(q) }}", finish, f"{{ (−1)^{L} }}", ""),
            ("6", "{ S[i](q) }", finish, "{ (−1)^c[j] }", "for the check i number j of the basis"),
            ("∴", f"{{ (−1)^{x} }}", whole, f"{{ (−1)^{L} }}", "by H-loop, lines 1, 3, 5"),
            ("∴", "{ 1 }", whole, "{ (−1)^s[0, i] }", "by H-loop, lines 2, 4"),
            ("∴", "{ 1 }", whole, "{ (−1)^(s[r − 1, i] ⊕ s[r, i]) }", "by H-loop, line 4"),
            ("∴", "{ 1 }", whole, f"{{ (−1)^(s[{n} − 1, i] ⊕ c[j]) }}", "by H-loop, lines 4, 6"),
        ]
        wide = [max(len(row[k]) for row in rows) for k in range(4)]
        return "\n".join(
            "  ".join(text.ljust(w) for text, w in zip(row, wide)) + f"  {row[4]}".rstrip()
            for row in rows
        )

    def line(self, number: int = 0) -> Text:
        """The derivation of one line for this number of rounds, without the invariant."""
        return Proof(self.of).line(number)


def _ticks(c: Command) -> bool:
    """Whether a time step ends inside of a decision."""
    return isinstance(c, Decide) and any(isinstance(x, Tick) or _ticks(x) for x in (*c.yes, *c.no))


def _time(made: Meaning) -> Iterator[str]:
    """The commands and the ticks of a part, for Lean."""
    first, some, n = made.known, list[Command](), len(made.qubits)
    for c in (*commands(made.timed), None):
        if some and (c is None or isinstance(c, Tick) or len(some) >= TOGETHER):
            yield f"some ({body(some, first, n)})"
            first, some = first + size(some), []
        if isinstance(c, Tick):
            yield "none"
        elif c is not None:
            some += c.parts if isinstance(c, Plus) else [c]


def _is_check(e: object) -> bool:
    return bool(re.match(r"S\[", str(e)))


def _number(e: object) -> int:
    found = re.match(r"S\[(\d+)\]", str(e))
    assert found
    return int(found[1])


def _moved(e: Condition, by: int) -> Condition:
    if isinstance(e, Sum):
        return Sum(e.of << by)
    if isinstance(e, Not):
        return Not(_moved(e.of, by))
    return replace(e, left=_moved(e.left, by), right=_moved(e.right, by))


def _later(c: Command, by: int) -> Command:
    """The same command, if there are so many more results before it."""
    if isinstance(c, Pauli):
        return replace(c, condition=_moved(c.condition, by))
    if isinstance(c, Decide):
        yes, no = (tuple(_later(x, by) for x in body) for body in (c.yes, c.no))
        return Decide(_moved(c.condition, by), yes, no)
    return c
