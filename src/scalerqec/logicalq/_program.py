"""Programs with a specification, and what they say about themselves."""

from __future__ import annotations

import html
import inspect
import re
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from functools import cache as cached
from functools import cached_property
from typing import Any, cast, overload

import numpy as np

from ..language import hoare
from ..language.checked import Checked, Numbered, Unproved
from ..language.forms import Unread
from ..language.python import Function, quietly
from ..language.python_back import compare as there_and_back
from ..language.shown import Text, listed, many, page, pieces, spans, with_comment
from ..language.source import NOWHERE, LanguageError, here
from ..language.view import Tree
from . import _algebra as algebra
from . import _by_hand as by_hand
from . import _proof as proof_
from . import _proof_text as proof_text
from ._algebra import FALSE, Assertion, Condition, Crossings, Is, Word, negated, xor
from ._built import Builder, used
from ._check import Goal, Refused, check
from ._code import Code
from ._compiled import Compiled, compiled
from ._counted import Bound, bounds, shown
from ._counted import lean as counted
from ._course import Counterexample, holds, search
from ._lean import Proved
from ._meaning import (
    Bits,
    Block,
    Lost,
    Meaning,
    checks,
    choices,
    meaning,
    pauli,
    recursion,
    settled,
    signed,
)
from ._noise import Noise
from ._python.back import CodeNormal, LogicalNormal, NoiseNormal
from ._python.codes import CodeReader
from ._python.expressions import again
from ._python.noise_text import in_python
from ._python.noises import NoiseReader
from ._python.programs import ProgramReader
from ._recorded import instead
from ._repeat import Repeated
from ._review import review
from ._syntax import LIMITS, CodeDef, Def, Flow, Match, claims, parse
from ._trial import Trial
from ._view import Part, Section, alone, cells, compare, latex, proved, tree, tried, written
from .library import LIBRARY

MEANS = """
For every state ψ with S·ψ = ψ for all checks S of the blocks that go in,
and for every course of events, with the results t, in which the program does K to the state:

    S·K·ψ = K·ψ           for all checks S of the blocks that come out
    B(t)·K·ψ = K·A·ψ      for every line A ↦ B"""

WITH_BITS = (
    """
For all bits that go in, for every state ψ with S·ψ = ψ for all checks S of the blocks that go in,
and for every course of events, in which the program does K to the state. The bits that go in and
the results are t:""",
    MEANS.split(":", 1)[1],
)
"""The same, if bits go in."""

FEW_NUMBERS = 4
"""A program for every n is tried for so many numbers, if it is not proved: 0, 1, 2, ..."""


class Program(Builder, Numbered):
    """A program. Print it, or one of its parts: ``.spec``, ``.program``, ``.proof``.

    `program` reads one from a text. It can also be built step by step:

    .. code-block:: python

        t = Program("Teleport")
        a = t.input("a")
        b = t.zero("b")
        x = t.measure(X(a) * X(b), name="x")
        z = t.measure(Z(a), name="z")
        t.z(b, when=x)
        t.x(b, when=z)
        t.returns(b)
        t.ensures(X(a) >> X(b), Z(a) >> Z(b))

    Args:
        definition: The name of a program that is built, or a tree.
        library: Other programs that it uses, by name.
        numbers: Values of its parameters of the type ℕ. ``program(n=5)`` gives some of them later.
    """

    def __init__(
        self,
        definition: Def | str,
        library: Mapping[str, Any] | None = None,
        numbers: Mapping[str, int] | None = None,
    ) -> None:
        new = isinstance(definition, str)
        tree = (
            Def(definition, (), (), (), (), place=here())
            if isinstance(definition, str)
            else definition
        )
        self._set(tree, ended=not new)
        self.title, self.parameters = tree.name, tree.parameters
        self.library = {**LIBRARY, **_with_theirs(library or {}, tree), tree.name: self}
        self.numbers = dict(numbers or {})

    @property
    def means(self) -> str:
        """What the statement in Lean says, for people who read it for the first time."""
        return "".join(WITH_BITS) if self.cases[0].known else MEANS

    def prove(self, text: str) -> Checked:
        """A proof that a person or a machine has written: line by line as `proof` is printed, or in Lean.

        In our notation, every part begins with a line of the specification, and below it stand the lines of the program,
        with what holds before them: ``{ X(a) }  b ← |0⟩``. In Lean, the text has a theorem ``proof : Goal``, and `goal`
        prints what this is. If the proof is right, it is the `proof` from now on. If not, its status says what is wrong.

        Raises:
            LanguageError: If the text is in our notation, and cannot be read or is about another program.
        """
        if not by_hand.looks(text):
            return super().prove(text)
        found = Proof(self, text)
        if not found.missing:
            self.given = found
        return found

    @property
    def texts(self) -> dict[str, str]:
        """The texts of the program, and of the programs and codes that it uses, by name."""
        found, left = dict[str, str](), list[Any]([self])
        for x in left:  # it grows
            if x.title not in found:
                tree = x.definition
                found[x.title] = str(tree if isinstance(tree, (Def, CodeDef)) else x.program)
                left += [x.library[n] for n in sorted(used(tree)) if n in x.library]
        return found

    def _with(self, numbers: dict[str, int]) -> Program:
        made = Program(self.definition, self.library, numbers)
        made.ended = self.ended
        return made

    def copy(self) -> Program:
        """The same program. What is added to one of them is not added to the other."""
        return self._with(self.numbers)

    def _change(self, **parts: Any) -> None:
        made = {
            k: self.__dict__.pop(k)
            for k in (
                "cases",
                "instances",
                "flows",
                "bounds",
                "_lines",
                "results",
                "found",
                "given",
                "repeated",
            )
            if k in self.__dict__
        }
        if proof := made.get("found"):  # it stays the proof of what was there
            proof.of = self.copy()
            proof.of.__dict__.update(made)
        self.definition = replace(self.definition, **parts)
        self.parameters = self.definition.parameters

    def __eq__(self, other: object) -> bool:
        """Whether both have the same tree, the same numbers, and use the same programs and codes."""
        if not isinstance(other, Program):
            return NotImplemented
        return (self.definition, self.numbers) == (other.definition, other.numbers) and all(
            self.library.get(n) == other.library.get(n)
            for n in used(self.definition) - {self.title}
        )

    __hash__ = None  # type: ignore[assignment]

    @cached_property
    def cases(self) -> tuple[Meaning, ...]:
        """The lines, with numbers for qubits and results. A recursion without a value has two cases."""
        if not self.ended:
            raise LanguageError("the program has to say what it returns", self.definition.place)
        if not self.missing:
            try:
                return (meaning(self.definition, self.library, self.numbers),)
            except RecursionError:
                raise LanguageError(
                    f"{self.name} has too many programs or decisions inside of each other",
                    self.definition.place,
                ) from None
        if len(self.missing) == 1:
            return recursion(self.definition, self.library, self.numbers, self.missing[0])
        raise LanguageError(
            f"{self.name} needs values for {listed(self.missing)}: "
            f"{self.definition.name}({', '.join(f'{n}=...' for n in self.missing)})",
            self.definition.place,
        )

    @cached_property
    def instances(self) -> tuple[Flow, ...]:
        """The lines of the specification. One with a range is here a line for each number."""
        made, found = self.cases[0], list[Flow]()
        for flow in self.definition.flows:
            if not flow.over:
                found.append(flow)
                continue
            for r in flow.over:
                if r.name in {*made.inputs, *made.outputs}:
                    raise LanguageError(f"{r.name} is there already", r.place)
            for own in choices(flow.over, made.inputs):
                before, after = settled(flow.before, own), settled(flow.after, own)
                found.append(Flow(before, after, place=flow.place))
        return tuple(found)

    @cached_property
    def flows(self) -> tuple[tuple[Word, Assertion], ...]:
        """The specification: what is measured before, and what is then the same afterwards.

        If bits go in, they can change the sign of the left side. Then this is a part of the right side.
        """
        return tuple((before, signed(after, sign)) for before, after, sign in self._lines)

    @cached_property
    def _lines(self) -> tuple[tuple[Word, Word, Condition], ...]:
        """The same with the sign as a condition: what is measured before, what afterwards, and the sign."""
        made, found = self.cases[0], []
        late = dict.fromkeys(made.outputs, Lost("it comes out, so it can stand only after ↦"))
        early = dict.fromkeys(made.inputs, Lost("it goes in, so it can stand only before ↦"))
        begin = checks(made.inputs)
        crossings = Crossings(c.word for c in begin)
        for flow in self.instances:
            before, own = pauli(flow.before, {**late, **made.inputs})
            if holds(own, 0):
                before, own = -before, negated(own)
            after, sign = pauli(flow.after, {**early, **made.outputs})
            if sign != FALSE and self.missing:
                raise LanguageError(
                    f"{flow.after} depends on results, and then {self.missing[0]} needs a value",
                    flow.place,
                )
            for text, p in ((flow.before, before), (flow.after, after)):
                if not p.observable:
                    raise LanguageError(
                        f"{text} is not an observable: its square is −1", flow.place
                    )
            if changed := crossings.of(before):
                lost = begin[next(algebra.bits(changed))].name
                check = f"S{lost.split('S', 1)[1]}"
                block = check.split("(")[1].rstrip(")")
                own = cast(Block, made.inputs[block]).code
                code = next(n for n, c in made.codes.items() if c.sheet is own)
                raise LanguageError(
                    f"{flow.before} changes the value of {check}, and the type of {block} says what this value is. "
                    f"With the type {code}[?] it says nothing about the checks",
                    flow.place,
                )
            found.append((before, after, xor(sign, own)))  # bits that go in stay as they are
        return tuple(found)

    @cached_property
    def bounds(self) -> tuple[Bound, ...]:
        """The lines of the specification about what the program counts, such as ``2 ≤ rounds ≤ 4``."""
        return bounds(self.definition, self.cases[0])

    @property
    def spec(self) -> Text:
        """The specification. This is what people review."""
        return Text(self.definition.named().specification, self.results)

    @property
    def program(self) -> Text:
        """The steps."""
        return Text(str(self.definition).split(" ≔\n", 1)[1], self.results)

    @cached_property
    def results(self) -> tuple[str, ...]:
        """The names of the results of its measurements."""
        cases = () if self._each else self.cases
        found = [r.split("/")[-1].split("[")[0] for made in cases for r in made.results]
        found += [t.names[0] for t in self.definition.outputs if t.type.name == "𝔹"]
        return tuple(dict.fromkeys(n for n in found if n))

    @property
    def proof(self) -> Proof:
        """The derivation, which Lean checks when it is printed or used, if there is no record."""
        return self.given or self.found  # type: ignore[return-value]  # `Given` has less

    @cached_property
    def repeated(self) -> Repeated:
        """The proof that any number of rounds of this program meets its specification, with the results of all rounds.

        It needs a program that gives back what it gets, and the proof for one round.
        """
        return Repeated(self)

    @cached_property
    def found(self) -> Proof:
        """The derivation that was found here."""
        return Proof(self)

    @property
    def review(self) -> Text:
        """What the specification says in words, what it leaves open, and whether shots are discarded."""
        return review(self)

    def compile(self, *, unproved: bool = False, **bits: Any) -> Compiled:
        """The circuit.

        .. code-block:: python

            memory.compile(x=1)

        Args:
            unproved: Also if the specification is not proved. Then the circuit has a mark.
            bits: The bits that go in, by name: 0 or 1, or a list of them, or a list of rows for a table. Those that are not here are 0. The circuit begins
                with these values.

        Raises:
            Unproved: If the specification is not proved.
            ValueError: If the values of some checks go in, as with ``q : Five[s]``: only another program knows them.
        """
        if self.missing:
            raise ValueError(f"a circuit needs a value for {listed(self.missing)}")
        made = self.cases[0]
        if made.begin:
            signs = [v.signs for v in made.inputs.values() if isinstance(v, Block) and v.bits]
            raise ValueError(
                f"{listed(signs)} {'are' if len(signs) > 1 else 'is'} known from measurements before "
                f"{self.definition.name}: use it in another program"
            )
        given = self._values(made, bits)
        why = self.proof.missing
        if why and not unproved:
            self.found.complete()
            raise Unproved(self.name, why)
        mark = "SPECIFICATION NOT PROVED" if why else ""
        if assumed := self.proof.assumed:
            mark += f"{'. ' * bool(mark)}ASSUMED{self.found._why}: {listed(assumed)}"
        return compiled(self.name, made, mark, given)

    @staticmethod
    def _values(made: Meaning, given: Mapping[str, Any]) -> list[int]:
        """The bits that go in, in their order."""
        own, found = {n: v for n, v in made.inputs.items() if isinstance(v, Bits)}, list[int]()
        if wrong := [name for name in given if name not in own]:
            raise ValueError(f"no bit with the name {wrong[0]} goes in")
        for name, bits in own.items():
            some = np.asarray(given.get(name, [0] * len(bits)))
            shape = (len(bits) // (bits.columns or 1), *([bits.columns] * bool(bits.columns)))
            one = some.ndim == 0 and len(bits) == 1
            if not (one or some.shape in (shape, (len(bits),))) or not np.isin(some, (0, 1)).all():
                size = (
                    f"{shape[0]} rows of {shape[1]} bits"
                    if bits.columns
                    else many(len(bits), "bit")
                )
                raise ValueError(f"{name} has to be {size}")
            found += map(int, some.ravel())
        return found

    def trial(
        self,
        repeat: int = 1,
        *,
        observables: Sequence[int] | Sequence[str] | str | None = None,
        unproved: bool = False,
        detectors: str | Sequence[int] = "XZ",
    ) -> Trial:
        """An experiment that tests the specification under noise, for every function of ScaLERQEC.

        .. code-block:: python

            logical_error_rate(SurfaceRound(5).trial(repeat=20), noise=SI1000NoiseModel(0.001))

        The program runs between perfect measurements. The lines of the specification become the detectors and the
        observables. A line about something that is known before, such as ``S[i](q) ↦ (−1)^s[i]`` for a block whose checks
        have been measured, is a detector. A line about a logical operator is an observable. For this, the logical qubits
        are entangled with qubits without noise, so X̄ and Z̄ are tested in the same shot.

        A program alone, as in ``logical_error_rate(program, noise=...)``, is short for ``program.trial()``.

        If the program decides something by its results, it begins with checks that have the values of its specification,
        and every way through the program has a decoder of its own, see `scalerqec.dynamic`.

        Args:
            repeat: How often the program runs, one after the other. It has to give back what it gets.
            observables: Which lines about logical operators can fail: "X" or "Z" for those about X̄ or Z̄, or their
                numbers among these lines. By default all. ``["L"]`` is for the lines about the result L, also if L is known
                without noise.
            unproved: Also if the specification is not proved. Then every result says so. The search has to find a
                derivation of every line.
            detectors: "X" or "Z" if the decoder sees only these checks. Or the numbers of the checks that it sees, such as
                ``range(16)`` for a program that measures only the checks from 0 to 15.
        """
        return Trial(self, repeat, observables, unproved, detectors)

    def memory(
        self,
        rounds: int,
        basis: str = "XZ",
        *,
        unproved: bool = False,
        detectors: str | Sequence[int] = "XZ",
    ) -> Trial:
        """The memory experiment in which this program is one round. It is ``trial(rounds, observables=basis)``.

        Args:
            rounds: The number of rounds.
            basis: "X" or "Z" if only this logical operator can fail, "XZ" for both in the same shot.
            unproved, detectors: See `trial`.
        """
        return self.trial(rounds, observables=basis, unproved=unproved, detectors=detectors)

    @property
    def _each(self) -> bool:
        """Whether numbers are open, and no proof for all of them is possible in this form."""
        steps = self.definition.steps
        return self.ended and bool(self.missing) and not any(isinstance(s, Match) for s in steps)

    @property
    def _status(self) -> str:
        if self._each:
            some = ", ".join(f"{n}=3" for n in self.missing)
            return f"each {' and '.join(self.missing)} has a proof of its own, such as {self.title}({some}).proof"
        return super()._status

    @property
    def python(self) -> Text:
        """The same program as a Python function with ``@program``.

        Raises:
            ValueError: If a name in the text cannot be a name in Python.
        """
        return Text(in_python(self.definition, self.library))

    @property
    def text(self) -> str:
        """The whole program, which `program` reads again, and in a comment whether it is proved."""
        numbers = "".join(f"{k} = {v}\n" for k, v in self.numbers.items())
        return with_comment(str(self.definition), numbers + self._status)


class Proof(Proved):
    """The proof of the specification of a program."""

    def __init__(self, of: Program, text: str = "") -> None:
        self.of = of
        if text:
            self._found = self._read(text)

    @cached_property
    def instead(self) -> str:
        """The largest size that has a record."""
        return instead(self.of)

    def _read(self, text: str) -> tuple[tuple[Meaning, ...], list[tuple[proof_.Tree, ...]]]:
        """The same as `_found`, with the lines that somebody has written."""
        flows = self.of.instances
        parts, own = by_hand.parts(text, flows), self.of.cases
        first: LanguageError | None = None
        # also with the lines of the programs that it uses
        for cases in (own, *[(own[0].longer,)] * (len(own) == 1)):
            try:
                given = {i: by_hand.read(cases, p, *self.of.flows[i]) for i, p in parts.items()}
            except LanguageError as error:
                first = first or error
                continue
            return cases, [given.get(i, trees) for i, trees in enumerate(self._every(cases))]
        assert first
        raise first

    @property
    def size(self) -> int:
        """How much work the proof is, roughly: qubits times lines of the specification."""
        return len(self.of.cases[0].qubits) * len(self.of.instances)

    @property
    def certain(self) -> list[proof_.Never]:
        """What the proof uses about the results: which ones never happen."""
        return proof_.used(d for each in (*self.derivations, *self.checks) for d in each)

    @cached_property
    def _found(self) -> tuple[tuple[Meaning, ...], list[tuple[proof_.Tree, ...]]]:
        """The lines of the proof, and for each flow and each check of the result its derivation."""
        own, wanted, every = self.of.cases, self._wanted, self._every
        first = every(own)
        open_ = [i for i, case in enumerate(first) if any(d.wrong for d in case)]
        if self.of.missing or not open_ or own[0].longer.rows == own[0].rows:
            return own, first
        false = [i for i in open_ if isinstance(search(own[0], *wanted[i]), Counterexample)]
        if false == open_:
            return own, first
        # then also with the lines of the programs that it uses
        second = every((own[0].longer,))
        if any(second[i][0].wrong for i in open_ if i not in false):
            return own, first
        if false:
            return own, [first[i] if i in false else second[i] for i in range(len(first))]
        return (own[0].longer,), second

    @property
    def _wanted(self) -> list[tuple[Word, Assertion]]:
        """The lines of the specification, and then ``1 ↦ S[i](b)`` for the blocks of codes that are returned."""
        return [*self.of.flows, *((Word(), c.after) for c in self.of.cases[0].wanted)]

    def _every(self, cases: tuple[Meaning, ...]) -> list[tuple[proof_.Tree, ...]]:
        """The derivations that are found here, with the lines of `cases`."""
        facts = cached(lambda: proof_.facts(cases[0]))
        some = None if self.of.missing else facts
        wanted = self._wanted
        return list(zip(*(proof_.derive_all(m, wanted, some) for m in cases)))

    @property
    def cases(self) -> tuple[Meaning, ...]:
        """The lines of the proof. They are those of the program, and if this is not enough, then a program that is
        used does not count as one line.
        """
        return self._found[0]

    @property
    def derivations(self) -> list[tuple[proof_.Tree, ...]]:
        """For every flow the derivation. There are two for a recursion: for 0, and for n + 1."""
        return self._found[1][: len(self.of.flows)]

    @property
    def checks(self) -> list[tuple[proof_.Tree, ...]]:
        """The same for ``1 ↦ S[i](b)``: the blocks of codes that are returned have to be right."""
        return self._found[1][len(self.of.flows) :]

    @property
    def theorems(self) -> int:
        # `Program.Meets`, with all flows, and one for each counter
        return 1 + len(self.of.bounds)

    @property
    def assumed(self) -> tuple[str, ...]:
        codes = self.of.cases[0].codes
        return tuple(f"{p} of {name}" for name, c in codes.items() for p in c.proof.assumed)

    _why = ", but this proof does not use it"

    @cached_property
    def empty(self) -> bool:
        """Whether the program discards every shot. Then it meets every specification."""
        return not any(proof_.derive(made, Word(), Is(-Word())).wrong for made in self.of.cases)

    @cached_property
    def lean(self) -> Text:
        self.complete()
        return self._written

    @property
    def _title(self) -> str:
        return f"{self.of.name}\n{self.of.definition.named().tall}"

    @cached_property
    def statement(self) -> str:
        if self.closed:
            raise LanguageError(self.closed)
        return proof_.goal(self.of.cases, self.of.instances, self._title)

    @cached_property
    def _written(self) -> Text:
        cases, title = self.cases, self._title
        flows = self.of.instances
        if len(cases) == 2:
            every = [
                [d for d in case if isinstance(d, proof_.Derivation)]
                for case in (*self.derivations, *self.checks)
            ]
            return Text(proof_.recursive(cases, flows, every, title))
        text = counted(self._circuit, cases[0], self.of.bounds)
        return Text(proof_.sums(cases[0]) + text)

    @cached_property
    def _circuit(self) -> str:
        """The text for Lean about the circuit of a program without open numbers. A counter is no part of it."""
        trees = [d for (d,) in (*self.derivations, *self.checks)]
        return proof_.lean(self.cases[0], self.of.instances, self._wanted, trees, self._title)

    @cached_property
    def wrong(self) -> tuple[int, proof_.Derivation] | None:
        """The first flow that has no derivation: its number, and what is wrong. The checks of the result come last."""
        every = [*self.derivations, *self.checks]
        failed = ((i, d) for i, case in enumerate(every) for d in case if d.wrong)
        return next(((i, d) for i, d in failed if isinstance(d, proof_.Derivation)), None)

    @cached_property
    def examples(self) -> dict[int, Counterexample | int]:
        """For every flow without a derivation, by its number: a course in which it is not true. If there is none, how many
        courses the program has, or 0 if not all of them were tried.
        """
        every = [*self.derivations, *self.checks]
        return {i: self._example(i) for i, case in enumerate(every) if any(d.wrong for d in case)}

    def _example(self, number: int) -> Counterexample | int:
        of, flows = self.of, self.of.instances
        for n in range(FEW_NUMBERS) if of.missing else [-1]:
            own = of(n) if of.missing else of
            made = own.cases[0]
            if number < len(flows):
                names = str(flows[number].before), str(flows[number].after)
                found = search(made, *own.flows[number], names)
            else:
                c = made.wanted[number - len(flows)]
                found = search(made, Word(), c.after, ("1", c.name))
            if isinstance(found, Counterexample):
                if n < 0:
                    return found
                return replace(found, course=f"{of.missing[0]} = {n}, {found.course}".rstrip(", "))
        return 0 if of.missing else found

    @property
    def gap(self) -> str:
        return self._open or self.closed

    @property
    def closed(self) -> str:
        made = self.of.cases[0]
        if not self.of.definition.flows and not made.wanted:
            return "there is no specification"
        for name, code in made.codes.items():
            if code.proof.missing:
                return f"the code {name} is not proved: {code.proof.missing}"
        return ""

    @property
    def _open(self) -> str:
        """What has no derivation."""
        made = self.of.cases[0]
        if not self.of.instances and not made.wanted:
            return "there is no specification"
        if self.of.missing and made.given:
            return (
                f"a proof for every {self.of.missing[0]} is only possible if no block of a code goes "
                "into the program"
            )
        if self.wrong:
            number, d = self.wrong
            name = "".join(c.name for c in made.wanted[number - len(self.derivations) :][:1])
            what = (
                d.wrong
                if number < len(self.derivations)
                else f"the check {name} of the result is not certain: {d.wrong}"
            )
            return f"{what}; {found}" if (found := self.against(number)) else what
        return next((b.wrong for b in self.of.bounds if b.wrong), "")

    def against(self, number: int) -> str:
        """What is known about a flow without a derivation: a course in which it is not true, or that there is none."""
        found = self.examples.get(number, 0)
        if isinstance(found, int):
            own = (*self.derivations, *self.checks)[number]
            why = [d.stopped for d in own if isinstance(d, proof_.Derivation) and d.stopped]
            text = ["but it is true in every course, only a derivation is missing"] * bool(found)
            return ". ".join([*text, *(w[0].upper() + w[1:] for w in why[:1])])
        return str(found)

    def complete(self) -> None:
        """Raises `Unproved` if there is something without a derivation."""
        if self.gap:
            place = self.wrong[1].place if self.wrong else None
            text, where = (place.text, place.place) if place else ("", NOWHERE)
            raise Unproved(self.of.name, self.gap, text, where)

    @property
    def _numbers(self) -> str:
        if self.of.missing:
            return f" for every {self.of.missing[0]}"
        given = [f"{k} = {v}" for k, v in self.of.numbers.items()]
        return f" for {listed(given)}" if given else ""

    @property
    def warning(self) -> str:
        if not self.empty:
            return ""
        return "THIS PROGRAM DISCARDS EVERY SHOT, so the specification says nothing"

    @property
    def results(self) -> tuple[str, ...]:
        """The names of the results of the measurements."""
        return self.of.results

    @cached_property
    def _checked(
        self,
    ) -> tuple[proof_text.Proof, dict[str, Goal]]:
        """What the text for Lean says, after every line was checked again, and compared with this program.

        Raises:
            Unread: If there is something in the text that nobody knows.
            Refused: If something is not right.
        """
        found = proof_text.read(self._written if len(self.cases) == 2 else self._circuit)
        goals = check(found)
        compare(found, goals, self.cases, self.of.flows)
        return found, goals

    @property
    def again(self) -> str:
        """Why the second checker refuses the text for Lean, or ""."""
        try:
            _ = None if self._open else self._checked
        except (Unread, Refused) as error:
            return str(error)
        return ""

    @cached_property
    def sections(self) -> tuple[Section, ...]:
        """The parts of the printed proof. If there is a gap, only what is wrong."""
        of, cases = self.of, self.cases
        sides = [(str(f.before), str(f.after)) for f in of.instances]
        if not self._open and not self.again:
            shown = proved(of.name, cases, sides, "".join(of.missing), *self._checked)
            return *shown, *(self._counted(b) for b in of.bounds)
        names = [f"{a} ↦ {b}" for a, b in sides] + [f"1 ↦ {c.name}" for c in cases[0].wanted]
        over = "".join(of.missing)
        titles = (
            [f"for {over} = 0:", f"for {over} + 1, if it is right for {over}:"] if over else [""]
        )
        found, good = (
            [Section(str(b.says), (f"✗ {b.wrong}",)) for b in of.bounds if b.wrong],
            list[Part](),
        )
        for i, (name, derived) in enumerate(zip(names, (*self.derivations, *self.checks))):
            parts: list[Part] = []
            for made, d, title in zip(cases, derived, titles):
                if d.wrong and isinstance(d, proof_.Derivation):
                    parts += [title] * bool(title) + [tried(of.name, made, d)]
            if against := self.against(i) if parts else "":
                parts.append(f"✗ {against}")
            if parts:
                found.append(Section(name, tuple(parts)))
            else:
                good.append(name)
        return *found, *([Section("A derivation was found", tuple(good))] * bool(good))

    def _counted(self, of: Bound) -> Section:
        """What the program does to its counter."""
        return Section(str(of.says), ("\n".join(shown(self.cases[0].own, of.name)),))

    @cached_property
    def tree(self) -> Tree:
        """The lines of the derivation, for `view`."""
        made = self.cases[0]
        checks = {made.words(p): name for name, p in made.given}
        found = tree([] if self.gap else self.sections, checks)
        letters = {}
        for text, name in found.names.items():
            if text not in checks:
                letters[re.sub(r"\(\w+\)$", "", name)] = text
        if checks:
            letters["S"] = f"the checks {', '.join(checks)}"
        head, known = f"{self.of.spec}", f"  {self.status}\n  {self._lines_by}"
        return replace(found, head=head, letters=letters, known=known, about=self.of.texts)

    @property
    def text(self) -> str:
        """The derivation: what holds before every step."""
        return "\n\n".join([f"{self.of.name}   {self.status}", written(self.sections)])

    def line(self, number: int = 0) -> Text:
        """The derivation of one line of the specification: what holds before every step.

        `text` has it, too, if the program is not so large that many lines go through it at once.
        """
        proof, goals = self._checked
        if isinstance(proof, proof_text.SharedProof):
            f, (d,) = self.of.instances[number], self.derivations[number]
            assert isinstance(d, proof_.Derivation)
            sides = str(f.before), str(f.after)
            return Text(
                written([alone(self.of.name, self.cases[0], proof, goals, number, sides, d)])
            )
        return Text(written(self.sections[number : number + 1]))

    @property
    def latex(self) -> str:
        """The same for a paper."""
        return latex(self.sections)

    @property
    def rules(self) -> Text:
        """The rules that `text` names, with what they need and what follows from them."""
        named = set(re.findall(r"\bH-[a-z]+", self.text))
        return Text("\n\n\n".join(r.text for r in hoare.RULES if r.name in named))

    def _repr_html_(self) -> str:
        def color(text: str) -> str:
            return spans(pieces(text, self.results))

        rows = [f"<pre><b>{html.escape(self.of.name)}</b>   {color(self.status.text)}</pre>"]
        for s in self.sections:
            rows += [f"<br><pre><b>{color(s.title)}</b></pre>", *(cells(p, color) for p in s.parts)]
        return page("".join(rows))


def _with_theirs(library: Mapping[str, Any], tree: Def) -> dict[str, Any]:
    """These programs and codes, and all that those of them use themselves that the program `tree` uses."""
    found, todo, done = dict(library), used(tree) - {tree.name}, set[str]()
    while todo:
        name = todo.pop()
        done.add(name)
        x = found.get(name)
        for other in used(getattr(x, "definition", None)) - {name}:
            theirs = x.library.get(other)  # type: ignore[union-attr]
            if theirs is None:  # a variable, or a type such as 𝔹
                continue
            if other == tree.name or found.get(other, LIBRARY.get(other, theirs)) != theirs:
                raise ValueError(f"{name} uses another {other}: give one of the two a new name")
            if other not in LIBRARY or other in found:
                found[other] = theirs
                todo |= {other} - done
    return found


def _read(text: str, library: Mapping[str, Any]) -> Any:
    """Reads programs, codes and noise models. The last one is returned, and it can use the others."""
    known: dict[str, Any] = {**LIBRARY, **library}
    own = set[str]()
    found: Program | Code | Noise | None = None
    for definition in parse(textwrap.dedent(text)):
        if definition.name in own:
            raise LanguageError(f"{definition.name} is there twice", definition.place)
        if isinstance(definition, Def):
            found = Program(definition, known)
        elif isinstance(definition, CodeDef):
            found = Code(definition, library=known)
        else:
            found = Noise.of(definition)
        known[definition.name] = found
        own.add(definition.name)
    return found


def _function(
    of: Callable[..., Any], what: str, most: int | None = None, then: str = LIMITS[0]
) -> Any:
    """What a function with ``@program``, ``@code`` or ``@noise`` describes. ``help`` shows the comment of the function."""
    made = _read_function(of, what, most, then)
    if of.__doc__:
        made.__doc__ = inspect.getdoc(of)
    return made


def _read_function(of: Callable[..., Any], what: str, most: int | None, then: str) -> Any:
    read = Function(of)
    if what == "noise":
        model = NoiseReader(read).definition()
        there_and_back(read, in_python(model), NoiseNormal)
        return Noise.of(model)
    if what == "code":
        codes = CodeReader(read)
        tree = codes.definition()
        again(tree, read)
        there_and_back(read, in_python(tree, codes.library), CodeNormal)
        return Code(tree, library={**LIBRARY, **codes.library})
    programs = ProgramReader(read, most, then)
    made = programs.definition()
    again(made, read)
    normal = type("Normal", (LogicalNormal,), {"blocks": programs.blocks})
    there_and_back(read, in_python(made, programs.library, said=programs.said), normal)
    return Program(made, {**LIBRARY, **programs.library})


@overload
def program(
    text: None = None, *, most: int, then: str = LIMITS[0]
) -> Callable[[Callable[..., Any]], Program]: ...


@overload
def program(text: str | Callable[..., Any], **library: Any) -> Program: ...


def program(
    text: str | Callable[..., Any] | None = None, *, most: int | None = None, then: str = LIMITS[0], **library: Any
) -> Program | Callable[[Callable[..., Any]], Program]:  # fmt: skip
    """Reads a program: a Python function, or a text. If the text has several, the last one is returned, and it can use the
    others.

    .. code-block:: python

        @program
        def Teleport(a: 𝒬):
            b = zero()
            x = measure(X(a) * X(b))
            z = measure(Z(a))
            Z(b, when=x)
            X(b, when=z)
            ensures(X(a) >> X(b), Z(a) >> Z(b))
            return b

    A program with a loop says how often it runs at most, as ``@program(most=3)``:

    .. code-block:: python

        @program(most=3)
        def Agree(q: 𝒬**2):
            rounds, again = 0, 1
            while again:
                q, a = ZZ(q)
                q, b = ZZ(q)
                rounds = rounds + 1
                again = a != b
            ensures(Z(q[0]) * Z(q[1]) >> (-1) ** a, 1 <= rounds <= 3)
            return q, a, rounds

    Args:
        text: The function, see `scalerqec.logicalq._python`, or the text, see `scalerqec.logicalq._syntax`.
        most: For a function: so often each `while` in it runs its body, at most.
        then: What happens if the condition still holds then: "go on" with the next step, or "discard" the shot.
        library: Other programs and codes that a text can use, by name. A function names them itself.
    """
    if most is not None and (type(most) is not int or most < 1):
        raise ValueError(f"most is how often a loop runs its body, at least 1, not {most!r}")
    if then not in LIMITS:
        raise ValueError(f'then must be "go on" or "discard", not {then!r}')
    if text is None:
        return lambda of: quietly(_function, of, "program", most, then)
    if not isinstance(text, str):
        return quietly(_function, text, "program", most, then)
    if most is not None:
        raise ValueError("in a text, every loop says it itself: while again = 1 max 3 { ... }")
    found = _read(text, library)
    if not isinstance(found, Program):
        raise TypeError(_other(found))
    return found


def code(text: str | Callable[..., Any], **library: Any) -> Any:
    """Reads a code: a Python function, or a text.

    .. code-block:: python

        @code
        def Five():
            ensures(parameters(5, 1, 3), X̄ == "XXXXX", Z̄ == "ZZZZZ")
            return "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"

        five = code("code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")

    Such a function is read, not called, see `scalerqec.logicalq._python`. With a specification as text, a function is called for
    every size, and returns its checks:

    .. code-block:: python

        @code("⟦n², 1, n⟧, weight ≤ 4")
        def Planar(n): ...
    """
    if not isinstance(text, str):
        return quietly(_function, text, "code")
    if text.strip().startswith(("⟦", "[")):
        claimed = claims(text)
        return lambda build: Code(build, claimed)
    found = _read(text, library)
    if not isinstance(found, Code):
        raise TypeError(_other(found))
    return found


def noise(text: str | Callable[..., Any]) -> Noise:
    """Reads a noise model: a Python function, see `scalerqec.logicalq._python.noises`, or a text.

    .. code-block:: python

        @noise
        def Flips(p: ℝ):
            requires(p <= 1 / 2)
            ensures(independent, local, Pauli, at.round == p)
            return {at.round: {X: p}}

        a = noise('''
            noise SD6 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
              gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p) after ;
              reset ↦ flip(p) after ; measure ↦ flip(p) before ; idle ↦ depolarize(p)
        ''')
        noisy = a(p=0.001).apply(circuit)
    """
    if not isinstance(text, str):
        return quietly(_function, text, "noise")
    found = _read(text, {})
    if not isinstance(found, Noise):
        raise TypeError(_other(found))
    return found


def _other(found: Program | Code | Noise) -> str:
    """Which function reads what was found."""
    what = {
        Program: "a program: program(...) reads programs",
        Code: "a code: code(...) reads codes",
    }
    return (
        f"{found.title} is {what.get(type(found), 'a noise model: noise(...) reads noise models')}"
    )
