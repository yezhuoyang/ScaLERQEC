"""Programs with a specification, and what they say about themselves."""

from __future__ import annotations

import html
import re
import textwrap
from collections.abc import Mapping, Sequence
from dataclasses import replace
from functools import cache as cached
from functools import cached_property
from typing import Any

import stim

from ..language import hoare
from ..language.checked import Numbered, Unproved
from ..language.forms import Unread
from ..language.shown import Text, listed, page, pieces, spans, with_comment
from ..language.source import NOWHERE, LanguageError, here
from . import _proof as proof_
from . import _proof_text as proof_text
from . import _trial as trial_
from ._algebra import FALSE, Assertion, Is, Word, branch
from ._built import Builder, used
from ._check import Goal, Refused, check
from ._code import Code
from ._compiled import Compiled, compiled
from ._course import Counterexample, search
from ._lean import Proved
from ._meaning import Meaning, choices, meaning, pauli, recursion, settled
from ._noise import Noise
from ._review import review
from ._syntax import CodeDef, Def, Flow, Match, claims, parse
from ._view import Part, Section, alone, cells, compare, latex, proved, tried, written
from .library import LIBRARY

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
        self.library = {**LIBRARY, **(library or {}), tree.name: self}
        self.numbers = dict(numbers or {})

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
            for k in ("cases", "instances", "flows", "results", "proof")
            if k in self.__dict__
        }
        if proof := made.get("proof"):  # it stays the proof of what was there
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
        """The specification: what is measured before, and what is then the same afterwards."""
        made, found = self.cases[0], []
        for flow in self.instances:
            before, sign = pauli(flow.before, made.inputs)
            if sign != FALSE:
                raise LanguageError(
                    f"the sign of {flow.before} cannot depend on results: nothing is measured yet",
                    flow.place,
                )
            after, sign = pauli(flow.after, made.outputs)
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
            found.append((before, branch(sign, Is(-after), Is(after))))
        return tuple(found)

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

    @cached_property
    def proof(self) -> Proof:
        """The derivation, which Lean checks when it is printed or used."""
        return Proof(self)

    @property
    def review(self) -> Text:
        """What the specification says in words, what it leaves open, and whether shots are discarded."""
        return review(self)

    def compile(self, *, unproved: bool = False) -> Compiled:
        """The circuit.

        Args:
            unproved: Also if the specification is not proved. Then the circuit has a mark.

        Raises:
            Unproved: If the specification is not proved.
        """
        if self.missing:
            raise ValueError(f"a circuit needs a value for {listed(self.missing)}")
        why = self.proof.missing
        if why and not unproved:
            self.proof.complete()
            raise Unproved(self.name, why)
        mark = "SPECIFICATION NOT PROVED" if why else ""
        if assumed := self.proof.assumed:
            mark += f"{'. ' * bool(mark)}ASSUMED{self.proof._why}: {listed(assumed)}"
        return compiled(self.name, self.cases[0], mark)

    def trial(
        self,
        noise: Any = None,
        *,
        repeat: int = 1,
        observables: Sequence[int] | None = None,
        unproved: bool = False,
    ) -> stim.Circuit:
        """A circuit that tests the specification under noise, for every function of ScaLERQEC.

        .. code-block:: python

            circuit = SurfaceRound(5).trial(noise(p=0.001), repeat=20)
            logical_error_rate(circuit)

        The program runs between perfect measurements. The lines of the specification become the detectors and the
        observables. A line about something that is known before, such as ``S[i](q) ↦ (−1)^s[i]`` for a block whose checks
        have been measured, is a detector. A line about a logical operator is an observable. For this, the logical qubits
        are entangled with qubits without noise, so X̄ and Z̄ are tested in the same shot.

        Args:
            noise: A noise model for the program, such as ``SI1000(p=0.001)``. The measurements before and after are perfect.
            repeat: How often the program runs, one after the other. It has to give back what it gets.
            observables: Which lines about logical operators are tested, by their numbers among these lines. By default all.
            unproved: Also if the specification is not proved. The search has to find a derivation of every line.

        Raises:
            Unproved: If the specification is not proved.
            ValueError: If the program decides something by its results, or cannot be repeated.
        """
        if self.missing:
            raise ValueError(f"a circuit needs a value for {listed(self.missing)}")
        if why := self.proof._open if unproved else self.proof.missing:
            raise Unproved(self.name, why)
        made = self.proof.cases[0]
        ends = [proof_.derive(made, Word(), Is(p)) for p in trial_.checks(made.outputs)]
        trees = [d[0] for d in self.proof.derivations]
        return trial_.trial(made, self.flows, trees, ends, noise, repeat, observables)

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
    def text(self) -> str:
        """The whole program, which `program` reads again, and in a comment whether it is proved."""
        numbers = "".join(f"{k} = {v}\n" for k, v in self.numbers.items())
        return with_comment(str(self.definition), numbers + self._status)


class Proof(Proved):
    """The proof of the specification of a program."""

    def __init__(self, of: Program) -> None:
        self.of = of

    @property
    def certain(self) -> list[proof_.Never]:
        """What the proof uses about the results: which ones never happen."""
        return proof_.used(d for each in (*self.derivations, *self.checks) for d in each)

    @cached_property
    def _found(self) -> tuple[tuple[Meaning, ...], list[tuple[proof_.Tree, ...]]]:
        """The lines of the proof, and for each flow and each check of the result its derivation."""
        own = self.of.cases
        wanted = [*self.of.flows, *((Word(), Is(p)) for _, p in own[0].wanted)]

        def every(cases: tuple[Meaning, ...]) -> list[tuple[proof_.Tree, ...]]:
            facts = cached(lambda: proof_.facts(cases[0]))
            some = None if self.of.missing else facts
            return [tuple(proof_.derive(m, a, b, some) for m in cases) for a, b in wanted]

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
        return 1  # `Program.Meets`, with all flows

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

    @cached_property
    def _written(self) -> Text:
        cases, title = self.cases, f"{self.of.name}\n{self.of.spec}"
        flows = self.of.instances
        if len(cases) == 2:
            every = [
                [d for d in case if isinstance(d, proof_.Derivation)]
                for case in (*self.derivations, *self.checks)
            ]
            return Text(proof_.recursive(cases, flows, every, title))
        found, checks = ([d for (d,) in each] for each in (self.derivations, self.checks))
        return Text(proof_.lean(cases[0], flows, found, checks, title))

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
                name, p = made.wanted[number - len(flows)]
                found = search(made, Word(), Is(p), ("1", name))
            if isinstance(found, Counterexample):
                if n < 0:
                    return found
                return replace(found, course=f"{of.missing[0]} = {n}, {found.course}".rstrip(", "))
        return 0 if of.missing else found

    @property
    def gap(self) -> str:
        if self._open:
            return self._open
        for name, code in self.of.cases[0].codes.items():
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
            name = "".join(name for name, _ in made.wanted[number - len(self.derivations) :][:1])
            what = (
                d.wrong
                if number < len(self.derivations)
                else f"the check {name} of the result is not certain: {d.wrong}"
            )
            return f"{what}; {found}" if (found := self.against(number)) else what
        return ""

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
    def status(self) -> Text:
        """One line: is the specification proved?"""
        if not self.missing and self.empty:
            return Text(
                f"⚠ THIS PROGRAM DISCARDS EVERY SHOT, so the specification says nothing ({self._how()})"
            )
        return super().status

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
        found = proof_text.read(self._written)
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
            return tuple(proved(of.name, cases, sides, "".join(of.missing), *self._checked))
        names = [f"{a} ↦ {b}" for a, b in sides] + [f"1 ↦ {name}" for name, _ in cases[0].wanted]
        over = "".join(of.missing)
        titles = (
            [f"for {over} = 0:", f"for {over} + 1, if it is right for {over}:"] if over else [""]
        )
        found, good = list[Section](), list[Part]()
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
        return *found, *([Section("A derivation was found for", tuple(good))] * bool(good))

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
            found = Code(definition)
        else:
            found = Noise.of(definition)
        known[definition.name] = found
        own.add(definition.name)
    return found


def program(text: str, **library: Any) -> Program:
    """Reads a program. If the text has several, the last one is returned, and it can use the others.

    Args:
        text: The program, see `scalerqec.logicalq._syntax`.
        library: Other programs and codes that it can use, by name.
    """
    found = _read(text, library)
    if not isinstance(found, Program):
        raise TypeError(_other(found))
    return found


def code(text: str, **library: Any) -> Any:
    """Reads a code, or makes a code of a Python function.

    .. code-block:: python

        five = code("code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")

        @code("⟦n², 1, n⟧, weight ≤ 4")
        def Planar(n): ...
    """
    if text.strip().startswith(("⟦", "[")):
        claimed = claims(text)
        return lambda build: Code(build, claimed)
    found = _read(text, library)
    if not isinstance(found, Code):
        raise TypeError(_other(found))
    return found


def noise(text: str) -> Noise:
    """Reads a noise model.

    .. code-block:: python

        a = noise('''
            noise SD6 (p : ℝ) ⊨ p ≤ 3/4, independent, local, each ≤ p, Pauli, ideal if p = 0 ≔
              gate₂ ↦ depolarize₂(p) after ; gate₁ ↦ depolarize(p) after ;
              reset ↦ flip(p) after ; measure ↦ flip(p) before ; idle ↦ depolarize(p)
        ''')
        noisy = a(p=0.001).apply(circuit)
    """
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
