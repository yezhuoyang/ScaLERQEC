"""Programs with a specification, and what they say about themselves."""

from __future__ import annotations

import textwrap
from collections.abc import Mapping
from functools import cached_property
from typing import Any

from ..language.checked import Numbered, Unproved
from ..language.shown import Text, listed
from ..language.source import LanguageError
from . import _proof as proof_
from ._algebra import FALSE, Assertion, Is, Word, branch
from ._code import Code
from ._compiled import Compiled, compiled
from ._lean import Proved
from ._meaning import Meaning, meaning, pauli, recursion
from ._noise import Noise
from ._review import review
from ._syntax import CodeDef, Def, claims, parse
from .library import LIBRARY


class Program(Numbered):
    """A program. Print it, or one of its parts: ``.spec``, ``.program``, ``.proof``.

    Args:
        definition: Its tree.
        library: Other programs that it uses, by name.
        numbers: Values of its parameters of the type ℕ. ``program(n=5)`` gives some of them later.
    """

    def __init__(
        self,
        definition: Def,
        library: Mapping[str, Any] | None = None,
        numbers: Mapping[str, int] | None = None,
    ) -> None:
        self.definition = definition
        self.title, self.parameters = definition.name, definition.parameters
        self.library = {**(library or {}), definition.name: self}
        self.numbers = dict(numbers or {})

    def _with(self, numbers: dict[str, int]) -> Program:
        return Program(self.definition, self.library, numbers)

    @cached_property
    def cases(self) -> tuple[Meaning, ...]:
        """The lines, with numbers for qubits and results. A recursion without a value has two cases."""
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
        raise ValueError(
            f"{self.name} needs values for {listed(self.missing)}: "
            f"{self.definition.name}({', '.join(f'{n}=...' for n in self.missing)})"
        )

    @cached_property
    def flows(self) -> tuple[tuple[Word, Assertion], ...]:
        """The specification: what is measured before, and what is then the same afterwards."""
        made, found = self.cases[0], []
        for flow in self.definition.flows:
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
        found = [r.split("/")[-1].split("[")[0] for made in self.cases for r in made.results]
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

    @property
    def text(self) -> str:
        """The specification, and whether it is proved."""
        return f"{self.spec}\n{self.proof.status}"


class Proof(Proved):
    """The proof of the specification of a program."""

    def __init__(self, of: Program) -> None:
        self.of = of

    @cached_property
    def facts(self) -> list[proof_.Fact]:
        """Which sums of results are certain."""
        return [] if self.of.missing else proof_.facts(self.of.cases[0])

    @cached_property
    def certain(self) -> list[proof_.Fact]:
        """The same, if a derivation uses them."""
        every = (d for each in (*self.derivations, *self.checks) for d in each)
        return self.facts if any(d.certain for d in every) else []

    def _derived(self, before: Word, after: Assertion) -> tuple[proof_.Derivation, ...]:
        return tuple(
            proof_.derive(made, before, after, lambda: self.facts) for made in self.of.cases
        )

    @cached_property
    def derivations(self) -> tuple[tuple[proof_.Derivation, ...], ...]:
        """For every flow the derivation. There are two for a recursion: for 0, and for n + 1."""
        return tuple(self._derived(a, b) for a, b in self.of.flows)

    @cached_property
    def checks(self) -> tuple[tuple[proof_.Derivation, ...], ...]:
        """The same for ``1 ↦ S[i](b)``: the blocks of codes that are returned have to be right."""
        return tuple(self._derived(Word(), Is(p)) for _, p in self.of.cases[0].wanted)

    @property
    def theorems(self) -> int:
        return len(self.derivations) + len(self.checks)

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
        cases, title = self.of.cases, f"{self.of.name}\n{self.of.spec}"
        if len(cases) == 2:
            return Text(proof_.recursive(cases, [*self.derivations, *self.checks], title))
        flows, checks = ([d for (d,) in each] for each in (self.derivations, self.checks))
        return Text(proof_.lean(cases[0], flows, checks, title, self.certain))

    @cached_property
    def wrong(self) -> tuple[str, proof_.Derivation] | None:
        """The first flow that has no derivation: a word about it, and what is wrong."""
        flows = [("", d) for case in self.derivations for d in case]
        names = [name for name, _ in self.of.cases[0].wanted]
        checks = [(name, d) for name, case in zip(names, self.checks) for d in case]
        return next(((name, d) for name, d in [*flows, *checks] if d.wrong), None)

    @property
    def gap(self) -> str:
        made = self.of.cases[0]
        if not self.of.definition.flows and not made.wanted:
            return "there is no specification"
        if self.of.missing and made.given:
            return (
                f"a proof for every {self.of.missing[0]} is only possible if no block of a code goes "
                "into the program"
            )
        if self.wrong:
            name, d = self.wrong
            return f"the check {name} of the result is not certain: {d.wrong}" if name else d.wrong
        for name, code in made.codes.items():
            if code.proof.missing:
                return f"the code {name} is not proved: {code.proof.missing}"
        return ""

    def complete(self) -> None:
        """Raises `Unproved` if there is something without a derivation."""
        if self.gap:
            place = self.wrong[1].place if self.wrong else None
            raise Unproved(self.of.name, self.gap, place.text if place else "")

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

    @property
    def text(self) -> str:
        """The derivation: what holds before every step."""
        parts, over = [f"{self.of.name}   {self.status}"], "".join(self.of.missing)
        titles = [f"{over} = 0", f"{over} + 1, if it is right for {over}"] if over else [""]
        cases = self.of.cases
        for flow, derived in zip(self.of.definition.flows, self.derivations):
            for made, d, title in zip(cases, derived, titles):
                text = proof_.shown(made, d, str(flow), title)
                parts.append(textwrap.indent(text, "  "))
        if self.checks:
            for k, title in enumerate(titles):
                text = proof_.table(cases[k], [d[k] for d in self.checks])
                parts.append(textwrap.indent(text + (f"\n(for {title})" if title else ""), "  "))
        if self.certain:
            parts.append(textwrap.indent(proof_.sure(cases[0], self.certain), "  "))
        return "\n\n".join(parts)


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
