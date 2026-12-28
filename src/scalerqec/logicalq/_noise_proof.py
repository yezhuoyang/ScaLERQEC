"""The proof that a noise model keeps its promises: for every circuit, and for all values of its parameters.

Lean gets the model as it stands in the text (`scalerqec.logicalq._noise_lean`), computes all kinds of places that there can
be, and proves one inequality for each of them.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

from ..language.expressions import Expression
from ..language.lean import Answer
from ..language.shown import Text, listed
from ..language.source import LanguageError
from ._lean import Proved
from ._noise_lean import CannotSay, exact, example, rates, text, written
from ._noise_places import (
    OTHER,
    Mistake,
    equations,
    is_rest,
    mistake,
    ranges,
    table,
    upper,
    without_place,
)
from ._noise_rules import without
from ._noise_short import Pair, short_forms
from ._noise_syntax import BOUNDS, Equal, Ideal, NoiseDef

if TYPE_CHECKING:
    from ._noise import Noise

LINE = "─" * 60


class NoiseProof(Proved):
    """The proof that a noise model keeps its promises, for every circuit that it accepts."""

    prose = True

    def __init__(self, of: Noise) -> None:
        self.of = of

    @property
    def theorems(self) -> int:
        """The promises, the table, and perhaps the equations and the short forms of the table."""
        return 2 + bool(equations(self.of.definition)) + bool(self._short)

    @cached_property
    def _short(self) -> list[Pair]:
        """Numbers of the table with a short form. There are none if Lean does not accept them."""
        return [] if self._written[1] else short_forms(self.of.definition)

    @property
    def answer(self) -> Answer | None:
        """What Lean says. If it refuses the text with the short forms, it gets the one without them."""
        answer, short = super().answer, self._short
        if not short or answer and (answer.good or not answer.ran):
            return answer
        plain = self._ask([])
        return plain if plain or answer else self._ask(short)

    @property
    def instead(self) -> str:
        """The operations without a rule. A model that has ``joint ↦ nothing``, too, is another text with another record."""
        lost = without(self.of.definition)
        return f". It has no rule for {lost}" * bool(lost)

    def _ask(self, short: list[Pair]) -> Answer | None:
        self._short, self._answer = short, None
        self.__dict__.pop("lean", None)
        return super().answer

    @property
    def assumed(self) -> tuple[str, ...]:
        """Promises with the word ``assume``."""
        return tuple(str(p.of) for p in self.of.definition.promises if p.assumed)

    @cached_property
    def _written(self) -> tuple[str, str]:
        """The model in Lean, or why there is none."""
        try:
            return written(self.of.definition), ""
        except CannotSay as error:
            return "", str(error)

    @cached_property
    def mistake(self) -> Mistake | None:
        """An example that shows that a promise is wrong, if there is a simple one."""
        return mistake(self.of.definition)

    @cached_property
    def counterexample(self) -> Counterexample | None:
        """The proof that a promise is wrong, if `mistake` has an example that Lean can read."""
        if self.mistake is None or not self.mistake.circuit or self._written[1]:
            return None
        return Counterexample(self.of, self.mistake)

    @cached_property
    def gap(self) -> str:
        """Why there is no complete proof for Lean, or ""."""
        model = self.of.definition
        if not model.promises:
            return "there is no specification"
        for promise in model.promises:
            if not promise.assumed and str(promise.of).startswith("total"):
                return (
                    f"'{promise}' depends on the circuit, so it cannot be proved for all of them. "
                    f"Write 'assume {promise}'"
                )
        if lost := without_place(model):
            return lost
        if self._written[1]:
            return f"Lean does not know yet what this means: {self._written[1]}"
        if self.mistake is None:
            return ""
        if not self.mistake.circuit:
            return self.mistake.text
        shown = self.counterexample
        if shown and not shown.missing:
            return f"{self.mistake.text}. This example is {shown.said}"
        return (
            f"Python finds an example against it, and Lean has not checked it: {self.mistake.text}"
        )

    @property
    def _refused(self) -> str:
        """Why Lean has not accepted this text, or ""."""
        if self.answer and self.answer.ran and not self.answer.good:
            return (
                "Lean finds no proof of a promise, and there is no simple example against it. "
                f"Lean says: {self.answer.text}"
            )
        return super()._refused

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        found = table(self.of.definition, self._short)
        parts = [f"({text(name)}, {text(some)})" for name, some in found]
        pairs = [f"({long}, {form})" for long, form in rates(self.of.definition, self._short)]
        short = [
            "def short : List (Rate × Rate) := [\n  " + ",\n  ".join(pairs) + "]",
            "/-- These numbers of the table have a short form. -/",
            "theorem short_right : model.ShortRight short := by prove_short model",
        ]
        equal = [
            "/-- For every circuit that the model accepts, and all values in the range: no equation says too much or too little. -/",
            "theorem equal : model.Equal equations := by prove_equal model promised",
            "",
        ]
        both = bool(equations(self.of.definition))
        lines = [
            *self._head("LogicalQ.Noise.Checked"),
            "/-- For every circuit that the model accepts, and all values in the range. -/",
            "theorem promised : model.Promised := by prove_noise model",
            "",
            *(equal if both else ()),
            "/-- Every place is in a row of the table, and something happens there with the probability of this row. -/",
            "theorem table_right : model.TableRight := Model.table_right promised",
            *(short if pairs else ()),
            "-- This is the table.",
            f"#guard tableText model.table{' short' * bool(pairs)} = [\n  "
            + ",\n  ".join(parts)
            + "]",
            "",
            "#print axioms promised",
            *(["#print axioms equal"] if both else ()),
            "#print axioms table_right",
            *(["#print axioms short_right"] if pairs else ()),
            "end LogicalQ.Noise.Checked",
            "",
        ]
        return Text("\n".join(lines))

    def _head(self, *space: str) -> list[str]:
        """The beginning of a text for Lean: the model as it is written."""
        more = exact(self.of.definition)
        return [
            "import LogicalQ.NoiseProof",
            "import LogicalQ.NoiseText",
            *(["import LogicalQ.NoiseEquations"] if more else ()),
            "set_option maxRecDepth 100000",
            f"namespace {space[0]}",
            *space[1:],
            f"/-!\n{self.of.definition}\n-/",
            "",
            self._written[0],
            "",
            *more,
        ]

    @cached_property
    def statement(self) -> str:
        """The model, and ``Goal``: it keeps its promises. A person or a machine can prove it."""
        if self.closed:
            raise LanguageError(self.closed)
        says = f"/-- What has to be proved{self._numbers}: the promises that are not assumed. -/"
        also = " ∧ model.Equal equations" if equations(self.of.definition) else ""
        end = [says, f"def Goal : Prop := model.Promised{also}", "end LogicalQ.Checked"]
        return "\n".join([*self._head("LogicalQ.Checked", "open Noise"), *end])

    @property
    def closed(self) -> str:
        """Why no proof from outside can help, or ""."""
        return self.gap

    @property
    def _numbers(self) -> str:
        names = [name for t in self.of.parameters for name in t.names]
        every = f" and every {listed(names)}" if names else ""
        return f" for every circuit{every}{self.within}"

    @property
    def within(self) -> str:
        """The range of the numbers, such as `` with 0 ≤ p ≤ 1/5``."""
        rates = [name for t in self.of.parameters if t.type.name.endswith("ℝ") for name in t.names]
        inside = [
            (str(of.parts[0]) if of.sign == "≤" else "", of) for of in ranges(self.of.definition)
        ]
        given = [f"0 ≤ {of}" if left in rates else str(of) for left, of in inside]
        given += [f"{name} ≥ 0" for name in rates if name not in {left for left, _ in inside}]
        return f" with {listed(given)}" if given else ""

    @property
    def text(self) -> str:
        """What happens at each kind of place, and why each promise holds."""
        out = [f"{self.of.title}   {self.status}"]
        definition = self.of.definition
        if self.gap or not definition.promises:
            return out[0]
        found = table(definition, self._short if self.answer and self.answer.good else ())
        wide = max(len(name) for name, _ in found)
        out += ["", f"  {'at':{wide}}   something happens with probability", f"  {LINE}"]
        out += [f"  {name:{wide}}   {some}" for name, some in found]
        lets = [f"{let.name} ≔ {let.value}" for let in definition.lets]
        out += [f"  where {', '.join(lets)}"] if lets else []
        out.append(f"  {LINE}")
        promises = [
            (said(definition, p.of), _why(p.of)) for p in definition.promises if not p.assumed
        ]
        wide = max(len(name) for name in [*(name for name, _ in promises), *self.assumed])
        digits = len(str(len(promises)))
        for i, (name, why) in enumerate(promises, 1):
            out.append(f"  {i:>{digits}}  {name:{wide}}   {why}")
        out += [f"  {'–':>{digits}}  {a:{wide}}   ASSUMED" for a in self.assumed]
        return "\n".join([*out, "", *(f"  {line}" for line in how_much(definition))])


class Counterexample(Proved):
    """The proof that a promise is wrong: Lean computes with the numbers of one example."""

    theorems = 1
    gap = ""
    _by_hand = ""

    def __init__(self, of: Noise, mistake: Mistake) -> None:
        self.of, self.mistake = of, mistake

    @property
    def _subject(self) -> str:
        return f"the example against {self.of.name}"

    @property
    def said(self) -> str:
        """Who has checked it."""
        return self._how().removeprefix("proved, ").removeprefix("proof ")

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        definition, is_equation = self.of.definition, self.mistake.exact
        model, wrong = "¬model.Promised", "Model.wrong_right"
        if is_equation:
            model, wrong = "¬(model.Promised ∧ model.Equal equations)", "Model.unequal_right"
        lines = [
            f"import LogicalQ.{'NoiseEquations' if is_equation else 'NoiseText'}",
            "set_option maxRecDepth 100000",
            "namespace LogicalQ.Noise.Checked",
            f"/-!\n{definition}\n\n{self.mistake.text}\n-/",
            "",
            written(definition),
            "",
            *(exact(definition) if is_equation else ()),
            *example(definition, self.mistake),
            "",
            "/-- The model does not keep its promises. -/",
            f"theorem broken : {model} := {wrong} (E := values) (resting := resting) (c := circuit) (by decide +kernel)",
            "",
            "#print axioms broken",
            "end LogicalQ.Noise.Checked",
            "",
        ]
        return Text("\n".join(lines))

    @property
    def text(self) -> str:
        """The example."""
        return f"{self.mistake.text}\n{self.mistake.circuit}\n{self.status}"


def said(model: NoiseDef, of: Expression | Ideal | Equal) -> str:
    """A promise as a reader sees it: ``all other gate₂ = p`` if an equation before it is about some of these places."""
    return f"{OTHER} {of}" if isinstance(of, Equal) and is_rest(model, of) else str(of)


def how_much(model: NoiseDef) -> list[str]:
    """What the promises do not say about how much noise there is, and about which."""
    is_bounded = any(str(p.of).split()[0] in BOUNDS for p in model.promises)
    if not equations(model):
        if is_bounded:
            return ["These promises are upper bounds: they do not say that there is enough noise."]
        return ["These promises do not say how much noise there is."]
    out = [
        "At every place with noise, a promise with = says how often something happens, not more and not less."
    ]
    if places := upper(model):
        only = (
            "Only an upper bound at" if is_bounded else "No promise says how much noise there is at"
        )
        out = [f"{only}: {', '.join(places)}."]
    return [
        *out,
        "These promises do not say which error happens: the rules say it.",
        "Some errors change nothing, such as Z after R or before M.",
    ]


def _why(of: Expression | Ideal | Equal) -> str:
    """The reason for a promise."""
    if isinstance(of, Equal):
        return "this is the probability above, at every such place"
    return {
        "independent": "every channel belongs to one place, and no rule asks for results",
        "local": "every channel acts on qubits of its place only",
        "Pauli": "every channel is made of Pauli operators, flipped results and reports",
        "each": "none of the probabilities above is larger",
        "unreported": "without the erasures, none of the probabilities above is larger",
        "ideal": "then all probabilities above are 0",
    }.get(str(of).split()[0], "then every number is a probability")


__all__ = ["Counterexample", "NoiseProof", "how_much", "said"]
