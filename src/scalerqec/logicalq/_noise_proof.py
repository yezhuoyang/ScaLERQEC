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
from ._noise_lean import CannotSay, example, rates, text, written
from ._noise_places import Mistake, mistake, ranges, table
from ._noise_short import Pair, short_forms
from ._noise_syntax import Ideal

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
        """The promises, the table, and perhaps its short forms."""
        return 2 + bool(self._short)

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
        if self._written[1]:
            return f"Lean does not know yet what this means: {self._written[1]}"
        if self.mistake is None:
            return ""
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
        lines = [
            *self._head("LogicalQ.Noise.Checked"),
            "/-- For every circuit that the model accepts, and all values in the range. -/",
            "theorem promised : model.Promised := by prove_noise model",
            "",
            "/-- Every place is in a row of the table, and something happens there with the probability of this row. -/",
            "theorem table_right : model.TableRight := Model.table_right promised",
            *(short if pairs else ()),
            "-- This is the table.",
            f"#guard tableText model.table{' short' * bool(pairs)} = [\n  "
            + ",\n  ".join(parts)
            + "]",
            "",
            "#print axioms promised",
            "#print axioms table_right",
            *(["#print axioms short_right"] if pairs else ()),
            "end LogicalQ.Noise.Checked",
            "",
        ]
        return Text("\n".join(lines))

    def _head(self, *space: str) -> list[str]:
        """The beginning of a text for Lean: the model as it is written."""
        return [
            "import LogicalQ.NoiseProof",
            "import LogicalQ.NoiseText",
            "set_option maxRecDepth 100000",
            f"namespace {space[0]}",
            *space[1:],
            f"/-!\n{self.of.definition}\n-/",
            "",
            self._written[0],
            "",
        ]

    @cached_property
    def statement(self) -> str:
        """The model, and ``Goal``: it keeps its promises. A person or a machine can prove it."""
        if self.closed:
            raise LanguageError(self.closed)
        says = f"/-- What has to be proved{self._numbers}: the promises that are not assumed. -/"
        end = [says, "def Goal : Prop := model.Promised", "end LogicalQ.Checked"]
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
        promises = [p for p in definition.promises if not p.assumed]
        wide = max((len(str(p)) for p in definition.promises), default=0)
        for i, p in enumerate(promises, 1):
            out.append(f"  {i}  {p!s:{wide}}   {_why(p.of)}")
        out += [f"  –  {a:{wide}}   ASSUMED" for a in self.assumed]
        return "\n".join(out)


class Counterexample(Proved):
    """The proof that a promise is wrong: Lean computes with the numbers of one example."""

    theorems = 1
    gap = ""

    def __init__(self, of: Noise, mistake: Mistake) -> None:
        self.of, self.mistake = of, mistake

    @property
    def said(self) -> str:
        """Who has checked it."""
        return self._how().removeprefix("proved, ").removeprefix("proof ")

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        lines = [
            "import LogicalQ.NoiseText",
            "set_option maxRecDepth 100000",
            "namespace LogicalQ.Noise.Checked",
            f"/-!\n{self.of.definition}\n\n{self.mistake.text}\n-/",
            "",
            written(self.of.definition),
            "",
            *example(self.of.definition, self.mistake),
            "",
            "/-- The model does not keep its promises. -/",
            "theorem broken : ¬model.Promised := Model.wrong_right (E := values) (resting := resting) (c := circuit) (by decide +kernel)",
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


def _why(of: Expression | Ideal) -> str:
    """The reason for a promise."""
    return {
        "independent": "every channel belongs to one place, and no rule asks for results",
        "local": "every channel acts on qubits of its place only",
        "Pauli": "every channel is made of Pauli operators, wrong results and reports",
        "each": "none of the probabilities above is larger",
        "unreported": "without the erasures, none of the probabilities above is larger",
        "ideal": "then all probabilities above are 0",
    }.get(str(of).split()[0], "then every number is a probability")


__all__ = ["Counterexample", "NoiseProof"]
