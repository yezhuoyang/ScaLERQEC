"""The proof that a noise model keeps its promises: for every circuit, and for all values of its parameters.

Lean gets the model as it stands in the text (`scalerqec.logicalq._noise_lean`), computes all kinds of places that there can
be, and proves one inequality for each of them.
"""

from __future__ import annotations

from functools import cached_property
from typing import TYPE_CHECKING

from ..language.expressions import Expression
from ..language.shown import Text, listed
from ._lean import Proved
from ._noise_lean import CannotSay, written
from ._noise_places import Mistake, mistake, ranges, rows
from ._noise_syntax import Ideal

if TYPE_CHECKING:
    from ._noise import Noise

LINE = "─" * 60


class NoiseProof(Proved):
    """The proof that a noise model keeps its promises, for every circuit that it accepts."""

    theorems = 1

    def __init__(self, of: Noise) -> None:
        self.of = of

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
        return self.mistake.text if self.mistake else ""

    @property
    def missing(self) -> str:
        """Why the promises are not proved, or ""."""
        if not self.gap and self.answer and self.answer.ran and not self.answer.good:
            return (
                "Lean finds no proof of a promise, and there is no simple example against it. "
                f"Lean says: {self.answer.text}"
            )
        return super().missing

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        lines = [
            "import LogicalQ.NoiseProof",
            "import LogicalQ.NoiseText",
            "set_option maxRecDepth 100000",
            "namespace LogicalQ.Noise.Checked",
            f"/-!\n{self.of.definition}\n-/",
            "",
            self._written[0],
            "",
            "/-- For every circuit that the model accepts, and all values in the range. -/",
            "theorem promised : model.Promised := by prove_noise model",
            "",
            "#print axioms promised",
            "end LogicalQ.Noise.Checked",
            "",
        ]
        return Text("\n".join(lines))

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
        table = [(row.name, str(row.some)) for row in rows(definition)]
        wide = max(len(name) for name, _ in table)
        out += ["", f"  {'at':{wide}}   something happens with probability", f"  {LINE}"]
        out += [f"  {name:{wide}}   {some}" for name, some in table]
        out.append(f"  {LINE}")
        promises = [p for p in definition.promises if not p.assumed]
        wide = max((len(str(p)) for p in definition.promises), default=0)
        for i, p in enumerate(promises, 1):
            out.append(f"  {i}  {p!s:{wide}}   {_why(p.of)}")
        out += [f"  –  {a:{wide}}   ASSUMED" for a in self.assumed]
        return "\n".join(out)


def _why(of: Expression | Ideal) -> str:
    """The reason for a promise."""
    return {
        "independent": "every channel belongs to one place, and no rule asks for results",
        "local": "every channel acts on qubits of its place only",
        "Pauli": "every channel is made of Pauli operators and wrong results",
        "each": "none of the probabilities above is larger",
        "ideal": "then all probabilities above are 0",
    }.get(str(of).split()[0], "then every number is a probability")


__all__ = ["NoiseProof"]
