"""What `memory_rate` and `kept_rate` give back: a theorem that was found, and its proof."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace
from fractions import Fraction
from functools import cached_property
from pathlib import Path
from typing import Generic, TypeVar

from ...language.checked import Checked
from ...language.lean import Answer
from ...language.shown import Shown, Text
from ...logicalq import Code
from ...logicalq._lean import RULES
from .form import EveryP, Form
from .parts import ask
from .whole import record_text, whole

RECORDS = Path(__file__).with_name("proofs.json")
"""The theorems of this folder that Lean has checked, for people without Lean. ``verified/prob/large_records.py`` writes this file."""
LARGE = replace(RULES, memory=8000, more=(RECORDS,))
"""A file with all layers needs up to 5 GB. This is only a limit."""

Of = TypeVar("Of", bound=Form)


@dataclass(frozen=True)
class Way(Generic[Of]):
    """One form of theorem that was tried.

    Attributes:
        form: Its class.
        says: How it counts.
        of: The theorem, or None if this form is not for this case.
        why: Why it is not.
        ends: Both ends, if they are numbers.
    """

    form: str
    says: str
    of: Of | None = None
    why: str = ""
    ends: tuple[Fraction, Fraction] | None = None

    def __str__(self) -> str:
        if self.of is None:
            return f"{self.form}: {self.why}"
        if self.ends is None:
            return f"{self.form}: {self.says}"
        low, high = self.ends
        return f"{self.form}: {float(low):.6e} to {float(high):.6e}, {self.says}"


class RateProof(Checked):
    """The proof of both ends: one file for Lean, with the code, the program, the noise, the decoder if there is one, and the rate."""

    library = LARGE
    gap = ""

    def __init__(self, by: Form, code: Code) -> None:
        self.by, self.code = by, code

    @cached_property
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""
        return Text(whole(self.by, self.code))

    @cached_property
    def record_text(self) -> Text:
        """What its record is about, see `Form.record_text`."""
        return Text(record_text(self.by, self.code)) if self.by.searches else self.lean

    @property
    def theorems(self) -> int:
        """How many theorems are in this text."""
        return self.lean.count("#print axioms ")

    @property
    def answer(self) -> Answer | None:
        """What Lean says. A file that is too large for one run is checked in parts."""
        if not self.by.large:
            return super().answer
        self._answer = self._answer or self.library.record(self.record_text)
        if (
            self._answer is None and LARGE.find()
        ):  # the text can need a search, so it is only written for Lean
            self._answer = ask(LARGE, self.lean, self.by.name, fine=self.by.small_parts)
        return self._answer

    @property
    def text(self) -> str:
        """The status, and what the file has."""
        size = (
            "" if self.by.searches else f"{self.theorems} theorems, {len(self.lean) // 1000} kB: "
        )
        return (
            f"{self.status}\n-- {size}.lean shows the file, .check() asks the Lean of this computer"
        )


class FoundRate(Shown, Generic[Of]):
    """A theorem about an error rate that was found, with its proof.

    Attributes:
        ways: The forms of theorems that were tried, the best one first.
        code: The code. That it is ⟦n, k, d⟧ is a part of the proof.
        by: The theorem.
        proof: Its proof. Nothing is proved before Lean has checked it.
    """

    def __init__(self, ways: Sequence[Way[Of]], code: Code) -> None:
        self.ways, self.code = ways, code
        of = ways[0].of
        assert of is not None
        self.by: Of = of
        self.proof = RateProof(of, code)

    @property
    def name(self) -> str:
        """The name of the theorem."""
        return self.by.name

    @property
    def spec(self) -> Text:
        """What the theorem says. Lean prints these lines, too, and compares them."""
        return Text(self.by.spec)

    def at(self, p: float | Fraction | str | None = None) -> tuple[Fraction, Fraction]:
        """Both ends at one p. A theorem for every p has them for those of `at`, and the others are calculated from its formulas."""
        return self._at(p).printed

    def _at(self, p: float | Fraction | str | None) -> Form:
        of: Form = self.by
        if isinstance(of, EveryP):
            if p is None:
                raise ValueError("the theorem is about every p, so this needs one")
            return of.single(exact(p))
        if p is not None and exact(p) != of.p:
            raise ValueError(f"the theorem is about p = {of.p}. `up_to` gives one for every p")
        return of

    @property
    def text(self) -> str:
        """The theorem, its status, and how it counts."""
        rows = [str(self.spec), "", str(self.proof.status), *(f"-- {way}" for way in self.ways)]
        return "\n".join(rows)


def exact(x: float | Fraction | str) -> Fraction:
    """0.001 is 1/1000, and not the binary number next to it."""
    return x if isinstance(x, Fraction) else Fraction(str(x))
