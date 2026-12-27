"""What programs and codes have in common: numbers that are given later, and a proof that Lean checks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, TypeVar

from . import _lean as lean_
from ._syntax import Shown, Text, Typed

Own = TypeVar("Own", bound="Numbered")


class Unproved(Exception):
    """The specification is not proved, so the program is not used.

    Attributes:
        reason: What is missing.
        line: The step or the operator that cannot be right, if it is one.
    """

    def __init__(self, name: str, reason: str, line: str = "") -> None:
        at = f", in the line '{line}'" if line else ""
        super().__init__(f"{name}{at}: {reason}")
        self.reason, self.line = reason, line


class Numbered(Shown, ABC):
    """Something with parameters of the type ℕ. ``it(n=5)`` or ``it(5)`` gives them their values."""

    title: str
    parameters: tuple[Typed, ...]
    numbers: dict[str, int]

    @abstractmethod
    def _with(self: Own, numbers: dict[str, int]) -> Own: ...

    @property
    def name(self) -> str:
        given = ", ".join(f"{k} = {v}" for k, v in self.numbers.items())
        return self.title + (f"({given})" if given else "")

    @property
    def missing(self) -> list[str]:
        """Parameters of the type ℕ that have no value yet."""
        names = [n for t in self.parameters if t.type.name == "ℕ" for n in t.names]
        return [n for n in names if n not in self.numbers]

    def __call__(self: Own, *values: int, **numbers: int) -> Own:
        if len(values) > len(self.missing):
            raise TypeError(f"{self.name} has {len(self.missing)} open numbers, not {len(values)}")
        for name, value in [*zip(self.missing, values), *numbers.items()]:
            if name not in self.missing:
                raise TypeError(f"{self.name} has no open number {name}")
            if type(value) is not int or value < 0:
                raise ValueError(f"{name} has to be one of the numbers 0, 1, 2, ...")
        given = dict(zip(self.missing, values))
        if twice := given.keys() & numbers.keys():
            raise TypeError(f"{self.name} gets two values for {', '.join(sorted(twice))}")
        return self._with({**self.numbers, **given, **numbers})


class Checked(Shown, ABC):
    """The proof of a specification: what Lean reads, and what it says."""

    @property
    @abstractmethod
    def lean(self) -> Text:
        """What Lean checks: these lines, and nothing else."""

    @property
    @abstractmethod
    def theorems(self) -> int:
        """How many theorems are in this text."""

    @property
    @abstractmethod
    def gap(self) -> str:
        """Why there is no complete proof for Lean, or ""."""

    _answer: lean_.Answer | None = None

    @property
    def answer(self) -> lean_.Answer | None:
        """What Lean says. Only an answer is kept: without one, a record may still arrive."""
        self._answer = self._answer or lean_.ask(self.lean, self.theorems)
        return self._answer

    def check(self) -> Text:
        """Asks Lean now, and does not read the record of an earlier answer. Without Lean, nothing changes.

        Use this if other people, or their programs, can write into the folder with the records.
        """
        if not self.gap:
            self._answer = lean_.ask(self.lean, self.theorems, again=True) or self._answer
        return self.status

    @property
    def missing(self) -> str:
        """Why the specification is not proved, or ""."""
        if self.gap:
            return self.gap
        if self.answer is None:
            return (
                "the proof is written down, but there is no Lean here to check it, and no record that "
                "it was checked"
            )
        return "" if self.answer.good else f"Lean refuses the proof: {self.answer.text}"

    @property
    def status(self) -> Text:
        """One line: is the specification proved?"""
        if self.missing:
            return Text(f"✗ NOT PROVED: {self.missing}")
        return Text(f"{'✓' if self.answer and self.answer.here else '○'} {self._how()}")

    @property
    def _numbers(self) -> str:
        """For which numbers the specification is proved: `` for n = 3``, `` for every n`` or nothing."""
        return ""

    def _how(self) -> str:
        assert self.answer
        how = f"Lean {self.answer.lean.lstrip('v')}"
        if self.answer.here:
            return f"proved{self._numbers}, checked by {how}"
        return f"proof{self._numbers} recorded ({how}, {self.answer.day}), not checked here"


def listed(names: Sequence[Any]) -> str:
    """``a, b and c``."""
    texts = [str(n) for n in names]
    return " and ".join([", ".join(texts[:-1]), texts[-1]]) if len(texts) > 1 else "".join(texts)
