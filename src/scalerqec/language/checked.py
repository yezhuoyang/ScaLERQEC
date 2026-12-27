"""What programs, codes, noise models and decoders have in common.

Each one is `Written`: it has a specification, a program and a proof. The proof is `Checked`: Lean reads
its text, and the status says in one line what Lean has said.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Protocol, TypeVar

from .expressions import Typed
from .lean import ABSENT, Answer, Library
from .shown import Shown, Text, listed, with_comment
from .source import NOWHERE, LanguageError, Place, PythonPlace

Own = TypeVar("Own", bound="Numbered")


class Unproved(Exception):
    """The specification is not proved, so the program is not used.

    Attributes:
        reason: What is missing.
        line: The step or the operator that cannot be right, if it is one.
        place: Where it is.
    """

    def __init__(self, name: str, reason: str, line: str = "", place: Place = NOWHERE) -> None:
        at = f", in the line '{line}'" if line else ""
        if isinstance(place, PythonPlace):
            at += f" ({place})"
        super().__init__(f"{name}{at}: {reason}")
        self.reason, self.line, self.place = reason, line, place


class Written(Protocol):
    """The interface of everything that has a specification."""

    @property
    def spec(self) -> Text:
        """The specification. This is what people review."""

    @property
    def program(self) -> Text:
        """The whole program."""

    @property
    def review(self) -> Text:
        """The specification in words, and what it leaves open."""

    @property
    def proof(self) -> Checked:
        """The derivation, with its status."""

    def compile(self, *, unproved: bool = False) -> Any:
        """What can be used. Without a proof this raises `Unproved`, except with ``unproved=True``."""


def brief(x: Written) -> str:
    """What `Shown.brief` is for all of them: the specification, whether it is proved, and where the rest is."""
    more = "print(…) shows the whole text, .review says it in words, .proof has the proof"
    return with_comment(f"{x.spec}\n{x.proof.status}", more)


class Numbered(Shown, ABC):
    """Something with parameters that are numbers. ``it(n=5)`` or ``it(5)`` gives them their values."""

    title: str
    parameters: tuple[Typed, ...]
    numbers: dict[str, Any]

    @abstractmethod
    def _with(self: Own, numbers: dict[str, Any]) -> Own: ...

    @property
    def brief(self) -> str:
        """The specification, and whether it is proved. For an unfinished text, all of it."""
        try:
            return brief(self)  # type: ignore[arg-type]  # everything with numbers is `Written`
        except LanguageError:
            return self.text

    @property
    def _status(self) -> str:
        """The status of the proof, also if the text is not finished or has a mistake."""
        try:
            return str(self.proof.status.text)  # type: ignore[attr-defined]
        except LanguageError as error:
            return f"✗ NOT PROVED: {error}"

    def _number(self, name: str, value: Any) -> Any:
        """The value of a parameter, if it can have this value. Here: one of the type ℕ."""
        if type(value) is not int or value < 0:
            raise ValueError(f"{name} has to be one of the numbers 0, 1, 2, ...")
        return value

    @property
    def name(self) -> str:
        """With the numbers that are given, such as ``Surface(d = 3)``."""
        given = ", ".join(f"{k} = {v}" for k, v in self.numbers.items())
        return self.title + (f"({given})" if given else "")

    @property
    def missing(self) -> list[str]:
        """Parameters of the types ℕ and ℝ that have no value yet."""
        names = [n for t in self.parameters if t.type.name in ("ℕ", "ℝ") for n in t.names]
        return [n for n in names if n not in self.numbers]

    def __call__(self: Own, *values: Any, **numbers: Any) -> Own:
        """The same with values for some parameters."""
        if len(values) > len(self.missing):
            raise TypeError(f"{self.name} has {len(self.missing)} open numbers, not {len(values)}")
        given = dict(zip(self.missing, values))
        for name in numbers:
            if name not in self.missing:
                raise TypeError(f"{self.name} has no open number {name}")
        if twice := given.keys() & numbers.keys():
            raise TypeError(f"{self.name} gets two values for {', '.join(sorted(twice))}")
        given = {k: self._number(k, v) for k, v in {**given, **numbers}.items()}
        return self._with({**self.numbers, **given})


class Checked(Shown, ABC):
    """The proof of a specification: what Lean reads, and what it says."""

    library: Library
    """The rules in Lean that the text uses."""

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

    _answer: Answer | None = None

    @property
    def answer(self) -> Answer | None:
        """What Lean says. Only an answer is kept: without one, a record may still arrive."""
        self._answer = self._answer or self.library.ask(self.lean, self.theorems)
        return self._answer

    @property
    def recorded(self) -> bool:
        """Whether there is a record that Lean has accepted the proof. Lean is not started for this answer."""
        return (
            bool(self._answer and self._answer.good) or self.library.record(self.lean) is not None
        )

    def check(self) -> Text:
        """Asks Lean now, and does not read the record of an earlier answer. Without Lean, nothing changes.

        Use this if other people, or their programs, can write into the folder with the records.
        """
        if not self.gap:
            self._answer = self.library.ask(self.lean, self.theorems, again=True) or self._answer
        return self.status

    @property
    def missing(self) -> str:
        """Why the specification is not proved, or ""."""
        return self.gap or self._refused

    @property
    def _refused(self) -> str:
        """Why Lean has not accepted this text, or ""."""
        if self.answer is None:
            why = self.library.look()
            why = why if isinstance(why, str) else ABSENT
            return (
                f"the proof is written down, but {why}, and there is no record that it was checked"
            )
        if not self.answer.ran:
            return f"Lean could not check the proof: {self.answer.text}"
        if not self.answer.good:
            return f"Lean refuses the proof: {self.answer.text}"
        return f"the second checker, in Python, refuses the proof: {self.again}" * bool(self.again)

    @property
    def again(self) -> str | None:
        """Why the second checker refuses the text for Lean, or "". None if this text has no second checker."""
        return None

    @property
    def long(self) -> tuple[str, ...]:
        """The promises that the second checker leaves out, because this would take too long."""
        return ()

    @property
    def status(self) -> Text:
        """One line: is the specification proved?"""
        if self.missing:
            return Text(f"✗ NOT PROVED: {self.missing}")
        sign = "✓" if self.answer and self.answer.here else "○"
        note = f". ⚠ ASSUMED{self._why}: {listed(self.assumed)}" if self.assumed else ""
        return Text(f"{sign} {self._how()}{note}")

    @property
    def known(self) -> str:
        """How a promise is known that this text is about, in the words of `status`. A review that goes through
        the promises one by one says this, so it never says "proved" where the status does not.
        """
        return f"NOT PROVED: {self._refused}" if self._refused else f"proved{self._numbers}"

    @property
    def assumed(self) -> tuple[str, ...]:
        """Promises with the word ``assume``, here or in what is used. Nobody proves them."""
        return ()

    _why = ""
    """What people should know about these promises."""

    @property
    def _numbers(self) -> str:
        """For which numbers the specification is proved: `` for n = 3``, `` for every n`` or nothing."""
        return ""

    def _how(self) -> str:
        assert self.answer
        how = f"Lean {self.answer.lean.lstrip('v')}"
        if self.answer.here:
            return f"proved{self._numbers}, checked by {how}"
        if self.again is None:
            return f"proof{self._numbers} recorded ({how}, {self.answer.day}), not checked here"
        every = f"every line but {listed(self.long)}" if self.long else "every line"
        return (
            f"proof{self._numbers} checked by {how} (recorded {self.answer.day}), and {every} checked "
            "again here by Python"
        )


__all__ = ["Checked", "Numbered", "Unproved", "Written", "brief", "listed"]
