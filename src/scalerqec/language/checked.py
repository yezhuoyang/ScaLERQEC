"""What programs, codes, noise models and decoders have in common.

Each one is `Written`: it has a specification, a program and a proof. The proof is `Checked`: Lean reads
its text, and the status says in one line what Lean has said.

A proof can also be `Given`: a person or a machine has written it. ``x.goal`` is what has to be proved, and ``x.prove(text)``
takes the proof. It counts exactly like one that was found here, and nobody has to trust its author:

- The statement is written by ScaLERQEC, from the text of the program. The proof stands behind it, and cannot change it.
- ``Given.lean``, in the folder of the rules, reads the proof. It can define things and prove theorems. It cannot run a program,
  switch off a check, or bring a new notation.
- The kernel of Lean checks all of it once more, and that ``proof`` proves this statement with the three standard axioms.
"""

from __future__ import annotations

import re
import textwrap
from abc import ABC, abstractmethod
from collections.abc import Iterable
from typing import Any, Protocol, TypeVar

from .._drawn import DrawnText
from .expressions import Typed
from .lean import ABSENT, FROM_OUTSIDE, Answer, Library
from .shown import Shown, Text, listed, with_comment
from .source import NOWHERE, LanguageError, Place, PythonPlace
from .view import Tree, View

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

    @property
    def goal(self) -> Text | Shown:
        """What has to be proved, in mathematical form and in Lean."""

    def prove(self, text: str) -> Checked:
        """Takes a proof that somebody else has written."""

    def compile(self, *, unproved: bool = False) -> Any:
        """What can be used. Without a proof this raises `Unproved`, except with ``unproved=True``."""


WHERE = "print(…) shows the whole text, .review says it in words, .proof has the proof"
"""The last line of `brief`."""


def brief(x: Written) -> str:
    """What `Shown.brief` is for all of them: the specification, whether it is proved, and where the rest is."""
    return with_comment(f"{x.spec}\n{x.proof.status}", WHERE)


class Numbered(DrawnText, Shown, ABC):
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

    given: Checked | None = None
    """A proof from outside, if there is one: see `prove`."""

    @property
    def means(self) -> str:
        """What the statement in Lean says, for people who read it for the first time."""
        return ""

    @property
    def goal(self) -> Shown:
        """What has to be proved, in mathematical form and in Lean."""
        lean = self.proof.own.statement  # type: ignore[attr-defined]
        return Goal(self.name, self.spec, self.means, lean)  # type: ignore[attr-defined]

    def prove(self, text: str) -> Checked:
        """A proof that a person or a machine has written, in Lean. It ends with ``theorem proof : Goal := …``.

        `goal` prints what `Goal` is. The proof counts exactly like one that is found here: Lean checks it, and nobody has to
        trust its author. If it is right, it is the `proof` from now on. If not, its status says what is wrong.
        """
        found = Given(self.proof.own, text)  # type: ignore[attr-defined]
        if not found.missing:
            self.given = found
        return found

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
    def statement(self) -> str:
        """The beginning of a text for Lean: what the proof is about, and ``Goal``, which has to be proved."""
        raise LanguageError(self.closed or "this has no statement in Lean yet")

    @property
    def closed(self) -> str:
        """Why no proof from outside can help, or ""."""
        return ""

    @property
    def own(self) -> Checked:
        """What was found here, also if there is a proof from outside."""
        return self

    @property
    def warning(self) -> str:
        """Why the specification says nothing, though it is proved, or ""."""
        return ""

    @property
    @abstractmethod
    def gap(self) -> str:
        """Why there is no complete proof for Lean, or ""."""

    _answer: Answer | None = None

    @property
    def answer(self) -> Answer | None:
        """What Lean says. Only an answer is kept: without one, a record may still arrive."""
        self._answer = self._answer or self.library.ask(
            self.lean, self.theorems, name=self._subject
        )
        return self._answer

    @property
    def _subject(self) -> str:
        """What Lean checks, for the line that says that it is at work."""
        name = getattr(getattr(self, "of", None), "name", "")
        return f"the proof of {name}" if name else "a proof"

    @property
    def recorded(self) -> bool:
        """Whether there is a record that Lean has accepted the proof. Lean is not started for this answer."""
        return (
            bool(self._answer and self._answer.good) or self.library.record(self.lean) is not None
        )

    def check(self) -> Text:
        """Asks the Lean of this computer now, and does not read the record of an earlier answer. Without Lean, nothing changes.

        Use this if you do not want to believe a record: one that came with the package, or one in a folder in which other people,
        or their programs, can write.
        """
        check_all([self], again=True)
        return self.status

    @property
    def missing(self) -> str:
        """Why the specification is not proved, or ""."""
        return self.gap or self._refused

    @property
    def instead(self) -> str:
        """What of the same kind has a record, for people without Lean, or ""."""
        return ""

    @property
    def _refused(self) -> str:
        """Why Lean has not accepted this text, or ""."""
        if self.answer is None:
            why = self.library.look()
            why = why if isinstance(why, str) else ABSENT
            return f"the proof is written down, but {why}, and there is no record that it was checked{self.instead}"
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
        if self.warning:
            return Text(f"⚠ {self.warning} ({self._how()})")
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
        day = self.answer.day
        if self._by_hand and self.library.find():
            day += f"; your own Lean: {self._by_hand}"
        if self.again is None:
            return f"proof{self._numbers} recorded ({how}, {day}), not checked here"
        every = f"every line but {listed(self.long)}" if self.long else "every line"
        return (
            f"proof{self._numbers} checked by {how} (recorded {day}), and {every} checked "
            "again here by Python"
        )

    @property
    def tree(self) -> Tree:
        """The lines of the derivation, for `view`."""
        raise LanguageError("this proof has no lines to show")

    @property
    def _lines_by(self) -> str:
        """Who has written the lines of `tree`, if Lean does not compare them."""
        return f"lines: written by Python from the proof {'for Lean' if self.missing else 'that Lean checks'}"

    def view(self, lines: int = 12) -> View:
        """The proof in at most so many lines: those nearest to the theorem. The others are counted behind a ``▸``."""
        return View(self.tree, lines, self.results)

    _by_hand = "proof.check()"
    """What people write behind what this proof is about, so that their own Lean checks it."""


def check_all(proofs: Iterable[Checked], *, again: bool = False) -> None:
    """Asks Lean about several proofs together. This is faster than one after the other, because Lean loads the rules once.

    It changes no status: each proof has the answer that it would have alone. With `again`, it does not read the records of
    earlier answers, like `Checked.check`.
    """
    groups: dict[Library, list[Checked]] = {}
    for proof in proofs:
        if not proof.gap and (again or proof._answer is None):
            groups.setdefault(proof.library, []).append(proof)
    for library, group in groups.items():
        texts, names = [(p.lean, p.theorems) for p in group], [p._subject for p in group]
        answers = library.ask_all(texts, again=again, names=names)
        for proof, answer in zip(group, answers, strict=True):
            proof._answer = answer or proof._answer


class Goal(Shown):
    """What has to be proved.

    Attributes:
        spec: The specification.
        lean: The same in Lean. The last definition, ``Goal``, is what the theorem ``proof`` has to prove.
    """

    def __init__(self, name: str, spec: Text, means: str, lean: str) -> None:
        self.name, self.spec, self.means, self.lean = name, spec, means, Text(lean)

    @property
    def text(self) -> str:
        """The statement in mathematical form, and then in Lean."""
        head = f"What has to be proved: {self.name} has this specification."
        notes = "The same in Lean. A proof is a text with the theorem  proof : Goal"
        notes = f"{self.means}\n\n{notes}" if self.means else notes
        notes = "\n".join(f"-- {row}".rstrip() for row in notes.splitlines())
        return f"-- {head}\n{self.spec}\n{notes}\n\n{self.lean}"


class Given(Checked):
    """A proof in Lean from outside.

    Attributes:
        given: The text from outside.
    """

    theorems = 1

    def __init__(self, own: Checked, text: str) -> None:
        text = textwrap.dedent(text).strip()
        if re.match(r"by\b", text):
            text = f"theorem proof : Goal := {text}"
        self._own, self.library, self.given = own, own.library, Text(text)

    @property
    def own(self) -> Checked:
        """What was found here. Its statement is the one that is proved."""
        return self._own

    @property
    def lean(self) -> Text:
        """The statement, which is from here, and behind it the text from outside."""
        start = self.own.statement
        space = re.findall(r"^end (\S+)$", start, re.MULTILINE)[-1]
        names = f"open {self.library.name} {space}"
        return Text(f"{start}\n{FROM_OUTSIDE}\n{names}\n{self.given}\n")

    @property
    def gap(self) -> str:
        """Why no proof can help, or ""."""
        return self.own.closed

    @property
    def assumed(self) -> tuple[str, ...]:
        """The promises that nobody proves."""
        return self.own.assumed

    @property
    def warning(self) -> str:
        """Why the specification says nothing, though it is proved, or ""."""
        return self.own.warning

    @property
    def _numbers(self) -> str:
        return self.own._numbers

    @property
    def _subject(self) -> str:
        return self.own._subject

    def _how(self) -> str:
        return f"{super()._how()}, with a proof from outside"

    @property
    def text(self) -> str:
        """The status and the proof."""
        return f"{self.status}\n\n{self.given}"


__all__ = [
    "Checked",
    "Given",
    "Goal",
    "Numbered",
    "Unproved",
    "Written",
    "brief",
    "check_all",
    "listed",
]
