"""The text of a theorem: what is at the beginning, a program with its noise and its decoder, and an assertion about the final state::

    theorem Rep3Memory (p : ℝ) (x : 𝔹)
      ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
      ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)

``q`` goes in, and ``q`` and ``d`` come out. ``∥`` and ``|`` are the same sign. An event says which operator of which block is compared with
what, and which bit of the answer belongs to it. Nothing about it is implicit.

``Flip(p) on {q[0], q[1]}`` is noise on these qubits only. The decoder is the one for ``Flip(p)`` on all of them: it does not know the set.

`Reader` makes the tree of a text. Whatever else makes such a tree gives it to `finished`, which has the checks.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass, replace
from typing import Any

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Expressions,
    Index,
    Name,
    Number,
    Typed,
    Unary,
)
from ..language.reader import _COLORS
from ..language.source import LanguageError, Node, Place
from .syntax import SIGNS, WIDTH, filled, joined

LATER = "this kind of assertion has no proof rules yet"
COMPARED = ("=", "≠")


@dataclass(frozen=True)
class Assertion(Node):
    """A theorem as a tree.

    Attributes:
        name: Its name.
        parameters: ``p : ℝ`` and ``x : 𝔹``.
        range: For which numbers it is, such as ``0 ≤ p ≤ 1/2``.
        lets: Short names for events.
        inputs: The registers at the beginning, such as ``q : Rep3``.
        known: What is known at the beginning, such as ``Z̄(q) = (−1)^x``.
        event: The event in ``ℙ[ … ]``, about the final state.
        low, value, high: ``low ≤ ℙ[ … ] ≤ high``, or ``ℙ[ … ] = value``.
        results, program, noise, answer, decoder: What stands after ``≔``: ``q, d``, ``Wait(q)``, ``Flip(p)``, ``c`` and ``Majority(d)``.
        on: The qubits that have the noise, such as ``q[0]``. Without a set in the text there are none, and the noise is on all qubits.
    """

    name: str
    parameters: tuple[Typed, ...]
    range: tuple[Expression, ...]
    lets: tuple[tuple[str, Expression], ...]
    inputs: tuple[Typed, ...]
    known: tuple[Expression, ...]
    event: Expression
    low: Expression | None
    value: Expression | None
    high: Expression | None
    results: tuple[str, ...]
    program: Apply
    noise: Expression
    answer: str
    decoder: Apply
    on: tuple[Expression, ...] = ()

    def __str__(self) -> str:
        head = " ".join([f"theorem {self.name}", *(f"({typed})" for typed in self.parameters)])
        given = [*map(str, self.range), *(f"let {name} ≔ {of}" for name, of in self.lets)]
        front = "".join(f"{part}, " for part in given)
        before, after, body = f"{{ {self.input} }}", f"{{ {self.says(self.event)} }}", self.body
        line = f"  ⊨ {front}{before} ↦ {after}"
        if len(line) > WIDTH:
            line = f"  ⊨ {front}{before}\n    ↦ {after}"
        return f"{head}\n{line}\n  ≔ {body}"

    @property
    def input(self) -> str:
        """What is at the beginning: ``q : Rep3, Z̄(q) = (−1)^x``."""
        return ", ".join(map(str, (*self.inputs, *self.known)))

    @property
    def body(self) -> str:
        """The program, the noise and the decoder."""
        return f"{self.call} ∥ {self.errors} ∥ {self.answer} ← {self.decoder}"

    @property
    def errors(self) -> str:
        """The noise and where it is: ``Flip(p)``, or ``Flip(p) on {q[0], q[1]}``."""
        return str(self.noise) + f" on {{{', '.join(map(str, self.on))}}}" * bool(self.on)

    @property
    def call(self) -> str:
        """The program: ``q, d ← Wait(q)``."""
        return f"{', '.join(self.results)} ← {self.program}"

    def says(self, event: Expression | str) -> str:
        """The assertion for this event."""
        of = f"ℙ[ {event} ]"
        if self.value is not None:
            return f"{of} = {self.value}"
        if self.low is None:
            return f"{of} ≤ {self.high}"
        return f"{of} ≥ {self.low}" if self.high is None else f"{self.low} ≤ {of} ≤ {self.high}"

    @property
    def whole(self) -> Expression:
        """The event without short names."""
        names: dict[str, Expression] = {}
        for name, of in self.lets:
            names[name] = filled(of, names)
        return filled(self.event, names)

    def named(self, kind: str) -> tuple[str, ...]:
        """The parameters of this type."""
        return tuple(n for typed in self.parameters if typed.type.name == kind for n in typed.names)

    @property
    def ends(self) -> list[tuple[str, Expression]]:
        """``("=", 3·p² − 2·p³)``, or a lower and an upper end."""
        every = (("=", self.value), ("≥", self.low), ("≤", self.high))
        return [(sign, of) for sign, of in every if of is not None]


class Reader(Expressions):
    """Reads theorems."""

    signs, points = SIGNS, True

    def __init__(self, text: str) -> None:
        for i, line in enumerate(text.splitlines(), 1):
            if found := re.search(r"[∃∀Σ]|\\?\b(?:exists|forall|sum)\b", line.partition("--")[0]):
                raise LanguageError(f"{found[0]} …: {LATER}", Place(i, found.start() + 1))
        super().__init__(joined(unicodedata.normalize("NFC", _COLORS.sub("", text))))

    def later(self, what: str) -> LanguageError:
        """What the language has, and what cannot be proved yet."""
        return LanguageError(f"{what}: {LATER}", self.now.place)

    def theorem(self) -> Assertion:
        """The whole text."""
        place = self.now.place
        self.need("theorem", "and a name")
        name = self.kind("word", "the name of the theorem")
        parameters = self.parameters()
        self.need(
            "⊨",
            "and for which numbers it is, what is at the beginning, and what is said about the end",
        )
        given: list[Expression] = []
        lets: list[tuple[str, Expression]] = []
        while self.now.text != "{":
            if self.take("let"):
                short = self.kind("word", "a short name for an event")
                if self.now.text == "(":
                    raise self.later(f"{short}(…), an event with a number")
                self.need("≔", "and the event")
                lets.append((short, self.event()))
            else:
                given.append(self.expression(4))
            self.need(",", "and what is at the beginning, such as { q : Five, Z̄(q) = (−1)^x }")
        inputs, known = self.beginning()
        self.need(
            "↦",
            "and what is said about the final state, such as { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] ≤ 1/1000 }",
        )
        self.need("{", "and what is said about the final state")
        event, low, value, high = self.probability()
        self.need("}", "after what is said about the final state")
        self.need("≔", "and the program, such as q, d ← Wait(q)")
        results = self.names()
        program = self.call("the program with what goes in, such as Wait(q)")
        self.need("|", "and the noise, such as Flip(p)")
        noise = self.expression(5)
        on = self.places() if self.take("on") else ()
        self.need("|", "and the decoder, such as c ← Majority(d)")
        answer = self.kind("word", "a name for the answer of the decoder, as in c ← Majority(d)")
        if self.now.text == ",":
            raise self.later("two answers")
        self.need("←", "and the decoder, such as Majority(d)")
        decoder = self.call("the decoder with the bits that it gets, such as Majority(d)")
        if self.now.text == "|":
            raise self.later("more than one decoder, or a condition")
        self.end("the theorem")
        parts = (results, program, noise, answer, decoder, on)
        return Assertion(
            name,
            parameters,
            tuple(given),
            tuple(lets),
            inputs,
            known,
            event,
            low,
            value,
            high,
            *parts,
            place=place,
        )

    def places(self) -> tuple[Expression, ...]:
        """``{q[0], q[1]}``"""
        what = "the qubits with this noise, such as {q[0], q[1]}"
        self.need("{", f"and {what}")
        if self.now.text == "}":
            raise self.expected(what)
        found = self.many(lambda: self.expression(5))
        if self.now.text == "|":
            raise self.later("a set with a condition")
        self.need("}", f"after {what}")
        return found

    def names(self) -> tuple[str, ...]:
        """``q, d ←``"""
        found: list[str] = []
        while True:
            name = self.kind("word", "a name for each result of the program, as in q, d ← Wait(q)")
            if self.now.text == "(":
                raise LanguageError(
                    f"write a name for each result of the program, as in q, d ← {name}(…)",
                    self.now.place,
                )
            found.append(name)
            if not self.take(","):
                break
        self.need("←", "and the program, such as q, d ← Wait(q)")
        return tuple(found)

    def beginning(self) -> tuple[tuple[Typed, ...], tuple[Expression, ...]]:
        """``{ q : Five, r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) }``"""
        self.need("{", "and what is at the beginning, such as { q : Five, Z̄(q) = (−1)^x }")
        inputs: list[Typed] = []
        known: list[Expression] = []

        def one() -> None:
            at = self.at
            while self.now.kind == "word":
                self.at += 1
            typed = self.at > at and self.now.text == ":"
            self.at = at
            if typed:
                inputs.append(self.typed())
                return
            known.append(self.expression(4))

        self.many(one)
        self.need("}", "after what is at the beginning")
        return tuple(inputs), tuple(known)

    def probability(
        self,
    ) -> tuple[Expression, Expression | None, Expression | None, Expression | None]:
        """``ℙ[ … ] = q``, ``q ≤ ℙ[ … ] ≤ r``, ``ℙ[ … ] ≤ r`` or ``ℙ[ … ] ≥ q``"""
        low = high = value = None
        if not self.asks():
            low = self.expression(5)
            self.need("≤", "and ℙ[ … ]")
            if not self.asks():
                raise self.expected("ℙ[ … ] with an event about the final state")
        self.at += 2
        event = self.event()
        if self.now.text == "|":
            raise self.later("ℙ[ … | … ], a probability under a condition")
        self.need("]", "after the event")
        if self.take("≤"):
            high = self.expression(5)
        elif low is None and self.take("="):
            value = self.expression(5)
        elif low is None and self.take("≥"):
            low = self.expression(5)
        elif low is None:
            raise (
                self.later(f"ℙ[ … ] {self.now.text} …")
                if self.now.text in "+−·/"
                else self.expected("=, ≤ or ≥")
            )
        if self.now.text in ("∧", "∨", ","):
            raise self.later("two assertions in one")
        return event, low, value, high

    def asks(self) -> bool:
        """Whether ``ℙ[`` comes next."""
        now, then = self.now.text, self.all[self.at + 1].text
        if now in ("𝔼", "E") and then == "[":
            raise self.later("𝔼[ … ], a mean")
        return now in ("ℙ", "P") and then == "["

    def event(self) -> Expression:
        """``Z̄(q) ≠ (−1)^(x ⊕ c)``, and such comparisons with ∧, ∨ and ¬."""
        return self.expression()

    def call(self, what: str) -> Apply:
        """``Wait(q)``"""
        found = self.expression(5)
        if not (isinstance(found, Apply) and isinstance(found.head, Name)):
            raise LanguageError(f"{found} is not {what}", found.place)
        return found


def comparisons(event: Expression) -> Iterator[Binary]:
    """The comparisons in an event, from the left to the right.

    Raises:
        LanguageError: If there is something else.
    """
    if isinstance(event, Unary) and event.sign == "¬":
        yield from comparisons(event.of)
    elif isinstance(event, Binary) and event.sign in ("∧", "∨"):
        for part in event.parts:
            yield from comparisons(part)
    elif isinstance(event, Binary) and event.sign in COMPARED and len(event.parts) == 2:
        yield event
    else:
        why = "write what it is compared with, as in Z̄(q) ≠ (−1)^(x ⊕ c)"
        if isinstance(event, Binary) and event.sign in COMPARED:
            why = "compare two things, and join such comparisons with ∧ or ∨"
        raise LanguageError(f"{event} is no event: {why}", event.place)


def used(of: Any) -> Iterator[Name]:
    """The names of registers and bits in an expression."""
    if isinstance(of, Name):
        yield of
    elif isinstance(of, Index):
        yield of.of
        yield from used(of.at)
    elif isinstance(of, Apply):
        for part in of.arguments:
            yield from used(part)
    elif isinstance(of, (Unary, Binary)):
        for part in of.parts if isinstance(of, Binary) else (of.of,):
            yield from used(part)


def finished(of: Assertion) -> Assertion:
    """The tree with ``0 ≤ p`` where only ``p ≤ 1/2`` was written: a rate is not negative, and the text says it.

    Raises:
        LanguageError: If there is a mistake that the grammar does not see.
    """
    for part in of.range:
        if not (isinstance(part, Binary) and part.sign in ("≤", "≥")):
            raise LanguageError(
                f"{part} says not for which numbers the theorem is, as 0 ≤ p ≤ 1/2 does", part.place
            )
    for part in of.known:
        if not (isinstance(part, Binary) and part.sign == "=" and len(part.parts) == 2):
            raise LanguageError(
                f"{part} says not what is at the beginning, as Z̄(q) = (−1)^x does", part.place
            )
    start = [n for typed in (*of.parameters, *of.inputs) for n in typed.names]
    start += [name for name, _ in of.lets]
    into = {str(a) for a in of.program.arguments}
    stay = [n for n in start if n not in into]
    for names in (start, [*stay, *of.results, of.answer]):
        if twice := next((n for i, n in enumerate(names) if n in names[:i]), None):
            raise LanguageError(f"two things have the name {twice}", of.place)
    for typed in of.parameters:
        if str(typed.type) not in ("ℝ", "𝔹"):
            raise LanguageError(
                f"a parameter is a number, ℝ, or a bit, 𝔹, not {typed.type}", typed.place
            )
    numbers = {*of.named("ℝ")}
    for part in (*of.range, *(of for _, of in of.ends)):
        for name in used(part):
            if name.text not in numbers:
                raise LanguageError(
                    f"{name} is no number: write ({name} : ℝ) after the name of the theorem",
                    name.place,
                )
    if other := next((n for n in used(of.noise) if n.text not in numbers), None):
        raise LanguageError(
            f"{other} is no parameter: write ({other} : ℝ) after the name of the theorem",
            other.place,
        )
    for _ in comparisons(of.whole):
        pass
    for i, qubit in enumerate(of.on):
        numbered = isinstance(qubit, Index) and isinstance(qubit.at, Number)
        if not (numbered or isinstance(qubit, Name)):
            raise LanguageError(
                f"{qubit} is no qubit: write each one with its number, as in {{q[0], q[1]}}",
                qubit.place,
            )
        register = str(next(used(qubit)))
        if register not in into:
            raise LanguageError(
                f"{register} does not go into the program, so it has no noise", qubit.place
            )
        if qubit in of.on[:i]:
            raise LanguageError(f"{qubit} stands twice in the set", qubit.place)

    def spelled(part: Expression) -> Binary:
        assert isinstance(part, Binary)
        parts = part.parts if part.sign == "≤" else tuple(reversed(part.parts))
        if isinstance(parts[0], Name):
            parts = (Number(0), *parts)
        return Binary("≤", parts, place=part.place)

    ranges = [*map(spelled, of.range)]
    # 0 ≤ p and p ≤ 1/3 are one range
    longer = [r.parts[:2] for r in ranges if len(r.parts) > 2]
    return replace(of, range=tuple(r for r in ranges if r.parts not in longer))


def read(text: str) -> Assertion:
    """The tree of a text.

    Raises:
        LanguageError: If there is a mistake in it. The message has the line and the column.
    """
    return finished(Reader(text).theorem())


__all__ = ["Assertion", "Reader", "comparisons", "finished", "read", "used"]
