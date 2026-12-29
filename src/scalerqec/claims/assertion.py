"""The text of a theorem: what is at the beginning, a program with its noise and its decoder, and an assertion about the final state::

    theorem Rep3Memory (p : ℝ) (x : 𝔹)
      ⊨ 0 ≤ p ≤ 1/2, { q : Rep3, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }
      ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Majority(d)

``q`` goes in, and ``q`` and ``d`` come out. ``∥`` and ``|`` are the same sign. An event says which operator of which block is compared with
what, and which bit of the answer belongs to it. Nothing about it is implicit.

``Flip(p) on {q[0], q[1]}`` is noise on these qubits only. The decoder is the one for ``Flip(p)`` on all of them: it does not know the set.

There can be several programs, one after the other, each with its noise or with ``nothing``. A loop runs them again::

      ≔ for t ∈ {0..2} { (q, a[t] ← Wait(q)) ∥ Flip(p) } ;
        (q, d ← Checks(q, a)) ∥ nothing ;
        c ← Fewest(d)

A block can have many logical qubits. ``{ q : Bicycle, ∀ i ∈ {0..11}, Z̄[i](q) = 1 }`` says something about each of them, and
``ℙ[ ∃ i ∈ {0..11}, Z̄[i](q) ≠ (−1)^c[i] ]`` that it is so for one or more. The same written out, with ∨ between the numbers, is the same theorem.

If the noise model has sets of qubits, the theorem says which ones they are: ``let left ≔ {q[i] | i ∈ {0..35}}, let right ≔ {q[36], q[40]}``.

`Reader` makes the tree of a text. Whatever else makes such a tree gives it to `finished`, which has the checks.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, replace
from itertools import chain, count
from typing import Any, TypeAlias

from ..language.expressions import (
    Apply,
    Binary,
    Expression,
    Expressions,
    Index,
    Name,
    Number,
    Quantified,
    Range,
    Type,
    Typed,
    Unary,
)
from ..language.reader import _COLORS
from ..language.source import LanguageError, Node, Place
from .each import LETTERS, Members, all_folded, all_plain, folded, plain, ranges
from .ends import decimal, ended
from .syntax import SIGNS, WIDTH, filled, joined

LATER = "this kind of assertion has no proof rules yet"
COMPARED = ("=", "≠")
NOTHING = "nothing"
EACH = ("∀", "∃")


@dataclass(frozen=True)
class Run(Node):
    """``(q, d ← Wait(q)) ∥ Flip(p)``: a program runs once, with this noise.

    Attributes:
        results: What comes out, such as ``q`` and ``a[t]``.
        program: The program with what goes in, such as ``Wait(q)``.
        noise: The noise, such as ``Flip(p)``, or None for ``nothing``.
        on: The qubits that have the noise, such as ``q[0]``. Without a set in the text there are none, and the noise is on all qubits.
    """

    results: tuple[Name | Index, ...]
    program: Apply
    noise: Expression | None
    on: tuple[Expression, ...] = ()

    @property
    def call(self) -> str:
        """The program: ``q, d ← Wait(q)``."""
        return f"{', '.join(map(str, self.results))} ← {self.program}"

    @property
    def errors(self) -> str:
        """The noise and where it is: ``Flip(p)``, ``Flip(p) on {q[0], q[1]}``, or ``nothing``."""
        return str(self.noise or NOTHING) + f" on {{{', '.join(map(str, self.on))}}}" * bool(
            self.on
        )

    def __str__(self) -> str:
        return f"({self.call}) ∥ {self.errors}"


@dataclass(frozen=True)
class Loop(Node):
    """``for t ∈ {0..2} { (q, a[t] ← Wait(q)) ∥ Flip(p) }``: the same runs for each number."""

    over: tuple[Range, ...]
    body: tuple[Runs, ...]

    def __str__(self) -> str:
        head, inside = f"for {', '.join(map(str, self.over))} {{", " ;\n".join(map(str, self.body))
        if len(self.body) == 1 and "\n" not in inside:
            return f"{head} {inside} }}"
        return "\n".join([head, *(f"  {line}" for line in inside.split("\n")), "}"])


Runs: TypeAlias = Run | Loop


@dataclass(frozen=True)
class Assertion(Node):
    """A theorem as a tree.

    Attributes:
        name: Its name.
        parameters: ``p : ℝ``, and ``x : 𝔹`` or ``x : 𝔹^12``.
        range: For which numbers it is, such as ``0 ≤ p ≤ 1/2``.
        lets: Short names for events, and for numbers such as ``2·p·(1 − p)``.
        inputs: The registers at the beginning, such as ``q : Rep3``.
        known: What is known at the beginning, such as ``Z̄(q) = (−1)^x``.
        event: The event in ``ℙ[ … ]``, about the final state.
        low, value, high: ``low ≤ ℙ[ … ] ≤ high``, or ``ℙ[ … ] = value``.
        runs: The programs after ``≔``, each with its noise: ``q, d ← Wait(q) ∥ Flip(p)``.
        answer, decoder: ``c`` and ``Majority(d)``.
        sets: The sets of qubits that the noise model has, such as ``{q[i] | i ∈ {0..35}}`` for ``left``.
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
    runs: tuple[Runs, ...]
    answer: str
    decoder: Apply
    sets: tuple[tuple[str, Members], ...] = ()

    def __post_init__(self) -> None:
        for end in ("low", "value", "high"):
            if (of := getattr(self, end)) is not None:
                object.__setattr__(self, end, decimal(of))

    def __str__(self) -> str:
        head = " ".join([f"theorem {self.name}", *(f"({typed})" for typed in self.parameters)])
        lets = (*self.sets, *self.lets)
        given = [*map(str, self.range), *(f"let {name} ≔ {of}" for name, of in lets)]
        front = "".join(f"{part}, " for part in given)
        before, after, body = f"{{ {self.input} }}", f"{{ {self.says(self.event)} }}", self.body
        line = f"  ⊨ {front}{before} ↦ {after}"
        if len(line) > WIDTH:
            line = f"  ⊨ {front}{before}\n    ↦ {after}"
        return f"{head}\n{line}\n  ≔ " + body.replace("\n", "\n    ")

    @property
    def input(self) -> str:
        """What is at the beginning: ``q : Rep3, Z̄(q) = (−1)^x``."""
        return ", ".join(map(str, (*self.inputs, *self.known)))

    @property
    def body(self) -> str:
        """The programs, the noise and the decoder."""
        last = f"{self.answer} ← {self.decoder}"
        if self.only:
            return f"{self.only.call} ∥ {self.only.errors} ∥ {last}"
        return " ;\n".join([*map(str, self.runs), last])

    @property
    def on(self) -> tuple[Expression, ...]:
        """The qubits with noise, such as ``q[0]``, if the text names them."""
        return tuple(dict.fromkeys(qubit for run in self.every for qubit in run.on))

    @property
    def only(self) -> Run | None:
        """The run, if there is one, and no loop."""
        first, *more = self.runs
        return first if isinstance(first, Run) and not more else None

    @property
    def one(self) -> Run:
        """The only run, for what is about one program."""
        assert self.only
        return self.only

    @property
    def every(self) -> list[Run]:
        """All runs in the text. One in a loop is here once."""
        found, left = list[Run](), [*reversed(self.runs)]
        while left:
            if isinstance(one := left.pop(), Run):
                found.append(one)
            else:
                left += reversed(one.body)
        return found

    @property
    def noise(self) -> Expression:
        """The noise of the first program that has one."""
        return next(run.noise for run in self.every if run.noise)

    @property
    def everywhere(self) -> Assertion:
        """The same with the noise on all qubits."""

        def of(run: Runs) -> Runs:
            if isinstance(run, Run):
                return replace(run, on=())
            return replace(run, body=tuple(map(of, run.body)))

        return replace(self, runs=tuple(map(of, self.runs)))

    @property
    def results(self) -> tuple[str, ...]:
        """The names of what comes out: ``q``, ``a`` for all ``a[t]``, and ``d``."""
        parts = chain(*(run.results for run in self.every))
        return tuple(dict.fromkeys((x.of if isinstance(x, Index) else x).text for x in parts))

    def says(self, event: Expression | str, whole: bool = False) -> str:
        """The assertion for this event, also with the numbers instead of their short names."""
        of, short = f"ℙ[ {event} ]", self.short if whole else {}
        ends = (self.value, self.low, self.high)
        value, low, high = (x and ended(filled(x, short)) for x in ends)
        if value is not None:
            return f"{of} = {value}"
        if low is None:
            return f"{of} ≤ {high}"
        return f"{of} ≥ {low}" if high is None else f"{low} ≤ {of} ≤ {high}"

    @property
    def short(self) -> dict[str, Expression]:
        """The numbers with a short name: ``2·p·(1 − p)`` for ``u``."""
        found: dict[str, Expression] = {}
        for name, of in self.lets:
            if _is_number(of):
                found[name] = filled(of, found)
        return found

    @property
    def whole(self) -> Expression:
        """The event without short names, with ∀ and ∃ for all ranges."""
        return folded(self.plain, self.letter)

    @property
    def plain(self) -> Expression:
        """The event without short names, with all ranges written out."""
        names: dict[str, Expression] = {}
        for name, of in self.lets:
            names[name] = filled(of, names)
        return plain(filled(self.event, names))

    @property
    def facts(self) -> tuple[Expression, ...]:
        """What is known at the beginning, with all ranges written out."""
        return tuple(all_plain(self.known))

    @property
    def names(self) -> list[str]:
        """All names that the text gives to something, each as often as it does."""
        typed = chain(*(t.names for t in (*self.parameters, *self.inputs)))
        loops = (r.name for r in ranges_of(self.runs))
        lets = (name for name, _ in (*self.sets, *self.lets))
        return [*typed, *lets, *loops, *self.results, self.answer]

    @property
    def letter(self) -> str:
        """The name for the number in ``∀ i ∈ {0..11}, …``. Nothing else has it."""
        every = chain(LETTERS, (f"i{k}" for k in count()))
        return next(name for name in every if name not in self.names)

    def named(self, kind: str) -> tuple[str, ...]:
        """The parameters of this type."""
        return tuple(n for typed in self.parameters if typed.type.name == kind for n in typed.names)

    @property
    def bits(self) -> dict[str, tuple[str, ...]]:
        """The bits among the parameters, by name: ``x`` for ``x : 𝔹``, and ``x[0]`` and ``x[1]`` for ``x : 𝔹^2``."""
        return {
            n: tuple(f"{n}[{i}]" for i in range(_size(t.type))) if t.type.size else (n,)
            for t in self.parameters
            if t.type.name == "𝔹"
            for n in t.names
        }

    @property
    def ends(self) -> list[tuple[str, Expression]]:
        """``("=", 3·p² − 2·p³)``, or a lower and an upper end, without short names."""
        every = (("=", self.value), ("≥", self.low), ("≤", self.high))
        return [(sign, filled(of, self.short)) for sign, of in every if of is not None]


class Reader(Expressions):
    """Reads theorems."""

    signs, points = SIGNS, True

    def __init__(self, text: str) -> None:
        for i, line in enumerate(text.splitlines(), 1):
            if found := re.search(r"Σ|\\?\bsum\b", line.partition("--")[0]):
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
        sets: list[tuple[str, Members]] = []
        while self.now.text != "{":
            if self.take("let"):
                short = self.kind("word", "a short name for an event or a number")
                if self.now.text == "(":
                    raise self.later(f"{short}(…), an event with a number")
                self.need("≔", "and the event, or a number such as 2·p·(1 − p)")
                if self.now.text == "{":
                    sets.append((short, self.members()))
                else:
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
        runs = self.runs()
        answer = self.kind("word", "a name for the answer of the decoder, as in c ← Majority(d)")
        if self.now.text == ",":
            raise self.later("two answers")
        self.need("←", "and the decoder, such as Majority(d)")
        decoder = self.call("the decoder with the bits that it gets, such as Majority(d)")
        if self.now.text == ",":
            self.every(str(decoder.head), high or value)
        if self.now.text == "|":
            raise self.later("more than one decoder, or a condition")
        self.end("the theorem")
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
            runs,
            answer,
            decoder,
            tuple(sets),
            place=place,
        )

    def members(self) -> Members:
        """``{q[0], q[2]}``, ``{q[i] | i ∈ {0..35}}`` or ``{}``"""
        place, over = self.now.place, None
        self.need("{", "and the qubits of the set, such as {q[0], q[2]}")
        found = () if self.now.text == "}" else self.many(lambda: self.expression(5))
        if self.take("|"):
            over = self.range()
            if over.where:
                raise self.later("a set with a condition")
        self.need("}", "after the qubits of the set, such as {q[0], q[2]}")
        return Members(found, over, place=place)

    def every(self, decoder: str, high: Expression | None) -> None:
        """``, for every decoder D`` behind ``c ← D(d)``"""
        place = self.now.place
        self.need(",", "")
        for word in ("for", "every", "decoder", decoder):
            self.need(word, f"as in c ← {decoder}(d), for every decoder {decoder}")
        if high is not None:
            raise LanguageError(
                f"one of the decoders {decoder} never gives an answer, and then the event always happens. "
                "So only a lower end, ℙ[ … ] ≥ q, can be said about every decoder",
                place,
            )
        raise self.later("a lower end for every decoder")

    def runs(self) -> tuple[Runs, ...]:
        """``q, d ← Wait(q) ∥ Flip(p) ∥``, or several programs, each in parentheses and with ``;`` behind its noise."""
        if self.now.text not in ("(", "for"):
            place, (results, program) = self.now.place, self.program()
            self.need("|", "and the noise, such as Flip(p)")
            noise, on = self.noise()
            self.need("|", "and the decoder, such as c ← Majority(d)")
            return (Run(results, program, noise, on, place=place),)
        found: list[Runs] = []
        while not found or self.now.text in ("(", "for"):
            found.append(self.run())
            self.need(";", "and the next program, or the decoder, such as c ← Majority(d)")
        return tuple(found)

    def run(self) -> Runs:
        """``(q, d ← Wait(q)) ∥ Flip(p)``, or a loop."""
        place = self.now.place
        if self.take("for"):
            over = self.ranges()
            if some := next((r for r in over if r.where), None):
                raise LanguageError(f"a loop with a condition: {LATER}", some.place)
            self.need("{", "and what runs for each number")
            body = self.nested(lambda: self.many(self.run, ";"))
            self.need("}", "after what runs for each number")
            return Loop(over, body, place=place)
        self.need("(", "and a program with its noise, such as (q, d ← Wait(q)) ∥ Flip(p)")
        results, program = self.program()
        self.need(")", "after the program")
        self.need("|", f"and the noise, such as Flip(p), or {NOTHING}")
        return Run(results, program, *self.noise(), place=place)

    def noise(self) -> tuple[Expression | None, tuple[Expression, ...]]:
        """``Flip(p)``, ``Flip(p) on {q[0], q[1]}`` or ``nothing``"""
        if self.take(NOTHING):
            return None, ()
        noise = self.expression(5)
        if not self.take("on"):
            return noise, ()
        what = "the qubits with this noise, such as {q[0], q[1]}"
        self.need("{", f"and {what}")
        if self.now.text == "}":
            raise self.expected(what)
        found = self.many(lambda: self.expression(5))
        if self.now.text == "|":
            raise self.later("a set with a condition")
        self.need("}", f"after {what}")
        return noise, found

    def program(self) -> tuple[tuple[Name | Index, ...], Apply]:
        """``q, d ← Wait(q)``"""
        found = self.many(self.result)
        self.need("←", "and the program, such as q, d ← Wait(q)")
        return found, self.call("the program with what goes in, such as Wait(q)")

    def result(self) -> Name | Index:
        """``q``, or ``a[t]`` in a loop."""
        if self.now.kind != "word":
            raise self.expected("a name for each result of the program, as in q, d ← Wait(q)")
        found = self.part()
        if not isinstance(found, (Name, Index)):
            head = found.head if isinstance(found, Apply) else "Wait"
            raise LanguageError(
                f"write a name for each result of the program, as in q, d ← {head}(…)", found.place
            )
        return found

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
            known.append(self.each(4) if self.now.text in EACH else self.expression(4))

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
        """``Z̄(q) ≠ (−1)^(x ⊕ c)``, and such comparisons with ∧, ∨, ¬, ∀ and ∃."""
        return self.expression()

    def _expression(self, level: int) -> Expression:
        """Also ``∃ i ∈ {0..11}, …``, where the event for the numbers goes on as far as it can."""
        if self.now.text not in EACH:
            return super()._expression(level)
        if level:
            raise LanguageError(
                f"write ({self.now.text} …), in parentheses, if something stands before it",
                self.now.place,
            )
        return self.each(0)

    def each(self, level: int) -> Quantified:
        """``∀ i ∈ {0..11}, Z̄[i](q) = 1``"""
        place, sign = self.now.place, self.now.text
        self.at += 1
        if self.all[self.at + 1].text != "∈":
            raise LanguageError(f"write a range, as in {sign} i ∈ {{0..11}}, …", place)
        over = self.range()
        if over.where:
            raise LanguageError(f"a range with a condition: {LATER}", over.where.place)
        self.need(",", f"and what holds for {over.name}, such as Z̄[{over.name}](q) = 1")
        return Quantified(sign, over, self.expression(level), place=place)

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


def ranges_of(runs: tuple[Runs, ...]) -> Iterator[Range]:
    """The ranges of all loops."""
    for one in runs:
        if isinstance(one, Loop):
            yield from one.over
            yield from ranges_of(one.body)


def _check_set(qubits: Sequence[Expression], into: Collection[Expression]) -> None:
    """Whether a set for the noise has only qubits that go into the program, each one once."""
    for i, qubit in enumerate(qubits):
        if not (isinstance(qubit, Index) and isinstance(qubit.at, Number)):
            raise LanguageError(
                f"{qubit} is no qubit: write each one with its number, as in {{q[0], q[1]}}",
                qubit.place,
            )
        if qubit.of not in into:
            raise LanguageError(
                f"{qubit.of} does not go into the program, so it has no noise", qubit.place
            )
        if qubit in qubits[:i]:
            raise LanguageError(f"{qubit} stands twice in the set", qubit.place)


def _is_number(of: Expression) -> bool:
    """Whether this is a number such as ``2·p·(1 − p)``, and no event."""
    if isinstance(of, Unary):
        return of.sign == "−" and _is_number(of.of)
    if isinstance(of, Binary):
        return of.sign in ("+", "−", "·", "/", "^") and all(map(_is_number, of.parts))
    return isinstance(of, (Number, Name))


def _size(of: Type) -> int:
    """12 for ``𝔹^12``, and 0 for all that is not like this."""
    many = of.size.value if isinstance(of.size, Number) and not of.columns else 0
    return many if of.name == "𝔹" and isinstance(many, int) else 0


def finished(of: Assertion) -> Assertion:
    """The tree with ``0 ≤ p`` where only ``p ≤ 1/2`` was written: a rate is not negative, and the text says it. And with
    ``∀ i ∈ {0..11}, …`` or ``∃ i ∈ {0..11}, …`` where the same is said about each number of a range.

    Raises:
        LanguageError: If there is a mistake that the grammar does not see.
    """
    for part in of.range:
        if not (isinstance(part, Binary) and part.sign in ("≤", "≥")):
            raise LanguageError(
                f"{part} says not for which numbers the theorem is, as 0 ≤ p ≤ 1/2 does", part.place
            )
    events = {name for name, event in of.lets if not _is_number(event)}
    every = (*of.known, of.event, *(event for name, event in of.lets if name in events))
    if again := next((r for r in chain(*map(ranges, every)) if r.name in of.names), None):
        raise LanguageError(f"two things have the name {again.name}", again.place)
    for part in of.known:
        if any(
            not (isinstance(x, Binary) and x.sign == "=" and len(x.parts) == 2)
            for x in all_plain([part])
        ):
            raise LanguageError(
                f"{part} says not what is at the beginning, as Z̄(q) = (−1)^x does", part.place
            )
    start = [n for typed in (*of.parameters, *of.inputs) for n in typed.names]
    start += [name for name, _ in (*of.sets, *of.lets)]
    into = {str(a) for run in of.every for a in run.program.arguments}
    stay = [n for n in start if n not in into]
    loops = [r.name for r in ranges_of(of.runs)]
    each = ([str(x) for x in run.results] for run in of.every)
    for names in (start, *each, [*stay, *loops, *of.results, of.answer], [*start, *loops]):
        if twice := next((n for i, n in enumerate(names) if n in names[:i]), None):
            raise LanguageError(f"two things have the name {twice}", of.place)
    for x in of.only.results if of.only else ():
        if isinstance(x, Index):
            raise LanguageError(
                f"{x} is a part, for a program that runs several times. Write a name such as d",
                x.place,
            )
    if not any(run.noise for run in of.every):
        raise LanguageError("no program of this theorem has noise", of.runs[0].place)
    for typed in of.parameters:
        if str(typed.type) not in ("ℝ", "𝔹") and _size(typed.type) < 2:
            raise LanguageError(
                f"a parameter is a number, ℝ, or a bit, 𝔹, or many bits, such as 𝔹^12, not {typed.type}",
                typed.place,
            )
    numbers = {*of.named("ℝ")}
    for part in (*of.range, *of.short.values(), *(of for _, of in of.ends)):
        for name in used(part):
            if name.text not in numbers:
                raise LanguageError(
                    f"{name} is no number: write ({name} : ℝ) after the name of the theorem",
                    name.place,
                )
    given_to = [*chain(*(used(run.noise) for run in of.every))]
    sets = {short: qubits.plain for short, qubits in of.sets}
    if other := next((n for n in given_to if n.text not in numbers and n.text not in sets), None):
        raise LanguageError(
            f"{other} is no parameter: write ({other} : ℝ) after the name of the theorem, or, if it is a set of qubits, let {other} ≔ {{q[0], q[1]}}",
            other.place,
        )
    if left := next((n for n in sets if n not in map(str, given_to)), None):
        raise LanguageError(f"no noise of this theorem has the set {left}", sets[left].place)
    for _ in comparisons(of.plain):
        pass
    for run in of.every:
        _check_set(run.on, run.program.arguments)
    registers = [Name(n) for typed in of.inputs for n in typed.names if n in into]
    for short, qubits in sets.items():
        _check_set(qubits.parts, registers)
        ordered = [
            x
            for r in registers
            for x in sorted(qubits.parts, key=lambda x: x.at.value)  # type: ignore[union-attr]
            if isinstance(x, Index) and x.of == r
        ]
        sets[short] = replace(qubits, parts=tuple(ordered)).folded(of.letter)

    def spelled(part: Expression) -> Binary:
        assert isinstance(part, Binary)
        parts = part.parts if part.sign == "≤" else tuple(reversed(part.parts))
        if isinstance(parts[0], Name):
            parts = (Number(0), *parts)
        return Binary("≤", parts, place=part.place)

    given = [*map(spelled, of.range)]
    # 0 ≤ p and p ≤ 1/3 are one range
    longer = [r.parts[:2] for r in given if len(r.parts) > 2]
    return replace(
        of,
        range=tuple(r for r in given if r.parts not in longer),
        known=tuple(all_folded(of.facts, of.letter)),
        event=folded(plain(of.event), of.letter),
        lets=tuple(
            (name, folded(plain(event), of.letter) if name in events else event)
            for name, event in of.lets
        ),
        sets=tuple(sets.items()),
    )


def read(text: str) -> Assertion:
    """The tree of a text.

    Raises:
        LanguageError: If there is a mistake in it. The message has the line and the column.
    """
    return finished(Reader(text).theorem())


__all__ = ["Assertion", "Loop", "Reader", "Run", "Runs", "comparisons", "finished", "read", "used"]
