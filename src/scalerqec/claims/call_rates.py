"""The assertion about a logical error rate, for a program that calls another one as often as the results say.

At each end the program says which result it returns: ``u ← c`` or ``u ← 0``. Then a last program measures all checks without noise, and a decoder
answers. `CallRate.of` reads the calls from the program, and ``str(…)`` is the text that Lean prints for the same assertion (``RateCalls.text``).
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor
from typing import TYPE_CHECKING

from .averages import INSIDE, Average, Calls, Differ, between, calls

if TYPE_CHECKING:
    from ..logicalq import Program


@dataclass(frozen=True)
class Answer:
    """``g ← Lookup(u[3..5] ⊕ s[3..5])``: the name of an answer, and what the decoder gets."""

    name: str
    takes: tuple[str, ...]
    first: int
    last: int

    def text(self, decoder: str) -> str:
        """The same as it stands in the assertion."""
        places = f"[{self.first}..{self.last}]"
        return f"{self.name} ← {decoder}({' ⊕ '.join(x + places for x in self.takes)})"


@dataclass(frozen=True)
class CallRate:
    """An assertion about an error rate. The parts are the text that stands in it."""

    calls: Average
    """the calls of the program and the noise, without ends"""
    ends: tuple[tuple[str, str], ...]
    bit: str
    known: str
    """``Z̄(q) = (−1)^x``: what is known at the beginning, where the bit x is not known"""
    gives: str
    after: str
    left: str
    promise: tuple[str, ...]
    """the name of the last program, of its results, and its specification"""
    decoder: str
    answers: tuple[Answer, ...]
    event: str
    """``Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g)``"""

    @classmethod
    def of(
        cls,
        name: str,
        program: Program,
        after: Program,
        decoder: str,
        *,
        range: Sequence[str],
        noise: str,
        known: str,
        gives: str,
        answers: Sequence[Answer],
        event: str,
        numbers: Sequence[str] = ("p",),
        sets: Sequence[str] = (),
        bit: str = "x",
        ends: Sequence[tuple[str, str]] = (),
    ) -> CallRate:
        """The assertion about the calls of this program."""
        own = Average.of(
            name, program, numbers=numbers, range=range, ends=(), noise=noise, sets=sets
        )
        last = after.definition
        return cls(
            calls=replace(own, tree=calls(program, gives)[1]),
            ends=tuple(ends),
            bit=bit,
            known=known,
            gives=gives,
            after=last.name,
            left=last.results[1].names[0],
            promise=tuple(map(str, last.flows)),
            decoder=decoder,
            answers=tuple(answers),
            event=event,
        )

    @property
    def asks(self) -> str:
        """``ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ]``"""
        return f"ℙ[ {self.event} ]"

    def told(self, of: str, ends: Sequence[tuple[str, str]]) -> tuple[str, ...]:
        """Both ends of ``ℙ[ … ]``. For all p, where the upper one is the lower one and a rest, these are two lines: ``L(p) ≤ ℙ[ … ] ≤ L(p) + 100·p⁹``, and what
        L(p) is.
        """
        said = dict(ends)
        low, high = (said.get(x, "") for x in "≥≤")
        if not (low and high.startswith(f"{low} + ")):
            return (between(of, ends),)
        name = f"L({', '.join(self.calls.numbers)})"
        return f"{name} ≤ {of} ≤ {name}{high.removeprefix(low)}", f"{name} = {low}"

    @property
    def lines(self) -> tuple[str, ...]:
        """The lines of the text, as Lean prints them."""
        own, q = self.calls, self.calls.block
        round_ = f"{own.round}({q}) : ({q}, {own.results}) ⊨ {', '.join(own.spec)}"
        both, *what = self.told(self.asks, self.ends)
        return (
            " ".join(
                [
                    f"theorem {own.name}",
                    *(f"({n} : ℝ)" for n in own.numbers),
                    f"({self.bit} : 𝔹)",
                ]
            ),
            ", ".join(own.range),
            f"{{ {own.input}, {self.known} }}",
            f"{{ {both} }}",
            *(INSIDE + x for x in what),
            f"({q}, {self.gives} ← {own.calls}({q})) ∥ {own.noise}",
            *(INSIDE + x for x in own._calls(own.tree)),
            INSIDE + round_,
            *(INSIDE + x for x in own.sets),
            f"({q}, {self.left} ← {self.after}({q})) ∥ nothing",
            f"{INSIDE}{self.after}({q}) : ({q}, {self.left}) ⊨ {', '.join(self.promise)}",
            *(x.text(self.decoder) for x in self.answers),
        )

    def __str__(self) -> str:
        return "\n".join(self.lines)

    @property
    def ways(self) -> tuple[str, ...]:
        """``ℙ[ a ≠ b ∧ the event ]`` for each way from the beginning to an end, in the order of Lean."""

        def go(of: Calls, before: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
            split = of[-1] if of and isinstance(of[-1], Differ) else None
            if split is None:
                yield before
                return
            yield from go(split.yes, (*before, f"{split.a} ≠ {split.b}"))
            yield from go(split.no, (*before, f"{split.a} = {split.b}"))

        return tuple(f"ℙ[ {' ∧ '.join([*x, self.event])} ]" for x in go(self.calls.tree, ()))

    def added(
        self, ways: Sequence[tuple[Fraction, Fraction]], digits: int
    ) -> list[tuple[tuple[str, str], tuple[str, str]]]:
        """The two ends of each way with so many digits after the point, rounded down and up, and at last those of the rate. They are the sum of the numbers
        that stand there, so that a reader can add them by hand.
        """
        size = 10**digits
        ends = [(floor(low * size), ceil(high * size)) for low, high in ways]
        low, high = zip(*ends, strict=True)
        shown = [
            [f"{Decimal(x).scaleb(-digits):f}" for x in both]
            for both in (*ends, (sum(low), sum(high)))
        ]
        return [(("≥", low), ("≤", high)) for low, high in shown]


def answers(bits: int, table: Sequence[int], decoder: str) -> str:
    """``Lookup: 000 ↦ 0, 100 ↦ 1, …``: what the decoder answers for each number, whose lowest bit stands first."""
    given = ("".join(str(k >> i & 1) for i in range(bits)) for k in range(1 << bits))
    return f"{decoder}: {', '.join(f'{x} ↦ {y}' for x, y in zip(given, table, strict=True))}"
