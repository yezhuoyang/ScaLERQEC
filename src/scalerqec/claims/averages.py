"""The assertion about the mean number of calls, for a program that calls another one as often as the results say.

`Average.of` reads the calls from the program. ``str(…)`` is the text that Lean prints for the same assertion (``AverageCalls.text``),
`read` gives the assertion back from this text, and `Average.lean` writes it for Lean.
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal
from fractions import Fraction
from math import ceil, floor
from string import ascii_lowercase
from typing import TYPE_CHECKING, TypeAlias

from ..language.expressions import Apply, Binary, Expression, Expressions, Index, Name, Number
from ..language.source import LanguageError
from ..logicalq._noise_lean import Writer, row
from ..logicalq._noise_lean import text as quoted
from ..logicalq._syntax import Bind, For, If, Return, Step, While
from .derived import SIGNS
from .ends import ended

if TYPE_CHECKING:
    from ..logicalq import Program

INSIDE = "  "


@dataclass(frozen=True)
class Differ:
    """``if a ≠ b { yes } else { no }``. If ``b`` is ``"0"``, one of the results ``a`` is 1."""

    a: str
    b: str
    yes: Calls = ()
    no: Calls = ()

    def __str__(self) -> str:
        return f"{self.a} ≠ {self.b}"


@dataclass(frozen=True)
class Gives:
    """``u ← c`` or ``u ← 0``: what the program returns at an end."""

    name: str
    value: str

    def __str__(self) -> str:
        return f"{self.name} ← {self.value}"


Calls: TypeAlias = "tuple[str | Differ | Gives, ...]"
"""The names of what the calls return, one after the other. A decision is the last one, and the calls after it are in its two parts."""


def _any(of: Calls) -> bool:
    """Whether there is a call, or a result."""
    return any(not isinstance(x, Differ) or _any(x.yes) or _any(x.no) for x in of)


def _empty(of: Calls) -> bool:
    """Whether there is a decision without a call after it."""
    return any(not _any((x,)) or _empty(x.yes) or _empty(x.no) for x in of if isinstance(x, Differ))


def calls(of: Program, gives: str = "") -> tuple[Program, Calls]:
    """Which program it calls, and when. The calls have the names a, b, c, … in their order. With `gives`, each end says what this result is there.

    Raises:
        LanguageError: If it calls none or several ones, or if a decision before a call is no comparison of the results of two calls.
    """
    from ..logicalq import Program

    called = dict[str, Program]()
    last = of.definition.body[-1] if of.definition.body else None
    taken = {str(x) for x in last.names} if isinstance(last, (Bind, Return)) else set()
    fresh = [x for x in ascii_lowercase if x not in taken]
    Known: TypeAlias = "Mapping[str, str | tuple[str, str] | Expression]"

    def bits(name: str) -> int:
        """How many bits a call returns."""
        (one,) = called.values()
        size = one.definition.results[1].type.size
        return int(str(size)) if size else 1

    def compared(condition: Expression, known: Known) -> tuple[str, str]:
        """The two calls whose results are not the same if the condition holds, or a call and 0."""
        parts = condition.parts if isinstance(condition, Binary) and condition.sign == "∨" else ()
        pairs = [
            x.parts if isinstance(x, Binary) and x.sign == "≠" else (x, Number(0))
            for x in parts or (condition,)
        ]
        names = {tuple(str(y.of) if isinstance(y, Index) else str(y) for y in x) for x in pairs}
        places = [{str(y.at) for y in x if isinstance(y, Index)} for x in pairs]
        if len(names) == 1:
            a, b = (known.get(x, x) for x in names.pop())
            if a in fresh and (b in fresh or b == "0"):
                every = [{str(i)} for i in range(bits(a))]
                if places == every or (places == [set()] and (b != "0" or len(every) == 1)):
                    return a, b
        raise LanguageError(
            f"'{condition}' does not compare all results of two calls", condition.place
        )

    def decided(condition: Expression, known: Known) -> bool | tuple[str, str]:
        """What the condition compares, or its value if it is always the same."""
        one = condition
        if isinstance(one, Binary) and one.sign == "=" and one.parts[1:] == (Number(1),):
            one = one.parts[0]
        value = known.get(str(one), one)
        if isinstance(value, tuple):
            return value
        return bool(value.value) if isinstance(value, Number) else compared(condition, known)

    def copied(step: For, known: Known) -> dict[str, str | Expression]:
        """``for i ∈ {0..5} { u[i] ← b[i] }`` is ``u ← b``, and ``u[i] ← 0`` is ``u ← 0``. Nothing is known after another loop."""
        out = dict[str, str | Expression]()
        for x in step.body:
            if isinstance(x, Bind) and isinstance(to := x.names[0], Index):
                (one, *more), value = step.over, x.value
                source = known.get(str(value.of), "") if isinstance(value, Index) else ""
                whole = not more and str(to.at) == one.name and str(one.first) == "0"
                whole = whole and one.where is None and int(str(one.last)) + 1 == bits("")
                if (
                    whole
                    and isinstance(value, Index)
                    and str(value.at) == str(to.at)
                    and source in fresh
                ):
                    out[str(to.of)] = source
                else:
                    zero = whole and str(value) == "0"
                    out[str(to.of)] = "0" if zero else Name("?")
        return out

    def called_in(steps: Sequence[Step]) -> bool:
        """Whether a program is called there."""
        parts = [y for x in steps if isinstance(x, (For, While)) for y in x.body]
        parts += [y for x in steps if isinstance(x, If) for y in (*x.yes, *x.no)]
        values = [x.value for x in steps if isinstance(x, Bind)]
        heads = {str(x.head) for x in values if isinstance(x, Apply)}
        return any(isinstance(of.library.get(x), Program) for x in heads) or (
            bool(parts) and called_in(parts)
        )

    def end(value: object) -> str:
        """What is returned: the results of a call, or zeros."""
        if value in fresh or value == "0":
            return str(value)
        raise LanguageError(f"at an end of {of.definition.name}, {gives} is no result of a call")

    def walk(steps: Sequence[Step], known: Known, turn: int) -> Calls:
        found, known = list[str | Differ | Gives](), dict(known)
        yes: tuple[Step, ...]
        no: tuple[Step, ...]
        for number, step in enumerate(steps):
            rest = steps[number + 1 :]
            if isinstance(step, While) and str(step.most) == "0":
                continue
            if isinstance(step, (If, While)):
                if isinstance(step, While):
                    again = replace(step, most=Number(int(str(step.most)) - 1))
                    yes, no = (*step.body, again), ()
                else:
                    yes, no = step.yes, step.no
                now = decided(step.condition, known)
                if isinstance(now, bool):
                    return (*found, *walk((*(yes if now else no), *rest), known, turn))
                if called_in(rest):
                    raise LanguageError("no call can stand below a decision", rest[0].place)
                ways = (walk((*way, *rest), known, turn) for way in (yes, no))
                return (*found, Differ(*now, *ways))
            if isinstance(step, For):
                if called_in(step.body):
                    raise LanguageError("no call can stand in a loop", step.place)
                known |= copied(step, known)
            if not isinstance(step, Bind) or not isinstance(step.value, Expression):
                continue
            value, name = step.value, str(step.names[-1])
            one = of.library.get(str(value.head)) if isinstance(value, Apply) else None
            if isinstance(one, Program):
                called[one.definition.name] = one
                if len(called) > 1:
                    raise LanguageError(f"{of.definition.name} calls two programs", step.place)
                known[name] = fresh[turn]
                found.append(fresh[turn])
                turn += 1
            else:
                try:
                    known[name] = known.get(str(value)) or compared(value, known)
                except LanguageError:
                    known[name] = value
        return (*found, *([Gives(gives, end(known.get(gives)))] if gives else []))

    tree = walk(of.definition.body, {}, 0)
    if not called:
        raise LanguageError(f"{of.definition.name} calls no program")
    return next(iter(called.values())), tree


def _expression(text: str) -> Expression:
    reader = type("Rates", (Expressions,), {"points": True})(text)
    return reader.expression()


@dataclass(frozen=True)
class Average:
    """An assertion about the mean of a counter. The parts are the text that stands in it."""

    name: str
    numbers: tuple[str, ...]
    range: tuple[str, ...]
    """``p = 1/100`` or ``0 ≤ p ≤ 1``"""
    input: str
    """``q : Color(3)``"""
    ends: tuple[tuple[str, str], ...]
    """``(("≥", "3.1"), ("≤", "3.2"))``"""
    calls: str
    """the name of the program"""
    tree: Calls
    round: str
    """the name of the program that it calls"""
    results: str
    spec: tuple[str, ...]
    noise: str
    """``CatGates(p, data)``"""
    sets: tuple[str, ...] = ()
    """``data ≔ {q[i] | i ∈ {0..6}}``"""
    counter: str = "rounds"

    @classmethod
    def of(
        cls,
        name: str,
        program: Program,
        *,
        numbers: Sequence[str] = ("p",),
        range: Sequence[str],
        ends: Sequence[tuple[str, str]],
        noise: str,
        sets: Sequence[str] = (),
        counter: str = "rounds",
    ) -> Average:
        """The assertion about the calls of this program."""
        one, tree = calls(program)
        return cls(
            name=name,
            numbers=tuple(numbers),
            range=tuple(range),
            input=str(program.definition.parameters[0]),
            ends=tuple(ends),
            calls=program.definition.name,
            tree=tree,
            round=one.definition.name,
            results=one.definition.results[1].names[0],
            spec=tuple(map(str, one.definition.flows)),
            noise=noise,
            sets=tuple(sets),
            counter=counter,
        )

    @property
    def block(self) -> str:
        """The name of the block."""
        return self.input.split(" ")[0]

    @property
    def asks(self) -> str:
        """``𝔼[ rounds ]``"""
        return f"𝔼[ {self.counter} ]"

    @property
    def lines(self) -> tuple[str, ...]:
        """The lines of the text, as Lean prints them."""
        q = self.block
        return (
            " ".join([f"theorem {self.name}", *(f"({n} : ℝ)" for n in self.numbers)]),
            ", ".join(self.range),
            f"{{ {self.input}, any state of the code }}",
            f"{{ {between(self.asks, self.ends)} }}",
            f"{self.counter} ← {self.calls}({q})",
            *(INSIDE + x for x in self._calls(self.tree)),
            f"{INSIDE}{self.counter} counts the calls of {self.round}"
            + ", and … has none" * _empty(self.tree),
            f"{INSIDE}{self.round}({q}) : ({q}, {self.results}) ⊨ {', '.join(self.spec)}",
            self.noise,
            *(INSIDE + x for x in self.sets),
        )

    def _calls(self, of: Calls) -> Iterator[str]:
        for x in of:
            if isinstance(x, str):
                yield f"{self.block}, {x} ← {self.round}({self.block})"
            elif isinstance(x, Gives):
                yield str(x)
            elif not _any((x,)):
                yield f"if {x} {{ … }}"
            else:
                yield f"if {x} {{"
                yield from self._inside(x.yes)
                if _any(x.no):
                    yield "} else {"
                    yield from self._inside(x.no)
                yield "}"

    def _inside(self, of: Calls) -> Iterator[str]:
        return (INSIDE + x for x in (self._calls(of) if _any(of) else ["…"]))

    def __str__(self) -> str:
        return "\n".join(self.lines)

    @property
    def ways(self) -> tuple[tuple[str, int], ...]:
        """The ways after the decisions, in the order of Lean: ``ℙ[ a ≠ b ∧ b ≠ c ]``, and how many calls come before the next decision."""

        def go(of: Calls, before: tuple[str, ...]) -> Iterator[tuple[str, int]]:
            for x in of:
                if isinstance(x, Differ):
                    for sign, next_ in (("≠", x.yes), ("=", x.no)):
                        now = (*before, f"{x.a} {sign} {x.b}")
                        yield f"ℙ[ {' ∧ '.join(now)} ]", first(next_)
                        yield from go(next_, now)

        return tuple(go(self.tree, ()))

    @property
    def split(self) -> str:
        """``𝔼[ rounds ] = 2 + ℙ[ a ≠ b ] + ℙ[ a ≠ b ∧ b ≠ c ]``"""
        more = [f"{k}·{x}" if k > 1 else x for x, k in self.ways if k]
        return f"{self.asks} = {' + '.join([str(first(self.tree)), *more])}"

    def added(
        self, ways: Sequence[tuple[Fraction, Fraction]], digits: int
    ) -> list[tuple[tuple[str, str], tuple[str, str]]]:
        """The two ends of each way that has calls, with so many digits after the point, rounded down and up, and at last those of the mean. They are
        the sum of the numbers that stand there, so that a reader can add them by hand.
        """
        size = 10**digits
        ends = [(floor(low * size), ceil(high * size)) for low, high in ways]
        times = [k for _, k in self.ways if k]
        ends.append(
            tuple(
                first(self.tree) * size + sum(k * x for k, x in zip(times, side, strict=True))
                for side in zip(*ends, strict=True)
            )
        )
        shown = [[f"{Decimal(x).scaleb(-digits):f}" for x in both] for both in ends]
        return [(("≥", low), ("≤", high)) for low, high in shown]

    def lean(self, qubits: tuple[int, int], **parts: str) -> str:
        """The assertion for Lean, and the text that Lean has to print for it.

        Args:
            qubits: How many qubits the program has that is called, and how many the whole program.
            parts: The names of ``program``, ``body``, ``spec``, ``noise`` and ``turns`` in Lean, and that of ``data`` if the noise has sets.
        """
        write = Writer(dict.fromkeys(self.numbers, "ℝ"))
        ends = [f"(.{SIGNS[sign]}, {write.rate(_expression(x))})" for sign, x in self.ends]
        fields = {
            "name": quoted(self.name),
            "numbers": row([*map(quoted, self.numbers)]),
            "range": row([row([write.rate(y) for y in _chain(x)]) for x in self.range]),
            "ends": row(ends),
            "counter": quoted(self.counter),
            "calls": quoted(self.calls),
            "round": quoted(self.round),
            "tree": tree(self.tree),
            **parts,
        }
        return "\n".join(
            [
                "/-- The assertion. -/",
                f"def assertion : AverageCalls {qubits[0]} {qubits[1]} where",
                *(f"  {name} := {x}" for name, x in fields.items()),
                "",
                "#guard assertion.text = [",
                *(f"  {quoted(x)}," for x in self.lines[:-1]),
                f"  {quoted(self.lines[-1])}]",
            ]
        )


def between(of: str, ends: Sequence[tuple[str, str]]) -> str:
    """``3.1 ≤ 𝔼[ rounds ] ≤ 3.2``"""
    said = {sign: ended(_expression(x)) for sign, x in ends}
    if said.keys() == {"≥", "≤"}:
        return f"{said['≥']} ≤ {of} ≤ {said['≤']}"
    ((sign, x),) = said.items()
    return f"{of} {sign} {x}"


def first(of: Calls) -> int:
    """How many calls come before the first decision."""
    return sum(isinstance(x, str) for x in of)


def tree(of: Calls) -> str:
    """The calls for Lean."""
    one = ".done"
    for x in reversed(of):
        if isinstance(x, Gives):
            one = f".done (some ({quoted(x.name)}, {quoted(x.value)}))"
        elif isinstance(x, str):
            one = f".call {quoted(x)} {one if one == '.done' else f'({one})'}"
        else:
            b = "none" if x.b == "0" else f"(some {quoted(x.b)})"
            yes, no = (y if y == ".done" else f"({y})" for y in map(tree, (x.yes, x.no)))
            one = f".differ {quoted(x.a)} {b} {yes} {no}"
    return one


def _chain(text: str) -> list[Expression]:
    """``p = 1/100`` is ``1/100 ≤ p ≤ 1/100``."""
    if " = " in text:
        name, value = map(_expression, text.split(" = "))
        return [value, name, value]
    return [*map(_expression, text.split(" ≤ "))]


def read(text: str) -> Average:
    """The assertion from its text.

    Raises:
        LanguageError: If this is no text of such an assertion.
    """
    rest = text.split("\n")

    def need(form: str) -> tuple[str, ...]:
        found = re.fullmatch(form, rest[0]) if rest else None
        if not found:
            raise LanguageError(f"'{rest[0] if rest else ''}' is not expected here")
        rest.pop(0)
        return found.groups()

    name, numbers = need(r"theorem (\w+)((?: \(\w+ : ℝ\))*)")
    (range_,) = need(r"(.*)")
    (input_,) = need(r"\{ (.*), any state of the code \}")
    (ends,) = need(r"\{ (.*) \}")
    counter, program, q = need(r"(\w+) ← (\w+)\((\w+)\)")

    def tree(margin: str) -> Calls:
        found = list[str | Differ]()
        while call := re.fullmatch(rf"{margin}{q}, (\w+) ← \w+\({q}\)", rest[0]):
            found.append(call[1])
            rest.pop(0)
        if decision := re.fullmatch(rf"{margin}if (\w+) ≠ (\w+) \{{( … \}})?", rest[0]):
            rest.pop(0)
            yes: Calls = ()
            no: Calls = ()
            if not decision[3]:
                yes = inside(margin)
                if rest[0] == f"{margin}}} else {{":
                    rest.pop(0)
                    no = inside(margin)
                need(rf"{margin}\}}")
            found.append(Differ(decision[1], decision[2], yes, no))
        return tuple(found)

    def inside(margin: str) -> Calls:
        if rest[0] == f"{margin}{INSIDE}…":
            rest.pop(0)
            return ()
        return tree(margin + INSIDE)

    made = tree(INSIDE)
    (round_,) = need(rf"{INSIDE}{counter} counts the calls of (\w+)(?:, and … has none)?")
    results, spec = need(rf"{INSIDE}{round_}\({q}\) : \({q}, (\w+)\) ⊨ (.*)")
    (noise,) = need(r"(\S.*)")
    of = Average(
        name=name,
        numbers=tuple(re.findall(r"\((\w+) :", numbers)),
        range=tuple(range_.split(", ")),
        input=input_,
        ends=_ends(ends, f"𝔼[ {counter} ]"),
        calls=program,
        tree=made,
        round=round_,
        results=results,
        spec=tuple(re.split(r", (?=\S+\([^)]*\) ↦|1 ↦)", spec)),
        noise=noise,
        sets=tuple(x.removeprefix(INSIDE) for x in rest),
        counter=counter,
    )
    if str(of) != text:
        raise LanguageError("this text has another form")
    return of


def _ends(text: str, of: str) -> tuple[tuple[str, str], ...]:
    left, _, right = text.partition(of)
    if left:
        return (("≥", left.removesuffix(" ≤ ")), ("≤", right.removeprefix(" ≤ ")))
    sign, _, value = right.strip().partition(" ")
    return ((sign, value),)
