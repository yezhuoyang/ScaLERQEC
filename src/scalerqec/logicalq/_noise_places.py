"""What a noise model does at each kind of place: a table for people, and examples against wrong promises.

No proof depends on this. A promise that has an example against it is not proved, and Lean is not asked.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from fractions import Fraction
from itertools import islice, product
from typing import Any, NamedTuple

from ..language.expressions import Binary, Expression, Name, Number
from ..language.shown import listed, many
from ._noise_rules import Rules, cases, every_word, exact, names_of, number
from ._noise_syntax import Channel, Happens, Ideal, NoiseDef, Rule, Where, others, paulis
from ._walk import KINDS, MEASURE, MEASURE_RESET, PARITY, RESET

MOST = {"depolarize": Fraction(3, 4), "depolarize₂": Fraction(15, 16)}
"""The largest probabilities that Stim allows, if they are not 1."""
KNOWN = ("H", "CX", "R", "M")
"""Operations that everybody knows are better examples."""
NEARLY = Fraction(1, 10**30)
"""Roots have 50 digits only, so a smaller difference is none."""


# The table


class Chance(NamedTuple):
    """The probability that a channel does something.

    Attributes:
        each: Whether every qubit has such a channel for itself.
        some: This probability, for one of them.
        most: The largest that Stim allows.
        rates: The numbers of its outcomes.
    """

    each: bool
    some: Expression
    most: Fraction
    rates: tuple[Expression, ...]


def chance(channel: Happens, qubits: tuple[str, ...], size: int) -> Chance:
    """The numbers of a channel at a place with so many qubits."""
    if isinstance(channel, Channel):
        some = channel.rate
        if channel.kind == "uniform":  # one of the outcomes is that nothing happens
            every = 2 * 4**size
            some = Binary("·", (Binary("/", (Number(every - 1), Number(every))), some))
        each = channel.kind in ("depolarize", "flip")
        return Chance(each, some, MOST.get(channel.kind, Fraction(1)), (channel.rate,))
    names = names_of(channel, qubits)
    parts = [rate for of, rate in channel.parts if {*(paulis(of) or {}).values()} - {"I"}]
    rates = tuple(rate for _, rate in channel.parts)
    if channel.others:
        count = len(others(channel, names))
        parts.append(_times(count, channel.others))
        rates += (channel.others,)
    some = Number(0) if not parts else parts[0] if len(parts) == 1 else Binary("+", tuple(parts))
    return Chance(names == ("",), some, Fraction(1), rates)


def _times(count: int, rate: Expression) -> Expression:
    return rate if count == 1 else Binary("·", (Number(count), rate))


class Example(NamedTuple):
    """A small circuit with a place of some kind.

    Attributes:
        circuit: Its text.
        where: The place, for people.
        qubits: Its qubits.
        during: What the operations of its time step are called.
    """

    circuit: str
    where: str
    qubits: tuple[int, ...]
    during: frozenset[str] = frozenset()


class Row(NamedTuple):
    """Places that are alike.

    Attributes:
        name: What people call them.
        rules: The rules that count there, each with those of its channels that do.
        size: How many qubits there are, or 0 for any number from 3 on.
        operation: The name of an operation of this kind, or the mark.
        half: "measure" or "reset" for a half of a measure-reset.
    """

    name: str
    rules: tuple[tuple[Rule, tuple[Happens, ...]], ...]
    size: int = 1
    operation: str = ""
    half: str = ""

    @property
    def chances(self) -> list[tuple[Rule, Chance]]:
        """The numbers of all channels there."""
        return [
            (rule, chance(channel, rule.where.qubits, self.size or 3))
            for rule, channels in self.rules
            for channel in channels
        ]

    @property
    def some(self) -> Expression:
        """The probability that something happens there. ``w`` is the number of qubits."""
        parts = [c for _, c in self.chances]
        if not parts:
            return Number(0)
        if len(parts) == 1 and (self.size == 1 or not parts[0].each):
            return parts[0].some
        left: list[Expression] = []
        for c in parts:
            rest = Binary("−", (Number(1), c.some))
            power = self.size if c.each else 1
            left.append(
                rest if power == 1 else Binary("^", (rest, Number(power) if power else Name("w")))
            )
        return Binary("−", (Number(1), left[0] if len(left) == 1 else Binary("·", tuple(left))))

    def examples(self, first: int) -> Iterator[Example]:
        """Circuits with such a place at the qubit `first`, and at those after it."""
        kinds = [rule.where.kind for rule, _ in self.rules]
        size = self.size or 3
        qubits = tuple(range(first, first + size))
        if kinds[0] == "operation":
            line = _line(self.operation, qubits)
            yield Example(line, line, qubits)
            return
        if kinds[0] == "at":
            line = (
                f"{'II' if size == 2 else 'I'}_ERROR[{self.operation}] {' '.join(map(str, qubits))}"
            )
            yield Example(line, line, qubits)
            return
        own = [f"H {first}"] if kinds == ["wait"] else []
        reads = "wait" in kinds
        named = self.rules[0][0].where.names if kinds[0] == "idle" else ()
        steps: list[list[tuple[str, int]]] = [[("H", 1)], []] if not named else []
        steps += [[(name, least)] for _, name, least in cases(named)] if named else []
        if reads:
            steps = [s if any(map(_reads, s)) else [*s, ("M", 1)] for s in steps[::-1]]
            steps += [[("R", 1)]]
        for step in steps:
            lines, at, during = list(own), first + 1, frozenset[str]()
            for name, least in step:
                lines.append(_line(name, tuple(range(at, at + least))))
                at, during = at + least, during | every_word(name, least)
            there = f"during {' and '.join(lines)}" if lines else "during an empty time step"
            circuit = "\n".join([*lines, "TICK", f"H {first}"])
            yield Example(circuit, f"qubit {first} {there}", qubits, during)

    def fits(self, rules: Rules, example: Example) -> bool:
        """Whether these rules are the first ones that fit there."""
        return all(
            rules.rule(rule.where.kind, example.qubits, self.operation, self.half, example.during)
            is rule
            for rule, _ in self.rules
        )


def _line(name: str, qubits: tuple[int, ...]) -> str:
    if name in ("MPP", "SPP", "SPP_DAG"):
        return f"{name} {'*'.join(f'X{q}' for q in qubits)}"
    return f"{name} {' '.join(map(str, qubits))}"


def _reads(operation: tuple[str, int]) -> bool:
    return KINDS[operation[0]] in (RESET, MEASURE, MEASURE_RESET, PARITY)


def rows(model: NoiseDef) -> Iterator[Row]:
    """All kinds of places that the rules know. A rule has several if they are not alike."""
    idle = [r for r in model.rules if r.where.kind == "idle"]
    wait = [r for r in model.rules if r.where.kind == "wait"]
    for rule in model.rules:
        where = rule.where
        if where.kind == "operation" and not where.beside:
            yield from _operations(rule)
        elif where.kind == "at":
            yield Row(str(where), ((rule, rule.channels),), len(where.qubits) or 1, where.names[0])
        elif where.kind == "idle" and not (
            wait and where.names and all(map(_reads, _named(where)))
        ):
            yield Row(str(where), ((rule, rule.channels),))
    for first, second in product(idle, wait):
        both = (first, first.channels), (second, second.channels)
        yield Row(f"{first.where} and {second.where}", both)
    for rule in wait:
        yield Row(str(rule.where), ((rule, rule.channels),))


def _named(where: Where) -> list[tuple[str, int]]:
    return [(name, size) for _, name, size in cases(where.names)]


def _operations(rule: Rule) -> Iterator[Row]:
    """The kinds of operations of one rule. They differ if a channel belongs to one half of a measure-reset only, or
    if the number of qubits matters.
    """
    given, found = len(rule.where.qubits), dict[tuple[Any, int], Row]()
    every = sorted(cases(rule.where.names, given), key=lambda c: (c[2], c[1] not in KNOWN))
    for half, name, least in every:
        counts, size = _half(rule, name, half), given or (0 if least > 2 else least)
        if all(_possible(c, size) for c in counts):
            row = Row(str(rule.where), ((rule, counts),), size, name, half)
            found.setdefault((counts, size), row)
    for (counts, size), row in found.items():
        alike = [other for (own, _), other in found.items() if own == counts]
        title = row.name
        if len(alike) < len(found) and counts != rule.channels:
            title += f" ({'measurement' if row.half == 'measure' else row.half})"
        if len({str(other.some) for other in alike}) > 1:
            title += f" on {many(size, 'qubit') if size else 'w qubits'}"
        elif row is not alike[0]:
            continue
        yield row._replace(name=title)


def _possible(channel: Happens, size: int) -> bool:
    """Whether a channel can be there. If not, a circuit with such an operation is refused."""
    kind = channel.kind if isinstance(channel, Channel) else ""
    return size == 2 if kind == "depolarize₂" else kind != "uniform" or size in (1, 2)


def _half(rule: Rule, name: str, half: str) -> tuple[Happens, ...]:
    """The channels of a rule that belong to an operation, or to this half of a measure-reset."""
    own = half and name in rule.where.names
    skipped = {"measure": "after", "reset": "before"}[half] if own else "none"
    result = ("wrong", "uniform") if half == "reset" else ()
    return tuple(
        c
        for c in rule.channels
        if c.side != skipped and not (isinstance(c, Channel) and c.kind in result)
    )


# Examples that show that a promise is wrong


class Mistake(NamedTuple):
    """An example that shows that a promise is wrong.

    Attributes:
        text: What is wrong, in words.
        values: The values of the parameters.
        circuit: A circuit.
        chance: The probability that something happens at its place, or -1 if a number is no probability.
    """

    text: str
    values: dict[str, Any]
    circuit: str
    chance: Fraction = Fraction(-1)


SAMPLES = [Fraction(1), Fraction(0), Fraction(1, 2), Fraction(1, 10), Fraction(1, 100)]
"""Parts of the range of a parameter. If there are many parameters, only the first ones are tried."""
MANY = 130


class _Every:
    """The set of all qubits, or of all pairs."""

    def __contains__(self, _: object) -> bool:
        return True


def is_range(of: Expression | Ideal) -> bool:
    """Whether a promise says for which values the others are."""
    left = of.parts[0] if isinstance(of, Binary) else None
    return left is not None and not (isinstance(left, Name) and left.text in ("each", "total"))


def ranges(model: NoiseDef) -> list[Binary]:
    """The parts of a specification such as ``p ≤ 1/5``."""
    return [p.of for p in model.promises if isinstance(p.of, Binary) and is_range(p.of)]


def samples(model: NoiseDef) -> Iterator[dict[str, Any]]:
    """Some values for all parameters, in the range of the text. A table has the same value everywhere."""
    types = {name: t.type.name for t in model.parameters for name in t.names}
    rates = [name for name, kind in types.items() if kind.endswith("ℝ")]
    sets = [name for name, kind in types.items() if kind.startswith("Set")]
    tables = [name for name in rates if "→" in types[name]]
    top = dict.fromkeys(rates, Fraction(10))
    for of in ranges(model):
        left, right = of.parts
        if isinstance(left, Name) and left.text in top:
            try:
                top[left.text] = max(Fraction(0), min(top[left.text], number(right, {})))
            except (KeyError, ValueError, ZeroDivisionError):
                continue  # it depends on another parameter
    turns = {name: lambda q: q + 1 for name, kind in types.items() if kind == "𝒬 → 𝒬"}
    members = product((_Every(), frozenset()), repeat=len(sets))
    few = next(k for k in (5, 4, 3, 2, 1) if k ** len(rates) <= MANY)
    for parts, chosen in islice(product(product(SAMPLES[:few], repeat=len(rates)), members), MANY):
        entries = {name: part * top[name] for name, part in zip(rates, parts)}
        values: dict[str, Any] = {**entries, **turns, **dict(zip(sets, chosen))}
        values |= {name: lambda *_, value=entries[name]: value for name in tables}
        if all(within(of, values, entries) for of in ranges(model)):
            yield values


def within(of: Binary, values: Mapping[str, Any], entries: Mapping[str, Any]) -> bool:
    """Whether values are in a range. `entries` has an entry for each table that the range is about."""
    left, right = of.parts
    try:
        return bool(number(left, {**values, **entries}) <= number(right, values))
    except (ValueError, ZeroDivisionError):
        return False


def mistake(model: NoiseDef) -> Mistake | None:
    """An example that shows that a promise is wrong, or None. All numbers are exact fractions."""
    every, first = [*rows(model)], sorted({0, *_numbers(model)})
    found = False
    for values in samples(model):
        found = True
        try:
            rules = Rules(model, values)
            checked = [_look(rules, row, first) for row in every]
        except (ZeroDivisionError, ValueError):
            continue  # a rate has no value here, such as 1/p for p = 0
        given = _given(model, values)
        for example, some, wrong in checked:
            if example is None:
                continue
            if wrong:
                return Mistake(given + wrong + _hint(model, wrong), values, example.circuit)
            for promise in model.promises:
                if promise.assumed:
                    continue
                size = len(example.qubits)
                if against := _against(promise.of, some, {**values, "w": Fraction(size)}):
                    text = (
                        f"{promise} is wrong: {given}something happens with probability {_short(some)} "
                        f"at {example.where}{against}"
                    )
                    return Mistake(text, values, example.circuit, some)
    return None if found else Mistake("no value is in the range of the text", {}, "")


def _look(rules: Rules, row: Row, first: list[int]) -> tuple[Example | None, Fraction, str]:
    """A place where these rules count, the probability that something happens there, and what is no probability."""
    for example in (example for at in first for example in row.examples(at)):
        if row.fits(rules, example):
            break
    else:
        return None, Fraction(0), ""
    left = Fraction(1)
    for rule, c in row.chances:
        scope = {**rules.scope, **dict(zip(rule.where.qubits, example.qubits))}
        for rate in c.rates:
            value = exact(number(rate, scope))
            if not -NEARLY <= value <= c.most + NEARLY:
                return (
                    example,
                    value,
                    (
                        f"{rate} is {_short(value)} in '{rule}', and it has to be between 0 and {c.most}"
                    ),
                )
        some = exact(number(c.some, scope))
        if some > c.most + NEARLY:
            return example, some, f"the probabilities in '{rule}' have the sum {_short(some)}"
        left *= (1 - some) ** (len(example.qubits) if c.each else 1)
    return example, 1 - left, ""


def _against(of: Expression | Ideal, some: Fraction, scope: Mapping[str, Any]) -> str:
    """The rest of the sentence that says that a promise is wrong here."""
    if isinstance(of, Ideal):
        return ", and it should be 0" if some and not any(scope[name] for name in of.zero) else ""
    if isinstance(of, Binary) and str(of.parts[0]) == "each":
        bound = number(of.parts[1], scope)
        if some > bound + NEARLY:
            return f", and {of.parts[1]} is {_short(bound)}"
    return ""


def _short(value: Fraction) -> str:
    return str(value) if value.denominator < 10**6 else f"{float(value):.6g}"


def _given(model: NoiseDef, values: Mapping[str, Any]) -> str:
    """The values, for people."""
    said = []
    for name, kind in ((n, t.type.name) for t in model.parameters for n in t.names):
        value = values[name]
        if kind == "ℝ":
            said.append(f"{name} = {value}")
        elif kind.endswith("ℝ"):
            said.append(f"{name} = {value(0, 1)} everywhere")
        elif kind.startswith("Set"):
            said.append(f"{name} = {'all' if isinstance(value, _Every) else '∅'}")
    return f"for {listed(said)}, " if said else ""


def _hint(model: NoiseDef, wrong: str) -> str:
    """What helps if a parameter has no largest value."""
    bounded = {str(of.parts[0]) for of in ranges(model)}
    names = [n for t in model.parameters if t.type.name.endswith("ℝ") for n in t.names]
    free = [n for n in names if n not in bounded]
    return f". Say how large {free[0]} can be, such as {free[0]} ≤ 1/10" if free else ""


def _numbers(model: NoiseDef) -> Iterator[int]:
    """The numbers of qubits in the conditions of a model."""
    for condition in (rule.where.condition for rule in model.rules if rule.where.condition):
        for of in nodes(condition):
            if isinstance(of, Number) and 0 <= of.value < 1000 and of.value % 1 == 0:
                yield int(of.value)


def nodes(of: Expression) -> Iterator[Expression]:
    """An expression and all of its parts."""
    yield of
    for name in "head", "of", "parts", "arguments":
        inner = getattr(of, name, ())
        for part in inner if isinstance(inner, tuple) else (inner,):
            yield from nodes(part)


def names(of: Expression) -> set[str]:
    """All names in an expression, also those of functions."""
    return {part.text for part in nodes(of) if isinstance(part, Name)}


__all__ = ["Mistake", "Row", "is_range", "mistake", "names", "ranges", "rows", "samples", "within"]
