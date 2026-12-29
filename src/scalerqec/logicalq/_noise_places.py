"""What a noise model does at each kind of place: a table for people, and examples against wrong promises.

No proof depends on this. A promise that has an example against it is not proved, and Lean is not asked.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from itertools import chain, islice, product
from typing import Any, NamedTuple, TypeAlias

from ..language.expressions import Apply, Binary, Expression, Name, Number, Unary
from ..language.shown import listed, many
from ._noise_rules import (
    CASES,
    Rules,
    alike,
    every_word,
    exact,
    names_of,
    number,
    places_of,
    words,
)
from ._noise_syntax import (
    BOUNDS,
    CLASSES,
    RESULTS,
    Channel,
    Choice,
    Equal,
    Happens,
    Ideal,
    NoiseDef,
    Rule,
    others,
    paulis,
    report_of,
)
from ._walk import KINDS, MEASURE, MEASURE_RESET, PARITY, RESET

MOST = {"depolarize": Fraction(3, 4), "depolarize₂": Fraction(15, 16)}
"""The largest probabilities that Stim allows, if they are not 1."""
KNOWN = ("H", "CX", "M", "R")
"""Operations that everybody knows are better examples."""
NEARLY = Fraction(1, 10**30)
"""Roots have 50 digits only, so a smaller difference is none."""
OTHER = "all other"
"""What stands before the places of an equation if one before it has some of them. ("Every other" can mean each second one.)"""
_ORDER = (*CLASSES[:2], "SPP", "SPP_DAG", *CLASSES[2:], "at", "idle", "wait", "idle and wait")


# The table


class Chance(NamedTuple):
    """The probability that a channel does something.

    Attributes:
        each: Whether every qubit has such a channel for itself.
        some: This probability, for one of them.
        total: The sum of all numbers, also of an outcome in which nothing happens.
        most: The largest that Stim allows.
        rates: The numbers of its outcomes.
        loud: The part of `some` that has a report.
    """

    each: bool
    some: Expression
    total: Expression
    most: Fraction
    rates: tuple[Expression, ...]
    loud: Expression = Number(0)


def chance(channel: Happens, qubits: tuple[str, ...], size: int) -> Chance:
    """The numbers of a channel at a place with so many qubits."""
    channel = report_of(channel) or channel
    if isinstance(channel, Channel):
        some = channel.rate
        if channel.kind == "uniform":  # one of the outcomes is that nothing happens
            every = 2 * 4**size
            some = Binary("·", (Binary("/", (Number(every - 1), Number(every))), some))
        each = channel.kind in ("depolarize", "flip")
        return Chance(
            each, some, channel.rate, MOST.get(channel.kind, Fraction(1)), (channel.rate,)
        )
    names = names_of(channel, qubits)
    parts = [rate for of, rate in channel.parts if {*(paulis(of) or {}).values()} - {"I"}]
    rates = tuple(rate for _, rate in channel.parts)
    left: list[Expression] = []
    if channel.others:
        count = len(others(channel, names))
        left = [_times(count, channel.others)] if count else []
    given = (channel.others,) if channel.others and left else ()
    own = (channel.erased,) if channel.erased else ()
    some, total = _sum([*own, *parts, *left]), _sum([*own, *rates, *left])
    loud, each = channel.erased or Number(0), names == ("",) and not own
    return Chance(each, some, total, Fraction(1), own + rates + given, loud)


def _times(count: int, rate: Expression) -> Expression:
    return rate if count == 1 else Binary("·", (Number(count), rate))


def _sum(parts: list[Expression]) -> Expression:
    return Number(0) if not parts else parts[0] if len(parts) == 1 else Binary("+", tuple(parts))


class Example(NamedTuple):
    """A small circuit with a place of some kind.

    Attributes:
        circuit: Its text.
        where: The place, for people.
        qubits: Its qubits.
        during: What the operations of its time step are called.
        resting: The qubits that have noise while they rest.
    """

    circuit: str
    where: str
    qubits: tuple[int, ...]
    during: frozenset[str] = frozenset()
    resting: tuple[int, ...] = ()


class Row(NamedTuple):
    """Places that are alike.

    Attributes:
        rules: The rules that count there, each with those of its channels that do. A qubit that rests has one or two.
        size: How many qubits there are, or 0 for `least` and more.
        least: The same, but never 0.
        half: "measure" or "reset" if some channels of the rule belong to the other half of a measure-reset.
        name: What people call these places.
        operation: The name of an operation of this kind, or the mark.
        halves: "measure" or "reset" if the operation is a measure-reset.
        during: For a qubit that rests: operations of its time step, each with a number of qubits.
        gate: An operation on one qubit that the model accepts, such as H.
        asks: What the place is: "operation", "at", "idle", "wait", or "idle" and "wait" for a qubit that rests while others
            are measured or reset.
    """

    rules: tuple[tuple[Rule, tuple[Happens, ...]], ...]
    size: int = 1
    least: int = 1
    half: str = ""
    name: str = ""
    operation: str = ""
    halves: str = ""
    during: tuple[tuple[str, int], ...] = ()
    gate: str = "H"
    asks: tuple[str, ...] = ("operation",)

    @property
    def chances(self) -> list[tuple[Rule, Chance]]:
        """The numbers of all channels there."""
        return [
            (rule, chance(channel, rule.where.qubits, self.least))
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

    def example(self, first: int) -> Example:
        """A circuit with such a place at the qubit `first`, and at those after it."""
        qubits = tuple(range(first, first + self.least))
        kind = self.asks[0]
        if kind == "operation":
            line = _line(self.operation, qubits)
            return Example(line, line, qubits)
        if kind == "at":
            pair = "II" if self.least == 2 else "I"
            line = f"{pair}_ERROR[{self.operation}] {' '.join(map(str, qubits))}"
            return Example(line, line, qubits)
        own = [f"{self.gate} {first}"] if kind == "wait" else []
        lines, at, during = list(own), first + 1, frozenset[str]()
        for name, least in self.during:
            lines.append(_line(name, tuple(range(at, at + least))))
            at, during = at + least, during | every_word(name, least)
        there = f"during {' and '.join(lines)}" if lines else "during an empty time step"
        circuit = "\n".join([*lines, "TICK", f"{self.gate} {first}"])
        return Example(circuit, f"qubit {first} {there}", qubits, during, qubits)

    def fits(self, rules: Rules, example: Example) -> bool:
        """Whether these rules, and no others, are the first ones that fit there."""
        found = [
            rules.rule(kind, example.qubits, self.operation, self.halves, example.during)
            for kind in self.asks
        ]
        return [r for r in found if r] == [rule for rule, _ in self.rules]


def _line(name: str, qubits: tuple[int, ...]) -> str:
    if name in ("MPP", "SPP", "SPP_DAG"):
        return f"{name} {'*'.join(f'X{q}' for q in qubits)}"
    return f"{name} {' '.join(map(str, qubits))}"


def _reads(operation: tuple[str, int]) -> bool:
    return KINDS[operation[0]] in (RESET, MEASURE, MEASURE_RESET, PARITY)


def rows(model: NoiseDef) -> list[Row]:
    """All kinds of places where rules count, as ``Model.table`` in Lean finds them, in the order of the rules."""
    many_ = max([2, *(len(r.where.qubits) for r in model.rules)]) + 1  # then all numbers are alike
    found: dict[tuple[Any, ...], Row] = {}
    for row in _every(model, many_):
        if row.rules and row.rules[0][0].where.kind == row.asks[0]:  # `wait` alone has its own row
            found.setdefault((row.rules, row.size, row.half), row)
    order = {id(rule): i for i, rule in enumerate(model.rules)}

    def place(row: Row) -> tuple[Any, ...]:
        waits = row.rules[0][0].where.kind == "wait"
        first = 2 if waits else len(row.rules) - 1
        return first, *(order[id(rule)] for rule, _ in row.rules), row.size or many_

    every = [row._replace(name=_title(row)) for row in sorted(found.values(), key=place)]
    texts = [(row.name, str(row.some)) for row in every]
    for i, (name, some) in enumerate(texts):
        if any(other == name and text != some for other, text in texts):
            size = many(every[i].size, "qubit") if every[i].size else "w qubits"
            every[i] = every[i]._replace(name=f"{name} on {size}")
    return every


def table(
    model: NoiseDef, short: Iterable[tuple[Expression, Expression]] = ()
) -> list[tuple[str, str]]:
    """What people read: each kind of place, and the probability that something happens there.

    Args:
        model: The model.
        short: Numbers with a short form, and this form. It is shown first.
    """
    forms = {str(long): str(form) for long, form in short}
    found: dict[tuple[str, str], list[str]] = {}
    for name, p in dict.fromkeys((row.name, str(row.some)) for row in rows(model)):
        found.setdefault(("" if _simple(name) else name, p), []).append(name)
    return [
        (", ".join(titles), f"{forms[p]}   (= {p})" if p in forms else p)
        for (_, p), titles in found.items()
    ]


def equations(model: NoiseDef) -> list[Equal]:
    """The promises such as ``gate₂ = p``."""
    return [p.of for p in model.promises if isinstance(p.of, Equal)]


def equal_rows(model: NoiseDef) -> list[tuple[Row, Equal | None]]:
    """All kinds of places, also those without a rule, and the equation that counts there: the first one that is about them."""
    own = equations(model)
    named = [r.where.qubits for r in model.rules] + [e.qubits for e in own]
    every = _every(model, max([2, *map(len, named)]) + 1)
    return [(row, next((e for e in own if _about(e, row)), None)) for row in every]


def _about(of: Equal, row: Row) -> bool:
    """Whether an equation is about a place. ``idle`` is about every qubit that rests, also while others are measured."""
    if not {*of.kinds} <= {*row.asks}:
        return False
    names, count = {*of.parts[0].names}, len(of.qubits)
    if of.kinds == ("operation",):
        called = words(row.operation, row.least, row.halves)
        return count in (0, row.least) and not names.isdisjoint(called)
    return of.kinds != ("at",) or (names == {row.operation} and (count or 1) == row.least)


def upper(model: NoiseDef) -> list[str]:
    """The places with a rule and without an equation, as ``Model.upper`` in Lean finds them."""
    every, open_ = dict[str, set[Row]](), dict[str, set[Row]]()
    for row, equation in equal_rows(model):
        if row.rules:
            place = row._replace(rules=(), half="", during=())
            every.setdefault(_word(row), set()).add(place)
            if equation is None:
                open_.setdefault(_word(row), set()).add(place)
    both, found = "idle and wait", list[str]()
    for word in sorted(every, key=lambda word: _ORDER.index(word if word in _ORDER else "at")):
        if word not in open_ or (word == both and {"idle", "wait"} & {*open_}):
            continue
        has_equation = word in ("idle", "wait") and both in every and both not in open_
        is_whole = open_[word] == every[word] and not has_equation
        found.append(word if is_whole else f"{OTHER} {word}")
    return found


def _word(row: Row) -> str:
    """What people call a place: an operation by its class, if it has one."""
    if row.asks != ("operation",):
        return f"at {row.operation}" if row.asks == ("at",) else " and ".join(row.asks)
    called = words(row.operation, row.least, row.halves)
    return next((word for word in called if word in CLASSES), row.operation)


def is_rest(model: NoiseDef, of: Equal) -> bool:
    """Whether an equation before this one is about some of its places, so that this one is about all others."""
    own = equations(model)
    before = own[: own.index(of)]
    return any(alike(a, b) for e in before for a in places_of(e) for b in places_of(of))


def without_place(model: NoiseDef) -> str:
    """Which equation says nothing, or "": the model accepts no circuit with a place where it counts."""
    counts = [e for _, e in equal_rows(model)]
    for of in equations(model):
        if of not in counts and is_rest(model, of):
            return (
                f"'{of}' says nothing: {model.name} has a rule only for those places that the equations "
                "before it are about"
            )
        if of not in counts:
            return f"'{of}' says nothing: {model.name} has no rule for {of.left}, and refuses circuits with it"
    return ""


def _simple(title: str) -> bool:
    """Whether a title is only a list of names, such as ``RX`` or ``gate₁, idle``. Such rows are one if their numbers are equal."""
    return not any(word in title for word in ("(", " if ", " on ", " and ", " during "))


def _title(row: Row) -> str:
    half = {"measure": " (measurement)", "reset": " (reset)"}.get(row.half, "")
    return " and ".join(str(rule.where) for rule, _ in row.rules) + half


def _every(model: NoiseDef, many_: int) -> Iterator[Row]:
    """All kinds of places in circuits that the model accepts. From `many_` qubits on, places are alike."""
    yield from _operations(model, many_)
    yield from _marks(model)
    yield from _resting(model)


def _first(rules: Iterable[Rule]) -> Iterator[Rule | None]:
    """The rules of one place that can be the first that fits. None: perhaps no rule fits."""
    for rule in rules:
        yield rule
        if not rule.where.condition:
            return
    yield None


def _operations(model: NoiseDef, many_: int) -> Iterator[Row]:
    own = _own(model)
    for name, least in _usual(model):
        sizes = [(size, size) for size in range(3, many_)] + [(0, many_)] if least > 2 else []
        for size, least_ in sizes or [(least, least)]:
            for half in ("measure", "reset") if KINDS[name] == MEASURE_RESET else ("",):
                called = {*words(name, least, half)}
                about = [
                    r
                    for r in own
                    if called & {*r.where.names} and len(r.where.qubits) in (0, least_)
                ]
                for rule in _first(about):
                    if rule is None:
                        continue
                    counts = _half(rule, name, half)
                    if all(_possible(c, rule.where.qubits, least_) for c in counts):
                        shown = half if counts != rule.channels else ""
                        yield Row(((rule, counts),), size, least_, shown, "", name, half)


def _own(model: NoiseDef) -> list[Rule]:
    return [r for r in model.rules if r.where.kind == "operation" and not r.where.beside]


def _accepted(model: NoiseDef, name: str, size: int) -> bool:
    """Whether there are rules for an operation, up to their conditions."""
    halves = ("measure", "reset") if KINDS[name] == MEASURE_RESET else ("",)
    return all(
        any({*words(name, size, half)} & {*r.where.names} for r in _own(model)) for half in halves
    )


def _usual(model: NoiseDef) -> list[tuple[str, int]]:
    """All operations. The first ones are those that the model accepts, and that everybody knows."""
    known = {name: i for i, name in enumerate(KNOWN)}
    return sorted(CASES, key=lambda c: (not _accepted(model, *c), known.get(c[0], len(known))))


def _marks(model: NoiseDef) -> Iterator[Row]:
    own = [r for r in model.rules if r.where.kind == "at"]
    for mark in dict.fromkeys(r.where.names[0] for r in own):
        for size in 1, 2:
            about = [
                r for r in own if r.where.names[0] == mark and (len(r.where.qubits) or 1) == size
            ]
            for rule in _first(about) if about else ():
                yield Row(_whole(rule), size, size, operation=mark, asks=("at",))


def _whole(*rules: Rule | None) -> tuple[tuple[Rule, tuple[Happens, ...]], ...]:
    """These rules, with all of their channels."""
    return tuple((rule, rule.channels) for rule in rules if rule)


def _resting(model: NoiseDef) -> Iterator[Row]:
    """A qubit that rests, in a time step with at most one operation, or with one that measures or resets and one more."""
    idle = [r for r in model.rules if r.where.kind == "idle"]
    wait = [r for r in model.rules if r.where.kind == "wait"]
    gate = "H" if _accepted(model, "H", 1) else "H[ideal]"
    alone = [(case,) for case in _usual(model)]
    calm = [steps for steps in alone if not _reads(steps[0])]
    loud = [steps for steps in alone if _reads(steps[0])]

    def about(during: tuple[tuple[str, int], ...]) -> list[Rule]:
        called = {word for case in during for word in every_word(*case)}
        return [r for r in idle if not r.where.names or called & {*r.where.names}]

    for during in (*calm, ()):
        for rule in _first(about(during)):
            yield Row(_whole(rule), during=during, gate=gate, asks=("idle",))
    seen = set[tuple[int, ...]]()
    for reads, more in product(loud, ((), *alone)):
        during = reads + more
        own = about(during)
        if (key := tuple(map(id, own))) in seen:
            continue
        seen.add(key)
        for pair in product(_first(own), _first(wait)):
            yield Row(_whole(*pair), during=during, gate=gate, asks=("idle", "wait"))
    for rule in _first(wait):
        yield Row(_whole(rule), during=loud[0], gate=gate, asks=("wait",))


def _possible(channel: Happens, qubits: tuple[str, ...], size: int) -> bool:
    """Whether a channel can be there. If not, a circuit with such an operation is refused."""
    if isinstance(channel, Choice):  # one report for all qubits, so the other errors need names
        return not channel.erased or size == 1 or names_of(channel, qubits) != ("",)
    kind = channel.kind
    return size == 2 if kind == "depolarize₂" else kind != "uniform" or size in (1, 2)


def _half(rule: Rule, name: str, half: str) -> tuple[Happens, ...]:
    """The channels of a rule that belong to an operation, or to this half of a measure-reset."""
    own = half and name in rule.where.names
    skipped = {"measure": "after", "reset": "before"}[half] if own else "none"
    result = RESULTS if half == "reset" else ()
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
        entries: The same, with one entry for each table: it has this number everywhere.
        circuit: A circuit.
        resting: Its qubits that have noise while they rest.
        chance: The probability that the promise is about, at its place, or -1 if a number is no probability.
        found: What is wrong, its value, and what it should be, or should be at most: the promise, or a number that is no
            probability.
        roots: The values of all roots that are fractions.
        exact: Whether the promise is an equation.
    """

    text: str
    values: dict[str, Any]
    entries: dict[str, Fraction]
    circuit: str
    resting: tuple[int, ...] = ()
    chance: Fraction = Fraction(-1)
    found: tuple[str, Fraction, Fraction] = ("", Fraction(0), Fraction(0))
    roots: tuple[Fraction, ...] = ()
    exact: bool = False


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
    return left is not None and not (isinstance(left, Name) and left.text in BOUNDS)


def ranges(model: NoiseDef) -> list[Binary]:
    """The parts of a specification such as ``p ≤ 1/5``."""
    return [p.of for p in model.promises if isinstance(p.of, Binary) and is_range(p.of)]


Sums: TypeAlias = dict[str, Fraction]
"""The factor of each name in a sum, and the number beside them with the name ""."""


def _sums(of: Expression) -> Sums | None:
    """An expression such as ``2·p + q/3 − 1/100``. None if it is no such sum."""
    if isinstance(of, Number):
        return {"": Fraction(of.value)}
    if isinstance(of, Name):
        return {of.text: Fraction(1)}
    if isinstance(of, Unary) and of.sign == "−":
        return _sums(Binary("−", (Number(0), of.of)))
    if not isinstance(of, Binary) or of.sign not in "+−·/^":
        return None
    first, *rest = map(_sums, of.parts)
    for f in rest:
        if first is None or f is None:
            return None
        if of.sign in "+−":
            sign = 1 if of.sign == "+" else -1
            first = {n: first.get(n, Fraction(0)) + sign * f.get(n, 0) for n in {*first, *f}}
            continue
        if of.sign == "^":  # such as 10². A root is not exact here
            if {*first, *f} != {""} or f[""] not in range(100):
                return None
            first = {"": first[""] ** int(f[""])}
            continue
        if f.keys() != {""}:
            if of.sign == "/" or first.keys() != {""}:
                return None
            first, f = f, first
        if of.sign == "/" and not f[""]:
            return None
        first = {n: x / f[""] if of.sign == "/" else x * f[""] for n, x in first.items()}
    return first


def _inside(of: Sequence[Sums], rates: Sequence[str]) -> Iterator[Sums]:
    """Values of these rates for which no sum is negative: both ends of what each of them can be, and the middle. There is
    none only if there are no such values at all. This is the elimination of Fourier and Motzkin.
    """
    if not rates:
        if all(f.get("", 0) >= 0 for f in of):
            yield {}
        return
    *rest, x = rates
    of = [*of, {x: Fraction(1)}]  # no rate is negative
    least = [f for f in of if f.get(x, 0) > 0]
    most = [f for f in of if f.get(x, 0) < 0]
    left = [f for f in of if not f.get(x, 0)]
    for f, g in product(least, most):  # the end of f is not above the end of g
        both = {*f, *g} - {x}
        left.append({n: f.get(n, Fraction(0)) / f[x] - g.get(n, 0) / g[x] for n in both})
    for point in _inside(left, rest):
        given = {**point, "": Fraction(1)}

        def end(f: Sums, given: Sums = given) -> Fraction:
            return -sum((k * given[n] for n, k in f.items() if n != x), Fraction(0)) / f[x]

        low = max(map(end, least))
        high = min(map(end, most), default=max(Fraction(10), 2 * low))
        yield from ({**point, x: value} for value in dict.fromkeys((low, high, (low + high) / 2)))


def _corners(model: NoiseDef) -> Iterator[Sums]:
    """Values for all rates in that part of the range that is told by sums. There is none only if the range is empty."""
    rates = [n for t in model.parameters if t.type.name.endswith("ℝ") for n in t.names]
    found = []
    for of in ranges(model):
        f = _sums(Binary("−", of.parts[::-1]))
        if f is not None and {*f} <= {*rates, ""}:
            found.append(f)
    # what one rate can be depends on the others before it, as in t ≤ T
    return chain(*(islice(_inside(found, own), MANY) for own in (rates, rates[::-1])))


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
    members = [*product((_Every(), frozenset()), repeat=len(sets))]
    few = next(k for k in (5, 4, 3, 2, 1) if k ** len(rates) <= MANY)
    parts = product(SAMPLES[:few], repeat=len(rates))
    simple = ({name: part * top[name] for name, part in zip(rates, own)} for own in parts)
    found = False
    for some in simple, _corners(model):
        for entries, chosen in islice(product(some, members), MANY):
            values: dict[str, Any] = {**entries, **turns, **dict(zip(sets, chosen))}
            values |= {name: lambda *_, value=entries[name]: value for name in tables}
            if all(within(of, values, entries) for of in ranges(model)):
                found = True
                yield values
        if found:
            return  # the ends are for a range that none of the simple values is in, such as 20 ≤ T


def within(of: Binary, values: Mapping[str, Any], entries: Mapping[str, Any]) -> bool:
    """Whether values are in a range. `entries` has an entry for each table that the range is about."""
    left, right = of.parts
    try:
        return bool(number(left, {**values, **entries}) <= number(right, values))
    except (ValueError, ZeroDivisionError):
        return False


def mistake(model: NoiseDef) -> Mistake | None:
    """An example that shows that a promise is wrong, or None. All numbers are exact fractions."""
    first, found = sorted({0, *_numbers(model)}), False
    every: list[tuple[Row, Equal | None]] = [(row, None) for row in rows(model)]
    alike_ = dict[tuple[Any, ...], tuple[Row, Equal | None]]()
    for row, equation in equal_rows(model):
        if equation:
            alike_.setdefault((equation, row.rules, row.size, row.half, row.asks), (row, equation))
    every += alike_.values()
    for values in samples(model):
        found = True
        try:
            rules = Rules(model, values)
            looks = [(_look(rules, row, first), equation) for row, equation in every]
        except (ZeroDivisionError, ValueError):
            continue  # a rate has no value here, such as 1/p for p = 0
        given = _given(model, values)
        for (row, _), (look, equation) in zip(every, looks):
            if look is None:
                continue
            size = Fraction(len(look.example.qubits))
            text, wrong, some = f"{given}{look.wrong}{_hint(model)}", look.found, Fraction(-1)
            if not wrong and equation:
                if wrong := _unequal(equation, look, {**values, "w": size}):
                    some, should = wrong[1:]
                    is_number = isinstance(equation.right, Number)
                    text = (
                        f"{equation} does not hold: {given}something happens with probability {_short(some)} at {look.example.where}, "
                        f"and {'it should be' if is_number else f'{equation.right} is'} {_short(should)}"
                    )
                    if len(row.asks) > len(equation.parts):  # people think of qubits that only rest
                        named = any(rule.where.qubits for rule, _ in row.rules)
                        text += (
                            f". '{equation.left}' is also about qubits that rest while others are measured: "
                            f"write 'idle and wait = {'...' if named else row.some}' before it"
                        )
            elif not wrong:
                text, wrong = "", _against(model, look, {**values, "w": size})
                if wrong and (promise := wrong[0]):
                    some, most = wrong[1], "it should be 0"
                    kind, _, bound = promise.partition(" ≤ ")
                    if kind in BOUNDS:
                        most = f"{bound} is {_short(wrong[2])}"
                    silent = " without a report" * (kind == "unreported")
                    text = (
                        f"{promise} does not hold: {given}something happens{silent} with probability {_short(some)} "
                        f"at {look.example.where}, and {most}"
                    )
            if wrong:
                roots = tuple(_roots(model, {**rules.scope, "w": size}))
                of, entries = look.example, _entries(model, values)
                is_equation = equation is not None and not look.found
                return Mistake(
                    text, values, entries, of.circuit, of.resting, some, wrong, roots, is_equation
                )
    if found or next(_corners(model), None) is not None:
        return None  # if no value was found, there can still be one, and Lean is asked
    return Mistake("no value is in the range of the text", {}, {}, "")


def _entries(model: NoiseDef, values: Mapping[str, Any]) -> dict[str, Fraction]:
    """The numbers of all rates. A table has the same number everywhere."""
    names = [n for t in model.parameters if t.type.name.endswith("ℝ") for n in t.names]
    return {n: values[n](0, 1) if callable(values[n]) else values[n] for n in names}


def _roots(model: NoiseDef, scope: Mapping[str, Any]) -> Iterator[Fraction]:
    """The values of all roots in a model that are fractions."""
    every: list[Expression] = [let.value for let in model.lets]
    every += [p.of for p in model.promises if not isinstance(p.of, (Equal, Ideal))]
    every += [e.right for e in equations(model)]
    for rule in model.rules:
        every += [rule.where.condition] if rule.where.condition else []
        for c in rule.channels:
            every += [c.rate] if isinstance(c, Channel) else [rate for _, rate in c.parts]
            every += [of for of in (c.others, c.erased) if of] if isinstance(c, Choice) else []
    named = [r.where.qubits for r in model.rules] + [e.qubits for e in equations(model)]
    scope = {**dict.fromkeys((q for own in named for q in own), 0), **scope}
    found = set[Fraction]()
    for of in (part for whole in every for part in nodes(whole)):
        if isinstance(of, Apply) and str(of.head) == "√":
            try:
                value, root = number(of.arguments[0], scope), number(of, scope)
            except (KeyError, ValueError, ZeroDivisionError):
                continue
            if root * root == value and root not in found:
                found.add(root)
                yield root


class _Look(NamedTuple):
    """A place with numbers: the probability that something happens there, or a number that is no probability.

    `silent` is the probability that something happens there and has no report.
    """

    example: Example
    some: Fraction = Fraction(0)
    silent: Fraction = Fraction(0)
    found: tuple[str, Fraction, Fraction] | None = None
    wrong: str = ""


def _look(rules: Rules, row: Row, first: list[int]) -> _Look | None:
    """A place where these rules count, if there is one with these numbers."""
    example = next((e for e in map(row.example, first) if row.fits(rules, e)), None)
    if example is None:
        return None
    left = calm = Fraction(1)  # the probabilities that nothing happens, and that there is no report
    for rule, c in row.chances:
        scope = {**rules.scope, **dict(zip(rule.where.qubits, example.qubits))}
        for rate in c.rates:
            value = exact(number(rate, scope))
            if not -NEARLY <= value <= c.most + NEARLY:
                wrong = f"{rate} is {_short(value)} in '{rule}', and it has to be between 0 and {c.most}"
                return _Look(example, found=(str(rate), value, c.most), wrong=wrong)
        total = exact(number(c.total, scope))
        if total > c.most + NEARLY:
            wrong = f"the probabilities in '{rule}' have the sum {_short(total)}"
            return _Look(example, found=(str(c.total), total, c.most), wrong=wrong)
        times = len(example.qubits) if c.each else 1
        left *= (1 - exact(number(c.some, scope))) ** times
        calm *= (1 - exact(number(c.loud, scope))) ** times
    return _Look(example, 1 - left, calm - left)


def _against(
    model: NoiseDef, look: _Look, scope: Mapping[str, Any]
) -> tuple[str, Fraction, Fraction] | None:
    """A promise that is wrong here, the probability that it is about, and what it should be at most."""
    for promise in model.promises:
        of, most, some = promise.of, None, look.some
        if promise.assumed:
            continue
        if isinstance(of, Ideal) and not any(scope[name] for name in of.zero):
            most = Fraction(0)
        elif isinstance(of, Binary) and (name := str(of.parts[0])) in ("each", "unreported"):
            most = exact(number(of.parts[1], scope))
            some = look.some if name == "each" else look.silent
        if most is not None and some > most + NEARLY:
            return str(promise), some, most
    return None


def _unequal(
    of: Equal, look: _Look, scope: Mapping[str, Any]
) -> tuple[str, Fraction, Fraction] | None:
    """An equation, the probability that something happens here, and what the equation says, if they are not equal."""
    value = exact(number(of.right, {**scope, **dict(zip(of.qubits, look.example.qubits))}))
    return None if abs(look.some - value) <= NEARLY else (str(of), look.some, value)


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


def _hint(model: NoiseDef) -> str:
    """What helps if a parameter has no largest value."""
    bounded = {str(of.parts[0]) for of in ranges(model)}
    bounded |= {str(of.parts[1]) for of in ranges(model) if not names(of.parts[0])}
    rates = [n for t in model.parameters if t.type.name.endswith("ℝ") for n in t.names]
    free = [n for n in rates if n not in bounded]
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


__all__ = [
    "OTHER",
    "Mistake",
    "Row",
    "equations",
    "is_range",
    "is_rest",
    "mistake",
    "names",
    "ranges",
    "rows",
    "samples",
    "table",
    "upper",
    "within",
    "without_place",
]
