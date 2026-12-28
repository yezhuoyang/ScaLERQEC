"""What the text of a noise model means: which rule fits, and with which numbers.

`check` finds mistakes without a circuit, and names their places: unknown names, a channel that cannot be there, and
a rule that can never fit because others before it have all its operations. `Rules` are the rules with the numbers of
the parameters. `scalerqec.logicalq._walk` asks them what happens at each place of a circuit.

All probabilities are fractions until the end, so that p/10 is exact. A number of the circuit is the double that is
nearest to the exact one. Roots, `exp` and broken exponents have 50 digits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from decimal import Context, Decimal
from fractions import Fraction
from functools import cached_property
from itertools import groupby, product
from math import isqrt
from typing import Any, NamedTuple

import stim

from ..language.expressions import Apply, Binary, Expression, Name, Number, Unary
from ..language.shown import listed, many
from ..language.source import LanguageError, Place, PythonPlace
from ._noise_records import ADDED
from ._noise_syntax import (
    BOUNDS,
    CLASSES,
    PROMISES,
    Channel,
    Choice,
    Equal,
    Happens,
    Ideal,
    NoiseDef,
    Pair,
    Rule,
    Where,
    others,
    paulis,
    report_of,
)
from ._walk import CLASSES as WORDS
from ._walk import (
    GATE1,
    GATE2,
    KINDS,
    MEASURE,
    MEASURE_RESET,
    NOISE,
    NOTE,
    PARITY,
    RESET,
    ROTATION,
    SPARE,
)

NUMBER, QUBIT, TRUTH, PAIR = "ℝ", "𝒬", "𝔹", "𝒬 × 𝒬"
WHAT = {NUMBER: "a number", QUBIT: "a qubit", TRUTH: "a condition", PAIR: "a pair of qubits"}
DIGITS = Context(prec=50)

# Which operations there are, as pairs (name, number of qubits). 3 stands for 3 or more.
Case = tuple[str, str, int]  # "measure", "reset" or "" for both, name, qubits
_SIZES = {GATE1: (1,), GATE2: (2,), RESET: (1,), MEASURE: (1,), MEASURE_RESET: (1,)}
CASES = [
    (name, size)
    for name, kind in KINDS.items()
    if kind not in (NOTE, NOISE)
    for size in ((1, 2, 3) if name in ("MPP", "SPP", "SPP_DAG") else _SIZES.get(kind, (2,)))
]


def kind_of(name: str, size: int) -> str:
    """The class of an operation. A rotation of one or two qubits is a gate."""
    kind = KINDS.get(name, "")
    return {1: GATE1, 2: GATE2}.get(size, ROTATION) if kind == ROTATION else kind


def words(name: str, size: int, half: str = "") -> tuple[str, ...]:
    """What a rule can call an operation, or one half of a measure-reset such as MRX: MRX, MX and measure."""
    if not half:
        return (name, *WORDS.get(kind_of(name, size), ()))
    return (name, name.replace("R", "", 1) if half == "measure" else name[1:], half)


def without(model: NoiseDef) -> str:
    """The operations that no rule names: classes, and single operations of the others."""
    named = {
        name
        for rule in model.rules
        if rule.where.kind == "operation" and not rule.where.beside
        for name in rule.where.names
    }

    def is_lost(case: Case) -> bool:
        half, name, size = case
        return named.isdisjoint(words(name, size, half))

    out = []
    for kind in CLASSES:
        own = [
            (half, name, size)
            for name, size in CASES
            for half in (("measure", "reset") if KINDS[name] == MEASURE_RESET else ("",))
            if size < 3 and kind in words(name, size, half)
        ]
        lost = list(dict.fromkeys(name for half, name, size in own if is_lost((half, name, size))))
        if len(lost) == len({name for _, name, _ in own}):
            out.append(f"{kind} ({', '.join(lost)})" if len(lost) < 5 else kind)
        else:
            out += lost
    return listed(dict.fromkeys(out))


def every_word(name: str, size: int) -> set[str]:
    """What a rule can call an operation, or one of its halves."""
    halves = ("measure", "reset") if KINDS[name] == MEASURE_RESET else ("",)
    return {word for half in halves for word in words(name, size, half)}


def cases(names: Iterable[str], size: int = 0) -> list[Case]:
    """The operations with one of these names, a measure-reset as two."""
    wanted, found = {*names}, []
    for name, own in CASES:
        if size and min(size, 3) != own:
            continue
        for half in ("measure", "reset") if KINDS.get(name) == MEASURE_RESET else ("",):
            if not wanted.isdisjoint(words(name, own, half)):
                found.append((half, name, own))
    return found


# Mistakes that need no circuit


def check(model: NoiseDef) -> None:
    """Raises `LanguageError` if something in the text cannot be right."""
    scope: dict[str, str] = {}
    for typed in model.parameters:
        for name in typed.names:
            _new(name, scope, typed.place)
            scope[name] = typed.type.name
    for promise in model.promises:
        _promise(promise.of, scope)
    for let in model.lets:
        _new(let.name, scope, let.place)
        _need(let.value, scope, NUMBER)
        scope[let.name] = NUMBER
    if not model.rules:
        raise LanguageError(f"{model.name} has no rule", model.place)
    for rule in model.rules:
        _rule(rule, scope)
    _order(model.rules)
    _turns([p.of for p in model.promises if isinstance(p.of, Equal)])


def _new(name: str, scope: Mapping[str, str], place: Place) -> None:
    if name in scope:
        raise LanguageError(f"{name} is there twice", place)


def _promise(of: Expression | Ideal, scope: Mapping[str, str]) -> None:
    if isinstance(of, Ideal):
        _need(of.when, scope, TRUTH)
    elif isinstance(of, Equal):
        for part in of.parts:
            _rule(Rule(part), scope)
        _need(of.right, {**scope, "w": NUMBER, **dict.fromkeys(of.qubits, QUBIT)}, NUMBER)
    elif isinstance(of, Binary):
        left, right = of.parts
        named = left.text if isinstance(left, Name) else ""
        if named in BOUNDS:
            _need(right, scope if named == "total" else {**scope, "w": NUMBER}, NUMBER)
        else:  # a range. A table is meant with all of its entries
            tables = {n: NUMBER if t.endswith("→ ℝ") else t for n, t in scope.items()}
            _need(left, tables, NUMBER)
            _need(right, scope, NUMBER)
    else:
        assert isinstance(of, Name) and of.text in PROMISES


def _need(of: Expression, scope: Mapping[str, str], what: str) -> None:
    if what == QUBIT and _whole(of):
        return
    found = type_of(of, scope)
    if found != what:
        raise LanguageError(f"'{of}' is {WHAT.get(found, found)}, and not {WHAT[what]}", of.place)


def _whole(of: Expression) -> bool:
    """Whether this can be the number of a qubit."""
    return isinstance(of, Number) and Fraction(of.value).denominator == 1


def type_of(of: Expression, scope: Mapping[str, str]) -> str:
    """The type of an expression: a number, a qubit, a pair of qubits or a condition."""
    if isinstance(of, Number):
        return NUMBER
    if isinstance(of, Pair):
        for part in of.parts:
            _need(part, scope, QUBIT)
        if len(of.parts) != 2:
            raise LanguageError(f"'{of}' should be a pair of qubits", of.place)
        return PAIR
    if isinstance(of, Name):
        found = scope.get(of.text)
        if found is None:
            raise LanguageError(f"there is no {of.text} here: {_there(scope)}", of.place)
        if "→" in found:
            raise LanguageError(f"{of.text} is a table: it needs {_of(found)}", of.place)
        return found
    if isinstance(of, Unary):
        what = NUMBER if of.sign == "−" else TRUTH
        _need(of.of, scope, what)
        return what
    if isinstance(of, Apply) and isinstance(of.head, Name):
        head = of.head.text
        if head in ("√", "exp", "max", "min"):
            for part in of.arguments:
                _need(part, scope, NUMBER)
            if head in ("√", "exp") and len(of.arguments) != 1:
                raise LanguageError(f"{head} has one argument", of.place)
            return NUMBER
        found = scope.get(head, "")
        if "→" not in found:
            raise LanguageError(f"there is no function or table {head}", of.place)
        for part in of.arguments:
            _need(part, scope, QUBIT)
        if len(of.arguments) != 1 + ("×" in found):
            raise LanguageError(f"{head} needs {_of(found)}", of.place)
        return found.split(" → ")[1]
    if isinstance(of, Binary):
        return _binary(of, scope)
    raise LanguageError(f"'{of}' cannot stand in a noise model", of.place)


def _there(scope: Mapping[str, str]) -> str:
    return f"there is {listed(scope)}" if scope else "the model has no parameters"


def _of(table: str) -> str:
    return "two qubits, as in g(a, b)" if "×" in table else "a qubit, as in g(a)"


def _binary(of: Binary, scope: Mapping[str, str]) -> str:
    if of.sign in "∧∨":
        for part in of.parts:
            _need(part, scope, TRUTH)
        return TRUTH
    if of.sign in "∈∉":
        left, right = of.parts[0], of.parts[-1]
        what = type_of(left, scope)
        name = scope.get(right.text, "") if isinstance(right, Name) else ""
        if len(of.parts) != 2 or name != {QUBIT: "Set 𝒬", PAIR: "Set (𝒬 × 𝒬)"}.get(what):
            raise LanguageError(
                f"after {of.sign} stands a parameter that is a set of qubits, or of pairs", of.place
            )
        return TRUTH
    if of.sign in "=≠≤≥":
        # q = 3 is about the qubit with this number
        what = type_of(next((p for p in of.parts if not isinstance(p, Number)), of.parts[0]), scope)
        if what not in (NUMBER, QUBIT) or what == QUBIT and of.sign in "≤≥":
            raise LanguageError(f"{of.sign} compares numbers", of.place)
        for part in of.parts[1:]:
            _need(part, scope, what)
        return TRUTH
    if of.sign not in "+−·/^":
        raise LanguageError(f"{of.sign} cannot stand in a noise model", of.place)
    for part in of.parts:
        _need(part, scope, NUMBER)
    return NUMBER


def _rule(rule: Rule, scope: Mapping[str, str]) -> None:
    where = rule.where
    qubits = where.qubits + (where.beside[1] if where.beside else ())
    for name in qubits:
        _new(name, scope, where.place)
    inner = {**scope, **dict.fromkeys(qubits, QUBIT)}
    if where.condition:
        _need(where.condition, inner, TRUTH)
    sizes = {len(where.qubits) or 1}
    if where.kind == "at" and len(where.qubits) > 2:
        raise LanguageError("a mark has one or two qubits", where.place)
    if where.kind == "operation":
        named = [(where.names, where.qubits)]
        named += [((where.beside[0],), where.beside[1])] if where.beside else []
        for names, own in named:
            for name in names:
                if not cases([name], len(own)):
                    has = {size for _, _, size in cases([name])}
                    raise LanguageError(
                        f"{name} acts on {many(max(has), 'qubit')}, not on {len(own)}", where.place
                    )
        sizes = {size for _, _, size in cases(where.names, len(where.qubits))}
    results = 0
    for channel in rule.channels:
        results += isinstance(channel, Channel) and channel.kind in ("wrong", "uniform")
        _channel(channel, where, sizes, qubits, inner)
    if results > 1:
        raise LanguageError("a result can be wrong for one reason only", rule.place)


def _channel(
    channel: Happens,
    where: Where,
    sizes: set[int],
    qubits: tuple[str, ...],
    scope: Mapping[str, str],
) -> None:
    kind = channel.kind if isinstance(channel, Channel) else ""
    if where.beside and kind:
        raise LanguageError(
            "for two operations write the operators with their qubits, such as {Z(b)·Z(c) : p}",
            channel.place,
        )
    if where.kind == "operation" and not where.beside:
        if kind in ("wrong", "uniform") and channel.side:
            raise LanguageError(
                f"{kind} belongs to the result: it has no before and no after", channel.place
            )
        if kind in ("wrong", "uniform") and channel.tag:
            raise LanguageError(f"{kind} cannot have a tag", channel.place)
        if kind not in ("wrong", "uniform") and not channel.side:
            raise LanguageError(f"'{channel}' needs 'before' or 'after'", channel.place)
        for name in where.names:
            _fits(kind, name, channel.place)
    elif channel.side:
        raise LanguageError(
            "only the noise of an operation can be before or after it; here is the time step"
            if where.kind != "at"
            else "the noise is where the mark is, not before or after it",
            channel.place,
        )
    elif kind in ("flip", "wrong", "uniform"):
        raise LanguageError(f"{kind} needs an operation", channel.place)
    if kind == "depolarize₂" and (2 not in sizes or where.kind in ("idle", "wait")):
        raise LanguageError("depolarize₂ needs two qubits, and here is one", channel.place)
    if isinstance(channel, Channel):
        _need(channel.rate, scope, NUMBER)
        return
    if channel.erased:
        _need(channel.erased, scope, NUMBER)
        if where.beside:
            raise LanguageError("an erasure belongs to one operation", channel.place)
        if names_of(channel, where.qubits) == ("",) and sizes != {1}:
            raise LanguageError(
                "there is one report for all qubits of an operation, so the other errors need their names, "
                "as in gate₂(a, b) ↦ {erased : p, Z(a) : q} after",
                channel.place,
            )
    seen: list[dict[str, str]] = []
    alone = bool(channel.parts) and "" in (paulis(channel.parts[0][0]) or {})
    for operator, rate in channel.parts:
        letters = paulis(operator) or {}
        for name in letters:
            if name and name not in qubits:
                raise LanguageError(
                    f"'{operator}' names {name}, and the rule does not", operator.place
                )
        if ("" in letters) != alone:
            raise LanguageError(
                "either all operators name their qubits, as in Z(a), or none", operator.place
            )
        letters = {q: x for q, x in letters.items() if x != "I"}
        if letters in seen:
            raise LanguageError(f"'{operator}' is there twice", operator.place)
        seen.append(letters)
        _need(rate, scope, NUMBER)
    if where.beside and "" in (paulis(channel.parts[0][0]) or {} if channel.parts else {}):
        raise LanguageError("name the qubits of the operators, as in Z(b)·Z(c)", channel.place)
    if channel.others:
        _need(channel.others, scope, NUMBER)
        if where.beside or len(where.qubits) > 2:
            raise LanguageError("'others' would be too many: name the operators", channel.place)
        if not others(channel, names_of(channel, where.qubits)):
            raise LanguageError("there are no others", channel.place)


def names_of(channel: Choice, qubits: tuple[str, ...]) -> tuple[str, ...]:
    """The names of the qubits on which a choice acts: ``("",)`` if it is made for each qubit alone."""
    unnamed = channel.parts and "" in (paulis(channel.parts[0][0]) or {})
    return ("",) if unnamed or not qubits else qubits


def _fits(kind: str, name: str, place: Place) -> None:
    """Whether this channel can belong to an operation with this name."""
    of = {KINDS[case] for _, case, _ in cases([name])}
    if kind == "flip" and (
        not of <= {RESET, MEASURE, MEASURE_RESET, PARITY} or name in ("joint", "MPP")
    ):
        raise LanguageError(
            f"flip is the Pauli operator that a reset or a measurement in one basis notices, and {name} is none. "
            "Name the operator, such as {Z : p}",
            place,
        )
    if kind == "wrong" and not of <= {MEASURE, MEASURE_RESET, PARITY}:
        raise LanguageError(f"{name} has no result that could be wrong", place)
    if kind == "uniform" and of != {PARITY}:
        raise LanguageError("uniform is for joint measurements: write 'joint ↦ uniform(p)'", place)


def _order(rules: Sequence[Rule]) -> None:
    """Finds a rule that can never fit, because others before it have everything."""
    has: dict[tuple[str | int, ...], Rule] = {}
    for rule in rules:
        where = rule.where
        if where.beside:
            continue
        for case in (own := _places(where)):
            if case not in has and _more(case) not in has:
                break
        else:
            first = has.get(own[0]) or has[_more(own[0])]
            at = f" ({first.place})" if first.place.line else ""
            raise LanguageError(
                f"the rule '{where}' can never fit: '{first.where}'{at} comes first, and the first rule that fits "
                "counts. Put the special rule before the general one",
                rule.place,
            )
        if not where.condition:
            for case in own:
                has.setdefault(case, rule)


def _turns(equations: Sequence[Equal]) -> None:
    """Finds an equation that never counts, because others before it have all of its places."""
    for i, late in enumerate(equations):
        own = places_of(late)
        first = [e for e in equations[:i] if any(alike(a, b) for a in places_of(e) for b in own)]
        if not all(any(b in (a, _more(a)) for e in first for b in places_of(e)) for a in own):
            continue
        said = listed(f"'{e}'" for e in first)
        if len(first) == 1 and {*places_of(first[0])} == {*own}:
            raise LanguageError(
                f"{said} and '{late}' are about the same places, and only the first one counts. Write one of them",
                late.place,
            )
        order = ", ".join(map(str, (late, *first)))
        come = "comes first and is" if len(first) == 1 else "come first and are"
        raise LanguageError(
            f"'{late}' never counts: {said} {come} about all of its places, and the first equation that is "
            f"about a place counts. Put the special one before the general one: {order}",
            late.place,
        )


def places_of(of: Equal) -> list[tuple[str | int, ...]]:
    """All places that an equation is about, as in `_places`. A qubit that rests can also wait."""
    kinds = {"idle": ["idle", "idle and wait"], "wait": ["wait", "idle and wait"]}
    if len(of.parts) > 1:
        return [("idle and wait", 1)]
    if own := kinds.get(of.kinds[0]):
        return [(kind, 1) for kind in own]
    return _places(of.parts[0])


def alike(a: tuple[str | int, ...], b: tuple[str | int, ...]) -> bool:
    """Whether some places are in both."""
    return a in (b, _more(b)) or b == _more(a)


MORE = -1
"""A number of qubits in `_places`: all that are three or more."""


def _more(case: tuple[str | int, ...]) -> tuple[str | int, ...]:
    """The place of a rule for every number of qubits that also has this one."""
    return (*case[:-1], MORE) if case[-1] not in (0, 1, 2) else case


def _places(where: Where) -> list[tuple[str | int, ...]]:
    """All places for a rule, up to those that are the same for every rule. The number of qubits comes last."""
    if where.kind == "operation":
        n = len(where.qubits)
        return [
            (half, name, size if size < 3 else n or MORE)
            for half, name, size in cases(where.names, n)
        ]
    if where.kind == "idle":
        during = [
            ("idle", name, size)
            for name, size in CASES
            if not where.names or {*words(name, size)} & {*where.names}
        ]
        return [*during, *([] if where.names else [("idle", "", 0)])]
    return [(where.kind, *where.names, n) for n in [len(where.qubits) or 1]]


# Numbers


def exact(value: Any) -> Fraction:
    """A number as a fraction. A double such as 0.1 means 1/10, the shortest decimal number that gives it."""
    if isinstance(value, (int, Fraction, Decimal)):
        return Fraction(value)
    return Fraction(repr(float(value)))


def number(of: Expression, scope: Mapping[str, Any]) -> Any:
    """The value of an expression: a fraction, a qubit, a pair, or whether it is true."""
    if isinstance(of, Number):
        return Fraction(of.value)
    if isinstance(of, Name):
        return scope[of.text]
    if isinstance(of, Pair):
        return tuple(number(part, scope) for part in of.parts)
    if isinstance(of, Unary):
        value = number(of.of, scope)
        return -value if of.sign == "−" else not value
    if isinstance(of, Apply) and isinstance(of.head, Name):
        head, given = of.head.text, [number(part, scope) for part in of.arguments]
        if head in ("max", "min"):
            return (max if head == "max" else min)(given)
        if head == "√":
            return _root(given[0], of)
        if head == "exp":
            return Fraction(DIGITS.exp(_decimal(given[0])))
        return entry(head, scope[head], given)
    assert isinstance(of, Binary)
    first, *rest = (number(part, scope) for part in of.parts)
    if of.sign in "∧∨":
        return all((first, *rest)) if of.sign == "∧" else any((first, *rest))
    if of.sign in "∈∉":
        return (first in rest[0]) == (of.sign == "∈")
    if of.sign in "=≠≤≥":
        pairs = zip((first, *rest), rest)
        compare: Callable[[Any, Any], bool] = {
            "=": lambda a, b: a == b,
            "≠": lambda a, b: a != b,
            "≤": lambda a, b: a <= b,
            "≥": lambda a, b: a >= b,
        }[of.sign]
        return all(compare(a, b) for a, b in pairs)
    for value in rest:
        if of.sign == "+":
            first += value
        elif of.sign == "−":
            first -= value
        elif of.sign == "·":
            first *= value
        elif of.sign == "/":
            if not value:
                raise ValueError(f"'{of}' divides by 0")
            first /= value
        else:
            first = _power(first, value, of)
    return first


def _decimal(value: Fraction) -> Decimal:
    return DIGITS.divide(Decimal(value.numerator), Decimal(value.denominator))


def _root(value: Fraction, of: Expression) -> Fraction:
    if value < 0:
        raise ValueError(f"'{of}' is the root of a negative number")
    above, below = isqrt(value.numerator), isqrt(value.denominator)
    if above**2 == value.numerator and below**2 == value.denominator:
        return Fraction(above, below)
    return Fraction(DIGITS.sqrt(_decimal(value)))


def _power(value: Fraction, exponent: Fraction, of: Expression) -> Fraction:
    if exponent.denominator == 1 and abs(exponent) <= 1000:
        if not value and exponent < 0:
            raise ValueError(f"'{of}' divides by 0")
        return value ** int(exponent)
    if value < 0:
        raise ValueError(f"'{of}' is a broken power of a negative number")
    return Fraction(DIGITS.power(_decimal(value), _decimal(exponent))) if value else Fraction(0)


def entry(name: str, table: Any, at: list[int]) -> Any:
    """An entry of a table: a function, a dictionary or a list. If there is none, the error names it."""
    at = [int(q) for q in at]  # a number in the text is a fraction
    key = at[0] if len(at) == 1 else tuple(at)
    try:
        found = table(*at) if callable(table) else table[key]
    except (KeyError, IndexError):
        found = None
    if found is None:
        raise ValueError(
            f"{name} has no value for {f'qubit {key}' if len(at) == 1 else f'the qubits {key}'}"
        )
    return found


# The rules with numbers


class Put(NamedTuple):
    """A channel with its numbers: an instruction for all qubits, or a chain of operators for each group.

    With `reports`, each group has a report: a result, and a detector for it. In a chain, it is an X on one more qubit,
    which has the number `SPARE` there.
    """

    text: str
    tag: str = ""
    chain: tuple[tuple[float, tuple[tuple[str, int], ...]], ...] = ()
    reports: bool = False


class Plan(NamedTuple):
    """What happens at an operation."""

    before: tuple[Put, ...] = ()
    wrong: float = 0
    uniform: Uniform | None = None
    between: tuple[Put, ...] = ()  # after the measurement and before the reset of a measure-reset
    after: tuple[Put, ...] = ()


def chosen(operators: Mapping[str, Fraction], tag: str = "") -> Put | None:
    """At most one of these operators happens, such as ``XZ`` for two qubits. None if all have the probability 0."""
    if not any(operators.values()):
        return None
    size, name = len(next(iter(operators))), f"[{tag}]" if tag else ""
    if size == 1 and len(operators) == 1:
        ((letter, p),) = operators.items()
        return Put(f"{letter}_ERROR{name}({float(p)})")
    if size <= 2 and len(operators) > 1:
        every = ["".join(letters) for letters in product("IXYZ", repeat=size)][1:]
        numbers = ", ".join(str(float(operators.get(x, 0))) for x in every)
        return Put(f"PAULI_CHANNEL_{size}{name}({numbers})")
    chain = _chain((p, _letters(word)) for word, p in operators.items() if word.strip("I"))
    return Put("", name, chain) if chain else None


def erasure(p: Fraction, operators: Mapping[str, Fraction], size: int, tag: str = "") -> Put | None:
    """An erasure of `size` qubits with a report, or one of the other errors, without a report.

    Stim can say this for one qubit. For more, or with other errors, there is one event for each operator.
    """
    if not p:
        return chosen(operators, tag)
    if size == 1 and not any(operators.values()):
        return Put(f"HERALDED_ERASE[{ADDED}{tag}]({float(p)})", reports=True)
    words = ("".join(letters) for letters in product("IXYZ", repeat=size))
    events = [(p / 4**size, (*_letters(word), ("X", SPARE))) for word in words]
    events += [(q, _letters(word)) for word, q in operators.items() if word.strip("I")]
    return Put("", f"[{tag}]" if tag else "", _chain(events), reports=True)


def _letters(word: str) -> tuple[tuple[str, int], ...]:
    return tuple((x, i) for i, x in enumerate(word) if x != "I")


def _chain(
    events: Iterable[tuple[Fraction, tuple[tuple[str, int], ...]]],
) -> tuple[tuple[float, tuple[tuple[str, int], ...]], ...]:
    """Events of which at most one happens. Stim wants the probability of each if none before it has happened."""
    left, chain = Fraction(1), []
    for p, letters in events:
        if p:
            chain.append((float(p / left), letters))
            left -= p
    return tuple(chain)


class NoRule(ValueError):
    """There is no rule for an operation.

    Attributes:
        name: The operation.
        half: "measure" or "reset" if only this half of a measure-reset has none.
    """

    def __init__(self, model: NoiseDef, name: str, size: int, half: str = "") -> None:
        kind = kind_of(name, size)
        what = f"{name} is a measurement and a reset, and {model.name} has no rule for the {'measurement' if half == 'measure' else half}"
        if not half:
            article = "an" if kind[0] in "aeio" else "a"
            what = f"{model.name} has no rule for {name}, which is {article} {kind}"
        where = half or ("joint" if kind == PARITY else name)
        how = f": {where} ↦ nothing"
        if (
            isinstance(model.place, PythonPlace) and model.place.column
        ):  # a function, and not built step by step
            how = f" with {where}: nothing"
        super().__init__(f"{what}. If it has no noise, say so{how}")
        self.name, self.kind, self.half = name, kind, half


class Rules:
    """The rules of a noise model with the numbers of its parameters.

    Args:
        model: The text.
        values: A fraction, a table or a set for every parameter.
    """

    def __init__(self, model: NoiseDef, values: Mapping[str, Any]) -> None:
        self.model, self.scope = model, dict(values)
        for let in model.lets:
            self.scope[let.name] = number(let.value, self.scope)
        by: dict[str, list[Rule]] = {"operation": [], "idle": [], "wait": [], "at": [], "with": []}
        for rule in model.rules:
            by["with" if rule.where.beside else rule.where.kind].append(rule)
        self._by = by
        self._plans: dict[tuple[str, int | tuple[int, ...]], Plan] = {}
        self._found: dict[tuple[str, int, str], list[Rule]] = {}
        self._fixed: dict[int, tuple[Put, ...]] = {}
        self.marks: set[str] = set()
        """The marks of the circuit that had a rule."""

    @cached_property
    def timed(self) -> bool:
        """Whether idle or waiting qubits have noise."""
        return any(
            not self._constant(rule) or self._puts(rule, rule.channels, ())
            for rule in (*self._by["idle"], *self._by["wait"])
        )

    @cached_property
    def reports(self) -> bool:
        """Whether some errors are reported. Then the noise adds results to the circuit."""
        return any(report_of(c) for rule in self.model.rules for c in rule.channels)

    @property
    def crosstalk(self) -> bool:
        """Whether there are rules for two operations of one time step."""
        return bool(self._by["with"])

    def names(self, name: str) -> bool:
        """Whether a rule has the name of this instruction, and not only its class."""
        return any(name in rule.where.names for rule in self._by["operation"])

    words = staticmethod(every_word)

    # Which rule fits

    @staticmethod
    def _constant(rule: Rule) -> bool:
        """Whether the rule is the same for all qubits."""
        return not rule.where.condition and not rule.where.qubits

    def _scope(self, rule: Rule, qubits: tuple[int, ...]) -> dict[str, Any]:
        where = rule.where
        names = where.qubits + (where.beside[1] if where.beside else ())
        return {**self.scope, **dict(zip(names, qubits))} if names else self.scope

    def _first(self, rules: Iterable[Rule], qubits: tuple[int, ...]) -> Rule | None:
        for rule in rules:
            if len(rule.where.qubits) not in (0, len(qubits)):
                continue
            condition = rule.where.condition
            if condition is None or number(condition, self._scope(rule, qubits)):
                return rule
        return None

    def _of(self, name: str, size: int, half: str) -> list[Rule]:
        """The rules that have this operation, by name and by number of qubits."""
        key = (name, size, half)
        if key not in self._found:
            wanted = {*words(name, size, half)}
            self._found[key] = [
                rule
                for rule in self._by["operation"]
                if wanted & {*rule.where.names} and len(rule.where.qubits) in (0, size)
            ]
        return self._found[key]

    def plans(
        self, name: str, kind: str, size: int, qubits: list[int]
    ) -> list[tuple[int, int, Plan]]:
        """What happens at each group of qubits of an instruction. Neighbours with the same noise stay together."""
        halves = ("measure", "reset") if kind == MEASURE_RESET else ("",)
        found = [self._of(name, size, half) for half in halves]
        if all(rules and self._constant(rules[0]) for rules in found):
            return [
                (0, len(qubits), self._planned(name, halves, found, tuple(qubits[:size]), size))
            ]
        every = [
            (at, self._planned(name, halves, found, group, group))
            for at in range(0, len(qubits), size)
            for group in [tuple(qubits[at : at + size])]
        ]
        runs = [list(run) for _, run in groupby(every, key=lambda pair: pair[1])]
        return [(run[0][0], run[-1][0] + size, run[0][1]) for run in runs]

    def _planned(
        self,
        name: str,
        halves: tuple[str, ...],
        found: list[list[Rule]],
        qubits: tuple[int, ...],
        key: int | tuple[int, ...],
    ) -> Plan:
        if (name, key) not in self._plans:
            fit = [self._first(rules, qubits) for rules in found]
            for rule, half in zip(fit, halves):
                if rule is None:
                    raise NoRule(self.model, name, len(qubits), half)
            self._plans[name, key] = self._plan(name, halves, [r for r in fit if r], qubits)
        return self._plans[name, key]

    def _plan(
        self, name: str, halves: tuple[str, ...], rules: list[Rule], qubits: tuple[int, ...]
    ) -> Plan:
        flip = "Z" if name.endswith("X") else "X"
        sides: list[tuple[tuple[Put, ...], tuple[Put, ...]]] = []
        wrong = 0.0
        uniform: Uniform | None = None
        for rule, half in zip(rules, halves):
            own = half and name in rule.where.names  # before the measurement, and after the reset
            parts = []
            for side, not_for in ("before", "reset"), ("after", "measure"):
                skipped = own and half == not_for
                chosen = [c for c in rule.channels if c.side == side and not skipped]
                parts.append(self._puts(rule, chosen, qubits, flip, name))
            sides.append((parts[0], parts[1]))
            for channel in rule.channels if half != "reset" else ():
                if isinstance(channel, Channel) and channel.kind == "wrong":
                    wrong = float(self._rate(channel.rate, rule, self._scope(rule, qubits)))
                elif isinstance(channel, Channel) and channel.kind == "uniform":
                    p = self._rate(channel.rate, rule, self._scope(rule, qubits))
                    uniform = Uniform(p, name) if p else None
        before, after = sides[0][0], sides[-1][1]
        between = sides[0][1] + sides[1][0] if len(sides) == 2 else ()
        return Plan(before, wrong, uniform, between, after)

    # Channels with numbers

    def _rate(
        self, of: Expression, rule: Rule, scope: Mapping[str, Any], most: Fraction = Fraction(1)
    ) -> Fraction:
        value = number(of, scope)
        if not isinstance(value, Fraction):  # an entry of a table
            value = exact(value)
        if not 0 <= value <= most:
            raise ValueError(
                f"{self.model.name}: in '{rule}', {of} is {float(value):.6g}, and it has to be between 0 and {most}"
            )
        return value

    def _puts(
        self,
        rule: Rule,
        channels: Iterable[Happens],
        qubits: tuple[int, ...],
        flip: str = "",
        name: str = "",
    ) -> tuple[Put, ...]:
        """The channels without those that have the probability 0."""
        scope, found = self._scope(rule, qubits), []
        for channel in channels:
            tag = f"[{channel.tag}]" if channel.tag else ""
            put: Put | None
            if report := report_of(channel):
                put = self._erase(report, rule, scope, len(qubits) or 1, name)
            elif isinstance(channel, Choice):
                put = self._choice(channel, rule, scope)
            elif channel.kind == "flip":
                p = self._rate(channel.rate, rule, scope)
                put = Put(f"{flip}_ERROR{tag}({float(p)})") if p else None
            else:
                two = channel.kind == "depolarize₂"
                if two and len(qubits) != 2:
                    raise ValueError(
                        f"{self.model.name}: '{channel}' needs an operation on two qubits, and {name} has {len(qubits)}"
                    )
                p = self._rate(
                    channel.rate, rule, scope, Fraction(15, 16) if two else Fraction(3, 4)
                )
                put = Put(f"DEPOLARIZE{1 + two}{tag}({float(p)})") if p else None
            found += [put] if put else []
        return tuple(found)

    def _operators(
        self, choice: Choice, rule: Rule, scope: Mapping[str, Any], erased: Fraction = Fraction(0)
    ) -> dict[str, Fraction]:
        """The words of a choice with their numbers. `erased` counts for their sum."""
        where = rule.where
        names = names_of(choice, where.qubits + (where.beside[1] if where.beside else ()))
        rates = [
            (paulis(operator) or {}, self._rate(rate, rule, scope))
            for operator, rate in choice.parts
        ]
        if choice.others:
            rest = self._rate(choice.others, rule, scope)
            rates += [(letters, rest) for letters in others(choice, names)]
        if erased + sum(p for _, p in rates) > 1:
            raise ValueError(
                f"{self.model.name}: in '{rule}', the probabilities have a sum above 1"
            )
        return {"".join(letters.get(q, "I") for q in names): p for letters, p in rates}

    def _choice(self, choice: Choice, rule: Rule, scope: Mapping[str, Any]) -> Put | None:
        return chosen(self._operators(choice, rule, scope), choice.tag)

    def _erase(
        self, choice: Choice, rule: Rule, scope: Mapping[str, Any], size: int, name: str
    ) -> Put | None:
        assert choice.erased
        p = self._rate(choice.erased, rule, scope)
        if p and size > 4:
            raise ValueError(
                f"{self.model.name}: an erasure of {size} qubits would need {4**size} lines, and {name} has so many"
            )
        return erasure(p, self._operators(choice, rule, scope, p), size, choice.tag)

    # Places without an operation

    def _alone(
        self, rules: list[Rule], qubits: list[int]
    ) -> Iterator[tuple[tuple[Put, ...], list[int]]]:
        """What happens at single qubits. Neighbours in the list with the same noise stay together."""
        if not qubits:
            return
        if rules and self._constant(rules[0]):
            key = id(rules[0])
            if key not in self._fixed:
                self._fixed[key] = self._puts(rules[0], rules[0].channels, (0,), name="the mark")
            yield self._fixed[key], qubits
            return
        found = []
        for q in qubits:
            rule = self._first(rules, (q,))
            found.append(
                (q, self._puts(rule, rule.channels, (q,), name="the mark") if rule else ())
            )
        for puts, run in groupby(found, key=lambda pair: pair[1]):
            yield puts, [q for q, _ in run]

    def idle(
        self, names: set[str], qubits: list[int]
    ) -> Iterator[tuple[tuple[Put, ...], list[int]]]:
        """The noise of qubits without an operation in a time step with these operations."""
        return self._alone(self._during(names), qubits)

    def rests(self, qubit: int) -> bool:
        """Whether there is noise for this qubit while it is idle or waits."""
        rules = (r for r in (*self._by["idle"], *self._by["wait"]) if r.channels)
        return any(self._first([r], (qubit,)) is not None for r in rules)

    def _during(self, names: set[str]) -> list[Rule]:
        return [r for r in self._by["idle"] if not r.where.names or names & {*r.where.names}]

    def wait(self, qubits: list[int]) -> Iterator[tuple[tuple[Put, ...], list[int]]]:
        """The noise of qubits that are not measured or reset while others are."""
        return self._alone(self._by["wait"], qubits)

    def mark(self, op: stim.CircuitInstruction) -> list[tuple[tuple[Put, ...], list[int]]] | None:
        """The noise at a mark, or None if there is no rule for it."""
        tags, size = op.tag.split(), 1 + (op.name == "II_ERROR")
        rules = self._marked(tags, size)
        if not rules:
            if other := self._marked(tags, 3 - size):
                mark = other[0].where.names[0]
                raise ValueError(
                    f"{self.model.name} has noise at the mark {mark} for {many(3 - size, 'qubit')} only, and there is "
                    f"{op.name}[{mark}]. A rule for {many(size, 'qubit')} is 'at {mark}({'a, b' if size == 2 else 'a'}) ↦ …'"
                )
            return None
        self.marks.update(tags)
        qubits, found = [t.value for t in op.targets_copy()], []
        if size == 1:
            return list(self._alone(rules, qubits))
        for at in range(0, len(qubits), size):
            group = tuple(qubits[at : at + size])
            if rule := self._first(rules, group):
                puts = self._puts(
                    rule, rule.channels, group, name=f"the mark {rule.where.names[0]}"
                )
                found.append((puts, list(group)))
        return found

    def _marked(self, tags: Iterable[str], size: int) -> list[Rule]:
        return [
            r
            for r in self._by["at"]
            if r.where.names[0] in tags and (len(r.where.qubits) or 1) == size
        ]

    def rule(
        self,
        kind: str,
        qubits: tuple[int, ...],
        name: str = "",
        half: str = "",
        during: Iterable[str] = (),
    ) -> Rule | None:
        """The rule that counts at one place.

        Args:
            kind: "operation", "at", or "idle" or "wait" for a qubit without an operation.
            qubits: The qubits of the place.
            name: The operation, or the mark.
            half: "measure" or "reset" for a half of a measure-reset.
            during: What the operations of the time step are called, for a qubit that is idle.
        """
        size = len(qubits)
        if kind == "operation":
            return self._first(self._of(name, size, half), qubits)
        if kind == "at":
            return self._first(self._marked([name], size), qubits)
        if kind == "idle":
            return self._first(self._during({*during}), qubits)
        return self._first(self._by["wait"], qubits)

    def both(
        self, operations: list[tuple[str, tuple[int, ...]]]
    ) -> Iterator[tuple[tuple[Put, ...], list[int]]]:
        """The noise of two operations in the same time step, for every ordered pair of them."""
        for i, (name, group) in enumerate(operations if self._by["with"] else ()):
            for k, (other, beside) in enumerate(operations):
                if i == k:
                    continue
                for rule in self._by["with"]:
                    where = rule.where
                    assert where.beside
                    if (
                        len(where.qubits) == len(group)
                        and len(where.beside[1]) == len(beside)
                        and every_word(name, len(group)) & {*where.names}
                        and where.beside[0] in every_word(other, len(beside))
                        and (
                            where.condition is None
                            or number(where.condition, self._scope(rule, group + beside))
                        )
                    ):
                        yield self._puts(rule, rule.channels, group + beside), [*group, *beside]
                        break


@dataclass(frozen=True)
class Uniform:
    """The probability of each error in `scalerqec.logicalq._walk`, for a joint measurement on some qubits."""

    p: Fraction
    name: str

    def __call__(self, size: int) -> float:
        if size > 2:
            raise ValueError(
                f"there is no rule 'uniform' for {self.name} on {size} qubits: it is for one or two"
            )
        q = (
            DIGITS.power(_decimal(1 - self.p), _decimal(Fraction(1, 4**size)))
            if self.p < 1
            else Decimal(0)
        )
        return float((1 - Fraction(q)) / 2)


__all__ = ["NoRule", "Rules", "check", "exact", "number", "without"]
