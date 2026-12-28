"""Short forms of the numbers in a table: ``p`` for ``z/3 + z/3 + z/3 + 12·(o/12)``, if z and o are parts of p.

This is only an idea for Lean. It is shown if Lean has proved that both are equal for all values in the range.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from fractions import Fraction
from random import Random
from typing import Any

from ..language.expressions import Apply, Binary, Expression, Name, Number
from ._noise_places import names, nodes, rows
from ._noise_rules import number
from ._noise_syntax import NoiseDef

Pair = tuple[Expression, Expression]
AGAIN = 3
"""How many values are tried once more."""


def short_forms(model: NoiseDef) -> list[Pair]:
    """Each number of the table for which there is a shorter one, and this one: a sum of parameters, or of names from ``let``."""
    found: dict[str, Pair] = {}
    for row in rows(model):
        long = row.some
        if str(long) not in found:
            qubits = row.rules[0][0].where.qubits if row.rules else ()
            short = next(_sums(model, long, qubits), None)
            if short is not None:
                found[str(long)] = long, short
    return list(found.values())


def _sums(model: NoiseDef, long: Expression, qubits: tuple[str, ...]) -> Iterator[Expression]:
    lets = {let.name: let.value for let in model.lets}
    used = {name: lets[name] for name in _used(long, lets)}
    for free in (
        (set(), {*used}) if used else (set(),)
    ):  # sums of parameters, then of names from let
        inside = [long, *(value for name, value in used.items() if name not in free)]
        short = _sum(model, long, used, free, qubits) if all(map(_plain, inside)) else None
        if short is not None and len(str(short)) < len(str(long)):
            yield short


def _used(of: Expression, lets: Mapping[str, Expression]) -> list[str]:
    """The names from ``let`` in an expression, also those in their values, in the order of the text."""
    found, todo = set[str](), [of]
    while todo:
        new = {name for name in names(todo.pop()) if name in lets} - found
        found |= new
        todo += [lets[name] for name in new]
    return [name for name in lets if name in found]


def _plain(of: Expression) -> bool:
    """Whether there are only sums, products, quotients and whole powers. All other numbers are not exact here."""
    for part in nodes(of):
        if isinstance(part, Apply) and str(part.head) in ("√", "exp", "max", "min"):
            return False
        if isinstance(part, Name) and part.text == "w":
            return False
        if isinstance(part, Binary) and part.sign == "^":
            power = part.parts[1]
            if not isinstance(power, Number) or power.value % 1:
                return False
    return True


def _sum(
    model: NoiseDef,
    long: Expression,
    lets: Mapping[str, Expression],
    free: set[str],
    qubits: tuple[str, ...],
) -> Expression | None:
    """``c₁·x₁ + c₂·x₂ + …`` with the same value. The x are parameters, entries of tables, or the names in `free`."""
    kinds = {name: t.type.name for t in model.parameters for name in t.names}
    fixed: dict[str, Any] = {q: 1000 + i for i, q in enumerate(qubits)}
    fixed |= {name: lambda q: q + 10_000 for name, kind in kinds.items() if kind == "𝒬 → 𝒬"}
    inside = [long, *(value for name, value in lets.items() if name not in free)]
    tables = {name for name, kind in kinds.items() if kind.endswith("→ ℝ")}
    entries: dict[tuple[str, tuple[Any, ...]], Expression] = {}
    for part in (p for of in inside for p in nodes(of)):
        if isinstance(part, Apply) and str(part.head) in tables:
            at_ = tuple(number(q, fixed) for q in part.arguments)
            entries.setdefault((str(part.head), at_), part)
    used = {name for of in inside for name in names(of)}
    atoms: dict[Any, Expression] = {n: Name(n) for n, k in kinds.items() if k == "ℝ" and n in used}
    atoms |= {name: Name(name) for name in lets if name in free and name in names(long)}
    atoms |= entries

    def value(at: Mapping[Any, Fraction]) -> Fraction:
        scope: dict[str, Any] = {**fixed, **{x: v for x, v in at.items() if isinstance(x, str)}}
        for table in tables:
            scope[table] = lambda *q, table=table: at[table, q]
        for name, of in lets.items():
            if name not in free:
                scope[name] = number(of, scope)
        return Fraction(number(long, scope))

    rng = Random(1)

    def some() -> dict[Any, Fraction]:
        return {x: Fraction(rng.randrange(1, 10**6), 10**7) for x in atoms}

    try:
        first = some()
        start, step = value(first), Fraction(1, 97)
        factors = {x: (value({**first, x: first[x] + step}) - start) / step for x in atoms}
        rest = start - sum(factors[x] * first[x] for x in atoms)
        for at in (some() for _ in range(AGAIN)):
            if value(at) != rest + sum(factors[x] * at[x] for x in atoms):
                return None
    except (ValueError, ZeroDivisionError):
        return None
    terms: list[tuple[Fraction, Expression | None]] = [
        (factors[x], atoms[x]) for x in atoms if factors[x]
    ]
    terms += [(rest, None)] if rest or not terms else []
    more = [_term(c, x) for c, x in terms if c >= 0]
    less = [_term(-c, x) for c, x in terms if c < 0]
    if not more:
        return None
    short = more[0] if len(more) == 1 else Binary("+", tuple(more))
    return Binary("−", (short, *less)) if less else short


def _term(factor: Fraction, of: Expression | None) -> Expression:
    """``2·p``, ``p/10``, ``7/8·p`` or a number."""
    above, below = Number(factor.numerator), Number(factor.denominator)
    if of is None:
        return above if factor.denominator == 1 else Binary("/", (above, below))
    if factor.numerator == 1:
        return of if factor.denominator == 1 else Binary("/", (of, below))
    return Binary("·", (above if factor.denominator == 1 else Binary("/", (above, below)), of))


__all__ = ["short_forms"]
