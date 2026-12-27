"""A code as two matrices of numbers, for the circuits and the decoders of ScaLERQEC."""

from __future__ import annotations

import operator
from collections.abc import Iterable, Mapping
from functools import reduce
from itertools import pairwise
from typing import TYPE_CHECKING, Any, TypeAlias

import numpy as np

from ..language.expressions import Apply, Binary, Expression, Index, Name, Number, Range, Unary
from ..QEC.ldpc import CheckMatrices
from ._algebra import Word
from ._meaning import COMPARED, Gate, Meaning, Measure, Qubits, Tick, commands, whole
from ._syntax import Bind, Do, For, Return, Stop

if TYPE_CHECKING:
    from ._program import Program

Values: TypeAlias = Any
"""A number, or an array with a number for each turn of a loop."""
_OPERATORS = {
    "+": operator.add,
    "−": operator.sub,
    "·": operator.mul,
    "%": operator.mod,
    "^": operator.pow,
    "∧": operator.and_,
    "∨": operator.or_,
    "⊕": operator.xor,
}


def check_matrices(
    name: str, n: int, checks: tuple[Word, ...], round_: Program | None
) -> CheckMatrices:
    """The X checks and the Z checks as matrices, in their order, with the time steps of a round."""
    if any(w.x and w.z for w in checks):
        raise ValueError(f"a check of {name} has X and Z, so it is in none of the two matrices")
    both = [[w.x for w in checks if w.x], [w.z for w in checks if not w.x]]
    rows = [np.array([[r >> q & 1 for q in range(n)] for r in h], np.uint8) for h in both]
    hx, hz = (h.reshape(-1, n) for h in rows)
    if round_ is None:
        return CheckMatrices(hx, hz)
    steps = _steps(round_.cases[0], n)
    if len(steps) != len(checks) or any(
        kind != ("X" if w.x else "Z") or sum(1 << q for q in at) != w.qubits
        for w, (kind, at) in zip(checks, steps)
    ):
        raise ValueError(f"{round_.name} does not measure the checks of {name} in their order")
    times = np.zeros((len(checks), n), np.int32)
    for i, (_, at) in enumerate(steps):
        times[i, list(at)] = list(at.values())
    is_x = np.array([bool(w.x) for w in checks])
    return CheckMatrices(hx, hz, (times[is_x], times[~is_x]))


def _steps(made: Meaning, n: int) -> list[tuple[str, dict[int, int]]]:
    """For every measurement its letter, and the time step of the gate at every data qubit."""
    blocks = [v for v in made.inputs.values() if isinstance(v, Qubits)]
    if len(blocks) != 1 or len(blocks[0]) != n:
        raise ValueError(f"a round has one block with {n} qubits, and no other qubits")
    data = {q: i for i, q in enumerate(blocks[0])}
    now, first = 0, -1
    met: dict[int, tuple[str, dict[int, int]]] = {}
    found = []
    for c in commands(made.timed):
        if isinstance(c, Tick):
            now += 1
        elif isinstance(c, Gate):
            a, b = c.qubits if c.name == "CX" else (-1, -1)
            if (a in data) == (b in data):
                raise ValueError(f"{c.name} is no CX between an ancilla and a data qubit")
            first = now if first < 0 else first
            letter, ancilla, q = ("Z", b, data[a]) if a in data else ("X", a, data[b])
            kind, at = met.setdefault(ancilla, (letter, {}))
            if kind != letter or q in at:
                raise ValueError("an ancilla has CX in two directions, or twice with one qubit")
            at[q] = now - first + 1
        elif isinstance(c, Measure):
            found.append(met.pop(c.word.qubits.bit_length() - 1, ("", {})))
    return found


def measured(round_: Program) -> CheckMatrices:
    """The checks that a round measures, and its time steps, read from its text.

    This is for large codes. The variables of a loop are arrays here, so that a loop is one step, and nothing is compared
    with the checks of a code: the tests do this for many sizes, and `check_matrices` does it for a code and any round.

    Raises:
        ValueError: If the text has more than ancillas, loops with CX, ``tick``, and one list of measurements.
    """
    [(block, kind)] = [(p.names[0], p.type) for p in round_.parameters if p.type.name != "ℕ"]
    code, numbers = round_.library[kind.name], round_.numbers
    given = (whole(a, numbers) for a in kind.arguments)
    n = whole(code.claimed.size.n, {**code.numbers, **dict(zip(code.missing, given))})
    names: dict[str, int] = {}

    def ancilla(e: Expression, own: Mapping[str, Values], turns: int) -> np.ndarray:
        """One number for x, x[r] or x[r, c]."""
        name, places = (e.of, (e.at, e.then)) if isinstance(e, Index) else (e, (None, None))
        key = names.setdefault(str(name), len(names))
        for at in places:
            key = key << 20 | (0 if at is None else _value(at, own) + 1)
        return np.broadcast_to(key, turns)

    now, gates, checks = 0, list[tuple[np.ndarray, ...]](), list[tuple[np.ndarray, ...]]()
    for step in round_.definition.steps:
        body, over = (step.body, step.over) if isinstance(step, For) else ((step,), ())
        own, turns = _turns(over, numbers)
        for each in body:
            if isinstance(each, Stop) and each.word == "tick" and not over:
                now += 1
            elif isinstance(each, Do) and (gate := _call(each.what, 2, "CX")):
                a, b = gate.arguments
                to_z = isinstance(a, Index) and str(a.of) == block
                q, other = (a, b) if to_z else (b, a)
                if not isinstance(q, Index) or str(q.of) != block or q.then:
                    raise ValueError(f"{each} is no CX between an ancilla and a data qubit")
                at = np.broadcast_to(_value(q.at, own), turns)
                gates.append(
                    (np.full(turns, now), np.full(turns, to_z), ancilla(other, own, turns), at)
                )
            elif isinstance(each, Bind) and isinstance(each.value, tuple) and not over:
                for m in each.value:
                    outer = _call(m.of, 1, "M")
                    p = _call(outer.arguments[0], 1, "X", "Z") if outer else None
                    if p is None:
                        raise ValueError(f"{m.of} does not measure X or Z of an ancilla")
                    inner, many = _turns(m.over, numbers)
                    key = ancilla(p.arguments[0], inner, many)
                    checks.append((np.full(many, str(p.head) == "Z"), key))
            elif not isinstance(each, Return) and not (
                isinstance(each, Bind) and isinstance(each.value, str)
            ):
                raise ValueError(f"{each} cannot be read here: use check_matrices of the code")
    if not gates or not checks:
        raise ValueError(f"{round_.name} measures no check with an ancilla")
    is_z, keys = (np.concatenate(some) for some in zip(*checks))
    times, letter, key, at = (np.concatenate(some) for some in zip(*gates))
    order = np.argsort(keys)
    row = order[np.searchsorted(keys, key, sorter=order) % len(keys)]
    table = np.zeros((len(keys), n), np.int32)
    right = (
        (keys[row] == key).all() and (is_z[row] == letter).all() and 0 <= at.min() <= at.max() < n
    )
    if right:
        table[row, at] = times - times.min() + 1
    if not right or np.count_nonzero(table) != len(row):
        raise ValueError(f"{round_.name} does not have one ancilla for each check")
    x, z = table[~is_z], table[is_z]
    return CheckMatrices((x > 0).astype(np.uint8), (z > 0).astype(np.uint8), (x, z))


def _call(e: Expression, many: int, *heads: str) -> Apply | None:
    """The expression, if it is one of these with so many arguments."""
    if isinstance(e, Apply) and str(e.head) in heads and len(e.arguments) == many:
        return e
    return None


def _value(e: Expression, names: Mapping[str, Values]) -> Values:
    """The value of an expression, for all turns of a loop together."""
    if isinstance(e, Number):
        return int(e.value)
    if isinstance(e, Name) and e.text in names:
        return names[e.text]
    if isinstance(e, Unary):
        inner = _value(e.of, names)
        return -inner if e.sign == "−" else np.logical_not(inner)
    if isinstance(e, Binary) and e.sign in {*_OPERATORS, *COMPARED}:
        parts = [_value(p, names) for p in e.parts]
        if e.sign in COMPARED:
            return reduce(operator.and_, (COMPARED[e.sign](a, b) for a, b in pairwise(parts)))
        return reduce(_OPERATORS[e.sign], parts)
    raise ValueError(f"{e} cannot be read here: use check_matrices of the code")


def _turns(over: Iterable[Range], names: Mapping[str, Values]) -> tuple[Mapping[str, Values], int]:
    """The names, with an array for each variable of a loop, and the number of turns. The last variable goes fastest."""
    turns = 1
    for r in over:
        first, last = _value(r.first, names), _value(r.last, names)
        sizes = np.maximum(np.broadcast_to(last - first + 1, turns), 0)
        turn = np.repeat(np.arange(turns), sizes)
        start = np.broadcast_to(first, turns) - np.cumsum(sizes) + sizes
        own = {n: v[turn] if isinstance(v, np.ndarray) else v for n, v in names.items()}
        own[r.name] = start[turn] + np.arange(len(turn))
        if r.where:
            keep = np.broadcast_to(_value(r.where, own), len(turn))
            own = {n: v[keep] if isinstance(v, np.ndarray) else v for n, v in own.items()}
        names, turns = own, len(own[r.name])
    return names, turns
