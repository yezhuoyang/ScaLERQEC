"""Memory experiments for CSS codes that are given by two check matrices, such as qLDPC codes.

::

    circuit = css_memory(hx, hz, rounds=6)                       # any CSS code
    circuit = bicycle_code("[[144,12,12]]").memory(rounds=12)    # a published circuit
    circuit = hypergraph_product(h1, h2).memory(rounds=6, basis="X")

The circuits have no noise: put a model on them, for example ``SD6NoiseModel(0.001)``.

**Schedules.** The ancilla of an X check is the control of its CNOT gates, the ancilla of a
Z check is their target. So the gates of checks of one type may come in any order. If an X
check and a Z check share a qubit, their gates there do not commute. The two checks share an
even number of qubits, and both outcomes are right if, and only if, the X check goes first on
an even number of them. A schedule says in which time step 1, 2, ... every gate happens. It is
used only if this holds for all pairs of checks, and if no qubit has two gates in one step.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import partial
from itertools import count
from numbers import Integral
from typing import Any, NamedTuple

import numpy as np
import stim
from numpy.typing import NDArray
from scipy.sparse import csr_array, issparse

Matrix = NDArray[Any]
Schedule = tuple[Matrix, Matrix]

# Table 3 of arXiv:2308.07915. The distances of the last two codes are upper bounds.
_BICYCLES = {
    "[[72,12,6]]": (6, 6, "x^3 + y + y^2", "y^3 + x + x^2"),
    "[[90,8,10]]": (15, 3, "x^9 + y + y^2", "1 + x^2 + x^7"),
    "[[108,8,10]]": (9, 6, "x^3 + y + y^2", "y^3 + x + x^2"),
    "[[144,12,12]]": (12, 6, "x^3 + y + y^2", "y^3 + x + x^2"),
    "[[288,12,18]]": (12, 12, "x^3 + y^2 + y^7", "y^3 + x + x^2"),
    "[[360,12,24]]": (30, 6, "x^9 + y + y^2", "y^3 + x^25 + x^26"),
    "[[756,16,34]]": (21, 18, "x^3 + y^10 + y^17", "y^5 + x^3 + x^19"),
}
# Table 5: the steps in which X and Z checks use the terms A1, A2, A3 and B1, B2, B3.
_BICYCLE_STEPS = ((6, 1), (2, 6), (7, 2)), ((4, 3), (3, 4), (5, 5))


class CheckMatrices(NamedTuple):
    """A CSS code: its check matrices and, if one is known, a schedule for their gates."""

    hx: Matrix
    hz: Matrix
    schedule: Schedule | None = None

    def memory(self, rounds: int, basis: str = "Z", **options: Any) -> stim.Circuit:
        """:func:`css_memory` for this code, with its schedule."""
        options = {"schedule": self.schedule, **options}
        return css_memory(self.hx, self.hz, rounds, basis, **options)


def css_memory(
    hx: Any,
    hz: Any,
    rounds: int,
    basis: str = "Z",
    *,
    schedule: Schedule | None = None,
    detectors: str = "XZ",
    common_readout: bool = False,
) -> stim.Circuit:
    """A memory experiment for any CSS code, without noise.

    All data qubits are prepared in the state 0 of the ``basis``, all checks are measured
    ``rounds`` times, and the data qubits are measured in the same basis. The observables
    are all k logical operators of this basis, see :func:`logical_operators`.

    The qubits are the n data qubits, then one ancilla for every row of ``hx``, then one
    for every row of ``hz``. A detector has the coordinates (row of the check, round,
    kind); the kind is 0 for an X check and 1 for a Z check. The last ones compare a check
    with the final measurement of the data qubits and have the round ``rounds``. Detectors
    are numbered by round, then by kind, then by row.

    Args:
        hx: Binary matrix, dense or from scipy.sparse, with a row for every X check and a
            column for every data qubit.
        hz: The same for the Z checks.
        rounds: How often all checks are measured.
        basis: "Z" is for the errors that flip logical Z, "X" for those that flip logical
            X.
        schedule: Two matrices of the shapes of ``hx`` and ``hz`` with the time step 1, 2,
            ... of the gate at every 1 of the check matrix, and 0 elsewhere. By default
            all X checks go first and all Z checks second, each type in as few steps as
            possible: the largest number of ones in a row or column. A shorter schedule
            has less idle noise. The order also matters because a fault on an ancilla
            spreads to all data qubits that it meets afterwards: the circuit can have a
            smaller distance than the code.
        detectors: "XZ", or only the type of the ``basis``. The checks of the other type
            are measured in any case. As detectors they tell a decoder more about Y
            errors, but the error model becomes several times larger.
        common_readout: By default an ancilla is reset in the step before its first gate
            and measured in the step after its last one, while others have their gates.
            With True all ancillas are measured and reset together, in one more step, as
            in the circuits that Stim generates. This suits models such as SI1000, in
            which all other qubits wait during a measurement or a reset.

    Raises:
        ValueError: If the matrices do not define a CSS code with a logical qubit, or if
            the schedule does not measure its checks.
    """
    hx, hz = _checked(hx, hz)
    if not isinstance(rounds, Integral) or isinstance(rounds, bool) or rounds < 1:
        raise ValueError(f"rounds must be a positive integer, not {rounds!r}")
    if basis not in ("X", "Z"):
        raise ValueError(f'basis must be "X" or "Z", not {basis!r}')
    if detectors not in ("XZ", basis):
        raise ValueError(f'detectors must be "XZ" or "{basis}", not {detectors!r}')
    logicals = logical_operators(hx, hz)["XZ".index(basis)]
    if not len(logicals):
        raise ValueError("this code has no logical qubit")
    steps = _x_then_z(hx, hz) if schedule is None else _proven(hx, hz, schedule)
    checks, n = steps.shape
    is_x = np.arange(checks) < len(hx)
    begins_fixed = is_x if basis == "X" else ~is_x  # its first outcome is known
    last, depth = steps.max(axis=1), int(steps.max())
    first = np.where(steps, steps, depth).min(axis=1)
    cycle = max(depth, int((last - first).max()) + 3)  # with time to measure and reset
    if common_readout:
        first[:], last[:], cycle = 1, depth, depth + 1
    check, qubit = np.nonzero(steps)
    ancilla = n + check
    gates = np.where(is_x[check], (ancilla, qubit), (qubit, ancilla)).T
    when = steps[check, qubit]

    # The steps 2 ... cycle + 1 make a round. In the last two of them the next round
    # begins. So all outcomes of a round are in it, and always in the same order.
    back = np.empty(checks, int)  # where they are, counted from the end of the round
    back[np.argsort(last, kind="stable")] = np.arange(-checks, 0)

    lines: list[str] = []

    def add(name: str, targets: Iterable[object]) -> None:
        """Add an instruction if it has targets. As text, because Stim is slow with lists."""
        words = " ".join(map(str, targets))
        if words:
            lines.append(f"{name} {words}")

    def step(t: int, more: bool) -> None:
        """Add time step t of a round; ``more`` says that another round follows."""
        starts = [0, cycle] if more else [0]
        for start in starts:
            add("CX", gates[when == t - start].ravel().tolist())
        measured = last == t - 1
        reset = np.any([first == t + 1 - start for start in starts], axis=0)
        for name, which in (
            ("MR", measured & reset),
            ("M", measured & ~reset),
            ("R", reset & ~measured),
        ):
            for suffix, kind in ("X", is_x), ("", ~is_x):
                add(name + suffix, (n + np.flatnonzero(which & kind)).tolist())

    def detector(check: int, records: Iterable[int]) -> None:
        kind = int(~is_x[check])
        if "XZ"[kind] in detectors:
            row = check - kind * len(hx)
            add(f"DETECTOR({row}, 0, {kind})", (f"rec[{i}]" for i in records))

    def one_round(begins: bool, ends: bool) -> None:
        for t in range(2, depth + 1 if ends else cycle + 2):
            step(t, not ends)
            lines.append("TICK")
        if ends:
            step(depth + 1, False)
            add("MX" if basis == "X" else "M", range(n))
        for check, now in enumerate((back - n if ends else back).tolist()):
            if not begins:
                detector(check, [now, now - checks])
            elif begins_fixed[check]:
                detector(check, [now])
        lines.append("SHIFT_COORDS(0, 1, 0)")

    add("RX" if basis == "X" else "R", range(n))
    for t in 0, 1:
        step(t, False)
        lines.append("TICK")
    one_round(True, rounds == 1)
    if rounds > 2:
        lines.append(f"REPEAT {rounds - 2} {{")
        one_round(False, False)
        lines.append("}")
    if rounds > 1:
        one_round(False, True)
    for check in np.flatnonzero(begins_fixed).tolist():
        data = np.flatnonzero(steps[check]) - n
        detector(check, [*data.tolist(), int(back[check]) - n])
    for k, logical in enumerate(logicals):
        records = np.flatnonzero(logical) - n
        add(f"OBSERVABLE_INCLUDE({k})", (f"rec[{i}]" for i in records.tolist()))
    return stim.Circuit("\n".join(lines))


def logical_operators(hx: Any, hz: Any) -> tuple[Matrix, Matrix]:
    """Logical X and logical Z operators ``(lx, lz)`` of a CSS code.

    Both are binary matrices with k rows, one for every logical qubit. Row i of ``lx`` and
    row j of ``lz`` share an odd number of qubits if i = j, and an even number otherwise.
    They are not the operators with the smallest weight.
    """
    hx, hz = _checked(hx, hz)
    lx = _beyond(_integers(hx), _kernel(hz))
    lz = _beyond(_integers(hz), _kernel(hx))
    for i, z in enumerate(lz):  # combine X operators until only number i is odd with z
        odd = [j for j, x in enumerate(lx) if (x & z).bit_count() % 2]
        chosen = next(j for j in odd if j >= i)
        partner = lx[chosen]
        lx = [x ^ partner if j in odd else x for j, x in enumerate(lx)]
        lx[chosen], lx[i] = lx[i], partner
    return _binary(lx, hx.shape[1]), _binary(lz, hx.shape[1])


def bicycle_code(l: int | str, m: int = 0, a: str = "", b: str = "") -> CheckMatrices:
    """A bivariate bicycle code (Bravyi et al., arXiv:2308.07915) on 2 l m data qubits.

    ``bicycle_code("[[144,12,12]]")`` is a published code. The names are [[72,12,6]],
    [[90,8,10]], [[108,8,10]], [[144,12,12]], [[288,12,18]], [[360,12,24]] and
    [[756,16,34]]. The same code by its definition is
    ``bicycle_code(12, 6, "x^3 + y + y^2", "y^3 + x + x^2")``.

    x and y are cyclic shifts of l and of m elements, and the check matrices are
    hx = [A | B] and hz = [B^T | A^T]. If A and B have three terms each, the code has the
    published schedule: 7 steps with gates, 8 for a round. It depends on the order in
    which the terms are written.
    """
    if isinstance(l, str):
        if l not in _BICYCLES:
            raise ValueError(f"{l!r} is unknown: the names are {', '.join(_BICYCLES)}")
        return bicycle_code(*_BICYCLES[l])
    for size in l, m:
        if not isinstance(size, Integral) or size < 1:
            raise ValueError(f"l and m must be positive integers, not {size!r}")
    terms = _terms(a, l, m), _terms(b, l, m)
    published = len(terms[0]) == len(terms[1]) == 3
    half = l * m
    codes, steps = np.zeros((2, 2, half, 2 * half), np.uint8)
    row = np.arange(half)
    for polynomial, times, side in zip(terms, _BICYCLE_STEPS, (0, half)):
        for i, (dx, dy) in enumerate(polynomial):
            column = (row // m + dx) % l * m + (row % m + dy) % m
            x, z = (0, row, side + column), (1, column, half - side + row)
            codes[x] = codes[z] = 1
            if published:
                steps[x], steps[z] = times[i]
    schedule = (steps[0], steps[1]) if published else None
    return CheckMatrices(codes[0], codes[1], schedule)


def hypergraph_product(h1: Any, h2: Any) -> CheckMatrices:
    """The hypergraph product (Tillich and Zemor, arXiv:0903.0566) of two classical codes.

    ``h1`` and ``h2`` are their check matrices, of shapes (r1, n1) and (r2, n2). The
    quantum code has n1 n2 + r1 r2 data qubits, r1 n2 X checks and n1 r2 Z checks::

        hx = [h1 x 1 | 1 x h2^T]        hz = [1 x h2 | h1^T x 1]

    Two repetition codes give the surface code (not the rotated one), and two rings of
    checks give the toric code.

    The schedule is the cardinal circuit of arXiv:2109.14609, in which X and Z checks have
    their gates at the same time: 4 steps for the toric code, and 8 instead of 14 if h1
    and h2 have 4 ones in every row and 3 in every column. The order of the gates does not
    matter for the distance of the circuit: with these codes it is never smaller than the
    distance of the code (arXiv:2308.15520).
    """
    h1, h2 = _matrix("h1", h1), _matrix("h2", h2)
    c1, c2 = _colours(h1), _colours(h2)
    middle, half = int(c1.max(initial=0)), int(c2.max(initial=0) + 1) // 2
    # The gates of h1 come between two halves of those of h2, and a Z check uses an entry
    # of h2 in the other half than an X check. So of two checks that share the two qubits
    # of an entry of h1 and an entry of h2, the same one is first on both.
    steps1 = np.where(h1, half + c1, 0)
    x2 = np.where(c2 > half, middle + c2, c2)
    z2 = np.where(c2 > half, c2 - half, np.where(h2, half + middle + c2, 0))
    (r1, n1), (r2, n2), eye = h1.shape, h2.shape, partial(np.eye, dtype=int)
    x = np.hstack([np.kron(steps1, eye(n2)), np.kron(eye(r1), x2.T)])
    z = np.hstack([np.kron(eye(n1), z2), np.kron(steps1.T, eye(r2))])
    return CheckMatrices((x > 0).astype(np.uint8), (z > 0).astype(np.uint8), (x, z))


# Reading and checking the input


def _matrix(name: str, h: Any) -> NDArray[np.bool_]:
    h = h.toarray() if issparse(h) else np.asarray(h)
    if h.ndim != 2 or not np.isin(h, (0, 1)).all():
        raise ValueError(
            f"{name} must be a matrix of 0 and 1, with a row for every check"
        )
    return h.astype(bool)


def _checked(hx: Any, hz: Any) -> tuple[NDArray[np.bool_], NDArray[np.bool_]]:
    """The two matrices as arrays of bools, if they define a CSS code."""
    hx, hz = _matrix("hx", hx), _matrix("hz", hz)
    if hx.shape[1] != hz.shape[1]:
        raise ValueError(
            f"hx has {hx.shape[1]} columns and hz has {hz.shape[1]}, "
            "but both need one for every data qubit"
        )
    if not len(hx) + len(hz):
        raise ValueError("this code has no checks")
    for kind, h in ("X", hx), ("Z", hz):
        empty = np.flatnonzero(~h.any(axis=1))
        if len(empty):
            raise ValueError(f"{kind} check {empty[0]} acts on no qubit")
    odd = _first_odd(csr_array(hx.astype(int)) @ csr_array(hz.astype(int)).T)
    if odd:
        raise ValueError(
            "X check {} and Z check {} do not commute: ".format(*odd)
            + "they share an odd number of qubits"
        )
    return hx, hz


def _first_odd(numbers: csr_array) -> tuple[int, int] | None:
    """The row and the column of the first odd number."""
    numbers.data %= 2
    row, column = numbers.nonzero()
    return min(zip(row.tolist(), column.tolist()), default=None)


def _terms(polynomial: str, l: int, m: int) -> list[tuple[int, int]]:
    """The powers of x modulo l and of y modulo m in every term, such as x^3, y or 1."""
    terms = []
    for term in polynomial.replace(" ", "").split("+"):
        if not re.fullmatch(r"1|([xy](\^?-?\d+)?)+", term):
            raise ValueError(
                f"cannot read the term {term!r} of {polynomial!r}: "
                "write a polynomial such as x^3 + y + y^2"
            )
        powers = {"x": 0, "y": 0}
        for variable, power in re.findall(r"([xy])\^?(-?\d+)?", term):
            powers[variable] += int(power or 1)
        terms.append((powers["x"] % l, powers["y"] % m))
    if len(set(terms)) < len(terms):
        raise ValueError(f"two terms of {polynomial!r} are the same shift, and cancel")
    return terms


# Schedules


def _x_then_z(hx: NDArray[np.bool_], hz: NDArray[np.bool_]) -> Matrix:
    """The shortest time steps for all X checks, and then for all Z checks."""
    x, z = _colours(hx), _colours(hz)
    return np.vstack([x, np.where(hz, z + x.max(initial=0), 0)])


def _colours(h: NDArray[np.bool_]) -> Matrix:
    """Numbers 1, 2, ... for the ones of a matrix, different in every row and column.

    There are as few of them as possible: the largest number of ones in a row or column
    (König's theorem). A new entry gets the colour a that is free in its row. If its column
    has a, but b is free there, a and b are exchanged along the chain of entries a, b, a,
    ... that begins in the column. The chain comes to other rows only with a, so it never
    comes to the row of the new entry.
    """
    rows: list[dict[int, int]] = [{} for _ in h]  # rows[row][colour] is a column
    columns: list[dict[int, int]] = [{} for _ in h.T]
    at = rows, columns
    for row, column in np.argwhere(h).tolist():
        a = next(c for c in count(1) if c not in rows[row])
        b = next(c for c in count(1) if c not in columns[column])
        chain, side, place, colour = [], 1, column, a
        while colour in at[side][place]:
            other = at[side][place][colour]
            chain.append((*((other, place) if side else (place, other)), colour))
            side, place, colour = 1 - side, other, a + b - colour
        for r, c, colour in chain:
            del rows[r][colour], columns[c][colour]
        chain = [(r, c, a + b - colour) for r, c, colour in chain]
        for r, c, colour in [*chain, (row, column, a)]:
            rows[r][colour], columns[c][colour] = c, r
    result = np.zeros(h.shape, np.int32)
    for row, used in enumerate(rows):
        result[row, list(used.values())] = list(used)
    return result


def _proven(hx: NDArray[np.bool_], hz: NDArray[np.bool_], schedule: Schedule) -> Matrix:
    """The time steps of a schedule, X checks first, after the proof that it is right."""
    if not isinstance(schedule, (tuple, list)) or len(schedule) != 2:
        raise ValueError("a schedule consists of two matrices, for hx and for hz")
    both = []
    for name, h, steps in ("hx", hx, schedule[0]), ("hz", hz, schedule[1]):
        steps = steps.toarray() if issparse(steps) else np.asarray(steps)
        right = steps.shape == h.shape and steps.dtype.kind in "iu"
        if not right or (steps < 0).any() or ((steps > 0) != h).any():
            raise ValueError(
                f"the schedule needs a time step 1, 2, ... at every 1 of {name}, "
                "and 0 elsewhere"
            )
        both.append(steps.astype(np.int32))
    (x, z), steps = both, np.vstack(both)
    depth = int(steps.max())
    for what, table in ("X check", x), ("Z check", z), ("qubit", steps.T):
        used = np.nonzero(table)[0] * (depth + 1) + table[table > 0]  # (row, step)
        used.sort()
        twice = used[1:][used[1:] == used[:-1]]
        if len(twice):
            i = twice[0] // (depth + 1)
            raise ValueError(f"{what} {i} has two gates in the same time step")
    x_first = sum(  # the number of qubits on which the X check goes before the Z check
        csr_array((x == t).astype(int)) @ csr_array((z > t).astype(int)).T
        for t in np.unique(x[x > 0]).tolist() or [1]
    )
    odd = _first_odd(x_first)
    if odd:
        raise ValueError(
            "the schedule makes the outcomes of X check {} and Z check {} random: ".format(
                *odd
            )
            + "each goes first on an odd number of the qubits that they share"
        )
    return steps


# Linear algebra modulo 2. A vector is an integer, and its bits are the entries.


def _integers(h: Matrix) -> list[int]:
    packed = np.packbits(h, axis=1, bitorder="little")
    return [int.from_bytes(row.tobytes(), "little") for row in packed]


def _binary(vectors: list[int], n: int) -> Matrix:
    size = (n + 7) // 8
    data = b"".join(v.to_bytes(size, "little") for v in vectors)
    packed = np.frombuffer(data, np.uint8).reshape(-1, size)
    return np.unpackbits(packed, axis=1, count=n, bitorder="little")


def _kernel(h: Matrix) -> list[int]:
    """A basis of the vectors v with h v = 0: the sets of columns whose sum is zero."""
    pivots: dict[int, tuple[int, int]] = {}
    kernel = []
    for j, column in enumerate(_integers(h.T)):
        columns = 1 << j
        while column and column.bit_length() in pivots:
            other, others = pivots[column.bit_length()]
            column, columns = column ^ other, columns ^ others
        if column:
            pivots[column.bit_length()] = column, columns
        else:
            kernel.append(columns)
    return kernel


def _beyond(span: list[int], vectors: list[int]) -> list[int]:
    """The vectors that are no sum of vectors of the span and of those before them."""
    pivots: dict[int, int] = {}

    def is_new(v: int) -> bool:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
        return v > 0

    for v in span:
        is_new(v)
    return [v for v in vectors if is_new(v)]
