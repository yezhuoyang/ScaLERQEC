"""Codes that become larger while they hold a state, and codes that begin with a single qubit.

The qubits of the old code are some of the qubits of the new one. The others are prepared first:
each of them in the state 0 or +, or two of them in a Bell pair. Then the checks of the new code are
measured. Let G be all operators that are known before that: the old checks, and those of the
preparation. The logical qubits survive if every logical operator L of the old code, times a product
g of operators in G, commutes with all new checks. Then L g is a logical operator of the new code
with the value that L had, and this is what `carried` finds, or proves that it is not so. New checks
that are products of operators in G have a certain outcome in the first round, and the more there
are, the more errors are seen at once.

**Injection** is the same with a single qubit as the old code, which has no checks and the logical
operators X and Z.

**T gates on all qubits.** In a code whose X checks are its Z checks, S gates on all data qubits do
the logical gate S, up to a Pauli operator. This operator does not matter for S, but for T it would.
A face with w qubits, where S acts on w - f of them and its inverse on f, turns the product X..X of
the face to (-1)^(w/2 - f) Y..Y. So f has to be w/2 plus an even number, for each face (`halves`).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np

from .ldpc import CheckMatrices, Matrix, _array, _binary, _integers
from .surgery import _shape, fill, lightest
from .tracking import Span


class Growth(NamedTuple):
    """How a code becomes a larger one. The numbers of qubits are those of the new code.

    Attributes:
        places: The number that every old qubit has.
        x: The new qubits that begin in +.
        z: Those that begin in 0.
        pairs: Those that begin in Bell pairs, one row for each pair.
        logicals: What the logical X and Z operators of the old code become.
        certain: How many checks have a certain outcome in the first round.
    """

    places: Matrix
    x: Matrix
    z: Matrix
    pairs: Matrix
    logicals: tuple[Matrix, Matrix]
    certain: int


def self_dual(code: CheckMatrices) -> bool:
    """Whether the X checks are the Z checks, and the products of all X and of all Z are logical
    operators of its only logical qubit.
    """
    return (
        np.array_equal(code.hx, code.hz)
        and code.n % 2 == 1
        and code.k == 1
        and not (code.hx.sum(axis=1) % 2).any()
    )


def carried(operators: Matrix, known: Matrix, others: Matrix) -> Matrix | None:
    """Every operator times a product of known ones, so that it commutes with all the others, which
    are of the other kind. None: there is no such product. All are binary rows, one for each
    operator.
    """
    bits = np.asarray(others, np.int64).T
    span, rows = Span(_integers(known @ bits % 2)), _integers(known)
    found = []
    for operator, clashing in zip(_integers(operators), _integers(operators @ bits % 2)):
        rest, used = span.reduce(clashing)
        if rest:
            return None
        for i, row in enumerate(rows):
            operator ^= row if used >> i & 1 else 0
        found.append(operator)
    return _binary(found, operators.shape[1])


def growth(
    old: CheckMatrices,
    new: CheckMatrices,
    places: Sequence[int] | None = None,
    logicals: tuple[Matrix, Matrix] | None = None,
) -> Growth:
    """How the first code becomes the second one.

    Args:
        places: The number in the new code of every qubit of the old one. None: for color codes and
            for surface codes, both in the same corner.
        logicals: Logical operators of the old code, if others are wanted than
            `CheckMatrices.logicals`.
    """
    places = _corner(old, new) if places is None else _array(places)
    if (
        places.shape != (old.n,)
        or len({*places.tolist()}) < old.n
        or not np.isin(places, np.arange(new.n)).all()
    ):
        raise ValueError(
            f"places must have a different number of the {new.n} qubits of the new code for each "
            f"of the {old.n} qubits of the old one"
        )
    inside = np.isin(np.arange(new.n), places)
    start = tuple(_put(rows, places, new.n) for rows in logicals or old.logicals)
    checks = _put(old.hx, places, new.n), _put(old.hz, places, new.n)
    fresh = np.flatnonzero(~inside)
    if (
        np.array_equal(new.hx, new.hz)
        and np.array_equal(old.hx, old.hz)
        and (pairs := _pairs(new, checks[0], fresh)) is not None
    ):
        ways = [(fresh[:0], fresh[:0], pairs)]
    else:
        ways = []
    ways.append((*_letters(old, new, places, checks, inside), np.zeros((0, 2), int)))
    for x, z, pairs in ways:
        together = _units(pairs, new.n)
        known = [
            np.vstack([mine, _units(single[:, None], new.n), together])
            for mine, single in zip(checks, (x, z))
        ]
        carry = [
            carried(mine, group, others)
            for mine, group, others in zip(start, known, (new.hz, new.hx))
        ]
        if carry[0] is not None and carry[1] is not None:
            certain = sum(
                not span.reduce(row)[0]
                for group, rows in zip(known, (new.hx, new.hz))
                for span in [Span(_integers(group))]
                for row in _integers(rows)
            )
            return Growth(places, x, z, pairs, (carry[0], carry[1]), certain)
    raise ValueError(
        "the logical qubits do not survive this growth: no logical operator of the new code "
        "continues one of the old code"
    )


def _put(rows: Matrix, places: Matrix, n: int) -> Matrix:
    """The same rows with the numbers of the new code."""
    out = np.zeros((len(rows), n), np.uint8)
    out[:, places] = np.asarray(rows) > 0
    return out


def _units(sets: Matrix, n: int) -> Matrix:
    """A binary row for each set of qubits."""
    out = np.zeros((len(sets), n), np.uint8)
    np.put_along_axis(out, sets, 1, axis=1)
    return out


def _corner(old: CheckMatrices, new: CheckMatrices) -> Matrix:
    small, large = _shape(old), _shape(new)
    if small and large and small[0] <= large[0] and small[1] <= large[1] and small[2] == large[2]:
        return (np.arange(small[0])[:, None] * large[1] + np.arange(small[1])).ravel()
    if old.positions is not None and new.positions is not None:
        at = {tuple(x): i for i, x in enumerate(np.round(new.positions[: new.n], 6).tolist())}
        found = [at.get(tuple(x), -1) for x in np.round(old.positions[: old.n], 6).tolist()]
        if -1 not in found:
            return np.array(found)
    raise ValueError(
        "where are the qubits of the old code in the new one? Give places=[...], the number in the "
        "new code of each of them"
    )


def _letters(
    old: CheckMatrices,
    new: CheckMatrices,
    places: Matrix,
    checks: tuple[Matrix, Matrix],
    inside: Matrix,
) -> tuple[Matrix, Matrix]:
    """New qubits in + and in 0: those that continue a light logical operator of each kind, and the
    rest so that many checks have a certain outcome.
    """
    letters: dict[int, str] = {}
    old_places = places.tolist()
    for kind, rows, continued, others in zip("XZ", old.logicals, new.logicals, (new.hz, new.hx)):
        for row in rows:
            mine = _put(lightest(old, kind, row)[None], places, new.n)[0]
            taken = [q for q, letter in letters.items() if letter != kind]
            # which of the new logical operators continues it?
            for other in continued if (others @ mine % 2).any() else ():
                try:
                    letters |= dict.fromkeys(
                        np.flatnonzero(
                            lightest(new, kind, mine ^ other, [*old_places, *taken], 4)
                        ).tolist(),
                        kind,
                    )
                    break
                except ValueError:  # not this one
                    continue
    known = [Span(_integers(rows)) for rows in checks]
    left = [
        (kind, frozenset(np.flatnonzero(row * ~inside).tolist()))
        for kind, span, rows in zip("XZ", known, (new.hx > 0, new.hz > 0))
        for row, part in zip(rows, _integers(rows * inside))
        if not span.reduce(part)[0]
    ]
    fill(letters, left)
    fresh = np.flatnonzero(~inside)
    in_x = np.array([letters.get(int(q)) == "X" for q in fresh], bool)
    return fresh[in_x], fresh[~in_x]


def _pairs(new: CheckMatrices, checks: Matrix, fresh: Matrix, tries: int = 1000) -> Matrix | None:
    """New qubits of a code with equal X and Z checks in pairs, so that both kinds begin in the same
    way. None: this is not possible.

    A face has a certain outcome if its old part is a product of old checks and every pair is in it
    with both qubits or with none. From any partners that share a face, two pairs exchange theirs
    again and again, as long as no fewer faces have one.
    """
    faces = new.hx > 0
    inside, span = np.ones(new.n, bool), Span(_integers(checks))
    inside[fresh] = False
    shared = faces.T.astype(int) @ faces
    able = faces[[not span.reduce(part)[0] for part in _integers(faces * inside)]].astype(int)

    def match(left: frozenset[int]) -> list[list[int]] | None:
        """The qubit with the fewest partners first."""
        if not left:
            return []
        partners = {q: [r for r in left if r != q and shared[q, r]] for q in left}
        q = min(left, key=lambda q: (len(partners[q]), q))
        for r in sorted(partners[q], key=lambda r: (-shared[q, r], r)):
            if (rest := match(left - {q, r})) is not None:
                return [[q, r], *rest]
        return None

    def certain(pairs: Matrix) -> int:
        return int((able[:, pairs].sum(axis=2) % 2 == 0).all(axis=1).sum())

    found = match(frozenset(fresh.tolist()))
    if found is None:
        return None
    pairs = best = np.array(found, int).reshape(-1, 2)
    random = np.random.default_rng(0)
    for _ in range(tries if len(pairs) > 1 else 0):
        i, j = random.choice(len(pairs), 2, replace=False)
        (a, b), (c, d) = pairs[i], pairs[j]
        ways = [
            way for way in ([[a, c], [b, d]], [[a, d], [b, c]]) if all(shared[q, r] for q, r in way)
        ]
        if ways:
            other = pairs.copy()
            other[[i, j]] = ways[random.integers(len(ways))]
            if certain(other) >= certain(pairs):
                pairs = other
                best = pairs if certain(pairs) > certain(best) else best
    return np.sort(best, axis=1)[np.lexsort(np.sort(best, axis=1).T[::-1])]


def halves(code: CheckMatrices) -> Matrix:
    """The data qubits on which a transversal T gate must be its inverse, so that T gates (and
    inverses) before and after X on all qubits measure the logical operator (X + Y) / sqrt(2), up to
    a sign that is the same whatever happens.
    """
    if not self_dual(code):
        raise ValueError(
            "a check of a T state needs a code whose X checks are its Z checks and that has one "
            "logical qubit, such as color_code(3)"
        )
    faces = code.hx > 0
    span = Span(_integers(faces.T))  # the faces around each qubit
    rest, used = span.reduce(_integers((faces.sum(axis=1) // 2 % 2)[None])[0])
    if rest:
        raise ValueError(
            "in this code, no choice of T gates and their inverses on the data qubits is a logical "
            "operation"
        )
    inverse = np.array([used >> q & 1 for q in range(code.n)], bool)
    # the other one belongs to (X - Y) / sqrt(2)
    return inverse if (code.n - 2 * inverse.sum()) % 4 == 1 else ~inverse


def undo(
    code: CheckMatrices,
    logicals: tuple[Matrix, Matrix],
    kind: str,
    checks: Sequence[int],
    without: Sequence[int] = (),
) -> Matrix:
    """For each of these checks of a kind (by their numbers) an operator of the other kind that
    clashes with it and with no other check, except those in `without`, and commutes with the
    logical operators.
    """
    rows, mine = (code.hx, logicals[0]) if kind == "X" else (code.hz, logicals[1])
    keep = [i for i in range(len(rows)) if i not in {*without}]
    seen = np.vstack([np.asarray(rows)[keep] > 0, mine]).astype(np.uint8)
    span, found = Span(_integers(seen.T)), []
    for check in checks:
        rest, used = span.reduce(1 << keep.index(check))
        if rest:
            raise ValueError(
                f"no operator changes the {kind} check {check} alone: the checks depend on each "
                "other"
            )
        found.append(used)
    return _binary(found, code.n)
