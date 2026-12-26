"""Families of CSS codes, from the surface code to lifted products over non-abelian groups.

::

    surface_code(5)                             # rotated, with the usual gate order
    toric_code(6), planar_code(5), color_code(7)
    bicycle_code("[[144,12,12]]")               # arXiv:2308.07915
    quasi_cyclic_code("[[1020,136,20]]")        # arXiv:2308.08648
    mitten_code("[[300,60,14]]")                # arXiv:2607.28795, with the published schedule

    x, = cyclic(31).generators                  # your own code: a generalized bicycle code
    two_block_code(1 + x + x**3, 1 + x**5 + x**7)

Every function returns :class:`~scalerqec.QEC.CheckMatrices`: the check matrices, a schedule for
their gates, the numbers ``n`` and ``k``, and ``memory(rounds)``, the circuit of a memory
experiment. All codes here are products of small matrices or tilings, so a new family takes a few
lines: :func:`lifted_product` and :func:`hypergraph_product` do the rest.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Any

import numpy as np

from .groups import Group, Sum, alternating, cyclic, dihedral, direct_product, semidirect
from .ldpc import CheckMatrices, Matrix, hypergraph_product, lifted_product

# Base matrices over the polynomials in x with x^l = 1 (arXiv:2308.08648, Methods): l, and the
# powers of x. The distances are upper bounds: those of the classical codes, and the smallest that
# the authors found.
_QUASI_CYCLIC = {
    "[[544,80,12]]": (16, [[0, 0, 0, 0, 0], [0, 2, 4, 7, 11], [0, 3, 10, 14, 15]]),
    "[[714,100,16]]": (21, [[0, 0, 0, 0, 0], [0, 4, 5, 7, 17], [0, 14, 18, 12, 11]]),
    "[[1020,136,20]]": (30, [[0, 0, 0, 0, 0], [0, 2, 14, 24, 25], [0, 16, 11, 14, 13]]),
    "[[1428,184,24]]": (42, [[0, 0, 0, 0, 0], [0, 6, 7, 9, 30], [0, 40, 15, 31, 35]]),
}
# The mitten codes of arXiv:2607.28795: the group, A = [a0 | a1], B = [b0 | b1], and the time steps
# of the terms of A and B for the X checks, and then for the Z checks. The paper gives the group
# elements by their positions in the lists of GAP, and the schedules in the files that belong to it.
# A test compares the result with these positions. The distances from [[630,126,20]] on are upper
# bounds.
_MITTENS: dict[str, tuple[Callable[[], Group], str, str, str]] = {
    "[[150,30,10]]": (
        lambda: direct_product(cyclic(5), dihedral(3)),
        "s + x r s + x^2 r^2 | s + r^2 + x s",
        "x s + x^2 r^2 s + x^4 s | r s + x r s + x^4",
        "5 3 1 6 2 4 | 9 8 7 10 12 11 | 20 21 19 24 23 22 | 13 15 17 16 14 18",
    ),
    "[[200,40,12]]": (
        lambda: direct_product(cyclic(4), dihedral(5)),
        "1 + r + x r^2 s | r s + x r s + x^3 r^3 s",
        "1 + x + x^2 r | x r + x r^4 + x^2 r^4 s",
        "6 2 4 1 5 3 | 7 8 9 10 11 12 | 23 22 24 20 21 19 | 16 14 18 15 13 17",
    ),
    "[[300,60,14]]": (
        lambda: direct_product(cyclic(10), dihedral(3)),
        "r^2 + x r + x^8 s | x^2 r + x^3 r + x^9 r^2",
        "r + x r^2 + x^8 r^2 | x^2 r + x^5 + x^6 r^2 s",
        "5 4 1 2 3 6 | 7 9 8 10 11 12 | 19 20 21 23 22 24 | 17 13 18 16 14 15",
    ),
    "[[500,100,16]]": (
        lambda: semidirect(cyclic(5, "c"), cyclic(20, "y"), 3),
        "y^18 + c^2 y^2 + c^4 y^11 | 1 + c^2 y^11 + c^4 y^17",
        "c y^13 + c^2 y^10 + c^3 y^12 | 1 + c^3 y^5 + c^4 y^7",
        "5 1 4 6 2 3 | 12 11 10 7 8 9 | 22 24 23 19 21 20 | 15 13 14 18 16 17",
    ),
    "[[540,108,18]]": (
        lambda: semidirect(cyclic(9, "c"), cyclic(12, "y"), 5),
        "1 + c^4 y^6 + c^7 | y + c^2 y^3 + c^6 y^4",
        "1 + c^6 y^4 + c^8 y | c^2 y^11 + c^5 y^4 + c^6 y^6",
        "4 5 1 2 3 6 | 12 10 11 9 8 7 | 20 19 21 24 22 23 | 18 15 17 16 13 14",
    ),
    "[[630,126,20]]": (
        lambda: semidirect(cyclic(7, "c"), cyclic(18, "y"), 5),
        "c y^13 + c y^15 + c^2 y | 1 + c^2 y^15 + c^5",
        "c + c^2 y^10 + c^2 y^11 | 1 + c y^7 + c^3 y^15",
        "1 2 3 4 6 5 | 7 8 9 10 11 12 | 19 20 21 22 24 23 | 13 14 15 16 17 18",
    ),
    "[[780,156,22]]": (
        lambda: direct_product(cyclic(13), alternating(4)),
        "x^2 a1 a2^2 + x^4 a1^2 a2^2 + x^8 a1 | 1 + a2^2 + x^4 a1 a2^2 a1",
        "x a1^2 + x^4 a1 + x^10 a1 a2^2 a1 | 1 + x^2 a1 a2^2 + x^10 a2",
        "1 2 3 4 5 6 | 7 8 9 10 11 12 | 19 20 21 22 23 24 | 13 14 15 16 17 18",
    ),
    "[[975,195,24]]": (
        lambda: semidirect(cyclic(13, "c"), cyclic(15, "y"), 9),
        "c^5 y^2 + c^11 y + c^11 y^8 | 1 + c^4 y^2 + c^9",
        "c y + c^3 y^9 + c^9 y^6 | 1 + c^6 y^2 + c^9 y^11",
        "3 1 2 4 6 5 | 7 8 9 10 12 11 | 21 19 20 22 24 23 | 13 14 15 16 18 17",
    ),
}


def surface_code(d: int, width: int | None = None) -> CheckMatrices:
    """The rotated surface code on d x d data qubits, or on d rows and ``width`` columns.

    Data qubit (row r, column c) has the number r width + c. Logical Z is a column and logical X a
    row, so ``d`` faults make a logical Z error and ``width`` faults a logical X error. The gates
    take four steps, in the order of Stim's ``surface_code:rotated_memory_z``, mirrored at the
    diagonal: a fault on an ancilla spreads to two qubits that lie across the logical operator of
    the same type, so the circuit has the distance of the code. The checks are those of
    :class:`~scalerqec.QEC.SurfaceCode`.
    """
    return _patch(_size(d, 2, "d"), _size(d if width is None else width, 2, "width"), "X")


def stability_patch(d: int, width: int | None = None) -> CheckMatrices:
    """A patch of the rotated surface code whose four sides are all of Z type, for
    ``stability_patch(4).stability(rounds)``.

    It has d x d data qubits, or d rows and ``width`` columns, both even, and no logical qubit.
    Every data qubit is in two Z checks, so the product of all Z checks is +1 (arXiv:2204.13834).
    """
    height, width = _size(d, 2, "d"), _size(d if width is None else width, 2, "width")
    if height % 2 or width % 2:
        raise ValueError(f"the numbers of rows and columns must be even, not {height} and {width}")
    return _patch(height, width, "Z")


def _patch(height: int, width: int, sides: str) -> CheckMatrices:
    """A rectangle of the rotated surface code.

    Above and below it are Z checks, on its left and right those of type `sides`.
    """
    rows: dict[str, list[list[int]]] = {"X": [], "Z": []}
    faces: dict[str, list[tuple[float, float]]] = {"X": [], "Z": []}
    # The gates to the corners of a face, at steps 1 to 4: lower right, and so on.
    order = {"X": ((1, 1), (0, 1), (1, 0), (0, 0)), "Z": ((1, 1), (1, 0), (0, 1), (0, 0))}
    for r in range(-1, height):
        for c in range(-1, width):
            kind = ("ZX" if sides == "X" else "XZ")[(r + c) % 2]
            at_top_or_bottom, at_side = r in (-1, height - 1), c in (-1, width - 1)
            if (at_top_or_bottom and (kind == "X" or at_side)) or (at_side and kind != sides):
                continue
            row = [0] * (height * width)
            for step, (down, right) in enumerate(order[kind], 1):
                if 0 <= r + down < height and 0 <= c + right < width:
                    row[(r + down) * width + c + right] = step
            rows[kind].append(row)
            faces[kind].append((c + 0.5, r + 0.5))
    return _scheduled(
        np.array(rows["X"]),
        np.array(rows["Z"]),
        np.array(
            [*((c, r) for r in range(height) for c in range(width)), *faces["X"], *faces["Z"]]
        ),
    )


def planar_code(d: int, width: int | None = None) -> CheckMatrices:
    """The surface code that is not rotated: d^2 + (d - 1)^2 data qubits, or d width + (d - 1)
    (width - 1).
    """
    height, width = _size(d, 2, "d"), _size(d if width is None else width, 2, "width")
    return hypergraph_product(_chain(height), _chain(width))


def toric_code(d: int, width: int | None = None) -> CheckMatrices:
    """Kitaev's toric code on 2 d^2 data qubits (or 2 d width), with two logical qubits."""
    height, width = _size(d, 2, "d"), _size(d if width is None else width, 2, "width")
    return hypergraph_product(_ring(height), _ring(width))


def color_code(d: int) -> CheckMatrices:
    """The triangular color code on a honeycomb (6.6.6) with odd distance d and (3 d^2 + 1) / 4 data
    qubits.

    Every face has an X check and a Z check. ``color_code(3)`` is Steane's code. Its schedule, first
    all X and then all Z checks, measures the checks but does not keep the distance: one fault on an
    ancilla can spread to three data qubits.
    """
    if _size(d, 3, "d") % 2 == 0:
        raise ValueError(f"d must be odd, not {d}")
    # The points (x, y) with x, y >= 0 and x + y <= m of a triangular lattice; a third of them are
    # the faces.
    m = 3 * (d - 1) // 2
    points = [(x, y) for y in range(m + 1) for x in range(m + 1 - y)]
    qubit = {p: i for i, p in enumerate(p for p in points if (p[0] - p[1]) % 3 != 1)}
    faces = [p for p in points if (p[0] - p[1]) % 3 == 1]
    h = np.zeros((len(faces), len(qubit)), np.uint8)
    for row, (x, y) in enumerate(faces):
        for dx, dy in (1, 0), (0, 1), (-1, 1), (-1, 0), (0, -1), (1, -1):
            if (x + dx, y + dy) in qubit:
                h[row, qubit[x + dx, y + dy]] = 1
    at = [*qubit, *((x - 0.25, y) for x, y in faces), *((x + 0.25, y) for x, y in faces)]
    return CheckMatrices(h, h.copy(), None, np.array(at, float) @ [[1, 0], [0.5, 0.75**0.5]])


def two_block_code(a: Sum, b: Sum, schedule: Any = "cardinal") -> CheckMatrices:
    """The two-block group algebra code with hx = [L(a) | R(b*)] and hz = [R(b) | L(a*)]
    (arXiv:2306.16400).

    With a cyclic group this is a generalized bicycle code (arXiv:1904.02703), with a product of two
    cyclic groups a bivariate bicycle code. It is the :func:`lifted_product` of two 1 x 1 matrices.
    """
    return lifted_product([[a]], [[b]], schedule)


def quasi_cyclic_code(name: str, schedule: Any = "coloration") -> CheckMatrices:
    """A lifted product code of Xu et al., arXiv:2308.08648, over a cyclic group.

    The names are [[544,80,12]], [[714,100,16]], [[1020,136,20]] and [[1428,184,24]], as in the
    paper. The matrix that it prints for [[1020,136,20]] has logical operators of weight 16, so the
    distance of that code is at most 16. The schedule of the paper, "coloration", has 20 steps with
    gates. "cardinal" has 11.
    """
    size, powers = _find(_QUASI_CYCLIC, name)
    (x,) = cyclic(size).generators
    # Products of columns with themselves would be light logical operators of lifted_product(a, a).
    a, b = ([[x ** (sign * power) for power in row] for row in powers] for sign in (1, -1))
    return lifted_product(a, b, schedule)


def mitten_code(name: str, schedule: Any = None) -> CheckMatrices:
    """A mitten code (Bhardwaj, Ma et al., arXiv:2607.28795): rate 1/5, nine qubits in every check.

    The names are [[150,30,10]], [[200,40,12]], [[300,60,14]], [[500,100,16]], [[540,108,18]],
    [[630,126,20]], [[780,156,22]] and [[975,195,24]]. By default the code has the schedule that the
    authors published for it: 12 steps for the X checks, then 12 for the Z checks. Others are as in
    :func:`lifted_product`.
    """
    make_group, a, b, steps = _find(_MITTENS, name)
    group = make_group()
    base = [[group(entry) for entry in m.split("|")] for m in (a, b)]
    if schedule is None:
        schedule = [np.array(s.split(), int) for s in steps.split("|")]
    return lifted_product([base[0]], [base[1]], schedule)


def regular_checks(n: int, column: int, row: int, seed: int = 0) -> Matrix:
    """The check matrix of a random classical code: n bits, each in ``column`` checks, and ``row``
    bits in each check.

    For :func:`hypergraph_product`. No bit is twice in a check. The number of bits times ``column``
    must be a multiple of ``row``. The same ``seed`` gives the same matrix.

    Raises:
        ValueError: If there is no such matrix.
    """
    n, column, row = _size(n, 1, "n"), _size(column, 1, "column"), _size(row, 1, "row")
    seed = _size(seed, 0, "seed")
    checks = n * column // row
    if checks * row != n * column or row > n or column > checks:
        raise ValueError(
            f"there is no such matrix: {n} bits in {column} checks each are {n * column} ones, and "
            f"each check has {row}"
        )
    if 2 * row > n:  # the places of the zeros are such a matrix, too, and are found faster
        return 1 - (
            regular_checks(n, checks - column, n - row, seed)
            if row < n
            else np.zeros((checks, n), np.uint8)
        )
    rng = np.random.default_rng(seed)
    bits = rng.permutation(np.repeat(np.arange(n), column))
    h = np.zeros((checks, n), np.int64)  # how often each bit is in each check
    np.add.at(h, (np.arange(n * column) // row, bits), 1)
    while len(twice := np.argwhere(h > 1)):
        for check, bit in twice.tolist():
            # exchange it with a bit of another check, so that afterwards none of the two is there
            # twice. If there is no such bit, any exchange gives a new chance.
            free = (h > 0) & (h[:, [bit]] == 0) & (h[check] == 0)
            other, its = rng.choice(np.argwhere(free if free.any() else h > 0)).tolist()
            h[check, bit] -= 1
            h[other, bit] += 1
            h[other, its] -= 1
            h[check, its] += 1
    return h.astype(np.uint8)


def _size(value: Any, least: int, name: str) -> int:
    if not isinstance(value, Integral) or isinstance(value, bool) or value < least:
        raise ValueError(f"{name} must be an integer, at least {least}, not {value!r}")
    return int(value)


def _find(table: dict[str, Any], name: str) -> Any:
    """The entry of a published code, whose name may be written with spaces."""
    if (found := name.replace(" ", "") if isinstance(name, str) else "") not in table:
        raise ValueError(f"{name!r} is unknown: the names are {', '.join(table)}")
    return table[found]


def _scheduled(x: Matrix, z: Matrix, positions: Matrix) -> CheckMatrices:
    return CheckMatrices((x > 0).astype(np.uint8), (z > 0).astype(np.uint8), (x, z), positions)


def _chain(n: int) -> Matrix:
    """The checks of the repetition code: neighbours in a row of n bits are equal."""
    return np.eye(n, dtype=np.uint8)[:-1] + np.eye(n, k=1, dtype=np.uint8)[:-1]


def _ring(n: int) -> Matrix:
    return (np.eye(n, dtype=np.uint8) + np.roll(np.eye(n, dtype=np.uint8), 1, axis=1)) % 2
