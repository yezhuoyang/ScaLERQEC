"""Bivariate bicycle codes, and circuits with noise for codes that are given by their check
matrices.

The circuits are about bit flips: the checks of type Z find them, and the logical operators of type
Z tell whether something is wrong after the correction. Phase flips are treated in the same way with
the roles of the matrices exchanged. There are three kinds of noise:

* :func:`capacity`: each data qubit is hit once, and the checks are measured without errors;
* :func:`phenomenological`: the checks are measured in several rounds, each data qubit is hit before
  every round, and the results of the checks can be wrong;
* :func:`circuit_level`: the checks of both types are measured by a circuit, and every operation of
  this circuit can fail.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import stim

BICYCLE = {
    "bb72": (6, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "bb90": (15, 3, [(9, 0), (0, 1), (0, 2)], [(0, 0), (2, 0), (7, 0)]),
    "bb108": (9, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "bb144": (12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)]),
    "bb288": (12, 12, [(3, 0), (0, 2), (0, 7)], [(0, 3), (1, 0), (2, 0)]),
}
"""The codes by Bravyi et al. (Nature 627, 778): the orders of x and y, and the polynomials A and B
as lists of exponents.
"""

DISTANCE = {"bb72": 6, "bb90": 10, "bb108": 10, "bb144": 12, "bb288": 18}
"""The distances of these codes. Only the number of rounds in the experiments depends on them."""


class Code(NamedTuple):
    """The check matrices of a code, and its logical operators of type Z, with a row for each check
    and for each operator.
    """

    HX: np.ndarray
    HZ: np.ndarray
    logicals: np.ndarray


def _reduce(matrix: np.ndarray) -> tuple[np.ndarray, list[int]]:
    """The reduced row echelon form over GF(2) without zero rows, and the columns of the leading
    ones.
    """
    m = matrix.copy() % 2
    lead: list[int] = []
    for c in range(m.shape[1]):
        r = len(lead)
        if r == len(m):
            break
        below = np.flatnonzero(m[r:, c])
        if len(below) == 0:
            continue
        m[[r, r + below[0]]] = m[[r + below[0], r]]
        rows = np.flatnonzero(m[:, c])
        m[rows[rows != r]] ^= m[r]
        lead.append(c)
    return m[: len(lead)], lead


def logical_operators(HX: np.ndarray, HZ: np.ndarray) -> np.ndarray:
    """Logical operators of type Z, one for each logical qubit. They commute with all checks of type
    X, and no product of them is a product of checks of type Z.
    """
    n = HX.shape[1]
    reduced, lead = _reduce(HX)
    free = np.setdiff1d(np.arange(n), lead)
    kernel = np.zeros((len(free), n), dtype=np.uint8)
    kernel[np.arange(len(free)), free] = 1
    kernel[:, lead] = reduced[:, free].T
    # Of the rows of HZ and the kernel, take those that are independent of the rows before them.
    _, lead = _reduce(np.vstack([HZ, kernel]).T)
    return kernel[[i - len(HZ) for i in lead if i >= len(HZ)]]


def bicycle(name: str) -> Code:
    """One of the codes in ``BICYCLE``. The check ``i * m + j`` belongs to the monomial ``x^i y^j``,
    where ``m`` is the order of ``y``.
    """
    order_x, order_y, a, b = BICYCLE[name]
    size = order_x * order_y
    row = np.arange(size)
    i, j = np.divmod(row, order_y)

    def polynomial(terms: list[tuple[int, int]]) -> np.ndarray:
        out = np.zeros((size, size), dtype=np.uint8)
        for s, t in terms:
            out[row, (i + s) % order_x * order_y + (j + t) % order_y] ^= 1
        return out

    A, B = polynomial(a), polynomial(b)
    HX, HZ = np.hstack([A, B]), np.hstack([B.T, A.T])
    return Code(HX, HZ, logical_operators(HX, HZ))


def places(name: str) -> list[tuple[int, int]]:
    """The position of each check of a bicycle code on the torus."""
    order_x, order_y, *_ = BICYCLE[name]
    return [(i, j) for i in range(order_x) for j in range(order_y)]


def _read_out(
    out: stim.Circuit,
    HZ: np.ndarray,
    logicals: np.ndarray,
    place: Sequence[tuple[int, int]],
    t: int,
    others: int = 0,
) -> None:
    """Measure all data qubits. The checks and the logical operators are computed from the results.
    If ``t`` is not zero, the results of the last round of checks come before, and the detectors
    compare them. There are ``others`` more results between them and those of the data qubits.
    """
    checks, n = HZ.shape
    out.append("M", range(n))
    for c in range(checks):
        targets = [stim.target_rec(int(q) - n) for q in np.flatnonzero(HZ[c])]
        if t:
            targets.append(stim.target_rec(c - checks - others - n))
        out.append("DETECTOR", targets, (*place[c], t))
    for k, row in enumerate(logicals):
        out.append(
            "OBSERVABLE_INCLUDE", [stim.target_rec(int(q) - n) for q in np.flatnonzero(row)], k
        )


def capacity(
    HX: np.ndarray,
    HZ: np.ndarray,
    logicals: np.ndarray,
    p: float,
    *,
    noise: str = "X_ERROR",
    place: Sequence[tuple[int, int]] | None = None,
) -> stim.Circuit:
    """Each data qubit is hit once by ``noise``, and then the checks of type Z and the logical
    operators are measured without errors. They commute with each other, so they are read off from a
    measurement of all data qubits.

    Args:
        noise: ``X_ERROR``, or ``DEPOLARIZE1``, where a bit flip has the probability ``2 p / 3``.
        place: a position for each check, for the coordinates ``(x, y, t)`` of the detectors.
    """
    checks, n = HZ.shape
    out = stim.Circuit()
    out.append("R", range(n))
    out.append(noise, range(n), p)
    _read_out(out, HZ, logicals, place or [(c, 0) for c in range(checks)], 0)
    return out


def phenomenological(
    HX: np.ndarray,
    HZ: np.ndarray,
    logicals: np.ndarray,
    rounds: int,
    p: float,
    q: float,
    *,
    noise: str = "X_ERROR",
    place: Sequence[tuple[int, int]] | None = None,
) -> stim.Circuit:
    """In each round all data qubits are hit by ``noise``, and then the checks of type Z are
    measured with one more qubit for each check, where the result is wrong with probability ``q``.
    At the end the data qubits are hit once more and measured without errors, which gives the checks
    for the last time, and the logical operators. So there are ``rounds + 1`` layers of detectors,
    with the coordinates ``(x, y, t)`` for ``t = 0, …, rounds``.

    Args:
        noise: ``X_ERROR``, or ``DEPOLARIZE1``, where a bit flip has the probability ``2 p / 3``.
        place: a position for each check.
    """
    checks, n = HZ.shape
    place = place or [(c, 0) for c in range(checks)]
    helpers = range(n, n + checks)
    pairs = [int(x) for c in range(checks) for d in np.flatnonzero(HZ[c]) for x in (d, n + c)]
    out = stim.Circuit()
    out.append("R", range(n))
    for t in range(rounds):
        out.append(noise, range(n), p)
        out.append("R", helpers)
        out.append("CX", pairs)
        out.append("M", helpers, q)
        for c in range(checks):
            results = [c - checks, c - 2 * checks] if t else [c - checks]
            out.append("DETECTOR", [stim.target_rec(r) for r in results], (*place[c], t))
        out.append("TICK")
    out.append(noise, range(n), p)
    _read_out(out, HZ, logicals, place, rounds)
    return out


_LAYERS = ((None, 3), (1, 5), (4, 0), (3, 1), (5, 2), (0, 4), (2, None))
"""The seven layers of CNOT gates in a round. In each of them all checks of type X use the qubits
that belong to one of the six monomials in ``A`` and ``B``, and all checks of type Z those of one in
the transposed ``B`` and ``A``.
"""


def circuit_level(name: str, rounds: int, p: float) -> stim.Circuit:
    """The circuit of Bravyi et al. for one of the codes in ``BICYCLE``. A round measures the checks
    of both types, with one more qubit for each check and seven layers of CNOT gates. Each gate,
    idle qubit, preparation and measurement fails with the probability ``p``. At the end the data
    qubits are measured without errors.

    Only the checks of type Z have detectors, because the others say nothing about bit flips. The
    coordinates are ``(x, y, t)`` for ``t = 0, ..., rounds``. A fault flips at most six detectors.
    """
    order_x, order_y, a, b = BICYCLE[name]
    _, HZ, logicals = bicycle(name)
    checks, n = HZ.shape
    i, j = np.divmod(np.arange(checks), order_y)

    def used(terms: list[tuple[int, int]], sign: int, first: int) -> list[np.ndarray]:
        """The qubit of each check for each monomial. The qubits are those from ``first`` on."""
        return [
            first + (i + sign * s) % order_x * order_y + (j + sign * t) % order_y for s, t in terms
        ]

    qubits_x, qubits_z = used(a, 1, 0) + used(b, 1, checks), used(b, -1, 0) + used(a, -1, checks)
    data, helpers_x, helpers_z = (
        np.arange(n),
        np.arange(n, n + checks),
        np.arange(n + checks, n + 2 * checks),
    )
    out = stim.Circuit()
    out.append("R", [*data, *helpers_z])
    out.append("X_ERROR", helpers_z, p)
    for t in range(rounds):
        out.append("RX", helpers_x)
        out.append("Z_ERROR", helpers_x, p)
        for x, z in _LAYERS:
            pairs = [] if x is None else [q for pair in zip(helpers_x, qubits_x[x]) for q in pair]
            pairs += [] if z is None else [q for pair in zip(qubits_z[z], helpers_z) for q in pair]
            out.append("CX", pairs)
            out.append("DEPOLARIZE2", pairs, p)
            if z is None:
                out.append("M", helpers_z, p)
            idle = np.setdiff1d(data, pairs)
            if len(idle):
                out.append("DEPOLARIZE1", idle, p)
            out.append("TICK")
        out.append("MX", helpers_x, p)
        out.append("R", helpers_z)
        out.append("X_ERROR", helpers_z, p)
        out.append("DEPOLARIZE1", data, p)
        for c, place in enumerate(places(name)):
            results = [c - 2 * checks, c - 4 * checks] if t else [c - 2 * checks]
            out.append("DETECTOR", [stim.target_rec(r) for r in results], (*place, t))
        out.append("TICK")
    _read_out(out, HZ, logicals, places(name), rounds, checks)
    return out
