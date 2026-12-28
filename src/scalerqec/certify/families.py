"""Topological code families for the certificates: toric codes, planar surface codes, XZZX codes and
triangular colour codes.

Each function returns a :class:`scalerqec.certify.codes.Code` (the check matrices and the logical
operators of type Z) and a position for each check of type Z.
:func:`scalerqec.certify.codes.capacity` and :func:`scalerqec.certify.codes.phenomenological` turn
them into circuits with bit flips (:func:`memory` does this by name); :func:`toric_circuit` measures
the checks of both types of a toric code with a circuit in which every operation can fail.

Sources of the constructions:

* toric code: A. Kitaev, *Fault-tolerant quantum computation by anyons*, Ann. Phys. 303, 2 (2003):
  qubits on the edges of an ``L x L`` square lattice on the torus, a check of type X for each vertex
  and one of type Z for each face; ``[[2 L^2, 2, L]]``;
* planar (unrotated) surface code: S. Bravyi, A. Kitaev, *Quantum codes on a lattice with boundary*
  (1998): ``[[d^2 + (d - 1)^2, 1, d]]``;
* rotated surface code: H. Bombin, M. Martin-Delgado, Phys. Rev. A 76, 012305 (2007):
  ``[[d^2, 1, d]]``;
* triangular colour codes 6.6.6 (``[[(3 d^2 + 1) / 4, 1, d]]``) and 4.8.8
  (``[[(d^2 + 2 d - 1) / 2, 1, d]]``): H. Bombin, M. Martin-Delgado, Phys. Rev. Lett. 97, 180501
  (2006); the layouts are those of A. Landahl, J. Anderson, P. Rice, *Fault-tolerant quantum
  computing with color codes*, arXiv:1108.5738, figure 1. The 6.6.6 layout is the one of Stim's
  generator ``color_code:memory_xyz`` (the tests compare the two), the 4.8.8 layout is the one of
  ``qecsim``'s ``Color488Code`` (the tests compare them if ``qecsim`` is there);
* XZZX code: J. Bonilla Ataides et al., *The XZZX surface code*, Nat. Commun. 12, 2172 (2021).

The parameters are not taken on trust: ``tests/test_certify/test_families.py`` computes the number
of logical qubits from the ranks and the distance by a search.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import stim

from .codes import Code, _read_out, _reduce, capacity, logical_operators, phenomenological

Places = list[tuple[int, int]]


def rank(matrix: np.ndarray) -> int:
    """The rank over GF(2)."""
    return len(_reduce(matrix)[0])


def logical_qubits(code: Code) -> int:
    """The number of logical qubits of a code whose checks of the two types commute."""
    if (code.HX.astype(int) @ code.HZ.T.astype(int) % 2).any():
        raise ValueError("a check of type X anticommutes with one of type Z")
    return int(code.HX.shape[1]) - rank(code.HX) - rank(code.HZ)


def _code(HX: np.ndarray, HZ: np.ndarray) -> Code:
    return Code(HX, HZ, logical_operators(HX, HZ))


def toric(size: int, height: int | None = None) -> tuple[Code, Places]:
    """The toric code on a ``height x size`` torus (``size x size`` by default). The qubit
    ``i * size + j`` lies on the edge from the vertex ``(i, j)`` to ``(i, j + 1)``, the qubit
    ``height * size + i * size + j`` on the edge to ``(i + 1, j)``. The check of type X number
    ``i * size + j`` is the vertex ``(i, j)``, the check of type Z with this number is the face
    whose corner with the least coordinates is this vertex.
    """
    L, H = size, size if height is None else height
    n = H * L

    def right(i: int, j: int) -> int:
        return i % H * L + j % L

    def down(i: int, j: int) -> int:
        return n + i % H * L + j % L

    HX, HZ = np.zeros((n, 2 * n), dtype=np.uint8), np.zeros((n, 2 * n), dtype=np.uint8)
    for i, j in itertools.product(range(H), range(L)):
        for q in (right(i, j), right(i, j - 1), down(i, j), down(i - 1, j)):
            HX[i * L + j, q] ^= 1
        for q in (right(i, j), right(i + 1, j), down(i, j), down(i, j + 1)):
            HZ[i * L + j, q] ^= 1
    return _code(HX, HZ), [(i, j) for i in range(H) for j in range(L)]


def planar(distance: int) -> tuple[Code, Places]:
    """The unrotated surface code with boundaries, ``[[d^2 + (d - 1)^2, 1, d]]``: the toric lattice
    cut open. The qubits are the points ``(i, j)`` of a ``(2 d - 1) x (2 d - 1)`` grid for which
    ``i + j`` is even; the checks of type Z are the points with ``i`` even and ``j`` odd, those of
    type X the points with ``i`` odd and ``j`` even, and each check acts on its neighbours in the
    grid. A chain of bit flips from the left to the right side is a logical operator.
    """
    d, side = distance, 2 * distance - 1
    number = {
        (i, j): k
        for k, (i, j) in enumerate(
            (i, j) for i in range(side) for j in range(side) if (i + j) % 2 == 0
        )
    }

    def checks(points: list[tuple[int, int]]) -> np.ndarray:
        out = np.zeros((len(points), len(number)), dtype=np.uint8)
        for row, (i, j) in enumerate(points):
            for q in ((i - 1, j), (i + 1, j), (i, j - 1), (i, j + 1)):
                if q in number:
                    out[row, number[q]] = 1
        return out

    faces = [(i, j) for i in range(0, side, 2) for j in range(1, side, 2)]
    stars = [(i, j) for i in range(1, side, 2) for j in range(0, side, 2)]
    assert len(number) == d * d + (d - 1) ** 2
    return _code(checks(stars), checks(faces)), faces


def rotated(distance: int) -> tuple[Code, Places]:
    """The rotated surface code ``[[d^2, 1, d]]``. The qubit ``i * d + j`` is the point
    ``(2 i + 1, 2 j + 1)``; the checks are the points ``(2 i, 2 j)``, of type X if ``i + j`` is
    even, and those with two qubits lie on the sides: type X at the top and the bottom, type Z at
    the left and the right. This is the layout of Stim's ``surface_code:rotated_memory_z``.
    """
    d = distance
    kinds: dict[bool, list[tuple[int, int]]] = {True: [], False: []}
    for i, j in itertools.product(range(d + 1), repeat=2):
        of_x = (i + j) % 2 == 0
        inside = 0 < i < d and 0 < j < d
        if (
            inside
            or (of_x and j in (0, d) and 0 < i < d)
            or (not of_x and i in (0, d) and 0 < j < d)
        ):
            kinds[of_x].append((i, j))

    def checks(points: list[tuple[int, int]]) -> np.ndarray:
        out = np.zeros((len(points), d * d), dtype=np.uint8)
        for row, (i, j) in enumerate(points):
            for a, b in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)):
                if 0 <= a < d and 0 <= b < d:
                    out[row, a * d + b] = 1
        return out

    HX, HZ = checks(kinds[True]), checks(kinds[False])
    if (HX.astype(int) @ HZ.T % 2).any():  # the other choice of the sides
        raise AssertionError("the checks do not commute")
    return _code(HX, HZ), kinds[False]


def color666(distance: int) -> tuple[Code, Places]:
    """The triangular colour code on the honeycomb lattice, ``[[(3 d^2 + 1) / 4, 1, d]]``, for odd
    ``d``. The points ``(x, y)`` with ``0 <= y < w`` and ``0 <= x < w - y``, where
    ``w = d + (d - 1) / 2``, are faces if ``x - y`` is 2 modulo 3 and qubits otherwise, as in Stim's
    ``color_code:memory_xyz``; a face acts on its up to six neighbours. Both matrices of checks are
    the faces. The place of a face is ``(2 x + y, y)``, twice Stim's coordinates.
    """
    if distance % 2 == 0 or distance < 3:
        raise ValueError("the distance is odd and at least three")
    w = distance + (distance - 1) // 2
    points = [(x, y) for y in range(w) for x in range(w - y)]
    faces = [(x, y) for x, y in points if (x - y) % 3 == 2]
    number = {
        point: k
        for k, point in enumerate(point for point in points if (point[0] - point[1]) % 3 != 2)
    }
    H = np.zeros((len(faces), len(number)), dtype=np.uint8)
    for row, (x, y) in enumerate(faces):
        for q in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1), (x + 1, y - 1), (x - 1, y + 1)):
            if q in number:
                H[row, number[q]] = 1
    return _code(H, H.copy()), [(2 * x + y, y) for x, y in faces]


def color488(distance: int) -> tuple[Code, Places]:
    """The triangular colour code on the lattice of squares and octagons,
    ``[[(d^2 + 2 d - 1) / 2, 1, d]]``, for odd ``d``.

    The layout is the one of ``SquareOctagonColorCode`` in MQT QECC (P.-J. Derks, Chair for Design
    Automation, TUM; MIT licence;
    ``mqt/qecc/codes/constructions/color_codes/square_octagon_color_code.py``), written again: rows
    of qubits with two rows of faces in every three, a square acts on the four points
    ``(x +- 1, y +- 1)`` and an octagon on the eight points ``(x +- 2, y +- 1)`` and
    ``(x +- 1, y +- 2)`` that are qubits. The place of a face is its point.
    """
    if distance % 2 == 0 or distance < 3:
        raise ValueError("the distance is odd and at least three")
    d, top = distance, distance + distance // 2
    qubits: list[tuple[int, int]] = []
    squares: list[tuple[int, int]] = []
    octagons = [(x, 0) for x in range(4, d // 2 * 6, 6)]

    def row(first: int, y: int, many: int, steps: tuple[int, int], into: tuple[list, list]) -> None:
        x = first
        for k in range(many):
            into[k % 2].append((x, y))
            x += steps[k % 2]

    y, most = 1, d
    while y <= top:
        row(y - 1, y, most, (2, 4), (qubits, qubits))
        most -= 1 if y == 1 else 2
        y += 1
        if y <= top:
            row(y + 1, y, most, (2, 4), (qubits, qubits))
            y += 1
        if y <= top:
            if y % 2 == 0:
                row(y + 1, y, most, (3, 3), (squares, octagons))
            else:
                row(y - 2, y, most, (3, 3), (octagons, squares))
            y += 1
    number = {q: k for k, q in enumerate(sorted(qubits, key=lambda q: (q[1], q[0])))}
    near = {
        4: [(-1, -1), (1, -1), (1, 1), (-1, 1)],
        8: [(-2, -1), (-1, -2), (1, -2), (2, -1), (2, 1), (1, 2), (-1, 2), (-2, 1)],
    }
    faces = sorted(
        [(q, 4) for q in squares] + [(q, 8) for q in octagons], key=lambda f: (f[0][1], f[0][0])
    )
    H = np.zeros((len(faces), len(number)), dtype=np.uint8)
    for k, ((x, y), size) in enumerate(faces):
        for a, b in near[size]:
            if (x + a, y + b) in number:
                H[k, number[x + a, y + b]] = 1
    return _code(H, H.copy()), [f[0] for f in faces]


def distance_of(code: Code, limit: float = 600.0) -> int:
    """The least number of bit flips that violate no check of type Z and flip a logical operator of
    type Z, by integer linear programming (HiGHS, through SciPy): for each logical operator,
    minimise the number of flipped qubits such that every check sees an even number and this
    operator an odd one. This does not use the searches of the certificates.
    """
    from scipy.optimize import Bounds, LinearConstraint, milp

    HZ, logicals = code.HZ.astype(float), code.logicals.astype(float)
    checks, n = HZ.shape
    best = int(n) + 1
    for row in logicals:
        # variables: the qubits, half the number that each check sees, half the number minus one
        # that the operator sees
        A = np.zeros((checks + 1, n + checks + 1))
        A[:checks, :n], A[checks, :n] = HZ, row
        A[np.arange(checks), n + np.arange(checks)] = -2
        A[checks, n + checks] = -2
        right = np.r_[np.zeros(checks), 1.0]
        cost = np.r_[np.ones(n), np.zeros(checks + 1)]
        result = milp(
            cost,
            constraints=LinearConstraint(A, right, right),
            integrality=np.ones(n + checks + 1),
            bounds=Bounds(0, np.r_[np.ones(n), np.full(checks + 1, n)]),
            options={"time_limit": limit},
        )
        if result.status != 0:
            raise RuntimeError(f"the search for the distance did not finish: {result.message}")
        best = min(best, round(result.fun))
    return best


FAMILIES: dict[str, Callable[[int], tuple[Code, Places]]] = {
    "toric": toric,
    "planar": planar,
    "rotated": rotated,
    "color666": color666,
    "color488": color488,
}
"""The codes by name; each function takes the size (the distance) and returns the code and the
places of its checks.
"""


def memory(
    name: str, size: int, kind: str, p: float, rounds: int | None = None, noise: str = "X_ERROR"
) -> stim.Circuit:
    """A memory experiment for bit flips with one of the codes in ``FAMILIES``: ``kind`` is
    ``capacity`` (one perfect round) or ``phenomenological`` (``rounds`` noisy rounds, by default as
    many as the size, and wrong results with probability ``p``).
    """
    code, place = FAMILIES[name](size)
    if kind == "capacity":
        return capacity(code.HX, code.HZ, code.logicals, p, noise=noise, place=place)
    if kind == "phenomenological":
        rounds = size if rounds is None else rounds
        return phenomenological(
            code.HX, code.HZ, code.logicals, rounds, p, p, noise=noise, place=place
        )
    raise ValueError(f"no noise {kind}: capacity or phenomenological")


def toric_circuit(size: int, rounds: int, p: float) -> stim.Circuit:
    """A memory with the toric code ``[[2 L^2, 2, L]]`` and noise in every operation, for bit flips.

    A round measures the checks of both types with one more qubit for each check and four layers of
    CNOT gates. In layer ``k`` every vertex uses its edge in the direction number ``k`` of north,
    west, east, south as the target, and every face uses its side in this direction as the control.
    A vertex and a face that touch have two common qubits, and with this order either the vertex
    uses both first or the face does, so the checks are measured correctly (Stim would refuse the
    circuit otherwise: its detectors would be random). Each gate, preparation and measurement fails
    with the probability ``p`` as in :func:`scalerqec.certify.codes.circuit_level`: depolarization
    of both qubits after a gate, a wrong state after a preparation, a wrong result of a measurement,
    and depolarization of the data qubits once in each round for the time of the measurements. At
    the end the data qubits are measured without errors.

    Only the checks of type Z have detectors, with the coordinates ``(i, j, t)``; the two
    observables are the logical operators of type Z. A fault flips at most two detectors.
    """
    L = size
    code, place = toric(L)
    n, checks = 2 * L * L, L * L

    def right(i: int, j: int) -> int:
        return i % L * L + j % L

    def down(i: int, j: int) -> int:
        return L * L + i % L * L + j % L

    helpers_x = np.arange(n, n + checks)
    helpers_z = np.arange(n + checks, n + 2 * checks)
    # the edge of the vertex (i, j), and the side of the face whose first corner is (i, j), to the
    # north, west, east, south
    of_vertex = [
        lambda i, j: down(i - 1, j),
        lambda i, j: right(i, j - 1),
        right,
        down,
    ]
    of_face = [
        right,
        down,
        lambda i, j: down(i, j + 1),
        lambda i, j: right(i + 1, j),
    ]
    out = stim.Circuit()
    out.append("R", [*range(n), *helpers_z])
    out.append("X_ERROR", helpers_z, p)
    for t in range(rounds):
        out.append("RX", helpers_x)
        out.append("Z_ERROR", helpers_x, p)
        for vertex, face in zip(of_vertex, of_face):
            pairs = []
            for i, j in itertools.product(range(L), repeat=2):
                pairs += [int(helpers_x[i * L + j]), vertex(i, j)]
                pairs += [face(i, j), int(helpers_z[i * L + j])]
            out.append("CX", pairs)
            out.append("DEPOLARIZE2", pairs, p)
            out.append("TICK")
        out.append("MX", helpers_x, p)
        out.append("M", helpers_z, p)
        out.append("R", helpers_z)
        out.append("X_ERROR", helpers_z, p)
        out.append("DEPOLARIZE1", range(n), p)
        for c in range(checks):
            results = [c - checks, c - 3 * checks] if t else [c - checks]
            out.append("DETECTOR", [stim.target_rec(r) for r in results], (*place[c], t))
        out.append("TICK")
    _read_out(out, code.HZ, code.logicals, place, rounds)
    return out


def xzzx_memory(distance: int, p: float, bias: float, rounds: int = 0) -> stim.Circuit:
    """A memory with the XZZX surface code ``[[d^2, 1, d]]`` under noise that is biased towards Z,
    for one of its two logical operators.

    The XZZX code is the rotated surface code with a Hadamard gate on every second qubit (those with
    ``i + j`` odd, the set B). A qubit has the fault Z with the probability
    ``p * bias / (bias + 1)`` and X and Y with ``p / (2 (bias + 1))`` each. In the frame of the
    rotated code the Hadamard gates exchange X and Z on B. So for the checks of type Z of the
    rotated code a qubit outside B is flipped with the probability ``p / (bias + 1)`` (X or Y), and
    a qubit of B with ``p (2 bias + 1) / (2 (bias + 1))`` (Z or Y). This circuit has these bit
    flips: once before a perfect round if ``rounds`` is zero, and otherwise before each of
    ``rounds`` rounds whose results are wrong with the probability ``p``, and once more before the
    perfect last round. With ``bias = 1/2`` the noise is depolarizing and both sets are flipped with
    ``2 p / 3``. The observable is the logical operator of type Z of the rotated code.
    """
    d = distance
    code, place = rotated(d)
    others = [i * d + j for i in range(d) for j in range(d) if (i + j) % 2 == 0]
    special = [i * d + j for i in range(d) for j in range(d) if (i + j) % 2 == 1]
    rare, often = p / (bias + 1), p * (2 * bias + 1) / (2 * (bias + 1))
    # the same circuit as for one kind of noise, with two kinds in its place
    out = stim.Circuit()
    for ins in (
        phenomenological(*code, rounds, p, p, place=place)
        if rounds
        else capacity(*code, p, place=place)
    ):
        if ins.name == "X_ERROR":
            out.append("X_ERROR", others, rare)
            out.append("X_ERROR", special, often)
        else:
            out.append(ins)
    return out
