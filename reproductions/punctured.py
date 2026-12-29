"""The surface code with one hole and with two, as in arXiv:1308.6270, and the measurement of all checks.

A row of the lattice has the qubits on its horizontal edges, and after them those on the vertical edges below. An X
check belongs to a site, and a Z check to a plaquette. A hole is a square of r × r plaquettes without a check. The
qubits inside of it are no part of the code: each has an X check of its own. The border of the lattice and the other
hole are 4·r plaquettes away.
"""

from scalerqec.logicalq import *


@code
def TwoHoles(r: ℕ):
    # Z̄[a] is the loop around the hole a, and X̄[a] the path from there to the border at its side.
    ensures(
        parameters(252 * r**2 + 5 * r - 1, 2, at_most(4 * r)),
        X̄
        == [
            prod(X[(28 * r - 1) * 4 * r + 14 * r - 1 + i] for i in range(4 * r + 1)),
            prod(X[(28 * r - 1) * 4 * r + 14 * r - 1 + i] for i in range(10 * r - 1, 14 * r)),
        ],
        Z̄
        == [
            prod(
                Z[(28 * r - 1) * 4 * r + i + (5 * r - 1) * a]
                * Z[(28 * r - 1) * 5 * r + i + (5 * r - 1) * a]
                * Z[(28 * r - 1) * i + 18 * r - 1 + (5 * r - 1) * a]
                * Z[(28 * r - 1) * i + 19 * r - 1 + (5 * r - 1) * a]
                for i in range(4 * r, 5 * r)
            )
            for a in range(2)
        ],
        weight <= 4,
        CSS,
    )
    return (
        [
            prod(X[(28 * r - 1) * j + k] for k in range(i - 1, i + 1) if 0 <= k <= 14 * r - 2)
            * prod(
                X[(28 * r - 1) * k + 14 * r - 1 + i]
                for k in range(j - 1, j + 1)
                if 0 <= k <= 9 * r - 1
            )
            for j in range(9 * r + 1)
            for i in range(14 * r)
        ]
        + [
            X[(28 * r - 1) * j + i + (5 * r - 1) * a]
            for a in range(2)
            for j in range(4 * r + 1, 5 * r)
            for i in range(4 * r, 5 * r)
        ]
        + [
            X[(28 * r - 1) * j + 14 * r - 1 + i + (5 * r - 1) * a]
            for a in range(2)
            for j in range(4 * r, 5 * r)
            for i in range(4 * r + 1, 5 * r)
        ]
        + [
            Z[(28 * r - 1) * j + i]
            * Z[(28 * r - 1) * (j + 1) + i]
            * Z[(28 * r - 1) * j + 14 * r - 1 + i]
            * Z[(28 * r - 1) * j + 14 * r + i]
            for j in range(9 * r)
            for i in range(14 * r - 1)
            if j <= 4 * r - 1
            or j >= 5 * r
            or i <= 4 * r - 1
            or (5 * r <= i and i <= 9 * r - 2)
            or i >= 10 * r - 1
        ]
    )


@code
def OneHole(r: ℕ):
    ensures(
        parameters(2 * (9 * r - 1) * (9 * r - 2), 1, at_most(4 * r)),
        X̄ == prod(X[(18 * r - 3) * (4 * r - 1) + 9 * r - 2 + i] for i in range(4 * r)),
        Z̄
        == prod(
            Z[(18 * r - 3) * (4 * r - 1) + i]
            * Z[(18 * r - 3) * (5 * r - 1) + i]
            * Z[(18 * r - 3) * i + 13 * r - 3]
            * Z[(18 * r - 3) * i + 14 * r - 3]
            for i in range(4 * r - 1, 5 * r - 1)
        ),
        weight <= 4,
        CSS,
    )
    return (
        [
            prod(X[(18 * r - 3) * j + k] for k in range(i - 1, i + 1) if 0 <= k <= 9 * r - 3)
            * prod(
                X[(18 * r - 3) * k + 9 * r - 2 + i]
                for k in range(j - 1, j + 1)
                if 0 <= k <= 9 * r - 3
            )
            for j in range(9 * r - 1)
            for i in range(9 * r - 1)
        ]
        + [
            X[(18 * r - 3) * j + i]
            for j in range(4 * r, 5 * r - 1)
            for i in range(4 * r - 1, 5 * r - 1)
        ]
        + [
            X[(18 * r - 3) * j + 9 * r - 2 + i]
            for j in range(4 * r - 1, 5 * r - 1)
            for i in range(4 * r, 5 * r - 1)
        ]
        + [
            Z[(18 * r - 3) * j + i]
            * Z[(18 * r - 3) * (j + 1) + i]
            * Z[(18 * r - 3) * j + 9 * r - 2 + i]
            * Z[(18 * r - 3) * j + 9 * r - 1 + i]
            for j in range(9 * r - 2)
            for i in range(9 * r - 2)
            if j <= 4 * r - 2 or j >= 5 * r - 1 or i <= 4 * r - 2 or i >= 5 * r - 1
        ]
    )


@program
def LookAtTwo(r: ℕ, q):
    requires(q in TwoHoles(r))
    s = bits(254 * r**2 + r)
    for i in range(254 * r**2 + r):
        s[i] = measure(S[i](q))
    ensures(
        all(X̄[k](q) >> X̄[k](q) for k in range(2)),
        all(Z̄[k](q) >> Z̄[k](q) for k in range(2)),
        all(S[i](q) >> (-1) ** s[i] for i in range(254 * r**2 + r)),
    )
    return q, s


@program
def LookAtOne(r: ℕ, q):
    requires(q in OneHole(r))
    s = bits(163 * r**2 - 56 * r + 5)
    for i in range(163 * r**2 - 56 * r + 5):
        s[i] = measure(S[i](q))
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(163 * r**2 - 56 * r + 5)),
    )
    return q, s
