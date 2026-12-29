"""The injection of a state into the rotated surface code, as in LightStim (arXiv:2604.21472), as Python functions with a specification.

One data qubit has the state, and it can be any state: X(a) ↦ X̄(q) and Z(a) ↦ Z̄(q). The others begin in |+⟩ or |0⟩, in two triangles for the
corner and in four for the middle. Two rounds follow. The checks that lie in one triangle are known at once, and all others are compared.

The paper has two states: a = |0⟩, where Z̄(q) is read at the end, and a = |+⟩, where X̄(q) is. See `injection` in s2604_21472.py.
"""

from scalerqec.logicalq import *
from scalerqec.logicalq.library import Surface


@program
def Corner(d: ℕ, a: 𝒬):
    q = qubits()
    q[0] = a
    for i in range(d):
        for j in range(i, d):
            if i + j >= 1:
                q[d * i + j] = plus()
    for i in range(1, d):
        for j in range(i):
            q[d * i + j] = zero()
    ensures(
        q in Surface(d)[...],
        X(a) >> X̄(q),
        Z(a) >> Z̄(q),
        all(
            1 >> S[((r - 1) * (d + 1) + c - (r + 1) % 2) // 2](q)
            for r in range(1, d)
            for c in range(r + 1, d + 1)
            if (r + c) % 2 == 1
        ),
        all(
            1 >> S[(d**2 - 1 + r * (d - 1) + c - 2 + r % 2) // 2](q)
            for r in range(3, d + 1)
            for c in range(1, r - 1)
            if (r + c) % 2 == 0
        ),
    )
    return q


@program
def Middle(d: ℕ, a: 𝒬):
    q = qubits()
    q[(d**2 - 1) // 2] = a
    for i in range((d - 1) // 2):
        for j in range(i + 1, d - i):
            q[d * i + j] = zero()
    for i in range((d + 1) // 2, d):
        for j in range(d - 1 - i, i):
            q[d * i + j] = zero()
    for j in range((d - 1) // 2):
        for i in range(j, d - 1 - j):
            q[d * i + j] = plus()
    for j in range((d + 1) // 2, d):
        for i in range(d - j, j + 1):
            q[d * i + j] = plus()
    ensures(
        q in Surface(d)[...],
        X(a) >> prod(X(q[d * (d - 1) // 2 + j]) for j in range(d)),
        Z(a) >> prod(Z(q[d * i + (d - 1) // 2]) for i in range(d)),
        all(
            1 >> S[((r - 1) * (d + 1) + c - (r + 1) % 2) // 2](q)
            for c in range((d - 1) // 2)
            for r in range(c + 1, d - 1 - c)
            if (r + c) % 2 == 1
        ),
        all(
            1 >> S[((r - 1) * (d + 1) + c - (r + 1) % 2) // 2](q)
            for c in range((d + 3) // 2, d + 1)
            for r in range(d + 2 - c, c)
            if (r + c) % 2 == 1
        ),
        all(
            1 >> S[(d**2 - 1 + r * (d - 1) + c - 2 + r % 2) // 2](q)
            for r in range((d - 1) // 2)
            for c in range(r + 2, d - r)
            if (r + c) % 2 == 0
        ),
        all(
            1 >> S[(d**2 - 1 + r * (d - 1) + c - 2 + r % 2) // 2](q)
            for r in range((d + 3) // 2, d + 1)
            for c in range(d + 1 - r, r - 1)
            if (r + c) % 2 == 0
        ),
    )
    return q
