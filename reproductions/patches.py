"""Rounds of the rotated surface code that some papers have, and the library does not.

`MirroredRound` has the gates of `scalerqec.logicalq.rounds.SurfaceRound` in another order: left and
right are exchanged. In `MirroredRoundCZ`, all gates on two qubits are CZ. So there are layers of H
gates. The rounds with a Y at the end of their name are the same, and say what happens to logical Y.
"""

import numpy as np

from scalerqec import codes
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import SurfaceRound


@program
def MirroredRound(d: ℕ, q):
    requires(q in Surface(d))
    x = qubits()
    z = qubits()
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                x[r, c] = plus()
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                z[r, c] = zero()
    tick()
    for r in range(1, d):
        for c in range(1, d + 1):
            if (r + c) % 2 == 1:
                CX(x[r, c], q[d * r + c - 1])
    for r in range(d):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CX(q[d * r + c - 1], z[r, c])
    tick()
    for r in range(1, d):
        for c in range(1, d + 1):
            if (r + c) % 2 == 1:
                CX(x[r, c], q[d * (r - 1) + c - 1])
    for r in range(d):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CX(q[d * r + c], z[r, c])
    tick()
    for r in range(1, d):
        for c in range(d):
            if (r + c) % 2 == 1:
                CX(x[r, c], q[d * r + c])
    for r in range(1, d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CX(q[d * (r - 1) + c - 1], z[r, c])
    tick()
    for r in range(1, d):
        for c in range(d):
            if (r + c) % 2 == 1:
                CX(x[r, c], q[d * (r - 1) + c])
    for r in range(1, d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CX(q[d * (r - 1) + c], z[r, c])
    tick()
    s = [measure(X(x[r, c])) for r in range(1, d) for c in range(d + 1) if (r + c) % 2 == 1] + [
        measure(Z(z[r, c])) for r in range(d + 1) for c in range(1, d) if (r + c) % 2 == 0
    ]
    ensures(
        s in 𝔹 ** (d**2 - 1),
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(d**2 - 1)),
    )
    return q, s


@program
def MirroredRoundCZ(d: ℕ, q):
    requires(q in Surface(d))
    x = qubits()
    z = qubits()
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                x[r, c] = zero()
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                z[r, c] = zero()
    tick()
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                H(x[r, c])
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                H(z[r, c])
    for r in range(d):
        for c in range(d):
            if (r + c) % 2 == 0:
                H(q[d * r + c])
    tick()
    for r in range(1, d):
        for c in range(1, d + 1):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * r + c - 1])
    for r in range(d):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CZ(z[r, c], q[d * r + c - 1])
    tick()
    H(q)
    tick()
    for r in range(1, d):
        for c in range(1, d + 1):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * (r - 1) + c - 1])
    for r in range(d):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CZ(z[r, c], q[d * r + c])
    tick()
    for r in range(1, d):
        for c in range(d):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * r + c])
    for r in range(1, d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CZ(z[r, c], q[d * (r - 1) + c - 1])
    tick()
    H(q)
    tick()
    for r in range(1, d):
        for c in range(d):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * (r - 1) + c])
    for r in range(1, d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                CZ(z[r, c], q[d * (r - 1) + c])
    tick()
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                H(x[r, c])
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                H(z[r, c])
    for r in range(d):
        for c in range(d):
            if (r + c) % 2 == 0:
                H(q[d * r + c])
    tick()
    s = [measure(Z(x[r, c])) for r in range(1, d) for c in range(d + 1) if (r + c) % 2 == 1] + [
        measure(Z(z[r, c])) for r in range(d + 1) for c in range(1, d) if (r + c) % 2 == 0
    ]
    ensures(
        s in 𝔹 ** (d**2 - 1),
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(d**2 - 1)),
    )
    return q, s


@program
def MirroredRoundY(d: ℕ, q):
    requires(q in Surface(d))
    q, s = MirroredRoundCZ(d, q)
    ensures(
        s in 𝔹 ** (d**2 - 1),
        Ȳ(q) >> Ȳ(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(d**2 - 1)),
    )
    return q, s


@program
def SurfaceRoundY(d: ℕ, q):
    requires(q in Surface(d))
    q, s = SurfaceRound(d, q)
    ensures(
        s in 𝔹 ** (d**2 - 1),
        Ȳ(q) >> Ȳ(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(d**2 - 1)),
    )
    return q, s


def on_grid(data, checks, steps):
    """A code whose checks (kind, x, y) have gates with their neighbours in this order."""
    number = {place: i for i, place in enumerate(data)}
    matrices = {"X": [], "Z": []}
    for kind, x, y in checks:
        row = np.zeros(len(data), int)
        for step, corner in enumerate(steps[kind], 1):
            if corner and (x + corner[0], y + corner[1]) in number:
                row[number[x + corner[0], y + corner[1]]] = step
        matrices[kind].append(row)
    hx, hz = (np.array(matrices[kind]) for kind in "XZ")
    return codes.CheckMatrices(hx > 0, hz > 0, (hx, hz))
