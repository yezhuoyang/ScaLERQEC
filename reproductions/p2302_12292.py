"""Hook injection (arXiv:2302.12292), as a Python function with a specification.

A state enters the rotated surface code through one gate on one ancilla, in the middle of the first round of checks. One or two more rounds follow. A shot is kept only if no
detector of these rounds fires. The paper has the states |+⟩, without this gate, and |i⟩, where it is a Clifford gate.

After these rounds the code grows to distance 15 and waits. What happens then changes no result of the rounds before, so the program ends here. "Grown" is the other
way of the paper: the code has distance 15 from the start, and only the checks in the corner count.

The theorems are about how often a shot is kept. There is one for each program, for every p up to the largest published value, and there is no decoder.

    python reproductions/p2302_12292.py          # both ends of each number
    python reproductions/p2302_12292.py folder   # writes a file with all layers for each of them
"""

from fractions import Fraction

from about import About, main
from noises import noise_of

from scalerqec.claims.schemes.share import Prepared
from scalerqec.logicalq import *
from scalerqec.logicalq.library import Surface

PAPER = "2302.12292"


@program
def Hook(d: ℕ, n: ℕ, y: ℕ):
    # n rounds. The qubits on one side of the diagonal begin in |+⟩, the others in |0⟩. For y = 1, a gate on z[1, 1] turns X̄(q) into Ȳ(q).
    q = qubits()
    x = qubits()
    z = qubits()
    s = bits(n, d**2 - 1)
    for i in range(d):
        for j in range(d):
            q[d * i + j] = zero()
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                x[r, c] = zero()
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                z[r, c] = zero()
    tick()
    for i in range(d):
        for j in range(i):
            if (i + j) % 2 == 0:
                H(q[d * i + j])
    for i in range(d):
        for j in range(i + 1, d - 1):
            if (i + j) % 2 == 1:
                H(q[d * i + j])
    H(q[d])
    for r in range(1, d):
        for c in range(1, r):
            if (r + c) % 2 == 1:
                H(x[r, c])
    H(z[1, 1])
    for r in range(d):
        for c in range(r + 1, d):
            if (r + c) % 2 == 0:
                H(z[r, c])
    tick()
    # only the gates that do something: X checks with qubits in |0⟩, and Z checks with qubits in |+⟩
    for r in range(1, d):
        for c in range(1, r):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * r + c - 1])
    CZ(z[1, 1], q[d])
    for r in range(d):
        for c in range(r + 1, d):
            if (r + c) % 2 == 0:
                CZ(z[r, c], q[d * r + c - 1])
    tick()
    for i in range(d):
        for j in range(d):
            if (i + j) % 2 == 0 or j < d - 1:
                H(q[d * i + j])
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1 and (c == 0 or c > r):
                H(x[r, c])
    for r in range(2, d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0 and c <= r:
                H(z[r, c])
    tick()
    for r in range(1, d):
        for c in range(1, d + 1):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * (r - 1) + c - 1])
    for r in range(d):
        for c in range(1, d):
            if (r + c) % 2 == 0 and r != c:
                CZ(z[r, c], q[d * r + c])
    for r in range(1, d):
        CZ(z[r, r], q[d * (r - 1) + r - 1])
    tick()
    if y == 1:
        SQRT_X(z[1, 1])
        tick()
    for r in range(1, d):
        for c in range(d):
            if (r + c) % 2 == 1:
                CZ(x[r, c], q[d * r + c])
    for r in range(1, d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0 and r != c:
                CZ(z[r, c], q[d * (r - 1) + c - 1])
    for r in range(1, d):
        CZ(z[r, r], q[d * r + r])
    tick()
    for i in range(d - 1):
        for j in range(d):
            if (i + j) % 2 == 0:
                H(q[d * i + j])
    for i in range(d):
        for j in range(1, d):
            if (i + j) % 2 == 1:
                H(q[d * i + j])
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
    for i in range(d - 1):
        for j in range(d):
            if (i + j) % 2 == 0:
                H(q[d * i + j])
    for i in range(d):
        if i % 2 == 1:
            H(q[d * i])
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                H(x[r, c])
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                H(z[r, c])
    tick()
    for r in range(1, d):
        for c in range(d + 1):
            if (r + c) % 2 == 1:
                s[0, ((r - 1) * (d + 1) + c - (r + 1) % 2) // 2] = measure(Z(x[r, c]))
    for r in range(d + 1):
        for c in range(1, d):
            if (r + c) % 2 == 0:
                s[0, (d**2 - 1 + r * (d - 1) + c - 2 + r % 2) // 2] = measure(Z(z[r, c]))
    for k in range(1, n):
        tick()
        for r in range(1, d):
            for c in range(d + 1):
                if (r + c) % 2 == 1:
                    x[r, c] = zero()
        for r in range(d + 1):
            for c in range(1, d):
                if (r + c) % 2 == 0:
                    z[r, c] = zero()
        tick()
        for i in range(d - 1):
            for j in range(d):
                if (i + j) % 2 == 0:
                    H(q[d * i + j])
        for r in range(1, d):
            for c in range(d):
                if (r + c) % 2 == 1:
                    H(x[r, c])
        for r in range(1, d + 1):
            for c in range(1, d):
                if (r + c) % 2 == 0:
                    H(z[r, c])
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
        for i in range(d):
            for j in range(d):
                if (i + j) % 2 == 1 or i < d - 1:
                    H(q[d * i + j])
        for r in range(1, d):
            if (r + d) % 2 == 1:
                H(x[r, d])
        for c in range(1, d):
            if c % 2 == 0:
                H(z[0, c])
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
        for r in range(1, d):
            for c in range(1, d + 1):
                if (r + c) % 2 == 1:
                    CZ(x[r, c], q[d * (r - 1) + c - 1])
        for r in range(d):
            for c in range(1, d):
                if (r + c) % 2 == 0:
                    CZ(z[r, c], q[d * r + c])
        tick()
        for i in range(1, d):
            for j in range(d):
                if (i + j) % 2 == 0:
                    H(q[d * i + j])
        for i in range(d):
            for j in range(d - 1):
                if (i + j) % 2 == 1:
                    H(q[d * i + j])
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
        for i in range(1, d):
            for j in range(d):
                if (i + j) % 2 == 0:
                    H(q[d * i + j])
        for i in range(d):
            if (i + d) % 2 == 0:
                H(q[d * i + d - 1])
        for r in range(1, d):
            for c in range(d + 1):
                if (r + c) % 2 == 1:
                    H(x[r, c])
        for r in range(d + 1):
            for c in range(1, d):
                if (r + c) % 2 == 0:
                    H(z[r, c])
        tick()
        for r in range(1, d):
            for c in range(d + 1):
                if (r + c) % 2 == 1:
                    s[k, ((r - 1) * (d + 1) + c - (r + 1) % 2) // 2] = measure(Z(x[r, c]))
        for r in range(d + 1):
            for c in range(1, d):
                if (r + c) % 2 == 0:
                    s[k, (d**2 - 1 + r * (d - 1) + c - 2 + r % 2) // 2] = measure(Z(z[r, c]))
    ensures(
        q in Surface(d)[...],
        all(1 >> X̄(q) for k in range(1) if y == 0),
        all(1 >> Ȳ(q) for k in range(1) if y == 1),
        all(1 >> (-1) ** s[n - 1, i] * S[i](q) for i in range(d**2 - 1)),
        1 >> (-1) ** s[0, 0],
        all(
            1 >> (-1) ** s[0, ((r - 1) * (d + 1) + c - (r + 1) % 2) // 2]
            for r in range(1, d)
            for c in range(r + 1, d + 1)
            if (r + c) % 2 == 1
        ),
        all(
            1 >> (-1) ** s[0, (d**2 - 1 + r * (d - 1) + c - 2 + r % 2) // 2]
            for r in range(3, d + 1)
            for c in range(1, r - 1)
            if (r + c) % 2 == 0
        ),
        all(1 >> (-1) ** (s[k - 1, i] ^ s[k, i]) for k in range(1, n) for i in range(d**2 - 1)),
    )
    return q, s


def corner(d, small):
    """The numbers of the checks of Surface(d) that are in its corner of the size `small`."""
    if d == small:
        return None
    x = [(r, c) for r in range(1, d) for c in range(d + 1) if (r + c) % 2 == 1]
    z = [(r, c) for r in range(d + 1) for c in range(1, d) if (r + c) % 2 == 0]
    return frozenset(i for i, at in enumerate(x + z) if max(at) <= small)


def _share(state, small, rounds, grown, points):
    d, p = 15 if grown else small, max(points)
    return Prepared(
        f"Hook{'X' if state == '+' else 'Y'}{small}{'Grown' * grown}_{rounds}",
        Hook(d, rounds, int(state == "i")),
        noise_of(PAPER)(p=p),
        p,
        points,
        corner(d, small),
    )


POINTS = {
    ("+", 5, 2, False): ("0.0002", "0.0005", "0.001", "0.002"),
    ("+", 7, 2, False): ("0.001",),
    ("i", 3, 2, False): ("0.001",),
    ("i", 5, 2, False): ("0.001",),
    ("i", 7, 2, False): ("0.001",),
    ("i", 5, 3, False): ("0.001",),
    ("i", 3, 2, True): ("0.001",),
    ("i", 5, 3, True): ("0.001",),
}
"""The state, the size of the small code, its rounds, whether the code has its last size from the start, and the published values of p."""
CURVES = {
    (state, small, rounds, grown): _share(state, small, rounds, grown, tuple(map(Fraction, points)))
    for (state, small, rounds, grown), points in POINTS.items()
}
"""One theorem for each program, for every p up to the largest published value."""
SHARES = {
    (state, small, rounds, float(p), grown): one
    for (state, small, rounds, grown), of in CURVES.items()
    for p, one in of.points.items()
}
"""The theorems by the labels of the published numbers: the state, the size of the small code, its rounds, p, and whether the code has its last size from the start."""


def code(labels):
    return Surface(15 if labels[-1] else labels[1])


ABOUT = About(
    PAPER,
    code,
    {},
    SHARES,
    labels=("state", "small", "checked", "p", "grown"),
    items=("Share of the shots that are kept",),
    what="{n} shares of the shots that are kept",
    says="A shot is kept if no check of the first rounds fires. This number needs no decoder.",
    decoders="none: the numbers are about the program and its noise",
)

if __name__ == "__main__":
    main(ABOUT)
