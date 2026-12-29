"""Error correction with a number of rounds that depends on the results, for d = 3 (arXiv:2208.05601).

A round measures the six checks of the Steane code one after the other, the Z checks first, each with four qubits in a
cat state. There is one program for each of the three rules of the paper. It returns the results `u` that the decoder
gets, and `more`: whether another round was needed.

The decoder is a table: each error on one qubit has a syndrome of its own. It is used twice, for the results `u` and then for the
perfect checks after them, as the paper does.
"""

import stim

from scalerqec.logicalq import *
from scalerqec.logicalq.library import Color


def G(g):
    return g.detectors <= 32 and all(
        g.ends[e] != set() and all(g.ends[e] != g.ends[f] for f in range(e)) for e in range(g.edges)
    )


@decoder
def Lookup(g: Graph, s: Syndrome, T: Errors):
    requires(s == boundary(T), size(T) <= 1, G(g))
    ensures(total, answer == L(T))
    out = 0
    seen = 0
    for d in range(g.detectors):
        invariant(seen == sum(s[i] << i for i in range(d)))
        seen += s[d] << d
    for e in range(g.edges):
        invariant(out == xor(T[f] * g.flips[f] for f in range(e)))
        own = 0
        for d in g.ends[e]:
            invariant(own + sum(1 << i for i in rest) == sum(1 << i for i in g.ends[e]))
            own += 1 << d
        if own == seen:
            out = g.flips[e]
    return out


def flips(code):
    """X on each qubit of a code, with the Z checks that see it, and whether it flips Z̄: the graph for `Lookup`."""
    made = code.check_matrices(unproved=True)
    (logical,) = made.logicals[1]
    return stim.DetectorErrorModel(
        "\n".join(
            "error(0.01) "
            + " ".join(f"D{i}" for i, sees in enumerate(column) if sees)
            + " L0" * int(own)
            for column, own in zip(made.hz.T, logical)
        )
    )


@program
def Cat():
    # The noise of a cat state is that of the last four gates.
    k = qubits()
    k[0] = zero()
    for i in range(1, 4):
        k[i] = plus()
    for i in range(1, 4):
        CX(k[i], k[0])
    for i in range(4):
        H(k[i])
    ensures(
        k in 𝒬**4,
        1 >> X(k[0]) * X(k[1]) * X(k[2]) * X(k[3]),
        all(1 >> Z(k[0]) * Z(k[i]) for i in range(1, 4)),
    )
    return k


@program
def CatZ(q, a: ℕ, b: ℕ, c: ℕ, e: ℕ):
    requires(q in 𝒬**7)
    k = Cat()
    CZ(k[0], q[a])
    CZ(k[1], q[b])
    CZ(k[2], q[c])
    CZ(k[3], q[e])
    m = bits()
    for i in range(4):
        m[i] = measure(X(k[i]))
    s = m[0] ^ m[1] ^ m[2] ^ m[3]
    ensures(Z(q[a]) * Z(q[b]) * Z(q[c]) * Z(q[e]) >> (-1) ** s)
    return q, s


@program
def CatX(q, a: ℕ, b: ℕ, c: ℕ, e: ℕ):
    requires(q in 𝒬**7)
    k = Cat()
    CX(k[0], q[a])
    CX(k[1], q[b])
    CX(k[2], q[c])
    CX(k[3], q[e])
    m = bits()
    for i in range(4):
        m[i] = measure(X(k[i]))
    s = m[0] ^ m[1] ^ m[2] ^ m[3]
    ensures(X(q[a]) * X(q[b]) * X(q[c]) * X(q[e]) >> (-1) ** s)
    return q, s


@program
def ShorRound(q: Color(3)):
    s = bits(6)
    q, s[4] = CatZ(q, 0, 1, 3, 5)
    q, s[3] = CatZ(q, 1, 2, 3, 4)
    q, s[5] = CatZ(q, 3, 4, 5, 6)
    q, s[1] = CatX(q, 0, 1, 3, 5)
    q, s[0] = CatX(q, 1, 2, 3, 4)
    q, s[2] = CatX(q, 3, 4, 5, 6)
    ensures(
        q in Color(3),
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(6)),
    )
    return q, s


@program
def Rounds(n: ℕ, q: Color(3)):
    # What a rule has done after n rounds, whatever it decides then.
    s = bits(n, 6)
    for r in range(n):
        q, s[r] = ShorRound(q)
    ensures(
        q in Color(3),
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** s[r, i] for r in range(n) for i in range(6)),
    )
    return q, s


@program
def Shor(q: Color(3)):
    # Until two syndromes in a row are equal, or four rounds are over. The last one counts.
    u = bits(6)
    more = bits(2)
    q, a = ShorRound(q)
    q, b = ShorRound(q)
    more[0] = (
        a[0] != b[0] or a[1] != b[1] or a[2] != b[2] or a[3] != b[3] or a[4] != b[4] or a[5] != b[5]
    )
    if more[0]:
        q, c = ShorRound(q)
        more[1] = (
            b[0] != c[0]
            or b[1] != c[1]
            or b[2] != c[2]
            or b[3] != c[3]
            or b[4] != c[4]
            or b[5] != c[5]
        )
        if more[1]:
            q, e = ShorRound(q)
            for i in range(6):
                u[i] = e[i]
        else:
            for i in range(6):
                u[i] = c[i]
    else:
        more[1] = 0
        for i in range(6):
            u[i] = b[i]
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** u[i] for i in range(6)),
        1 >> (-1) ** more[0],
        1 >> (-1) ** more[1],
    )
    return q, u, more


@program
def AdaptiveStrong(q: Color(3)):
    # A third round if the first two differ. The last one counts.
    u = bits(6)
    q, a = ShorRound(q)
    q, b = ShorRound(q)
    more = (
        a[0] != b[0] or a[1] != b[1] or a[2] != b[2] or a[3] != b[3] or a[4] != b[4] or a[5] != b[5]
    )
    if more:
        q, c = ShorRound(q)
        for i in range(6):
            u[i] = c[i]
    else:
        for i in range(6):
            u[i] = b[i]
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** u[i] for i in range(6)),
        1 >> (-1) ** more,
    )
    return q, u, more


@program
def AdaptiveWeak(q: Color(3)):
    # A second round if a check of the first one is violated. If the two differ, there is no correction.
    u = bits(6)
    q, a = ShorRound(q)
    more = a[0] or a[1] or a[2] or a[3] or a[4] or a[5]
    if more:
        q, b = ShorRound(q)
        if (
            a[0] != b[0]
            or a[1] != b[1]
            or a[2] != b[2]
            or a[3] != b[3]
            or a[4] != b[4]
            or a[5] != b[5]
        ):
            for i in range(6):
                u[i] = 0
        else:
            for i in range(6):
                u[i] = b[i]
    else:
        for i in range(6):
            u[i] = a[i]
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** u[i] for i in range(6)),
        1 >> (-1) ** more,
    )
    return q, u, more
