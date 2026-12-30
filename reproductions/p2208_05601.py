"""Error correction with a number of rounds that depends on the results, for d = 3 (arXiv:2208.05601).

A round measures the six checks of the Steane code one after the other, the Z checks first, each with four qubits in a
cat state. There is one program for each of the three rules of the paper. It returns the results `u` that the decoder
gets, and the number of `rounds`.

The decoder is a table: each error on one qubit has a syndrome of its own. It is used twice, for the results `u` and then for the
perfect checks after them, as the paper does.

There is one theorem for each rule about its logical error rate, for all p ≤ 0.01 (`cat_curves.py`). Each published rate and pseudothreshold is a line in it. An
average number of rounds has a theorem of its own for each p, up to p = 1 (`cats.py`). Each theorem has all layers: the Steane code, the round and the program that calls it, the noise,
and the assertion. A rate has the perfect checks and `Lookup` with their promises, too.

    python reproductions/p2208_05601.py FOLDER                # writes the files for Lean
    python reproductions/p2208_05601.py FOLDER rounds Shor    # only those whose labels have these words
"""

import re
from decimal import Decimal

import cats
import stim
from about import About, main
from cat_curves import CatCurve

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
def Checks(q: Color(3)):
    # The perfect checks at the end.
    s = bits(6)
    for i in range(6):
        s[i] = measure(S[i](q))
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** s[i] for i in range(6)),
    )
    return q, s


@program(most=3)
def Shor(q: Color(3)):
    # Until two syndromes in a row are equal, or four rounds are over. The last one counts.
    rounds, again = 0, 1
    q, u = ShorRound(q)
    rounds += 1
    while again:
        q, v = ShorRound(q)
        rounds += 1
        again = u != v
        u = v
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** u[i] for i in range(6)),
        2 <= rounds <= 4,
    )
    return q, u, rounds


@program
def AdaptiveStrong(q: Color(3)):
    # A third round if the first two differ. The last one counts.
    rounds = 0
    q, a = ShorRound(q)
    rounds += 1
    q, u = ShorRound(q)
    rounds += 1
    if a != u:
        q, u = ShorRound(q)
        rounds += 1
    ensures(
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** u[i] for i in range(6)),
        2 <= rounds <= 3,
    )
    return q, u, rounds


@program
def AdaptiveWeak(q: Color(3)):
    # A second round if a check of the first one is violated. If the two differ, there is no correction.
    u = bits(6)
    rounds = 0
    q, a = ShorRound(q)
    rounds += 1
    if a[0] or a[1] or a[2] or a[3] or a[4] or a[5]:
        q, b = ShorRound(q)
        rounds += 1
        if a != b:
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
        1 <= rounds <= 2,
    )
    return q, u, rounds


PROGRAMS = {
    "Shor": ("Shor", Shor),
    "adaptive strong": ("Strong", AdaptiveStrong),
    "adaptive weak": ("Weak", AdaptiveWeak),
}
"""The rules by their names in the published numbers, with a short name for the theorems, and the program"""
FEW = (0.0001, 0.0001259, 0.0001585, 0.0001995, 0.0002512, 0.0003162)
BOTH = (0.0003981, 0.0005012, 0.000631, 0.0007943, 0.001, 0.001259, 0.001585, 0.001995)
MANY = (0.002512, 0.003162, 0.003981, 0.005012, 0.00631)
POINTS = {
    "Shor": (*FEW, *BOTH),
    "adaptive strong": (7.943e-05, *FEW, *BOTH),
    "adaptive weak": (*BOTH, *MANY),
}
"""The points of figure 3 for d = 3"""
BESIDE = {
    "Shor": ("0.0004238", "0.0004239"),
    "adaptive strong": ("0.0003918", "0.0003919"),
    "adaptive weak": ("0.0016025", "0.0016026"),
}
"""Two neighbouring points for each pseudothreshold, found by a search: up to the first one the rate is at most 2/3·p, and from the second one at least."""


def _decimal(p):
    return f"{Decimal(str(p)):f}".removesuffix(".0")


CURVES = {
    rule: CatCurve(f"{name}Rate", program, tuple(map(_decimal, POINTS[rule])), BESIDE[rule])
    for rule, (name, program) in PROGRAMS.items()
}
"""One theorem for each rule: its logical error rate for all p ≤ 0.01"""
ON_CURVES = {
    ("rate", 3, rule, p): of.points[_decimal(p)]
    for rule, of in CURVES.items()
    for p in POINTS[rule]
} | {("pseudothreshold", 3, rule): of.crossing for rule, of in CURVES.items()}
"""What these theorems say about the published error rates and pseudothresholds, by the labels of the published numbers: what the number is, the distance, the rule, and p"""
THEOREMS = {
    ("rounds", 3, rule, p): cats.Mean(f"{name}Rounds", program, _decimal(p))
    for rule, (name, program) in PROGRAMS.items()
    for p in (0.0001, 0.001, 0.01, 0.1, 1.0)
}
"""The theorems about the average numbers of rounds, by the same labels"""


def code(labels):
    return Color(3)


def _labels(item, known):
    """The labels of a published number: what it is, the distance, the rule, and p."""
    begins = {"Average": "rounds", "Figure": "rate", "Pseudothresholds": "pseudothreshold"}
    first = begins[re.split(r"[ ,]", item)[0]]
    return (first, *(known[x] for x in ("d", "rule", "p") if x in known))


ABOUT = About(
    "2208.05601",
    code,
    THEOREMS,
    ON_CURVES,
    labels=_labels,
    what="{n} averages of rounds at distances 3, 5, 7 and 9, error rates and pseudothresholds at distance 3",
    says="The paper gives no error and no number of shots for its averages. Its error rates are samples, and the proved ends lie inside the bounds that the "
    "paper draws. A pseudothreshold is where the error rate is 2/3·p. Up to the first of two values of p it is at most this, and from the second one to "
    "p = 0.01 at least this. A search has found the two.",
    decoders="`Lookup`: a table with one error for each syndrome; the averages need none",
)

if __name__ == "__main__":
    main(ABOUT)
