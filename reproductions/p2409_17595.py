"""The first stages of magic state cultivation with distance 3 (arXiv:2409.17595), as Python functions with a specification.

A state is brought into the Steane code, all checks are measured once, and then the logical operator of which it is an eigenstate.
A shot counts only if every result is 0. The state is S|+⟩ for z = 0, and Z|+⟩ for z = 1: these are the two of the paper that need no T
gate. The time steps are those of the paper: a qubit without a gate waits, and has an error.

Each theorem in `CURVES` is about one program and all p up to 1/100 or 1/500, and the published numbers are short theorems from it. It has all layers: the Steane
code, the program, the perfect checks at the end, the noise, how often a shot is kept, and the rate of the shots that are kept, both with formulas in p as their ends.
There is no decoder. The older theorems in `THEOREMS` have one value of p each.

    python reproductions/p2409_17595.py          # both ends of each number
    python reproductions/p2409_17595.py folder   # writes a file with all layers for each of them
"""

from fractions import Fraction

from about import About, main
from noises import noise_of

from scalerqec.claims.schemes.kept import Kept
from scalerqec.claims.schemes.rated import Rated
from scalerqec.logicalq import *
from scalerqec.logicalq.library import Color


@program
def Encode(z: ℕ):
    q = qubits()
    a = qubits()
    s = bits(7)
    # a state on one qubit, and gates that spread it over the code
    q[0] = plus()
    a[0] = plus()
    q[1] = plus()
    a[1] = plus()
    a[3] = plus()
    q[3] = plus()
    q[5] = plus()
    q[4] = plus()
    q[6] = plus()
    a[6] = plus()
    a[4] = zero()
    a[5] = zero()
    a[2] = zero()
    tick()
    CX(q[3], a[2])
    CX(q[5], a[4])
    CX(q[4], a[5])
    tick()
    CX(q[3], a[5])
    CX(q[5], a[2])
    tick()
    CX(q[3], a[4])
    CX(q[4], a[2])
    tick()
    CX(a[0], a[4])
    CX(a[1], a[5])
    CX(a[6], a[2])
    tick()
    CX(a[4], a[0])
    CX(a[5], a[1])
    CX(a[2], a[6])
    tick()
    CX(q[1], a[1])
    CX(q[6], a[6])
    tick()
    CX(q[1], a[0])
    CX(a[6], q[6])
    tick()
    CX(a[1], q[1])
    tick()
    CX(a[0], q[1])
    tick()
    if z == 1:
        Z(q[1])
    else:
        S_DAG(q[1])
    tick()
    CX(a[0], q[1])
    tick()
    CX(a[1], q[1])
    tick()
    CX(q[0], a[0])
    CX(a[3], a[1])
    tick()
    CX(a[0], q[0])
    CX(a[1], a[3])
    tick()
    # every check once, X and Z checks side by side
    a[0] = plus()
    a[1] = plus()
    a[2] = plus()
    a[4] = zero()
    a[5] = zero()
    q[2] = zero()
    a[6] = zero()
    tick()
    CX(a[0], a[4])
    CX(a[1], a[5])
    CX(a[3], q[2])
    CX(a[2], a[6])
    tick()
    CX(a[0], q[0])
    CX(a[4], q[5])
    CX(a[5], q[4])
    CX(q[2], a[3])
    CX(a[2], q[3])
    tick()
    CX(a[0], q[1])
    CX(a[4], q[3])
    CX(a[5], q[2])
    CX(a[2], q[4])
    tick()
    CX(a[1], q[1])
    CX(a[5], q[3])
    CX(a[2], q[5])
    CX(a[6], q[6])
    tick()
    CX(q[1], a[1])
    CX(q[3], a[5])
    CX(q[5], a[2])
    CX(q[6], a[6])
    tick()
    CX(q[0], a[0])
    CX(q[3], a[2])
    CX(q[5], a[4])
    CX(q[4], a[5])
    tick()
    CX(q[1], a[0])
    CX(q[3], a[4])
    CX(q[2], a[5])
    CX(q[4], a[2])
    tick()
    CX(a[0], a[4])
    CX(a[1], a[5])
    CX(a[2], a[6])
    tick()
    s[0] = measure(X(a[0]))
    s[1] = measure(X(a[1]))
    s[2] = measure(X(a[2]))
    s[3] = measure(Z(a[3]))
    s[4] = measure(Z(a[4]))
    s[5] = measure(Z(a[5]))
    s[6] = measure(Z(a[6]))
    ensures(
        q in Color(3),
        all(1 >> prod(Y(q[i]) for i in range(7)) for k in range(1) if z == 0),
        all(1 >> -prod(X(q[i]) for i in range(7)) for k in range(1) if z == 1),
        all(1 >> (-1) ** s[i] for i in range(7)),
    )
    return q, s


@program
def Bell():
    q = qubits()
    a = qubits()
    m = bits(5)
    # Bell pairs grow to a color code with one large check in X and three small ones in Z
    q[0] = plus()
    a[1] = plus()
    a[4] = plus()
    q[5] = plus()
    a[0] = plus()
    a[3] = zero()
    q[1] = zero()
    q[2] = zero()
    q[3] = zero()
    q[4] = zero()
    q[6] = zero()
    a[2] = zero()
    tick()
    CX(a[0], a[2])
    CX(a[1], a[3])
    CX(q[5], q[6])
    CX(a[4], q[3])
    tick()
    S_DAG(q[0])
    tick()
    CX(q[0], a[0])
    CX(a[1], q[1])
    CX(a[3], q[2])
    CX(q[5], a[2])
    CX(a[4], q[4])
    tick()
    CX(q[1], a[0])
    CX(q[3], a[2])
    CX(q[2], a[3])
    CX(q[4], a[4])
    tick()
    CX(a[0], q[0])
    CX(q[1], a[1])
    CX(a[2], q[5])
    tick()
    CX(a[0], q[1])
    CX(a[2], q[3])
    tick()
    CX(a[0], a[2])
    tick()
    m[0] = measure(Z(a[1]))
    m[1] = measure(Z(a[3]))
    m[2] = measure(Z(a[4]))
    m[3] = measure(Z(a[2]))
    m[4] = measure(X(a[0]))
    # for m[3] = 1 the paper flips q[0] and q[2], without an error. Here the signs of S[3] and S[4] say so
    ensures(
        q in Color(3)[...],
        1 >> (-1) ** m[4] * S[1](q),
        all(1 >> (-1) ** m[3] * S[i](q) for i in range(3, 5)),
        1 >> S[0](q),
        1 >> S[2](q),
        1 >> S[5](q),
        1 >> prod(Y(q[i]) for i in range(7)),
        all(1 >> (-1) ** m[i] for i in range(3)),
    )
    return q, m


@program
def Teleport():
    q = qubits()
    a = qubits()
    e = qubits()
    m = bits(8)
    n = bits(10)
    # the state begins on another small code, and goes over
    a[1] = plus()
    a[0] = plus()
    a[4] = plus()
    a[5] = plus()
    q[0] = zero()
    q[5] = zero()
    e[1] = zero()
    q[4] = zero()
    q[3] = zero()
    q[1] = zero()
    e[0] = zero()
    q[2] = zero()
    a[3] = zero()
    a[2] = zero()
    a[7] = zero()
    a[6] = zero()
    tick()
    CX(a[0], a[2])
    CX(a[1], a[3])
    CX(a[4], a[6])
    CX(a[5], a[7])
    tick()
    CX(a[0], q[1])
    CX(a[2], q[3])
    CX(a[3], q[2])
    CX(a[4], q[4])
    CX(a[5], e[0])
    CX(a[6], e[1])
    tick()
    CX(a[0], q[0])
    CX(a[2], q[5])
    CX(a[3], q[4])
    CX(a[4], q[3])
    CX(a[5], q[2])
    tick()
    CX(a[1], q[1])
    CX(a[3], q[3])
    CX(a[4], q[5])
    CX(a[5], q[4])
    CX(a[7], e[1])
    tick()
    CX(a[0], a[2])
    CX(a[1], a[3])
    CX(a[4], a[6])
    CX(a[5], a[7])
    tick()
    m[0] = measure(Z(a[3]))
    m[1] = measure(Z(a[2]))
    m[2] = measure(Z(a[7]))
    m[3] = measure(Z(a[6]))
    m[4] = measure(X(a[1]))
    m[5] = measure(X(a[0]))
    m[6] = measure(X(a[4]))
    m[7] = measure(X(a[5]))
    tick()
    a[1] = plus()
    a[0] = plus()
    a[4] = plus()
    a[5] = plus()
    a[6] = plus()
    q[6] = plus()
    a[3] = zero()
    a[2] = zero()
    a[7] = zero()
    tick()
    CX(a[0], a[2])
    CX(a[1], a[3])
    CX(a[4], q[3])
    CX(a[5], a[7])
    CX(a[6], e[1])
    tick()
    CX(a[1], q[1])
    CX(a[3], q[3])
    CX(a[4], q[5])
    CX(a[5], q[4])
    CX(q[6], a[6])
    CX(a[7], e[1])
    tick()
    CX(a[0], q[1])
    CX(a[2], q[3])
    CX(a[3], q[2])
    CX(a[4], q[4])
    CX(a[5], e[0])
    CX(e[1], a[6])
    tick()
    CX(a[0], q[0])
    CX(a[2], q[5])
    CX(a[3], q[4])
    CX(a[4], a[6])
    CX(a[5], q[2])
    tick()
    CX(a[0], a[2])
    CX(a[1], a[3])
    CX(a[5], a[7])
    CX(a[6], q[6])
    tick()
    S_DAG(e[0])
    tick()
    n[0] = measure(Z(a[7]))
    n[1] = measure(Z(a[2]))
    n[2] = measure(Z(a[3]))
    n[3] = measure(X(a[6]))
    n[4] = measure(X(a[4]))
    n[5] = measure(X(e[1]))
    n[6] = measure(X(e[0]))
    n[7] = measure(X(a[0]))
    n[8] = measure(X(a[1]))
    n[9] = measure(X(a[5]))
    ensures(
        q in Color(3)[...],
        1 >> (-1) ** n[8] * S[0](q),
        1 >> (-1) ** n[7] * S[1](q),
        1 >> (-1) ** n[4] * S[2](q),
        all(1 >> S[i](q) for i in range(3, 6)),
        1 >> (-1) ** (n[6] ^ n[7] ^ n[9]) * prod(Y(q[i]) for i in range(7)),
        all(1 >> (-1) ** m[i] for i in range(4)),
        all(1 >> (-1) ** n[i] for i in range(4)),
        1 >> (-1) ** n[5],
        1 >> (-1) ** (m[4] ^ n[8]),
        1 >> (-1) ** (m[5] ^ n[7]),
        1 >> (-1) ** (m[6] ^ n[4]),
        1 >> (-1) ** (m[7] ^ n[9]),
    )
    return q, m, n


@program
def Round(q: Color(3)[...]):
    a = qubits()
    s = bits(6)
    a[0] = plus()
    a[1] = plus()
    a[2] = plus()
    a[3] = zero()
    a[4] = zero()
    a[5] = zero()
    tick()
    CX(a[0], a[3])
    CX(a[1], a[4])
    CX(a[2], a[5])
    tick()
    CX(a[0], q[0])
    CX(a[3], q[5])
    CX(a[4], q[4])
    CX(a[2], q[3])
    tick()
    CX(a[0], q[1])
    CX(a[3], q[3])
    CX(a[4], q[2])
    CX(a[2], q[4])
    tick()
    CX(a[1], q[1])
    CX(a[4], q[3])
    CX(a[2], q[5])
    CX(a[5], q[6])
    tick()
    CX(q[0], a[0])
    CX(q[3], a[2])
    CX(q[5], a[3])
    CX(q[4], a[4])
    tick()
    CX(q[1], a[0])
    CX(q[3], a[3])
    CX(q[2], a[4])
    CX(q[4], a[2])
    tick()
    CX(q[1], a[1])
    CX(q[3], a[4])
    CX(q[5], a[2])
    CX(q[6], a[5])
    tick()
    CX(a[0], a[3])
    CX(a[1], a[4])
    CX(a[2], a[5])
    tick()
    s[1] = measure(X(a[0]))
    s[0] = measure(X(a[1]))
    s[2] = measure(X(a[2]))
    s[4] = measure(Z(a[3]))
    s[3] = measure(Z(a[4]))
    s[5] = measure(Z(a[5]))
    ensures(
        q in Color(3)[...],
        all(S[i](q) >> (-1) ** s[i] for i in range(6)),
        # the gates back to the ancillas change the signs of the checks in X
        S[1](q) >> S[0](q),
        S[0](q) * S[1](q) >> S[1](q),
        1 >> S[2](q),
        all(S[i](q) >> S[i](q) for i in range(3, 6)),
        S[0](q) * S[2](q) * prod(Y(q[i]) for i in range(7)) >> prod(Y(q[i]) for i in range(7)),
    )
    return q, s


@program
def Check(z: ℕ, q: Color(3)[...]):
    b = qubits()
    c = bits(7)
    # phase gates turn the logical operator into X on all seven qubits, which a tree of gates measures
    b[0] = plus()
    b[1] = plus()
    b[2] = plus()
    b[3] = plus()
    b[4] = plus()
    b[5] = plus()
    tick()
    for i in range(7):
        if z == 1:
            Z(q[i])
        else:
            S_DAG(q[i])
    tick()
    CX(b[0], q[0])
    CX(b[1], q[1])
    CX(b[2], q[3])
    CX(b[3], q[2])
    CX(b[4], q[5])
    CX(b[5], q[6])
    tick()
    CX(q[1], b[0])
    CX(q[3], b[3])
    CX(b[4], b[5])
    tick()
    CX(q[3], q[1])
    CX(b[4], q[4])
    tick()
    CX(q[3], b[4])
    tick()
    # the same way back
    c[0] = measure(X(q[3]))
    tick()
    q[3] = plus()
    tick()
    CX(q[3], b[4])
    tick()
    CX(q[3], q[1])
    CX(b[4], q[4])
    tick()
    CX(q[1], b[0])
    CX(q[3], b[3])
    CX(b[4], b[5])
    tick()
    CX(b[0], q[0])
    CX(b[1], q[1])
    CX(b[2], q[3])
    CX(b[3], q[2])
    CX(b[4], q[5])
    CX(b[5], q[6])
    tick()
    for i in range(7):
        if z == 1:
            Z(q[i])
        else:
            S(q[i])
    tick()
    c[1] = measure(X(b[0]))
    c[2] = measure(X(b[1]))
    c[3] = measure(X(b[2]))
    c[4] = measure(X(b[3]))
    c[5] = measure(X(b[4]))
    c[6] = measure(X(b[5]))
    ensures(
        q in Color(3)[...],
        all(prod(Y(q[i]) for i in range(7)) >> (-1) ** c[0] for k in range(1) if z == 0),
        all(-prod(X(q[i]) for i in range(7)) >> (-1) ** c[0] for k in range(1) if z == 1),
        all(
            prod(Y(q[i]) for i in range(7)) >> (-1) ** c[0] * prod(Y(q[i]) for i in range(7))
            for k in range(1)
            if z == 0
        ),
        all(
            -prod(X(q[i]) for i in range(7)) >> (-1) ** c[0] * -prod(X(q[i]) for i in range(7))
            for k in range(1)
            if z == 1
        ),
        all(S[i](q) >> (-1) ** c[0] * S[i](q) for i in range(3)),
        all(S[i](q) >> S[i](q) for i in range(3, 6)),
        1 >> (-1) ** (c[0] ^ c[3]),
        all(1 >> (-1) ** c[i] for i in range(1, 7) if i != 3),
    )
    return q, c


@program
def Cultivation(z: ℕ):
    q, s = Encode(z)
    tick()
    q, c = Check(z, q)
    ensures(
        q in Color(3),
        all(1 >> prod(Y(q[i]) for i in range(7)) for k in range(1) if z == 0),
        all(1 >> -prod(X(q[i]) for i in range(7)) for k in range(1) if z == 1),
        all(1 >> (-1) ** s[i] for i in range(7)),
        all(1 >> (-1) ** c[i] for i in range(7)),
    )
    return q, s, c


@program
def CultivationBell():
    q, m = Bell()
    tick()
    q, s = Round(q)
    tick()
    q, c = Check(0, q)
    ensures(
        q in Color(3)[...],
        1 >> prod(Y(q[i]) for i in range(7)),
        all(1 >> (-1) ** m[4] * S[i](q) for i in range(2)),
        1 >> S[2](q),
        all(1 >> (-1) ** m[3] * S[i](q) for i in range(3, 5)),
        1 >> S[5](q),
        all(1 >> (-1) ** m[i] for i in range(3)),
        1 >> (-1) ** s[0],
        1 >> (-1) ** (m[4] ^ s[1]),
        1 >> (-1) ** s[2],
        all(1 >> (-1) ** (m[3] ^ s[i]) for i in range(3, 5)),
        1 >> (-1) ** s[5],
        all(1 >> (-1) ** c[i] for i in range(7)),
    )
    return q, m, s, c


@program
def CultivationTeleport():
    q, m, n = Teleport()
    tick()
    q, s = Round(q)
    tick()
    q, c = Check(0, q)
    ensures(
        q in Color(3)[...],
        1 >> prod(Y(q[i]) for i in range(7)),
        1 >> (-1) ** (c[0] ^ s[1]) * S[0](q),
        1 >> (-1) ** (c[0] ^ s[0] ^ s[1]) * S[1](q),
        1 >> (-1) ** c[0] * S[2](q),
        all(1 >> S[i](q) for i in range(3, 6)),
        all(1 >> (-1) ** m[i] for i in range(4)),
        all(1 >> (-1) ** n[i] for i in range(4)),
        1 >> (-1) ** n[5],
        1 >> (-1) ** (m[4] ^ n[8]),
        1 >> (-1) ** (m[5] ^ n[7]),
        1 >> (-1) ** (m[6] ^ n[4]),
        1 >> (-1) ** (m[7] ^ n[9]),
        1 >> (-1) ** (n[8] ^ s[0]),
        1 >> (-1) ** (n[7] ^ s[1]),
        1 >> (-1) ** (n[4] ^ s[2]),
        all(1 >> (-1) ** s[i] for i in range(3, 6)),
        1 >> (-1) ** (n[4] ^ n[6] ^ n[7] ^ n[8] ^ n[9] ^ c[0]),
        1 >> (-1) ** (c[0] ^ c[3]),
        all(1 >> (-1) ** c[i] for i in range(1, 7) if i != 3),
    )
    return q, m, n, s, c


@program
def FinalChecks(q: Color(3)[...]):
    e = bits(6)
    for i in range(6):
        e[i] = measure(S[i](q))
    ensures(
        q in Color(3)[...],
        X̄(q) >> X̄(q),
        Z̄(q) >> Z̄(q),
        all(S[i](q) >> (-1) ** e[i] for i in range(6)),
    )
    return q, e


def _noise(p):
    return noise_of("2409.17595", "uniform")(p=p)


def _name(title, p):
    return f"{title}_{float(p)}".replace(".", "_")


def _kept(title, program, event, p):
    return Kept(_name(title, p), program, FinalChecks(), event, _noise(p), p)


def _rated(title, program, event, some, top, count):
    """One theorem for all p up to this one, and the published values from it."""
    published = {_name(title, p): Fraction(str(p)) for p in some}
    return Rated(
        title, program, FinalChecks(), event, _noise(top), top, published=published, count=count
    )


Y, X_MINUS = "Y" * 7, "−" + "X" * 7
WEAK, STRONG = (0.0005, 0.001, 0.002), (0.003, 0.005, 0.01)
ALONE = {
    (state, 0, 0, p): _kept(f"State{state}", Cultivation(z), event, Fraction(str(p)))
    for state, z, event, some in (
        ("S", 0, Y, (*WEAK, *STRONG)),
        ("Z", 1, X_MINUS, (*WEAK[1:], *STRONG)),
    )
    for p in some
} | {
    (0, name, 3, p): _kept(title, program(), Y, Fraction(str(p)))
    for name, title, program in (
        ("bell", "BellPairs", CultivationBell),
        ("teleport", "Teleportation", CultivationTeleport),
    )
    for p in WEAK
}
"""A theorem for each published number alone, by its labels: the state, or how it is brought in and the distance, and p. The curves below say the same, so these are only for the tests."""
CURVES = {
    ("S", 0, 0): _rated("StateS", Cultivation(0), Y, (*WEAK, *STRONG), Fraction(1, 100), 11),
    ("Z", 0, 0): _rated(
        "StateZ", Cultivation(1), X_MINUS, (*WEAK[1:], *STRONG), Fraction(1, 100), 11
    ),
    (0, "bell", 3): _rated("BellPairs", CultivationBell(), Y, WEAK, Fraction(1, 500), 6),
    (0, "teleport", 3): _rated(
        "Teleportation", CultivationTeleport(), Y, WEAK, Fraction(1, 500), 6
    ),
}
"""One theorem for each of the programs, for all p up to 1/100 or 1/500"""
ON_CURVES = {(*labels, float(p)): x for labels, of in CURVES.items() for p, x in of.points.items()}
"""The published values from them"""


def code(labels):
    return Color(3)


ABOUT = About(
    "2409.17595",
    code,
    {},
    ON_CURVES,
    labels=("state", "injection", "d", "p"),
    what="{n} rates of a Clifford state at distance 3",
    says="No decoder: only the shots with d = 0 count. Each theorem says how often this is, too. The six points of the state T are not among these numbers: "
    "the program has T gates there, and no theorem is about them yet.",
    decoders="none: only the shots with d = 0 count",
)

if __name__ == "__main__":
    main(ABOUT)
