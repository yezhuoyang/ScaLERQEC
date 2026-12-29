"""The injection of a state into the rotated surface code, as in LightStim (arXiv:2604.21472), as Python functions with a specification.

One data qubit has the state, and it can be any state: X(a) ↦ X̄(q) and Z(a) ↦ Z̄(q). The others begin in |+⟩ or |0⟩, in two triangles for the
corner and in four for the middle. Two rounds follow. The checks that lie in one triangle are known at once, and all others are compared.

The paper has two states: a = |0⟩, where Z̄(q) is read at the end, and a = |+⟩, where X̄(q) is. Only the shots in which no detector of the two rounds fires count,
and the detectors of the last measurements go into the decoder.

Each theorem has both numbers for d = 3 and every p ≤ 1/50: how often a shot counts, and the rate of a wrong logical qubit among those that do. The paper decodes with
PyMatching. So they are about every decoder whose set of edges weighs at most 1 more than a lightest one. For d = 5 and d = 7 the theorems are only about how often a shot counts, and
there is no decoder.

    python reproductions/p2604_21472.py          # both ends of each number
    python reproductions/p2604_21472.py folder   # writes a file with all layers for each of them
"""

from fractions import Fraction
from functools import lru_cache

from about import About, main
from noises import noise_of

from scalerqec.claims.schemes.kept_range import KeptRange
from scalerqec.claims.schemes.near import NearKept
from scalerqec.claims.schemes.share import Share
from scalerqec.logicalq import *
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import Surface
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

PAPER = "2604.21472"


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


@code
def Centered(d: ℕ):
    # The checks of Surface(d). X̄ is in the row in the middle and Z̄ in the column in the middle.
    ensures(
        parameters(d**2, 1, d),
        X̄ == prod(X[d * (d - 1) // 2 + j] for j in range(d)),
        Z̄ == prod(Z[d * i + (d - 1) // 2] for i in range(d)),
        weight <= 4,
        CSS,
    )
    return [
        prod(X[d * i + j] for i in range(r - 1, r + 1) for j in range(c - 1, c + 1) if 0 <= j < d)
        for r in range(1, d)
        for c in range(d + 1)
        if (r + c) % 2 == 1
    ] + [
        prod(Z[d * i + j] for i in range(r - 1, r + 1) if 0 <= i < d for j in range(c - 1, c + 1))
        for r in range(d + 1)
        for c in range(1, d)
        if (r + c) % 2 == 0
    ]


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
        q in Centered(d)[...],
        X(a) >> X̄(q),
        Z(a) >> Z̄(q),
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


INJECTION = {
    (place, state): memory_program(SurfaceRound, state, name=f"Inject{state}", begin=begin)
    for place, begin in (("corner", Corner), ("middle", Middle))
    for state in "XZ"
}


@lru_cache(maxsize=24)
def injection_of(place, state, d):
    return INJECTION[place, state](d, 2)


def injection(place, state, d) -> Trial:
    """The block q is Surface(d), with one logical qubit, and two rounds. In the middle it has the code Centered(d): the same checks, and X̄ and Z̄ go through
    the qubit in the middle.

    With state = Z, the injected qubit begins in |0⟩. So q begins with Z̄(q) = 1, and L is the value of Z̄(q), from the results of all qubits in
    the basis Z. With state = X, it begins in |+⟩, so X̄(q) = 1, and L is the value of X̄(q), from results in the basis X. E is L ≠ 0 after the
    correction, among the shots in which no detector of the two rounds has fired.
    """
    return injection_of(place, state, d).trial(unproved=True)


def noise(d, p):
    """Every qubit of the code is depolarized once per round."""
    return noise_of(PAPER)(p=p, data=range(d * d))


def discarded(circuit, d):
    """The detectors of the two rounds. Each of them discards the shot."""
    return range(circuit.num_detectors - (d * d - 1) // 2)


def _given(place, state, p):
    """What both kinds of theorems need."""
    trial = injection(place, state, 3)
    count = len(discarded(trial.circuit(), 3))
    return dict(trial=trial, noise=noise(3, p), p=p, rounds=2, unit=15 * p.denominator), count


def _name(place, state, p):
    return f"{place.title()}{state}_{float(p)}".replace(".", "_")


CLOSE = 1
"""How much heavier than a lightest set the edges of a decoder may be. An edge weighs ln((1 − P)/P), so such a set is at most e times less likely."""
TOP = Fraction(1, 50)
"""The theorems are about all p up to this one."""


def _alone(place, state, p):
    given, count = _given(place, state, p)
    return NearKept(_name(place, state, p), **given, delta=Fraction(CLOSE), first=count)


def _curve(place, state):
    """One theorem for all p up to `TOP`, and the published values from it."""
    given, count = _given(place, state, max(POINTS))
    published = {_name(place, state, p): p for p in POINTS}
    return KeptRange(
        f"{place.title()}{state}",
        **given,
        delta=Fraction(CLOSE),
        top=TOP,
        published=published,
        selected=count,
    )


POINTS = Fraction(1, 1000), Fraction(1, 200)
INJECTED = {
    (place, state, 3): _curve(place, state) for place in ("corner", "middle") for state in "ZX"
}
"""Both numbers for d = 3 and every p ≤ 1/50, for every decoder that is close to a lightest set of edges"""
ON_CURVES = {
    (*labels, float(p)): x for labels, of in INJECTED.items() for p, x in of.points.items()
}
"""The published values from them, by the labels of the published numbers"""
ALONE = {(*labels, float(p)): _alone(*labels[:2], p) for labels in INJECTED for p in POINTS}
"""A theorem for each published value alone. The four curves say the same, so these are only for the tests."""


def _share(place, state, d):
    p = max(POINTS)
    return Share(
        f"{place.title()}{state}{d}",
        injection(place, state, d),
        noise(d, p),
        p,
        rounds=2,
        unit=15 * p.denominator,
        published=POINTS,
    )


CURVES = {
    (place, state, d): _share(place, state, d)
    for d in (5, 7)
    for place in ("corner", "middle")
    for state in "ZX"
}
"""For larger patches only how often a shot counts, for every p ≤ 1/200. No decoder is needed for this number."""
SHARES = {(*labels, float(p)): of.points[p] for labels, of in CURVES.items() for p in POINTS}
"""The theorems by the labels of the published numbers."""


def code(labels):
    return {"corner": Surface, "middle": Centered}[labels[0]](labels[2])


ABOUT = About(
    "2604.21472",
    code,
    {},
    ON_CURVES,
    labels=("place", "state", "d", "p"),
    what="{n} numbers of injected states and of a memory, all at distance 3",
    says="Only the shots in which no check of the two rounds fires count. Each theorem is about every p ≤ 1/50, and has both numbers: how many shots these are, "
    "and their error rate. The paper decodes with PyMatching. The theorems are about every decoder that finds, for these shots, a set of edges that weighs at most 1 more than a "
    "lightest one. Blossom is proved to be one. For PyMatching this is tested for each of the 16 patterns that are left, not proved. The 16 published "
    "numbers are samples. They lie outside of the ends, because these are narrow: by at most 2.1 standard deviations of the paper's own counts, and 9 of "
    "the 16 by less than one.",
    decoders="every one whose edges weigh at most 1 more than a lightest set; for the paper's PyMatching this is tested, not proved",
)

if __name__ == "__main__":
    main(ABOUT)
