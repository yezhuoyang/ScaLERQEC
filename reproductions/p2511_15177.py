"""Rare failures of quantum error correction (Beverland, Carroll, Cross and Yoder 2025), toric codes with bit flips.

**Table 2**: how many sets of d/2 faults cannot be corrected. For the toric code with bit flips the paper has d·binomial(d, d/2) such sets: 24 for d = 4 and 120 for d = 6. Two sets with d/2 flips and one syndrome
can flip another logical qubit, and a decoder has only one answer for them. The kernel of Lean finds these families and adds up how many sets are lost.

So `Fewest` has 24·p²·(1 − p)³⁰ ≤ ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴. The number of the paper is the first term of both ends: exactly so many sets of d/2
flips are lost by this decoder.

**The rates P(p)** of the rotated toric code with d = 6. The theorems are about every decoder that answers with a set of the fewest flips, such as `Blossom`.
Several such sets can flip different logical operators, and the decoders differ there. So the ends are 20 to 31 % apart.

**The shares f(w)**: how likely a failure is, given exactly w flips. All sets with w flips are equally likely, so f(w) is a share of all sets, the same for
every p. `UT6` and `RT6` have these theorems, too, for every decoder that answers with a set of the fewest flips. Both are written as in the paper: Z errors
and X checks. The older theorems have X errors and Z checks, and the toric code is the same after this exchange.

**Every distance.** `ends_for_every_distance` has two ends for the toric code with any d ≥ 2, one for every decoder and one for every decoder that answers
with a set of the fewest flips. Lean has a proof of both for an open d. The upper one goes to 0 when d grows, for each p ≤ 0.0285.

    python reproductions/p2511_15177.py          # the theorems, and whether they are proved
    python reproductions/p2511_15177.py folder   # writes a file with all layers for each of them
"""

from fractions import Fraction
from math import comb, sqrt

from about import About, Said, main

from scalerqec import decoders
from scalerqec.claims.schemes.ties import Ties
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round


@code
def RotatedToric(d: ℕ):
    ensures(
        parameters(d**2, 2, d),
        X̄ == [prod(X[j] for j in range(d)), prod(X[d * i] for i in range(d))],
        Z̄ == [prod(Z[d * i] for i in range(d)), prod(Z[j] for j in range(d))],
        weight <= 4,
        CSS,
    )
    return [
        X[d * i + j]
        * X[d * i + (j + 1) % d]
        * X[d * ((i + 1) % d) + j]
        * X[d * ((i + 1) % d) + (j + 1) % d]
        for i in range(d)
        for j in range(d)
        if (i + j) % 2 == 0
    ] + [
        Z[d * i + j]
        * Z[d * i + (j + 1) % d]
        * Z[d * ((i + 1) % d) + j]
        * Z[d * ((i + 1) % d) + (j + 1) % d]
        for i in range(d)
        for j in range(d)
        if (i + j) % 2 == 1
    ]


Checks4, Checks6 = direct_round(Toric(4)), direct_round(Toric(6))
Checks = direct_round(RotatedToric(6), "RotatedToricChecks")
Fewest3, Fewest4 = decoders.fewest(3), decoders.fewest(4)
Fewest5, Fewest8 = decoders.fewest(5), decoders.fewest(8)
Blossom = decoders.blossom()


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


@noise
def PhaseFlip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {Z: p}, joint: nothing}


@theorem
def Toric4(p: ℝ, q: Toric(4)):
    requires(p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(2)))
    with Flip(p):
        q, s = Checks4(q)
    c = Fewest3(s)
    ensures(
        24 * p**2 * (1 - p) ** 30
        <= ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2)))
        <= 24 * p**2 + 960 * p**3 + 35960 * p**4
    )


@theorem
def Toric6(p: ℝ, q: Toric(6)):
    requires(p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(2)))
    with Flip(p):
        q, s = Checks6(q)
    c = Fewest4(s)
    ensures(
        120 * p**3 * (1 - p) ** 69
        <= ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2)))
        <= 120 * p**3 + 12600 * p**4 + 13991544 * p**5
    )


@theorem
def UT6(p: ℝ, q: Toric(6)):
    requires(p <= 1 / 2, all(X̄[i](q) == 1 for i in range(2)))
    with PhaseFlip(p):
        q, s = Checks6(q)
    c = Fewest5(s)
    ensures(
        120 * p**3 * (1 - p) ** 69 + 7920 * p**4 * (1 - p) ** 68 + 257400 * p**5 * (1 - p) ** 67
        <= ℙ(any(X̄[i](q) != (-1) ** c[i] for i in range(2)))
        <= 120 * p**3 * (1 - p) ** 69
        + 20700 * p**4 * (1 - p) ** 68
        + 1458792 * p**5 * (1 - p) ** 67
        + 156238908 * p**6
    )


@theorem
def RT6(p: ℝ, q: RotatedToric(6)):
    requires(p <= 1 / 2, all(X̄[i](q) == 1 for i in range(2)))
    with PhaseFlip(p):
        q, s = Checks(q)
    c = Fewest8(s)
    ensures(
        729 * p**3 * (1 - p) ** 33
        + 17010 * p**4 * (1 - p) ** 32
        + 185139 * p**5 * (1 - p) ** 31
        + 1224432 * p**6 * (1 - p) ** 30
        + 5864733 * p**7 * (1 - p) ** 29
        + 22276278 * p**8 * (1 - p) ** 28
        <= ℙ(any(X̄[i](q) != (-1) ** c[i] for i in range(2)))
        <= 873 * p**3 * (1 - p) ** 33
        + 24606 * p**4 * (1 - p) ** 32
        + 256239 * p**5 * (1 - p) ** 31
        + 1459644 * p**6 * (1 - p) ** 30
        + 6328377 * p**7 * (1 - p) ** 29
        + 23049234 * p**8 * (1 - p) ** 28
        + 94143280 * p**9
    )


@theorem
def Rotated6(p: ℝ, q: RotatedToric(6)):
    requires(p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(2)))
    with Flip(p):
        q, s = Checks(q)
    c = Blossom(s)
    ensures(ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2))) <= 1)


THEOREMS = {
    ("UT", 4, 0): Toric4,
    ("UT", 6, 0): Toric6,
    **{
        # the Z checks have the numbers 18 to 35, and the last one is the product of the others
        ("RT", 6, p): Ties(
            f"RotatedToric6_{str(p).replace('.', '_')}", Rotated6, Fraction(str(p)), 18, 17
        )
        for p in (0.002, 0.004, 0.01, 0.03, 0.08)
    },
}
"""The theorems by the labels of the published numbers: the code, the distance and p."""
MORE = {("UT", 6, "p"): UT6, ("RT", 6, "p"): RT6}
"""These two are about every p, and say something about f(w), too."""
RATES = {("UT", 6, p): ("UT", 6, "p") for p in (0.003, 0.004, 0.01)}
"""The published rates that a theorem about every p is for."""
SHARES = {
    **{("UT", 6, w): ("UT", 6, "p") for w in (3, 4, 5)},
    **{("RT", 6, w): ("RT", 6, "p") for w in (3, 4, 5, 8)},
}
"""The same for the published f(w), by the code, the distance and w. Both ends are `.proof.given[w]`."""


def code(labels):
    kind, d, _ = labels
    return Toric(d) if kind == "UT" else RotatedToric(d)


def ends_for_every_distance(d: int, p: float) -> tuple[float, float | None]:
    """Both ends of ℙ[ ∃ i, X̄[i](q) ≠ (−1)^c[i] ] for `Toric(d)` with `PhaseFlip(p)`, for d ≥ 2 and p ≤ 1/2.

    The lower one is for every decoder: `1 − ((1 + (1 − 2·F)^d)/2)²`, where F is the chance that more than half of d qubits have an error, and just half of
    them counts ½. The upper one is for every decoder that answers with a smallest set: `2·d/3·t^d/(1 − t)` with `t = 6·√(p·(1 − p))`. For p > 0.0285 there is
    none (`None`).
    """
    if d < 2 or not 0 <= p <= 1 / 2:
        raise ValueError("the theorems are about d ≥ 2 and 0 ≤ p ≤ 1/2")
    more = sum(
        (0.5 if 2 * k == d else 2 * k > d) * comb(d, k) * p**k * (1 - p) ** (d - k)
        for k in range(d + 1)
    )
    low = 1 - ((1 + (1 - 2 * more) ** d) / 2) ** 2
    t = 6 * sqrt(p * (1 - p))
    return low, 2 * d / 3 * t**d / (1 - t) if p <= 0.0285 else None


COUNTS = "Sets of d/2 faults that cannot be corrected"


def _labels(item, known):
    """The labels of the theorem about a published number."""
    if item == COUNTS:
        return None
    labels = known["code"], known["d"], known.get("p", 0)
    return RATES.get(labels, labels)


def _said(item, known):
    """What the theorems say about a count and about a share. Both are in the theorem about every p."""
    if "w" in known:
        of = ABOUT.theorem(SHARES.get((known["code"], known["d"], known["w"])))
        ends = of and of.of.proof.given.get(known["w"])  # nothing without a record of the code
        return Said(of, *ends, f"given that {known['w']} qubits are flipped") if ends else None
    if item == COUNTS and known["code"] == "UT":
        of = ABOUT.theorem(("UT", known["d"], 0))
        first = [next((k, c) for k, c in enumerate(end) if c) for end in of.ends]
        if first[0][0] == first[1][0] == known["d"] // 2:
            power = f"the first term of both ends, · p^{first[0][0]}"
            return Said(of, first[0][1], first[1][1], power)
    return None


ABOUT = About(
    "2511.15177",
    code,
    {**THEOREMS, **MORE},
    labels=_labels,
    said=_said,
    what="the counts 24 and 120, eight rates of the two tori with d = 6, and seven shares f(w) of the sets of w flips that fail",
    says="The rates and the shares are about every decoder that answers with a set of the fewest flips: so the paper defines a minimum-weight decoder. "
    "`Fewest` and `Blossom` are proved to be such. That PyMatching, which the paper uses, is one is not proved. Several smallest sets can flip different "
    "logical operators, and the paper does not say which one its decoder takes. So both ends are apart: by 21 to 31 % for P(p) of RT(6), and by up to a "
    "factor of 5.7 for f(5) of UT(6). f(3) of UT(6) is exactly 120/59640. This is the formula of the paper; the point in its figure is a sample, 12 % "
    "below, and its error bar contains the exact value. P(0.002) of RT(6) is a sample, too, 3 % above the upper end, and its own error is 13 %. In the "
    "theorems Toric4, Toric6 and RotatedToric6 X and Z are exchanged compared with the paper; the toric code is the same after this exchange.",
    decoders="every one with a set of the fewest flips; that the paper's is one is not proved",
    each=True,
)

if __name__ == "__main__":
    main(ABOUT)
