"""Rare failures of quantum error correction (Beverland, Carroll, Cross and Yoder 2025), toric codes with bit flips.

**Table 2**: how many sets of d/2 faults cannot be corrected. For the toric code with bit flips the paper has d·binomial(d, d/2) such sets: 24 for d = 4 and 120 for d = 6. Two sets with d/2 flips and one syndrome
can flip another logical qubit, and a decoder has only one answer for them. The kernel of Lean finds these families and adds up how many sets are lost.

So `Fewest` has 24·p²·(1 − p)³⁰ ≤ ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴. The number of the paper is the first term of both ends: exactly so many sets of d/2
flips are lost by this decoder.

**The rates P(p)** of the rotated toric code with d = 6. The theorems are about every decoder that answers with a set of the fewest flips, such as `Blossom`.
Several such sets can flip different logical operators, and the decoders differ there. So the ends are 20 to 31 % apart.

    python reproductions/p2511_15177.py          # the theorems, and whether they are proved
    python reproductions/p2511_15177.py folder   # writes a file with all layers for each of them
"""

import sys
from fractions import Fraction
from pathlib import Path

from ties import Ties
from whole import whole

from scalerqec import decoders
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
Blossom = decoders.blossom()


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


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


def code(labels):
    kind, d, _ = labels
    return Toric(d) if kind == "UT" else RotatedToric(d)


if __name__ == "__main__":
    for labels, of in THEOREMS.items():
        print(of.spec, "\n")
        if folder := sys.argv[1:]:
            to = Path(folder[0], f"{of.name}.lean")
            to.parent.mkdir(exist_ok=True)
            to.write_text(whole(of, code(labels)), encoding="utf-8", newline="\n")
