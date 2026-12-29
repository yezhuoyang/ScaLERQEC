"""Rare failures of quantum error correction (Beverland, Carroll, Cross and Yoder 2025), table 2: how many sets of d/2 faults cannot be corrected.

For the toric code with bit flips the paper has d·binomial(d, d/2) such sets: 24 for d = 4 and 120 for d = 6. Two sets with d/2 flips and one syndrome
can flip another logical qubit, and a decoder has only one answer for them. The kernel of Lean finds these families and adds up how many sets are lost.

So `Fewest` has 24·p²·(1 − p)³⁰ ≤ ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴. The number of the paper is the first term of both ends: exactly so many sets of d/2
flips are lost by this decoder.

    python reproductions/p2511_15177.py          # the theorems, and whether they are proved
    python reproductions/p2511_15177.py folder   # writes a file with all layers for each of them
"""

import sys
from pathlib import Path

from whole import whole

from scalerqec import decoders
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round

Checks4, Checks6 = direct_round(Toric(4)), direct_round(Toric(6))
Fewest3, Fewest4 = decoders.fewest(3), decoders.fewest(4)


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


THEOREMS = {4: Toric4, 6: Toric6}


if __name__ == "__main__":
    for d, of in THEOREMS.items():
        if folder := sys.argv[1:]:
            to = Path(folder[0], f"Toric{d}.lean")
            to.parent.mkdir(exist_ok=True)
            to.write_text(whole(of, Toric(d)), encoding="utf-8", newline="\n")
        else:
            print(of, "\n")
