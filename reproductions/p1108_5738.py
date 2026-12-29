"""Triangular color codes on squares and octagons (Landahl, Anderson and Rice 2011), section IV A: the three polynomials are proved.

The syndrome is perfect, and each data qubit flips with probability p. The integer program of the paper returns a smallest set of flips with
this syndrome, and that is what `Fewest` promises. The paper prints how likely another logical value is, as a sum over the sizes of all sets of flips: 48
coefficients for d = 3, 5 and 7, in the order below.

Each layer has a proof: the code (⟦n, 1, d⟧, X̄ and Z̄), the program that measures all checks, the noise, the decoder as a program, and the
rate. `whole.py` writes them into one file for Lean, with the theorem that they are about the same code.

    python reproductions/p1108_5738.py          # the theorems, and whether they are proved
    python reproductions/p1108_5738.py folder   # writes folder/Whole3.lean, Whole5.lean and Whole7.lean
"""

import sys
from pathlib import Path

from s1108_5738 import SQUARE_OCTAGON as SquareOctagon
from s1108_5738 import checks_of

from scalerqec import decoders
from scalerqec.claims.schemes.whole import whole
from scalerqec.logicalq import *

Checks3, Checks5, Checks7 = checks_of(3), checks_of(5), checks_of(7)
Fewest = decoders.fewest(6)  # a syndrome of the code with d = 7 needs at most 6 flips


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


@theorem
def Perfect3(p: ℝ, q: SquareOctagon(3)):
    requires(p <= 1 / 2, Z̄(q) == 1)
    with Flip(p):
        q, s = Checks3(q)
    c = Fewest(s)
    ensures(
        ℙ(Z̄(q) != (-1) ** c)
        == p**7
        + 7 * p**6 * (1 - p)
        + 28 * p**4 * (1 - p) ** 3
        + 7 * p**3 * (1 - p) ** 4
        + 21 * p**2 * (1 - p) ** 5
    )


@theorem
def Perfect5(p: ℝ, q: SquareOctagon(5)):
    requires(p <= 1 / 2, Z̄(q) == 1)
    with Flip(p):
        q, s = Checks5(q)
    c = Fewest(s)
    ensures(
        ℙ(Z̄(q) != (-1) ** c)
        == p**17
        + 17 * p**16 * (1 - p)
        + 136 * p**15 * (1 - p) ** 2
        + 348 * p**14 * (1 - p) ** 3
        + 725 * p**13 * (1 - p) ** 4
        + 3861 * p**12 * (1 - p) ** 5
        + 4764 * p**11 * (1 - p) ** 6
        + 12136 * p**10 * (1 - p) ** 7
        + 9747 * p**9 * (1 - p) ** 8
        + 14563 * p**8 * (1 - p) ** 9
        + 7312 * p**7 * (1 - p) ** 10
        + 7612 * p**6 * (1 - p) ** 11
        + 2327 * p**5 * (1 - p) ** 12
        + 1655 * p**4 * (1 - p) ** 13
        + 332 * p**3 * (1 - p) ** 14
    )


@theorem
def Perfect7(p: ℝ, q: SquareOctagon(7)):
    requires(p <= 1 / 2, Z̄(q) == 1)
    with Flip(p):
        q, s = Checks7(q)
    c = Fewest(s)
    ensures(
        ℙ(Z̄(q) != (-1) ** c)
        == p**31
        + 31 * p**30 * (1 - p)
        + 465 * p**29 * (1 - p) ** 2
        + 4495 * p**28 * (1 - p) ** 3
        + 25658 * p**27 * (1 - p) ** 4
        + 96790 * p**26 * (1 - p) ** 5
        + 344858 * p**25 * (1 - p) ** 6
        + 1288630 * p**24 * (1 - p) ** 7
        + 3742943 * p**23 * (1 - p) ** 8
        + 10488241 * p**22 * (1 - p) ** 9
        + 21436239 * p**21 * (1 - p) ** 10
        + 44259329 * p**20 * (1 - p) ** 11
        + 67781868 * p**19 * (1 - p) ** 12
        + 106951476 * p**18 * (1 - p) ** 13
        + 127137964 * p**17 * (1 - p) ** 14
        + 155845748 * p**16 * (1 - p) ** 15
        + 144694447 * p**15 * (1 - p) ** 16
        + 138044561 * p**14 * (1 - p) ** 17
        + 99301599 * p**13 * (1 - p) ** 18
        + 73338657 * p**12 * (1 - p) ** 19
        + 40412986 * p**11 * (1 - p) ** 20
        + 22915926 * p**10 * (1 - p) ** 21
        + 9671834 * p**9 * (1 - p) ** 22
        + 4145782 * p**8 * (1 - p) ** 23
        + 1340945 * p**7 * (1 - p) ** 24
        + 391423 * p**6 * (1 - p) ** 25
        + 73121 * p**5 * (1 - p) ** 26
        + 5807 * p**4 * (1 - p) ** 27
    )


THEOREMS = {3: Perfect3, 5: Perfect5, 7: Perfect7}


if __name__ == "__main__":
    for d, of in THEOREMS.items():
        if folder := sys.argv[1:]:
            to = Path(folder[0], f"Whole{d}.lean")
            to.parent.mkdir(exist_ok=True)
            to.write_text(whole(of, SquareOctagon(d)), encoding="utf-8", newline="\n")
        else:
            print(of, "\n")
