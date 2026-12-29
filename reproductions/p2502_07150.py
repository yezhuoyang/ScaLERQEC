"""Both ends of the eleven rates of nine surface codes of distance 3, arXiv:2502.07150.

A memory of Z̄ with three rounds, and the noise of the paper at one value of p. The paper decodes with PyMatching, and nobody has a proof about this
program. So the theorems are about every decoder whose set of edges is at most 1/20 heavier than a lightest one. `blossom` is proved to be one of
them, and PyMatching is tested to be one.

The paper prints 1 − ((1 + (1 − 2·ℙ[ c ≠ L ])^(1/3))/2)⁹, the rate at which any of nine codes fails in one round. The formula is a part of the theorem.
That rounds and codes are independent is an assumption of the paper.

    python reproductions/p2502_07150.py          # both ends of each number
    python reproductions/p2502_07150.py folder   # writes a file with all layers for each of them
"""

import sys
from fractions import Fraction
from pathlib import Path

from near import Near
from s2502_07150 import noise, surface_code
from whole import whole

from scalerqec.logicalq.library import Surface

VALUES = (0.0001, 0.0002, 0.0003, 0.0005, 0.00075, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01)


def theorem(p):
    x = Fraction(str(p))
    name = f"Surface3At{round(p * 10**5)}"  # p in units of 1/100000
    return Near(
        name,
        surface_code(3),
        noise(x),
        x,
        rounds=3,
        unit=15 * x.denominator,
        copies=9,
        delta=Fraction(1, 20),
    )


THEOREMS = {p: theorem(p) for p in VALUES}
"""The theorems by the value of p."""


def code(p):
    return Surface(3)


if __name__ == "__main__":
    for p, of in THEOREMS.items():
        low, high = map(float, of.printed)
        print(f"{of.name}: {low:.7e} ≤ {of.what} ≤ {high:.7e}")
        for folder in sys.argv[1:]:
            (Path(folder) / f"{of.name}.lean").write_text(
                whole(of, code(p)), encoding="utf-8", newline="\n"
            )
