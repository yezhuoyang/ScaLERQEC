"""Both ends of the eleven rates of nine surface codes of distance 3, arXiv:2502.07150.

A memory of Z̄ with three rounds, and the noise of the paper. The paper decodes with PyMatching, and nobody has a proof about this
program. So the theorems are about every decoder whose set of edges is at most 1/20 heavier than a lightest one. `blossom` is proved to be one of
them, and PyMatching is tested to be one.

`CURVE` is one theorem for all p up to 1/130, with formulas in p as its ends, and ten of the published values are short theorems from it. The one for
p = 0.01 stands alone. `ALONE` has such a theorem for each value, and the tests compare: the ends of the curve are at most 0.3 % further out.

The paper prints 1 − ((1 + (1 − 2·ℙ[ c ≠ L ])^(1/3))/2)⁹, the rate at which any of nine codes fails in one round. The formula is a part of the theorem.
That rounds and codes are independent is an assumption of the paper.

    python reproductions/p2502_07150.py          # both ends of each number
    python reproductions/p2502_07150.py folder   # writes a file with all layers for each of them
"""

from fractions import Fraction

from about import About, main
from s2502_07150 import noise, surface_code

from scalerqec.claims.schemes.curved import Curved
from scalerqec.claims.schemes.near import Near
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


ALONE = {p: theorem(p) for p in VALUES}
"""A theorem for each published number alone, by the value of p."""
THEOREMS = {0.01: ALONE[0.01]}
"""The one that the curve below does not say, too"""
CURVE = Curved(
    "Surface3",
    surface_code(3),
    noise(Fraction(1, 1000)),
    Fraction(1, 1000),
    rounds=3,
    unit=15000,
    copies=9,
    delta=Fraction(1, 20),
    top=Fraction(1, 130),
    published={f"Surface3_{p}".replace(".", "_"): Fraction(str(p)) for p in VALUES[:-1]},
    terms=7,
)
ON_CURVES = {float(p): of for p, of in CURVE.points.items()}
"""The published values from the theorem for all p"""


def code(p):
    return Surface(3)


ABOUT = About(
    "2502.07150",
    code,
    THEOREMS,
    ON_CURVES,
    labels=("p",),
    what="{n} rates of nine surface codes of distance 3",
    says="The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/20 heavier than a lightest one. Blossom is "
    "proved to be one. For PyMatching this is tested for every pattern of detectors, not proved. That rounds and codes are independent is an assumption "
    "of the paper, and its formula is a part of the theorem.",
    decoders="every one at most 1/20 from a lightest set; for the paper's PyMatching this is tested, not proved",
)

if __name__ == "__main__":
    main(ABOUT)
