"""How often a shot counts after the injection of a state, for d = 5 and 7 (arXiv:2604.21472).

A shot counts if no check of the two rounds fires. This is about the circuit and its noise alone, so there is no decoder. There is one theorem for each circuit, for every
p ≤ 1/200, and the published values of p are lines in it. The programs are those of p2604_21472.py, which has the theorems for d = 3.

    python reproductions/p2604_21472_shares.py          # both ends of each number
    python reproductions/p2604_21472_shares.py folder   # writes a file with all layers for each circuit
"""

from fractions import Fraction

from about import About, main
from p2604_21472 import Centered, injection, noise

from scalerqec.claims.schemes.share import Share
from scalerqec.logicalq.library import Surface

POINTS = Fraction(1, 1000), Fraction(1, 200)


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
        # with 7 numbers, Lean needs more than 8 GB for these two
        several=5 if (place, d) == ("corner", 7) else 7,
    )


CURVES = {
    (place, state, d): _share(place, state, d)
    for d in (5, 7)
    for place in ("corner", "middle")
    for state in "ZX"
}
"""One theorem for each circuit, for every p ≤ 1/200"""
SHARES = {(*labels, float(p)): of.points[p] for labels, of in CURVES.items() for p in POINTS}
"""What they say about the published shares, by the labels of these numbers"""


def code(labels):
    return {"corner": Surface, "middle": Centered}[labels[0]](labels[2])


ABOUT = About(
    "2604.21472",
    code,
    {},
    SHARES,
    labels=("place", "state", "d", "p"),
    items=("Injection, share of the shots that are kept",),
    says="For distance 5 and 7 the theorems are about how often a shot counts, for every p ≤ 1/200. This number needs no decoder.",
    decoders="for the shares at distance 5 and 7 none",
)

if __name__ == "__main__":
    main(ABOUT)
