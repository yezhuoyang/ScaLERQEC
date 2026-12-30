"""The error rate after the injection of a state, for d = 5 and 7 (arXiv:2604.21472).

Only the shots count in which no check of the two rounds fires. There is one theorem for each circuit, for every p ≤ 1/200, about every decoder whose set of edges weighs at
most 5/4 more than a lightest one. The published values of p are lines in it. The programs are those of p2604_21472.py, which has the theorems for d = 3.

For d = 3 four bits of d are left for the decoder, and Lean knows its answer to each of their values. Here 12 or 24 are left. So Lean counts exactly how one and two errors lead to
c ≠ L, and three errors or more only as shots that count. This is why the ends are 1.02 to 2.8 apart, less for smaller p.

    python reproductions/p2604_21472_rates.py          # both ends of each number
    python reproductions/p2604_21472_rates.py folder   # writes a file with all layers for each circuit
"""

from fractions import Fraction

from about import About, main
from p2604_21472 import Centered, discarded, injection, noise

from scalerqec.claims.schemes.kept_few import KeptFew
from scalerqec.logicalq.library import Surface

POINTS = Fraction(1, 1000), Fraction(1, 200)
CLOSE = Fraction(5, 4)
"""How much heavier than a lightest set the set of a decoder may be. PyMatching takes two edges with the same detectors for one, and for one value of d its set is 1.21 heavier."""


def _rate(place, state, d):
    trial, p = injection(place, state, d), max(POINTS)
    name = f"Rate{place.title()}{state}{d}"
    return KeptFew(
        name,
        trial,
        noise(d, p),
        p,
        rounds=2,
        unit=15 * p.denominator,
        delta=CLOSE,
        scale=10_000,
        top=p,
        published={f"{name}_{float(x)}".replace(".", "_"): x for x in POINTS},
        selected=len(discarded(trial.circuit(), d)),
        # with 7 numbers, Lean needs more than 8 GB for these two
        count=5 if (place, d) == ("corner", 7) else 7,
        halved=2 if (place, d) == ("middle", 7) else 0,
    )


CURVES = {
    (place, state, d): _rate(place, state, d)
    for d in (5, 7)
    for place in ("corner", "middle")
    for state in "ZX"
}
"""One theorem for each circuit, for every p ≤ 1/200"""
RATES = {(*labels, float(p)): x for labels, of in CURVES.items() for p, x in of.points.items()}
"""What they say about the published rates, by the labels of these numbers"""


def code(labels):
    return {"corner": Surface, "middle": Centered}[labels[0]](labels[2])


ABOUT = About(
    "2604.21472",
    code,
    {},
    RATES,
    labels=("place", "state", "d", "p"),
    items=("Injection with post-selection",),
    says="The error rates at distance 5 and 7 are about every p ≤ 1/200. Lean counts exactly how one and two errors lead to c ≠ L, and three or more only as shots that count. "
    "So the ends are 1.02 to 2.8 apart. PyMatching is tested for the values of d that one or two errors give, at both published p, not proved. Of the 16 published samples 7 are between the "
    "ends, and the others are outside by at most 1.2 standard deviations of the paper's own counts.",
    decoders="for the rates at distance 5 and 7 every one whose edges weigh at most 5/4 more than a lightest set",
)

if __name__ == "__main__":
    main(ABOUT)
