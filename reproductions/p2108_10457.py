"""Both ends of ℙ[ c ≠ L ] for the surface code of "A fault-tolerant honeycomb memory", arXiv:2108.10457, with d = 3, nine rounds and the noise SI1000.

SI1000 has an error with 5·p before a measurement, 2·p after a reset and p/10 at an idle qubit. The paper decodes with its own minimum-weight matching program, without correlations
(in its data 'internal'), which is not public. So the theorems are about every decoder whose set of edges is at most 1/100 heavier than a lightest one, and PyMatching is tested in its place.

40 detectors count for L. These are too many for a sum over all patterns, so both ends are from chains of errors, see `certified.py`. The paper gives the rate for three of the nine
rounds, (1 − (1 − 2·ℙ[ c ≠ L ])^(1/3))/2, and each theorem has both ends of this number, too.

    python reproductions/p2108_10457.py          # both ends of each number
    python reproductions/p2108_10457.py folder   # writes a file with all layers for each of them, and needs the extra "proofs"
"""

from fractions import Fraction

from about import About, main
from noises import noise_of
from s2108_10457 import surface

from scalerqec.claims.schemes.certified import SCALE, Certified
from scalerqec.logicalq.library import Surface

NOISE = "SI1000"
ENDS = {
    ("X", 0.0003): ("0.0009275", "0.001178", 0),
    ("Z", 0.0003): ("0.0009054", "0.001156", 0),
    ("X", 0.002): ("0.01978", "0.06178", 20),
    ("Z", 0.002): ("0.02269", "0.06039", 20),
}
"""Both ends by the basis and p, and the largest number of detectors in a region of the lower end. With 0 the lower end is from pairs of sets of errors."""


def _theorem(basis: str, p: float) -> Certified:
    x, (low, high, most) = Fraction(str(p)), ENDS[basis, p]
    return Certified(
        name=f"Surface{basis}_{str(p).replace('.', '_')}",
        trial=surface(NOISE, 3, basis),
        noise=noise_of("2108.10457", NOISE)(p=x),
        p=x,
        rounds=9,
        cells=3,
        copies=1,
        unit=1,
        scale=SCALE,
        most=most,
    ).set_up((low, high))


THEOREMS = {(NOISE, 3, *labels): _theorem(*labels) for labels in ENDS}
"""The theorems by the labels of the published numbers: the noise, the distance, the basis and p."""

SAYS = (
    "The paper decodes with its own minimum-weight matching program, without correlations, which is not public. Each theorem is about every decoder whose set of edges is at most "
    "1/100 heavier than a lightest one. Blossom is proved to be one. For PyMatching, in place of the paper's program, this is tested, not proved: for samples of patterns. The upper end adds up chains of errors. The lower end holds for every decoder that gets the checks of the kind of L."
)
"""What a page says below the theorems."""

ABOUT = About(
    "2108.10457",
    lambda labels: Surface(labels[1]),
    THEOREMS,
    labels=("noise", "d", "basis", "p"),
    items=("Surface code, SD6 and SI1000, matching",),
    what="{n} rates of the surface code with d = 3, nine rounds and the noise SI1000",
    says=SAYS,
    decoders="every one at most 1/100 from a lightest set; the paper's own matching program is not public, and for PyMatching in its place this is tested, not proved",
)

if __name__ == "__main__":
    main(ABOUT)
