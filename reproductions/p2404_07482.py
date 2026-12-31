"""Both ends of three logical error rates of the triangular color code under bit flips, arXiv:2404.07482 (concatenated matching).

The decoder of the paper matches twice for each color and takes the lightest result. Here it is a program in DecoderIR with a derivation in Hoare logic. The paper
does not say which one of several lightest sets it takes, so the theorems are about every decoder with this promise.

    python reproductions/p2404_07482.py          # both ends of each number
    python reproductions/p2404_07482.py folder   # writes a file with all layers for each of them

Lean checks such a file in verified/prob, after `lake build LogicalQ`:

    lake env lean -M 6000 folder/ColorFlips3.lean
"""

from fractions import Fraction

from about import About, main

from scalerqec.claims.schemes.colored import Colored
from scalerqec.logicalq.library import Color

THEOREMS = {
    (3, 0.08): Colored("ColorFlips3", 3, Fraction(8, 100)),
    (5, 0.02): Colored("ColorFlips5Low", 5, Fraction(2, 100)),
    (5, 0.05): Colored("ColorFlips5High", 5, Fraction(5, 100)),
}
"""The theorems by the labels of the published numbers: the distance and p."""
SAYS = (
    "The flips occur twice, as in the authors' program: before the round and before the last measurement. The text of the paper describes one round. The three published "
    "numbers are samples, 0.08, 0.3 and 0.13 % below the lower ends, and their own 99 % intervals are ±0.5, ±3.8 and ±3.8 %. For d = 3 the number can be derived by hand: "
    "if one round fails with the probability r = 0.09204288, one of the two fails, and not both, with 2·r·(1 − r) = 0.16714198. On each lattice all sets of one size "
    "are equally likely, so the lightest sets of the paper are the smallest ones: this is proved. The paper does not say how ties are broken, so the ends are for every way "
    "to break them. That algorithm 1 of the paper with PyMatching is such a decoder is tested for every d, not proved."
)
"""What a page says below the theorems."""


def code(labels):
    return Color(labels[0])


ABOUT = About(
    "2404.07482",
    code,
    THEOREMS,
    labels=("d", "p"),
    items=("Bit flips",),
    what="{n} rates of the color codes with d = 3 and 5 under bit flips",
    says=SAYS,
    decoders="every one that answers by smallest sets on each lattice; for the paper's decoder, which runs PyMatching on each lattice, this is tested, not proved",
    each=True,
)

if __name__ == "__main__":
    main(ABOUT)
