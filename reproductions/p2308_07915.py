"""Six syndrome cycles of the bicycle code [[72,12,6]] of Bravyi et al. 2024 (arXiv:2308.07915): a lower end of the error rate for every decoder.

    ℙ[ ∃ i ∈ {0..11}, X̄[i](q) ≠ (−1)^c[i] ] ≥ 113334·p³ − 11000000·p⁴ − 1380000000·p⁵ − 36200000000·p⁶   for 0 ≤ p ≤ 1/100

for every decoder that reads the 252 bits of the X checks, where c[i] is its answer for X̄[i]. The paper has BP+OSD, and there is no promise yet that gives an upper end for it. It decodes both
kinds of errors separately, so its answer for X̄ is such a function of these bits.

A shot of the paper fails if one of the operators X̄[i] or Z̄[i] has another sign. This happens at least as often as the event of the theorem, which is about X̄ alone. The paper
prints 1 − (1 − P)^(1/6), the rate of one cycle, and the second statement for each published p is in this unit.

There is no upper end, so no number is reproduced by this.

    python reproductions/p2308_07915.py          # the lower end at each published p
    python reproductions/p2308_07915.py folder   # finds the 10,728 families of sets of three errors, and writes the file for Lean
"""

from fractions import Fraction

from about import About, main
from noises import noise_of
from s2308_07915 import PAPER, cycle

from scalerqec.claims import least_rate

CODE, CYCLES = "[[72,12,6]]", 6
LEAST = least_rate(
    cycle(CODE).memory(CYCLES, "X", detectors="X", unproved=True),
    noise_of(PAPER),
    at=["1/2000", "1/1000", "1/500"],
    each=True,
    terms=(113334, 11000000, 1380000000, 36200000000),
).by
"""The theorem. The search finds the same terms, and they stand here so that nothing is searched when only the statement is needed."""


def labels(_, known):
    return known.get("code"), known.get("cycles"), Fraction(str(known.get("p", 0)))


ABOUT = About(
    PAPER,
    lambda _: LEAST.code,
    {},
    {(CODE, CYCLES, p): one for p, one in LEAST.points.items()},
    labels=labels,
    what="{n} rates of [[72,12,6]]",
    says=(
        "The paper decodes with BP+OSD, and there is no promise yet that gives an upper end for it. The theorem is about every decoder that reads the results of the X checks, so there is only a lower end. It "
        "counts a shot if the decoder has another sign than the state for one of X̄[0], …, X̄[11]; the paper also counts those of Z̄[i], and this can only make the rate larger."
    ),
    decoders="every decoder that reads d",
)

if __name__ == "__main__":
    main(ABOUT)
