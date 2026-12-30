"""Six rounds of the bicycle code [[72,12,6]] with noise at every operation, as in Gong, Cammerer and Renes 2024 (arXiv:2403.18901): a lower end for every decoder.

    ℙ[ ∃ i ∈ {0..11}, c[i] ≠ L[i] ] ≥ 58968·p³ − 4710000·p⁴ − 359000000·p⁵ − 9410000000·p⁶   for 0 ≤ p ≤ 1/100

for every decoder that reads the 252 bits of the Z checks. L[i] is the measured value of Z̄[i], and c[i] the answer of the decoder. This is the rate of all six rounds. Hillmann et al.
2025 (arXiv:2406.18655) have the same circuit with other decoders, see p2406_18655.py.

The article says that all idle qubits have noise. The authors' program has one idle error for each data qubit and round, and none for the right block in the last round; their notebook says that only one is implemented
(https://github.com/gongaa/SlidingWindowDecoder/blob/0e088feb22c0543ecc6e8c33faba6e28c4483147/IBM.ipynb). The proved end is about this program.

There is no upper end for the decoders of the papers, so no number is reproduced by this.

    python reproductions/p2403_18901.py          # the lower end at each published p
    python reproductions/p2403_18901.py folder   # finds the 7,200 families of sets of three errors, and writes the file for Lean
"""

from fractions import Fraction

from about import About, main
from s2406_18655 import bicycle_program, idle_once

from scalerqec.claims import least_rate

CODE, ROUNDS = 72, 6
LEAST = least_rate(
    bicycle_program(CODE)(ROUNDS),
    lambda p: idle_once(CODE, p),
    at=["3/5000", "1/1250", "1/1000", "3/2000", "1/500"],
    terms=(58968, 4710000, 359000000, 9410000000),
).by
"""The theorem. The search finds the same terms, and they stand here so that nothing is searched when only the statement is needed."""
SAYS = (
    "The paper decodes with {}, and there is no promise yet that gives an upper end for it. The theorem is about every decoder that reads the results of the Z checks, so there is only a lower end. "
    "The noise is that of the program of arXiv:2403.18901: one idle error on each data qubit in a round, and none on the right block in the last round. The article{} says that all "
    "idle qubits have noise."
)


def labels(_, known):
    return known.get("code"), known.get("rounds"), Fraction(str(known.get("p", 0)))


def about(paper, items, *words) -> About:
    """The same theorem for the numbers of a paper."""
    return About(
        paper,
        lambda _: LEAST.code,
        {},
        {(CODE, ROUNDS, p): one for p, one in LEAST.points.items()},
        labels=labels,
        items=items,
        what="{n} rates of [[72,12,6]]",
        says=SAYS.format(*words),
        decoders="every decoder that reads d",
    )


ABOUT = about(
    "2403.18901",
    ("Circuit noise, all rounds at once", "Circuit noise, sliding windows"),
    "BP+OSD, for all rounds at once and in windows",
    "",
)

if __name__ == "__main__":
    main(ABOUT)
