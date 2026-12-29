"""Both ends of ℙ[ c ≠ L ] for the rotated surface codes of "Tangling schedules", arXiv:2307.10147, with two rounds and p = 0.001.

The paper's basis X is the memory of Z̄ here, and its basis Z the memory of X̄. It decodes with PyMatching, and nobody has a proof about this program.
So the theorems are about every decoder whose set of edges is at most 1/100 heavier than a lightest one. `blossom` is proved to be one of them, and
PyMatching is tested to be one: for each of the 65,536 patterns of detectors of the 3 × 3 patch, and for samples of patterns of the larger ones.

For four patches Lean adds up all patterns of detectors, and the ends are close to each other. For the others both ends come from tables about chains of
errors, see `walked.py`.

    python reproductions/p2307_10147.py          # both ends of each number
    python reproductions/p2307_10147.py folder   # writes a file with all layers for each of them, and needs the extra "proofs"
"""

import sys
from fractions import Fraction
from pathlib import Path

from s2307_10147 import default, noise

from scalerqec.claims.schemes.near import Near
from scalerqec.claims.schemes.walked import Walked
from scalerqec.claims.schemes.whole import whole
from scalerqec.logicalq.library import SurfaceRectangle

P = Fraction(1, 1000)
SUMS = [("X", 3, 3), ("Z", 3, 3), ("Z", 5, 3), ("X", 3, 5)]
"""The patches with a sum over all patterns of detectors: the basis of the paper, the height and the width."""
ENDS = {
    ("X", 5, 3): ("0.00000455834788", "0.000011298"),
    ("Z", 3, 5): ("0.00000466421784", "0.000011331"),
    ("X", 5, 5): ("0.0000102713543", "0.000031079"),
    ("Z", 5, 5): ("0.0000104033606", "0.000031383"),
    ("X", 3, 7): ("0.000644629617", "0.001274"),
    ("Z", 7, 3): ("0.000648683897", "0.0012943"),
    ("X", 7, 3): ("0.0000000877537686", "0.00000031564"),
    ("Z", 3, 7): ("0.0000000902144421", "0.00000032161"),
    ("X", 7, 7): ("0.000000389070422", "0.0000021169"),
    ("Z", 7, 7): ("0.000000392909484", "0.0000021302"),
}
"""The other ones, with both ends from tables."""


def _theorem(basis, h, w) -> Near:
    given = dict(
        name=f"Memory{w}{h}{'Z' if basis == 'X' else 'X'}",
        trial=default(basis, h, w),
        noise=noise(P),
        p=P,
        rounds=2,
        unit=30_000,
        # for 3 × 3 the whole numbers of `Blossom` are 100·ln((1 − P)/P), and for a larger patch this is too coarse
        scale=10_000 if h * w > 9 else 0,
    )
    ends = ENDS.get((basis, h, w))
    return Walked(**given, ends=ends) if ends else Near(**given)


THEOREMS = {labels: _theorem(*labels) for labels in [*SUMS, *ENDS]}
"""The theorems by the labels of the published numbers: the basis of the paper, the height and the width of the patch."""


SAYS = (
    "The paper decodes with PyMatching. Each theorem is about every decoder whose set of edges is at most 1/100 heavier than a lightest one. Blossom is proved to be "
    "one. For PyMatching this is tested, not proved: for all patterns of the 3 × 3 patches, and for samples of patterns of the others. The published numbers are samples. "
    "For the four patches 3 × 3, Z 5 × 3 and X 3 × 5 Lean adds up all patterns of detectors, so the ends are close to each other, and the samples lie a little outside: 0.3 "
    "and 0.4 % below, and 0.09 and 0.05 % above. Their own error is 14 to 17 %, if the paper took the P^−1.5 shots that it names as the least. For the other patches "
    "the ends are a factor of 2 to 3.6 apart, and the samples lie between them. The lower end holds for every decoder. The two 7 × 7 patches have no theorem yet. In "
    "these theorems X and Z are exchanged compared with the paper: its basis X is the memory of Z̄ here, and its basis Z the memory of X̄. After this exchange every error "
    "flips the same detectors with the same probability as in the circuits of the authors. This is tested for the ten patches whose circuits we have: all but 5 × 5."
)
"""What a page says below the theorems."""


def code(labels):
    _, h, w = labels
    return SurfaceRectangle(w, h)


if __name__ == "__main__":
    for labels, of in THEOREMS.items():
        print(f"{of.name}: {float(of.low):.7e} ≤ ℙ[ c ≠ L ] ≤ {float(of.high):.7e}")
        for folder in sys.argv[1:]:
            (Path(folder) / f"{of.name}.lean").write_text(
                whole(of, code(labels)), encoding="utf-8", newline="\n"
            )
