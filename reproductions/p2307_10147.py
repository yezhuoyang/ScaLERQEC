"""Both ends of ℙ[ c ≠ L ] for the 3 × 3 surface code of "Tangling schedules", arXiv:2307.10147, with two rounds and p = 0.001.

The paper's basis X is the memory of Z̄ here, and its basis Z the memory of X̄. It decodes with PyMatching, and nobody has a proof about this program.
So the theorems are about every decoder whose set of edges is at most 1/100 heavier than a lightest one. `blossom` is proved to be one of them, and
PyMatching is tested to be one: for each of the 65,536 patterns of detectors.

    python reproductions/p2307_10147.py          # both ends of each number
    python reproductions/p2307_10147.py folder   # writes a file with all layers for each of them
"""

import sys
from fractions import Fraction
from pathlib import Path

from s2307_10147 import default, noise

from scalerqec.claims.schemes.near import Near
from scalerqec.claims.schemes.whole import whole
from scalerqec.logicalq.library import SurfaceRectangle

P = Fraction(1, 1000)
THEOREMS = {
    ("X", 3, 3): Near("Memory33Z", default("X", 3, 3), noise(P), P, rounds=2, unit=30_000),
    ("Z", 3, 3): Near("Memory33X", default("Z", 3, 3), noise(P), P, rounds=2, unit=30_000),
}
"""The theorems by the labels of the published numbers: the basis of the paper, the height and the width of the patch."""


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
