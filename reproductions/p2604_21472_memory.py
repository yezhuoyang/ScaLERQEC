"""Both ends of the memory of LightStim, arXiv:2604.21472: the surface code that is not rotated, with d = 3 and noise at every operation.

The code has 13 qubits, and three rounds measure its 12 checks. One of the published experiments ends with Z̄ and the other one with X̄. The paper decodes with PyMatching. So the
theorems are about every decoder whose set of edges is at most 1/100 heavier than a lightest one. PyMatching is tested to be one of them.

`CURVES` has one theorem for each basis, about every p ≤ 1/500. Its ends are functions of p, and each published number is one line behind it. `THEOREMS` has the same for one value of p,
with ends that are a little closer, and there `blossom` is proved to be one of the decoders.

An error on an ancilla can spread to two qubits that have no check in common. Then it is a pair of edges, and the tables of `walked.py` cannot have it. For d = 3 the cases with two
errors at most are enough, see `few.py`.

    python reproductions/p2604_21472_memory.py          # both ends of each number
    python reproductions/p2604_21472_memory.py folder   # writes a file with all layers for each curve
"""

import sys
from fractions import Fraction
from pathlib import Path

from s2604_21472 import memory, noise

from scalerqec.claims.schemes.few import Few
from scalerqec.claims.schemes.ranged import Ranged
from scalerqec.claims.schemes.whole import whole
from scalerqec.logicalq.library import Planar

VALUES = [(basis, 3, p) for basis in "ZX" for p in (0.001, 0.002)]
"""The labels of the published numbers: the basis, the distance and p."""


def theorem(basis: str, d: int, p: float) -> Few:
    x = Fraction(str(p))
    return Few(
        name=f"Planar{d}{basis}{round(p * 1000)}",  # p in units of 1/1000
        trial=memory(basis, d),
        noise=noise(d, x),
        p=x,
        rounds=d,
        unit=15 * x.denominator,
        scale=10_000,
    )


def curve(basis: str, d: int) -> Ranged:
    """The same for every p up to the largest published one, and then the published values as two lines behind it."""
    x = Fraction(1, 500)
    return Ranged(
        name=f"Planar{d}{basis}",
        trial=memory(basis, d),
        noise=noise(d, x),
        p=x,
        rounds=d,
        unit=15 * x.denominator,
        published={f"Planar{d}{basis}1": Fraction(1, 1000), f"Planar{d}{basis}2": x},
    )


CURVES = {(basis, 3): curve(basis, 3) for basis in "ZX"}
"""Both ends for every p, by the basis and the distance."""
ON_CURVES = {(*labels, float(p)): of for labels, x in CURVES.items() for p, of in x.points.items()}
"""The published values from the theorems for all p"""
THEOREMS = {labels: theorem(*labels) for labels in VALUES}
"""The theorems by these labels."""


def code(labels):
    return Planar(labels[1])


if __name__ == "__main__":
    for labels, of in CURVES.items():
        print(of.spec, end="\n\n")
        for one in of.points.values():
            low, high = map(float, one.printed)
            print(f"{one.name}: {low:.6e} ≤ ℙ[ c ≠ L ] ≤ {high:.6e}")
        for folder in sys.argv[1:]:
            (Path(folder) / f"{of.name}.lean").write_text(
                whole(of, code(labels)), encoding="utf-8", newline="\n"
            )
