"""The four hypergraph product codes of "Fast and parallelizable logical computation with homological product codes",
arXiv:2407.18490, with n, k and the distance as specifications.

The distance has two parts, and each code has both: a logical operator with so few qubits, and a proof that every lighter error is noticed or changes
no logical qubit. For that, the proof goes over all words of the classical code, of which there are 2^l.

    python reproductions/p2407_18490.py          # the four codes
    python reproductions/p2407_18490.py folder   # writes a file for Lean for each of them
"""

import sys
from functools import cache
from pathlib import Path

import numpy as np

from scalerqec.logicalq import Code
from scalerqec.logicalq.library import product

BASES = {
    "[[117,9,4]]": (3, "2 2 2 | 1 2 ."),
    "[[225,9,6]]": (3, "2 2 2 . | 2 . 2 2 | 2 2 1 2"),
    "[[400,16,8]]": (4, "3 3 . 3 | 3 2 3 2 | 3 3 2 ."),
    "[[625,25,9]]": (5, "4 . 4 3 | . 3 3 4 | 3 4 . 3"),
}
"""The size l of the circulants, and the base matrices. The number e is the circulant x^e, and the point is 0."""


def checks(code):
    size, base = BASES[code]
    x, zero = np.roll(np.eye(size, dtype=int), 1, axis=1), np.zeros((size, size), int)
    rows = [
        [zero if e == "." else np.linalg.matrix_power(x, int(e)) for e in row.split()]
        for row in base.split("|")
    ]
    return np.block(rows)


@cache
def Product(code) -> Code:
    """The hypergraph product of this matrix with itself."""
    h = checks(code)
    return product(h, h, "Product" + code.strip("[]").partition(",")[0])


THEOREMS = {code: Product(code) for code in BASES}
"""The codes by the names that the paper gives them."""

if __name__ == "__main__":
    for of in THEOREMS.values():
        print(of)
        for folder in sys.argv[1:]:
            (Path(folder) / f"{of.name}.lean").write_text(
                str(of.proof.lean), encoding="utf-8", newline="\n"
            )
