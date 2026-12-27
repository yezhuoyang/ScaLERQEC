"""Multivariate bicycle codes (Voss, Sim, Haug and Bharti, arXiv:2406.19151).

Reproduced: the logical error rates of seven codes with errors of the data qubits, and the
pseudo-thresholds of all 14 codes in the table.

A code counts as failed if any logical X or Z operator is wrong. The depolarizing noise p is an X, Y
or Z error, each with p/3. The decoder is BP+OSD for X and Z errors separately.
"""

import numpy as np
import stim
from compare import Choice, Item, Study
from s2308_07915 import SeparateBpOsd

from scalerqec import codes

# l, m, A and B. The authors' z is x y.
CODES = {
    "[[112,8,5]] w4": (7, 8, "x^2y^2 + x^6y^6", "x + x^6"),
    "[[64,2,8]] w4": (8, 4, "x + x^2", "x^3 + y"),
    "[[72,2,8]] w4": (4, 9, "x + y^2", "x^2 + y^2"),
    "[[96,2,8]] w4": (6, 8, "x^5 + y^6", "x y + x^4y^4"),
    "[[112,2,10]] w4": (7, 8, "x^6y^6 + x^5", "x^2y^2 + y^5"),
    "[[144,2,12]] w4": (8, 9, "x^3 + y^7", "x + y^5"),
    "[[30,4,5]] w5": (3, 5, "x + x^4y^4", "x + y^2 + x^2y^2"),
    "[[72,4,8]] w5": (4, 9, "x + y^3", "x^2 + y + y^2"),
    "[[96,4,8]] w5": (8, 6, "x^6 + x^3", "x^5y^5 + x^5 + y"),
    "[[30,6,4]] w6": (5, 3, "x^4 + x^3y^3", "x^4 + x + x^4y^4 + y"),
    "[[48,6,6]] w6": (4, 6, "x^2 + y^4", "x^3 + x^3y^3 + y^2 + y"),
    "[[40,4,6]] w6": (4, 5, "x^2 + y", "y^4 + y^2 + x^3 + x"),
    "[[48,4,6]] w6": (4, 6, "x^3 + y^5", "x + x^5y^5 + y^5 + y^2"),
    "[[30,4,5]] w7": (5, 3, "x^4 + x^2", "x + x^2 + y + x^2y^2 + x^3y^3"),
}


def one_layer(code, p):
    code = codes.bicycle_code(*CODES.get(code, [code]))
    return code.code_capacity(f"DEPOLARIZE1({p})", basis="XZ")


def of_x_checks(model):
    """Which detectors belong to X checks, and which ones to Z checks: the third coordinate says it."""
    is_x = np.array(
        [place[2] == 0 for _, place in sorted(model.get_detector_coordinates().items())]
    )
    return is_x, ~is_x


class PauliBpOsd(SeparateBpOsd):
    """BP+OSD for X and Z errors separately.

    The library may hand over a Y error as two parts, X ^ Z; here they are one error again.
    """

    kinds = staticmethod(of_x_checks)

    def __init__(self, model):
        whole = stim.DetectorErrorModel()
        for line in model.flattened():
            if line.type == "error":
                flipped = set()
                for target in line.targets_copy():
                    if not target.is_separator():
                        flipped ^= {target}  # what two parts flip stays as it is
                whole.append("error", line.args_copy(), sorted(flipped, key=str))
            else:
                whole.append(line)
        super().__init__(whole)


study = Study(
    paper="2406.19151",
    title="Multivariate bicycle codes",
    authors="L. Voss, S. J. Xian, T. Haug, K. Bharti",
    journal="Phys. Rev. A 111 (2025)",
    others=2,
    choices=[
        Choice(
            "The decoder has the settings in the program of Bravyi et al. (arXiv:2308.07915), whose method the authors follow: "
            "min-sum with the parallel schedule, at most 10,000 iterations, the factor 1 - 2^-k in iteration k, and a "
            "combination sweep of order 7.",
            "The paper does not state its settings.",
        ),
        Choice(
            "The pseudo-threshold is the p at which the logical error rate is p, as in the paper's curves.",
            "Another usual definition compares with the rate of k qubits without a code, and gives larger values.",
            looked=True,
            about=["pseudo-thresholds"],
        ),
    ],
    items=[
        Item("Seven codes, errors of data qubits", build=one_layer, decoder=PauliBpOsd),
        Item("Pseudo-thresholds of 14 codes", build=one_layer, decoder=PauliBpOsd),
    ],
)
