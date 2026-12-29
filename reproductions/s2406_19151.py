"""Multivariate bicycle codes (Voss, Sim, Haug and Bharti, arXiv:2406.19151).

Measured again: the logical error rates of seven codes with errors of the data qubits, and the
pseudo-thresholds of all 14 codes in the table.

A code counts as failed if any logical X or Z operator is wrong. The depolarizing noise p is an X, Y
or Z error, each with p/3. The decoder is BP+OSD for X and Z errors separately.
"""

from functools import lru_cache

import numpy as np
import stim
from compare import Choice, Item, Study
from noises import noise_of
from s2308_07915 import SeparateBpOsd

from scalerqec import codes
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import bicycle
from scalerqec.logicalq.rounds import direct_round

PAPER = "2406.19151"

# l, m, A and B. The authors' z is x y.
CODES = {
    "[[112,8,5]] w4": (7, 8, "x²·y² + x⁶·y⁶", "x + x⁶"),
    "[[64,2,8]] w4": (8, 4, "x + x²", "x³ + y"),
    "[[72,2,8]] w4": (4, 9, "x + y²", "x² + y²"),
    "[[96,2,8]] w4": (6, 8, "x⁵ + y⁶", "x·y + x⁴·y⁴"),
    "[[112,2,10]] w4": (7, 8, "x⁶·y⁶ + x⁵", "x²·y² + y⁵"),
    "[[144,2,12]] w4": (8, 9, "x³ + y⁷", "x + y⁵"),
    "[[30,4,5]] w5": (3, 5, "x + x⁴·y⁴", "x + y² + x²·y²"),
    "[[72,4,8]] w5": (4, 9, "x + y³", "x² + y + y²"),
    "[[96,4,8]] w5": (8, 6, "x⁶ + x³", "x⁵·y⁵ + x⁵ + y"),
    "[[30,6,4]] w6": (5, 3, "x⁴ + x³·y³", "x⁴ + x + x⁴·y⁴ + y"),
    "[[48,6,6]] w6": (4, 6, "x² + y⁴", "x³ + x³·y³ + y² + y"),
    "[[40,4,6]] w6": (4, 5, "x² + y", "y⁴ + y² + x³ + x"),
    "[[48,4,6]] w6": (4, 6, "x³ + y⁵", "x + x⁵·y⁵ + y⁵ + y²"),
    "[[30,4,5]] w7": (5, 3, "x⁴ + x²", "x + x² + y + x²·y² + x³·y³"),
}


@lru_cache(maxsize=2)
def checks_of(name):
    """All checks of a code, measured once. One of the codes is that of Bravyi et al."""
    if name not in CODES:
        return direct_round(bicycle(name))
    distance = int(name.partition("]]")[0].rpartition(",")[2])
    return direct_round(bicycle(*CODES[name], d=distance, name="Bicycle"))


def one_layer(code) -> Trial:
    return checks_of(code).trial(unproved=True)


def noise(p):
    return noise_of(PAPER)(p=p)


def of_x_checks(model):
    """Which detectors belong to X checks, and which ones to Z checks. The first half of the checks have X."""
    number = np.array([place[0] for _, place in sorted(model.get_detector_coordinates().items())])
    is_x = number < (number.max() + 1) // 2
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
    paper=PAPER,
    title="Multivariate bicycle codes",
    authors="L. Voss, S. J. Xian, T. Haug, K. Bharti",
    journal="Phys. Rev. A 111 (2025)",
    drawn=(
        "The code ⟦30, 4, 5⟧ with checks of weight 5",
        lambda: codes.bicycle_code(*CODES["[[30,4,5]] w5"]),
    ),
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
        Item(
            "Seven codes, errors of data qubits", build=one_layer, noise=noise, decoder=PauliBpOsd
        ),
        Item("Pseudo-thresholds of 14 codes", build=one_layer, noise=noise, decoder=PauliBpOsd),
    ],
)
