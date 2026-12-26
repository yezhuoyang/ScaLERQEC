"""Correlated decoding of logical algorithms with transversal gates (Cain et al. 2024).

Reproduced: Figure 2(b), the example that explains the idea. Two surface codes are in the states +
and 0, all data qubits get errors, and a transversal CNOT makes a Bell pair. It copies the X errors
of the first block to the second one and the Z errors of the second block to the first one, so one
of the blocks has twice as many errors as if it stood alone. If each block is decoded by itself, the
threshold falls to one half. If both are decoded together, it stays that of a single block.

The published rate is the mean of the error rates of the logical XX and ZZ.
"""

import stim
from compare import Item, Study

from scalerqec import codes


def half(d, p, basis, together):
    """X or Z errors with probability p on all data qubits, the CNOT, and the logical ZZ or XX.

    `together`: an error that is copied flips checks of both blocks, which matching cannot use. Here
    the detectors of the block that receives the copies are the products of the same check of both
    blocks. In these the copied errors cancel, so every error flips the checks of one block only,
    and matching finds the most likely errors of both blocks.
    """
    code = codes.surface_code(d)
    checks, logical = (
        (code.hz, code.logicals[1][0]) if basis == "Z" else (code.hx, code.logicals[0][0])
    )
    n = code.n
    circuit = stim.Circuit()
    circuit.append("R" if basis == "Z" else "RX", range(2 * n))
    circuit.append("X_ERROR" if basis == "Z" else "Z_ERROR", range(2 * n), p)
    circuit.append("CX", [q for i in range(n) for q in (i, n + i)])
    circuit.append("MZ" if basis == "Z" else "MX", range(2 * n))
    blocks = (-2 * n, -n)
    receiver = blocks[1] if basis == "Z" else blocks[0]
    for block in blocks:
        for check in checks:
            seen = blocks if together and block == receiver else [block]
            circuit.append(
                "DETECTOR",
                [stim.target_rec(start + q) for start in seen for q in check.nonzero()[0]],
            )
    circuit.append(
        "OBSERVABLE_INCLUDE",
        [stim.target_rec(start + q) for start in blocks for q in logical.nonzero()[0]],
        basis == "X",
    )
    return circuit


def bell_pair(d, p):
    """Both halves of the experiment, one after the other.

    Matching sees the errors as Stim splits them, as in the paper.
    """
    return half(d, p, "Z", together=False) + half(d, p, "X", together=False)


def bell_pair_together(d, p):
    return half(d, p, "Z", together=True) + half(d, p, "X", together=True)


def mean(P):
    """The mean of the rates of XX and ZZ, from the probability P that one of the two is wrong."""
    return 1 - (1 - P) ** 0.5


study = Study(
    paper="2403.03272",
    title="Correlated decoding of logical algorithms with transversal gates",
    authors="M. Cain, C. Zhao, H. Zhou, N. Meister, J. P. Bonilla Ataides, A. Jaffe, D. Bluvstein, M. D. Lukin",
    journal="Phys. Rev. Lett. 133, 240602 (2024)",
    items=[
        Item(
            "A CNOT, each block decoded by itself",
            build=bell_pair,
            decoder="pymatching",
            convert=mean,
            tolerance=0.05,
            why="How Stim splits the copied errors depends on the order of the detectors, which is not published. "
            "Our rates fall by 2 % if the checks of the two blocks take turns.",
        ),
        Item(
            "A CNOT, the most likely errors of both blocks",
            build=bell_pair_together,
            decoder="pymatching",
            convert=mean,
        ),
    ],
)
