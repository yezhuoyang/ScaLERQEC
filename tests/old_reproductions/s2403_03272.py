"""The circuits of 2403.03272 as they were written before there was a language. The tests compare the new ones with them."""

import stim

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
