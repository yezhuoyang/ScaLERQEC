"""The circuits of 2203.04948 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np
import stim

from scalerqec import codes


def memory(d, p):
    """The logical X operator is kept for d rounds."""
    code = codes.surface_code(d)  # exchanging its X and Z gives the order of the gates in the paper
    checks = [("X", steps) for steps in code.schedule[1]] + [
        ("Z", steps) for steps in code.schedule[0]
    ]
    circuit, data = stim.Circuit(), range(code.n)

    def look():
        for kind, steps in checks:
            circuit.append(
                "MPP",
                stim.target_combined_paulis(
                    [stim.target_pauli(q, kind) for q in np.flatnonzero(steps)]
                ),
            )

    def compare():
        for i in range(len(checks)):
            circuit.append(
                "DETECTOR", [stim.target_rec(i - len(checks)), stim.target_rec(i - 2 * len(checks))]
            )

    circuit.append("RX", data)
    look()
    for n in range(d):
        for ancilla, (kind, _) in enumerate(checks, code.n):
            circuit.append("R" if kind == "Z" else "RX", ancilla)
            circuit.append("X_ERROR" if kind == "Z" else "Z_ERROR", ancilla, 2 * p / 3)
        for step in range(1, 5):
            gates = [
                (kind, ancilla, q)
                for ancilla, (kind, steps) in enumerate(checks, code.n)
                for q in np.flatnonzero(steps == step)
            ]
            for kind, ancilla, q in gates:
                circuit.append("CX", [q, ancilla] if kind == "Z" else [ancilla, q])
                circuit.append("DEPOLARIZE2", [ancilla, q], p)
            circuit.append("DEPOLARIZE1", sorted({*data} - {q for _, _, q in gates}), p)
        for ancilla, (kind, _) in enumerate(checks, code.n):
            circuit.append("M" if kind == "Z" else "MX", ancilla, 2 * p / 3)
        compare()
        if n < d - 1:
            circuit.append("DEPOLARIZE1", data, p)
    look()
    compare()
    circuit.append("MX", data)
    circuit.append(
        "OBSERVABLE_INCLUDE",
        [stim.target_rec(int(q) - code.n) for q in np.flatnonzero(code.logicals[1][0])],
        0,
    )
    return circuit
