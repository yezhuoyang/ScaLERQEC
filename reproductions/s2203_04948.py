"""Matching for the surface code with circuit noise (Higgott et al. 2023).

There are d noisy rounds between two rounds without noise. A measurement and the next reset take one
step together. The article does not say exactly which qubits wait with noise. The published rates
come out if these are the data qubits without a gate, and all data qubits in the d - 1 steps between
two noisy rounds. If ancillas without a gate have this noise as well, there are 2.5 % more failures
for d = 5.
"""

import numpy as np
import stim
from compare import Item, Study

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


study = Study(
    paper="2203.04948",
    title="Improved decoding of circuit noise and fragile boundaries of tailored surface codes",
    authors="O. Higgott, T. C. Bohdanowicz, A. Kubica, S. T. Flammia, E. T. Campbell",
    journal="Phys. Rev. X 13, 031007 (2023)",
    others=3,
    notes="Chosen after a look at the numbers: which qubits wait with noise. Here they are the data "
    "qubits without a gate, and all data qubits between two rounds. The article does not say it "
    "exactly. If ancillas without a gate have this noise, too, 2.5 % more shots fail for d = 5.",
    items=[Item("Surface code, matching", build=memory, decoder="pymatching", quick={"d": 5})],
)
