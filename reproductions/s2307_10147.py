"""The rotated surface code with which "Tangling schedules" are compared (Geher et al. 2024).

The paper is about patches with a gap between two rows of data qubits, and compares them with the
usual rotated surface code of the same size. Here is only the latter. The rate is that of a failure
in two rounds. The noise is the one of s2312_11605, with time steps for the H gates that are not
written.
"""

import stim
from compare import Item, Study
from s2312_11605 import noise

from scalerqec import codes


def default(basis, h, w, p):
    """The circuits of the authors are those of the library if the names X and Z are exchanged."""
    circuit, step = stim.Circuit(), 0
    for operation in (
        codes.surface_code(w, h)
        .memory(2, "Z" if basis == "X" else "X", common_readout="two steps")
        .flattened()
    ):
        circuit.append(operation)
        if operation.name == "TICK":
            if step % 6 in (0, 1, 3, 4):  # behind the reset and the gates 1, 3 and 4
                circuit.append("TICK")
            step += 1
    return noise(p).apply(circuit)


study = Study(
    paper="2307.10147",
    title="Tangling schedules eases hardware connectivity requirements for quantum error correction",
    authors="G. P. Geher, O. Crawford, E. T. Campbell",
    journal="PRX Quantum 5, 010348 (2024)",
    others=1,
    items=[
        Item("Rotated surface code", build=default, decoder="pymatching"),
    ],
)
