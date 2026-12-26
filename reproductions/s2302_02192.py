"""Time-dynamic circuits for the surface code (McEwen, Bacon, Gidney 2023): three couplers for each
qubit are enough.

A memory for 4 d rounds in the usual circuit, on the square grid, is compared to a circuit for the
hexagonal grid. There, each ancilla has gates with only three of its neighbours: first in the role
that it had in the last round, then in the other one. So the bulk ancillas change between X and Z
checks from round to round. The library has no such circuit; it is generated here.

The noise is uniform (SD6) or SI1000. For SI1000 the paper has CZ gates and layers of Hadamard
gates. In this noise model a Hadamard gate fails like a qubit that waits, so CX gates, with time
steps in which nothing happens in place of these layers, have the same errors.
"""

import numpy as np
import stim
from compare import Item, Study

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes

NOISE = {"uniform": SD6NoiseModel, "SI1000": SI1000NoiseModel}


def square_grid(noise, basis, d, p):
    """The library's memory with two changes: the gate order has left and right exchanged, and the
    data are measured after the ancillas.
    """
    code = codes.surface_code(d)
    mirrored = (
        np.array([0, 3, 4, 1, 2])[code.schedule[0]],
        np.array([0, 2, 1, 4, 3])[code.schedule[1]],
    )
    circuit = (
        codes.CheckMatrices(code.hx, code.hz, mirrored)
        .memory(4 * d, basis, common_readout="two steps")
        .flattened()
    )
    pause = noise == "SI1000"
    result, step = stim.Circuit(), 0  # of a round: reset, 1, 2, 3, 4, measurement
    for operation in circuit:
        targets = [target.value for target in operation.targets_copy()]
        if operation.name in ("M", "MX") and min(targets) < d * d:
            result.append(operation.name, [q for q in targets if q >= d * d])
            result += stim.Circuit("TICK\n" * (1 + pause))
            result.append(operation.name, [q for q in targets if q < d * d])
        else:
            result.append(operation)
        if operation.name == "TICK":
            if pause and step in (0, 1, 3, 4):
                result.append("TICK")
            step = (step + 1) % 6
    return NOISE[noise](p).apply(result)


def hexagonal_grid(noise, basis, d, p):
    """Data qubits are at (row, column), and the ancilla (row, column) is at the lower right of the
    data qubit with the same name.
    """
    data = [(i, j) for i in range(d) for j in range(d)]
    ancillas = data[:-1]  # the one in the corner has no work
    qubits = range(2 * d * d - 1)  # first the data qubits, row by row, then the ancillas
    pause = ["TICK"] * (noise == "SI1000")

    def kind(a, phase):
        """The check that an ancilla measures: X at the right side, Z at the lower side, and in the
        bulk it depends on the phase, 0 or 1.
        """
        return "X" if a[1] == d - 1 else "Z" if a[0] == d - 1 else "XZ"[(sum(a) + phase) % 2]

    def gates(phase, layer):
        """Layer 0: with the data qubit at the upper left.

        Layer 1: at the lower left for X, at the upper right for Z.
        """
        lines = []
        for i, j in ancillas:
            role = "XZ"[(i + j + phase) % 2]
            if role == kind((i, j), phase):
                ancilla, qubit = d * d + i * d + j, i * d + j + layer * (d if role == "X" else 1)
                lines.append(f"CX {ancilla} {qubit}" if role == "X" else f"CX {qubit} {ancilla}")
        return lines

    def on_ancillas(operation, phase):
        return [f"{operation}{kind(a, phase)} {d * d + a[0] * d + a[1]}" for a in ancillas]

    records, lines = [], []  # what has been measured, in this order

    def detector(*measurements):
        lines.append(
            "DETECTOR "
            + " ".join(
                f"rec[{records.index(m) - len(records)}]" for m in measurements if m in records
            )
        )

    lines += [f"R{basis} {q}" for q in qubits] + ["TICK"] + pause
    for t in range(4 * d):
        phase = t % 2
        if t > 0:
            for of, layer in (1 - phase, 0), (1 - phase, 1), (phase, 1), (phase, 0):
                lines += gates(of, layer) + ["TICK"] + pause
        lines += on_ancillas("M", phase)
        records += [(t, kind(a, phase), a) for a in ancillas]
        for i, j in ancillas:
            check = kind((i, j), phase)
            if t > 1 or check == basis:
                before = (i, j - 1) if check == "X" else (i - 1, j)
                detector((t, check, (i, j)), (t - 1, check, (i, j)), (t - 1, check, before))
        lines += ["TICK"] + on_ancillas("R", phase) + ["TICK"] + pause

    # The last measurement is in the middle of a round: all qubits, in the basis of the memory.
    for layer in 0, 1:
        lines += gates(phase, layer) + ["TICK"] + pause
    lines += [f"M{basis} {q}" for q in qubits]
    records += [("end", q) for q in qubits]
    along, across = (1, d) if basis == "Z" else (d, 1)
    side = [a for a in ancillas if a[0 if basis == "Z" else 1] == d - 1]
    # they have had no gate since the last measurement
    unused = [a for a in side if "XZ"[(sum(a) + phase) % 2] != basis]
    for i, j in data:
        if (j if basis == "Z" else i) < d - 1:
            before = (i - 1, j) if basis == "Z" else (i, j - 1)
            q, a = i * d + j, d * d + i * d + j
            now = [
                ("end", q),
                ("end", q + along),
                ("end", a - across if min(before) >= 0 else None),
                ("end", a),
            ]
            detector(*now, (t, basis, before), *[(t, basis, (i, j))] * ((i, j) in unused))
    for i, j in side:
        detector(("end", d * d + i * d + j), *[(t, basis, (i, j))] * ((i, j) not in unused))
    lines.append(
        "OBSERVABLE_INCLUDE(0) " + " ".join(f"rec[{k * across - len(qubits)}]" for k in range(d))
    )
    return NOISE[noise](p).apply(stim.Circuit("\n".join(lines)))


matching = dict(
    decoder="correlated",
    tolerance=0.2,
    why="The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another "
    "implementation of this idea.",
)
study = Study(
    paper="2302.02192",
    title="Relaxing hardware requirements for surface code circuits using time-dynamics",
    authors="M. McEwen, D. Bacon, C. Gidney",
    journal="Quantum 7, 1172 (2023)",
    items=[
        Item("Square grid", build=square_grid, **matching),
        Item("Hexagonal grid", build=hexagonal_grid, **matching),
    ],
)
