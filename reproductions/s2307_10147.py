"""Checks over a distance on a square grid of qubits, from two circuits that break the usual rule
for their order (Geher et al. 2024).

Two checks that share two data qubits, one with X and the other with Z, are measured in an order in
which their circuits do not commute, and the ancillas are measured in the Y basis. Then the two
results together are the product of the checks. If the shared qubits are in a state of the Y basis,
this product is a check of the other data qubits. The "tangled" patch is a rotated surface code
whose first two rows of data qubits lie one step too far from each other. Between them there is a
row of such shared (accessory) qubits.

The rate is that of a failure in two rounds. The noise is the one of s2312_11605, with time steps
for the H gates that are not written.
"""

from itertools import count

import stim
from compare import Item, Study
from ldpc.sinter_decoders import SinterBpOsdDecoder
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


def tangled(basis, h, w, p):
    """Data qubits have odd coordinates (x, y) and faces even ones.

    The accessory qubits have y = 3, and w must be even.
    """
    data = [(x, y) for y in (1, *range(5, 2 * h + 2, 2)) for x in range(1, 2 * w, 2)]
    accessory = [(x, 3) for x in range(-1, 2 * w + 2, 2)]
    faces = {}  # the kind of a face, and its gates (step, Pauli operator, qubit)
    for y in range(0, 2 * h + 3, 2):
        for x in range(0, 2 * w + 1, 2):
            above, component = y < 3, y in (2, 4)
            kind = "XZ"[(x + y + 2 * above) // 2 % 2]
            corners = (
                [(-1, 1), (-1, -1), (1, 1), (1, -1)]
                if kind == "X" or component
                else [(-1, 1), (1, 1), (-1, -1), (1, -1)]
            )
            steps = (1, 2, 4, 5) if not component else (1, 3, 4, 5) if kind == "X" else (1, 2, 3, 4)
            gates = []
            for step, (i, j) in zip(steps, corners, strict=True):
                q = (x - i, y - j) if above else (x + i, y + j)
                if q in data:
                    gates.append((step, kind, q))
                elif q in accessory:
                    gates.append((step, kind if y == 4 else other(kind), q))
            if len(gates) > 2 or len(gates) == 2 and kind == ("X" if x in (0, 2 * w) else "Z"):
                faces[x, y] = kind, gates

    # the numbers of all measurements of a qubit
    circuit, records, results = stim.Circuit(), count(), {}

    def number(q):
        return q[0] + 1 + (2 * w + 3) * q[1]

    def measure(name, qubits):
        circuit.append("M" + name, [number(q) for q in qubits])
        for q in qubits:
            results.setdefault(q, []).append(next(records))

    def parity(name, terms, *arguments):
        """A detector, or the logical operator, from (qubit, rounds)."""
        found = [results[q][n] for q, rounds in terms for n in rounds]
        circuit.append(
            name, [stim.target_rec(r - circuit.num_measurements) for r in found], *arguments
        )

    circuit.append("R" + basis, [number(q) for q in data])
    circuit.append("RY", [number(q) for q in accessory])
    for n in range(2):
        circuit.append("RX", [number(face) for face in faces])
        for step in range(6):
            circuit.append("TICK")
            if step != 2:
                circuit.append("TICK")
            for face, (_, gates) in faces.items():
                for when, name, q in gates:
                    if when == step + 1:
                        circuit.append("C" + name, [number(face), number(q)])
        measure("X", [face for face in faces if face[1] not in (2, 4)])
        measure("Y", [face for face in faces if face[1] in (2, 4)])
        if n == 0:
            circuit.append("TICK")
    measure(basis, data)
    measure("Y", accessory)

    for (x, y), (kind, _) in faces.items():
        if y == 4:
            continue
        check = [(x, 2), (x, 4)] if y == 2 else [(x, y)]
        if kind == basis:
            parity("DETECTOR", [(face, [0]) for face in check])
            ends = [(q, [0]) for face in check for _, _, q in faces[face][1] if q in data]
            neighbours = [((i, 2), [0, 1]) for i in (x - 2, x + 2) if y == 2 and (i, 2) in faces]
            parity("DETECTOR", [(face, [1]) for face in check] + ends + neighbours)
        parity("DETECTOR", [(face, [0, 1]) for face in check])
    for x, y in accessory:
        parity(
            "DETECTOR",
            [((x, y), [0])] + [((i, 2), [0, 1]) for i in (x - 1, x + 1) if (i, 2) in faces],
        )
    line = [(q, [0]) for q in data if (q[1] == 2 * h + 1 if basis == "X" else q[0] == 1)]
    parity("OBSERVABLE_INCLUDE", line + ([((0, 2), [0, 1])] if basis == "Z" else []), 0)
    return noise(p).apply(circuit)


def other(name):
    return "Z" if name == "X" else "X"


USUAL = SinterBpOsdDecoder(
    max_iter=0, bp_method="minimum_sum", ms_scaling_factor=0, osd_method="osd_cs", osd_order=7
)

WHY = "The paper names BP+OSD, but not its settings, and this circuit depends on them: "

study = Study(
    paper="2307.10147",
    title="Tangling schedules eases hardware connectivity requirements for quantum error correction",
    authors="G. P. Geher, O. Crawford, E. T. Campbell",
    journal="PRX Quantum 5, 010348 (2024)",
    items=[
        Item("Rotated surface code", build=default, decoder="pymatching"),
        Item(
            "Tangled surface code",
            build=tangled,
            decoder=USUAL,
            why=WHY + "these are from the example of the package bposd.",
        ),
    ],
)
