"""The circuits of 2604.21472 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np
import stim

from scalerqec import Program, codes

PLANAR = {
    "X": [None, None, (0, 1), (0, -1), (-1, 0), (1, 0)],
    "Z": [(-1, 0), (1, 0), (0, 1), (0, -1), None, None],
}


ROTATED = {"X": [(1, 1), (-1, 1), (1, -1), (-1, -1)], "Z": [(1, 1), (1, -1), (-1, 1), (-1, -1)]}


def on_grid(data, checks, steps):
    """A code whose checks (kind, x, y) have gates with their neighbours in this order."""
    number = {place: i for i, place in enumerate(data)}
    matrices = {"X": [], "Z": []}
    for kind, x, y in checks:
        row = np.zeros(len(data), int)
        for step, corner in enumerate(steps[kind], 1):
            if corner and (x + corner[0], y + corner[1]) in number:
                row[number[x + corner[0], y + corner[1]]] = step
        matrices[kind].append(row)
    hx, hz = (np.array(matrices[kind]) for kind in "XZ")
    return codes.CheckMatrices(hx > 0, hz > 0, (hx, hz))


def planar(d):
    """The code that is not rotated, and the reflection x <-> y of its data qubits."""
    places = [(x, y) for x in range(2 * d - 1) for y in range(2 * d - 1)]
    data = [(x, y) for x, y in places if (x + y) % 2 == 0]
    code = on_grid(data, [("XZ"[y % 2], x, y) for x, y in places if (x + y) % 2], PLANAR)
    return code, [data.index((y, x)) for x, y in data]


def circuit_level(circuit, data, p, perfect_end=False):
    """The noise.

    Everything but the data qubits is an ancilla. Its RX and MX stand for a reset or a measurement
    and a Hadamard gate.
    """
    circuit, data = circuit.flattened(), {int(q) for q in data}
    noisy, start = stim.Circuit(), False
    last = max(
        i
        for i, op in enumerate(circuit)
        if op.name[0] == "M" and op.targets_copy()[0].value not in data
    )
    for i, op in enumerate(circuit):
        name, targets = (
            op.name,
            [t.value for t in op.targets_copy()] if op.name in stim.gate_data() else [],
        )
        if name == "TICK" and start:  # the ancillas are ready: a round begins
            noisy.append("DEPOLARIZE1", sorted(data), p)
            start = False
        if (
            (perfect_end and i > last)
            or not targets
            or name in ("QUBIT_COORDS", "DETECTOR", "OBSERVABLE_INCLUDE", "SHIFT_COORDS")
        ):
            noisy.append(op)
        elif name[0] in "RM":
            for mine in ([q for q in targets if q in data], [q for q in targets if q not in data]):
                if mine:
                    turned, flip = (
                        name[-1] == "X" and mine[0] not in data,
                        "Z_ERROR"
                        if name[-1] == "X"
                        else "Y_ERROR"
                        if name[-1] == "Y"
                        else "X_ERROR",
                    )
                    flip = "X_ERROR" if name[-1] == "Y" else flip
                    if name[0] == "M":
                        if turned:
                            noisy.append("DEPOLARIZE1", mine, p)
                        noisy.append(flip, mine, p)
                    noisy.append(name, mine)
                    if "R" in name:
                        noisy.append(flip, mine, p)
                        if turned:
                            noisy.append("DEPOLARIZE1", mine, p)
                        start = start or mine[0] not in data
        else:
            noisy.append(op)
            noisy.append(
                "DEPOLARIZE2" if stim.gate_data(name).is_two_qubit_gate else "DEPOLARIZE1",
                targets,
                p,
            )
    return noisy


def memory(basis, d, p):
    program = Program(common_readout=True)
    a = program.block(planar(d)[0], "0" if basis == "Z" else "+")
    program.idle(d)
    program.measure(a, basis)
    return circuit_level(program.circuit(), a.qubits, p)
