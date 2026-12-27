"""The circuits of 2312.04522 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np
import stim

from scalerqec import SI1000NoiseModel, codes


def patch(d, rounds, p):
    """One patch. The first two and the last two of its measurements are logical X and Z."""
    code = codes.surface_code(d)
    steps, checks = np.vstack(code.schedule), len(code.hx) + len(code.hz)
    of_x, data = np.arange(checks) < len(code.hx), steps.shape[1]
    ancillas, reference = data + np.arange(checks), data + checks

    def product(kind, qubits):
        return "MPP " + "*".join(f"{kind}{q}" for q in qubits)

    all_checks = stim.Circuit(
        "\n".join(product("X" if x else "Z", np.flatnonzero(row)) for x, row in zip(of_x, steps))
    )
    logical = stim.Circuit(
        "\n".join(
            product(kind, [*np.flatnonzero(row), reference])
            for kind, (row,) in zip("XZ", code.logicals)
        )
    )
    unchanged = stim.Circuit(
        "\n".join(f"DETECTOR rec[-{i}] rec[-{i + checks}]" for i in range(1, checks + 1))
    )

    one = stim.Circuit()
    one.append("RX", ancillas[of_x])
    one.append("R", ancillas[~of_x])
    one.append("TICK")
    for step in "waiting", 1, "waiting", 2, 3, "waiting", 4, "waiting":
        for check, qubit in np.argwhere(steps == step) if step != "waiting" else ():
            one.append("CX", [ancillas[check], qubit] if of_x[check] else [qubit, ancillas[check]])
        one.append("TICK")
    one.append("MX", ancillas[of_x])
    one.append("M", ancillas[~of_x])
    one += unchanged
    one.append("TICK")
    return (
        logical
        + all_checks
        + SI1000NoiseModel(p).apply(one * rounds)
        + all_checks
        + unchanged
        + logical
    )


def yoked(patches, yokes, d, rounds, compare="XZ"):
    """The patches never meet, so they can follow each other in time on the same qubits."""
    one = patch(d, rounds, 0.001)
    size = one.num_measurements
    circuit = one * patches

    def changes(which, *of):
        """The first and the last value of logical X (0) and Z (1) in some patches."""
        return [
            stim.target_rec(place - size * (patches - i))
            for i in of
            for k in which
            for place in (k, size - 2 + k)
        ]

    for which in {0: [], 1: [(0, 1)], 2: [(0,), (1,)]}[yokes]:
        circuit.append("DETECTOR", changes(which, *range(patches)))
    for i in range(patches * len(compare)):
        circuit.append(
            "OBSERVABLE_INCLUDE",
            changes(["XZ".index(compare[i % len(compare)])], i // len(compare)),
            i,
        )
    return circuit
