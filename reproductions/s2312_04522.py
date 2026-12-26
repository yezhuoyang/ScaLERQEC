"""Yoked surface codes (Gidney et al. 2023): patches of the surface code whose logical operators are
checks of a small outer code.

A patch of distance d stores one logical qubit for some rounds between perfect measurements. The
logical operators X and Z are compared at the same time, with the help of a perfect reference qubit.
With two yokes, the products of all logical X and of all logical Z of n patches are known at the
end, too. This detects one failed patch, and tells the decoder which of the two solutions was the
wrong one. A single yoke is the product of all logical Y. A shot fails if any logical operator is
predicted wrongly.

The noise is SI1000 for p = 0.001. The circuits of the paper have CZ gates and four layers of
Hadamard gates in each round. In this noise model a Hadamard gate fails like a qubit that waits. So
a circuit with CX gates, and with time steps in which nothing happens instead of the Hadamard gates,
has the same errors, and this is what is built here.
"""

import numpy as np
import stim
from compare import Item, Study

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


def single(d, compare):
    return yoked(1, 0, d, 4 * d, compare)


study = Study(
    paper="2312.04522",
    title="Yoked surface codes",
    authors="C. Gidney, M. Newman, P. Brooks, C. Jones",
    journal="Nature Communications 16, 4498 (2025)",
    items=[
        Item("Patches with and without yokes, plain matching", build=yoked, decoder="pymatching"),
        Item("Logical errors of one patch, plain matching", build=single, decoder="pymatching"),
        Item(
            "Matching with correlations",
            build=yoked,
            decoder="correlated",
            tolerance=0.1,
            why="The paper used an early version of the matching with correlations that is now in PyMatching. For one patch at d=5, "
            "PyMatching 2.4 fails 10 % more often than published, also when it decodes the "
            "published circuit without ScaLERQEC.",
        ),
    ],
)
