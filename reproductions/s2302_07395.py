"""Inplace access to the surface code Y basis (Gidney 2024): preparing and measuring logical Y,
compared to logical X and Z.

The noise is SI1000. The circuits of the paper have CZ gates and four layers of Hadamard gates in
each round. In this noise model a Hadamard gate fails like a qubit that waits. So a circuit with CX
gates, and with time steps in which nothing happens instead of the Hadamard gates, has the same
errors, and this is what is built here for the first two experiments: the usual memory for d rounds,
and three rounds between perfect measurements of the checks and of logical X, Y or Z.

The third experiment is the subject of the paper. A patch of the surface code is prepared in an
eigenstate of logical Y and measured in this basis after d rounds: in the new way, with boundaries
that change (Y), or by folding the patch (Y_folded). These circuits have several forms of the patch
and transitions between them. They are not built here: the script downloads the ones that the author
has published.
"""

import functools
import io
import urllib.request
import zipfile

import numpy as np
import stim
from compare import Item, Study

from scalerqec import SI1000NoiseModel, codes


def patch(d):
    """The surface code, with the gates of the checks in the order of the library, but with left and
    right exchanged.
    """
    code = codes.surface_code(d)
    mirrored = (
        np.array([0, 3, 4, 1, 2])[code.schedule[0]],
        np.array([0, 2, 1, 4, 3])[code.schedule[1]],
    )
    return codes.CheckMatrices(code.hx, code.hz, mirrored)


def memory(basis, d, p):
    circuit = patch(d).memory(d, basis, common_readout="two steps").flattened()
    result, step = stim.Circuit(), 0  # of a round: reset, 1, 2, 3, 4, measurement
    for operation in circuit:
        result.append(operation)
        if operation.name == "TICK":
            if step in (0, 1, 3, 4):
                result.append("TICK")
            step = (step + 1) % 6
    return SI1000NoiseModel(p).apply(result)


def three_rounds(basis, d, p):
    """Logical X is the first row of data qubits, and logical Z is the first column."""
    code = patch(d)
    steps, checks = np.vstack(code.schedule), len(code.hx) + len(code.hz)
    of_x, data = np.arange(checks) < len(code.hx), steps.shape[1]
    ancillas = data + np.arange(checks)
    logical = {
        "X": "*".join(f"X{q}" for q in range(d)),
        "Z": "*".join(f"Z{q}" for q in range(0, d * d, d)),
    }
    logical["Y"] = "Y0*" + logical["X"][3:] + "*" + logical["Z"][3:]
    products = [
        "*".join(f"{'X' if kind else 'Z'}{q}" for q in np.flatnonzero(row))
        for kind, row in zip(of_x, steps)
    ]
    perfect = stim.Circuit(f"MPP {' '.join(products)}")
    ends = stim.Circuit(f"MPP {logical[basis]}\nOBSERVABLE_INCLUDE(0) rec[-1]")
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
    return ends + perfect + SI1000NoiseModel(p).apply(one * 3) + perfect + unchanged + ends


@functools.cache
def published():
    with urllib.request.urlopen(
        "https://zenodo.org/records/7487893/files/circuits.zip", timeout=60
    ) as answer:
        return zipfile.ZipFile(io.BytesIO(answer.read()))


def logical_y(experiment, d, p):
    """Before and after the d rounds, the patch has changed boundaries for d // 2 more rounds."""
    start = (
        f"r={d},d={d},p={p},noise=SI1000,b={experiment},rb={d // 2 if experiment == 'Y' else 0},"
    )
    (name,) = [name for name in published().namelist() if name.split("/")[-1].startswith(start)]
    return stim.Circuit(published().read(name).decode())


matching = dict(
    decoder="correlated",
    tolerance=0.2,
    why="The paper used an internal decoder of Google, matching with correlations. The matching with correlations in PyMatching is another "
    "implementation of this idea.",
)
study = Study(
    paper="2302.07395",
    title="Inplace access to the surface code Y basis",
    authors="C. Gidney",
    journal="Quantum 8, 1310 (2024)",
    items=[
        Item("Memory of logical X and Z", build=memory, **matching),
        Item(
            "Three rounds between perfect measurements",
            build=three_rounds,
            decoder="correlated",
            tolerance=0.2,
            why=matching["why"]
            + " At d=3 and p=0.001 it fails 12 to 25 % more often than published, also when it decodes the published "
            "circuits without ScaLERQEC.",
        ),
        Item("Memory of logical Y, with the published circuits", build=logical_y, **matching),
    ],
)
