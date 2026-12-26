"""New circuits for the color code (Gidney and Jones 2023): the comparisons with codes that matching
can decode.

The paper decodes color codes with Chromobius, which is not part of ScaLERQEC. So here are its other
results: the rotated surface code at p = 0.001 with circuit noise, the surface code and the
repetition code with noisy checks, and the toric color code after the checks of one color are left
out, another color for X than for Z. Then an error flips no more than two checks of each type, and
matching is possible. The paper shows that this helps its decoder, too.

With circuit noise, everything fails with probability p, also waiting, and all ancillas are measured
in one time step and reset in the next. The other experiments last 4 d rounds between perfect
measurements. In each round the qubits are depolarized with probability p = 0.01 and the results of
the checks are wrong with probability p. There a shot fails if any logical operator is wrong, and
with circuit noise the paper has separate numbers for logical X and logical Z.
"""

import numpy as np
import stim
from compare import Item, Study

from scalerqec import NoiseModel, codes


def surface(d, basis):
    """The checks have their gates in the order of the library, but with left and right exchanged."""
    code = codes.surface_code(d)
    mirrored = (
        np.array([0, 3, 4, 1, 2])[code.schedule[0]],
        np.array([0, 2, 1, 4, 3])[code.schedule[1]],
    )
    circuit = codes.CheckMatrices(code.hx, code.hz, mirrored).memory(
        4 * d, basis, common_readout="two steps"
    )
    return NoiseModel(0.001, p_idle=0.001).apply(circuit)


def noisy_checks(code, d):
    if code == "surface":
        return codes.surface_code(d).phenomenological(4 * d, "DEPOLARIZE1(0.01)", 0.01, "XZ")
    chain = np.eye(d - 1, d, dtype=int) + np.eye(d - 1, d, 1, dtype=int)
    return codes.CheckMatrices(np.zeros((0, d), int), chain).phenomenological(
        4 * d, "DEPOLARIZE1(0.01)", 0.01, "Z"
    )


def thinned_color_code(d):
    """Hexagons on a torus of width d and height 4 d / 3, without the X checks of the color 0 and
    the Z checks of the color 2.
    """
    height = 4 * d // 3
    checks, around = [], ((0, -1), (1, 0), (1, 1), (0, 2), (-1, 1), (-1, 0))
    for y in range(0, height, 2):
        for x in range(y // 2 % 2, d, 2):
            corners = [((x + a) % d, (y + b) % height) for a, b in around]
            checks += [
                (kind, corners) for kind, left_out in (("X", 0), ("Z", 2)) if x % 3 != left_out
            ]
    qubits = sorted({q for _, corners in checks for q in corners})
    number = {q: i for i, q in enumerate(qubits)}
    logical = [  # two of the four logical qubits, each with a perfect reference qubit
        ("X", [q for q in qubits if q[0] == 0], len(qubits)),
        ("Z", [q for q in qubits if q[1] in (1, 2) and q[0] % 3 != 2], len(qubits)),
        ("X", [q for q in qubits if q[1] in (3, 4 % height) and q[0] % 3 != 0], len(qubits) + 1),
        ("Z", [q for q in qubits if q[0] == 2], len(qubits) + 1),
    ]
    products = " ".join("*".join(f"{kind}{number[q]}" for q in corners) for kind, corners in checks)
    ends = " ".join(
        "*".join([*(f"{kind}{number[q]}" for q in line), f"{kind}{other}"])
        for kind, line, other in logical
    )
    ends = f"MPP {ends}\n" + "\n".join(f"OBSERVABLE_INCLUDE({i}) rec[{i - 4}]" for i in range(4))
    unchanged = "\n".join(
        f"DETECTOR rec[-{i}] rec[-{i + len(checks)}]" for i in range(1, len(checks) + 1)
    )
    noise = f"DEPOLARIZE1(0.01) {' '.join(map(str, range(len(qubits))))}"
    return stim.Circuit(f"""
        {ends}
        MPP {products}
        REPEAT {4 * d} {{
            {noise}
            MPP(0.01) {products}
            {unchanged}
        }}
        MPP {products}
        {unchanged}
        {ends}""")


EARLY = (
    "The paper used an early version of the matching with correlations that is now in PyMatching."
)
study = Study(
    paper="2312.08813",
    title="New circuits for an open source color code",
    authors="C. Gidney, C. Jones",
    journal="arXiv:2312.08813 (2023)",
    others=1,
    items=[
        Item(
            "Surface code with circuit noise, plain matching", build=surface, decoder="pymatching"
        ),
        Item(
            "Surface code with circuit noise, matching with correlations",
            build=surface,
            decoder="correlated",
            tolerance=0.1,
            why=EARLY
            + " At distance 3 and in the basis X, PyMatching 2.4 fails 18 % more often than published, also when it decodes the "
            "published circuit without ScaLERQEC.",
        ),
        Item(
            "Surface code and repetition code with noisy checks",
            build=noisy_checks,
            decoder="pymatching",
            tolerance=0.2,
            why="The paper used Chromobius, which does the same as matching for these codes, but less accurately. For the surface code "
            "with circuit noise, the paper has both decoders, and Chromobius fails 7 to 16 % more "
            "often.",
        ),
        Item(
            "Toric color code with fewer checks, plain matching",
            build=thinned_color_code,
            decoder="pymatching",
        ),
    ],
)
