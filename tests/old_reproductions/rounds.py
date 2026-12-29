"""What several of these circuits of the rotated surface code have in common."""

import numpy as np
import stim

from scalerqec import codes


def mirrored(d):
    """The surface code, with the gates of the checks in the order of the library, but with left and right exchanged."""
    code = codes.surface_code(d)
    order = (
        np.array([0, 3, 4, 1, 2])[code.schedule[0]],
        np.array([0, 2, 1, 4, 3])[code.schedule[1]],
    )
    return codes.CheckMatrices(code.hx, code.hz, order)


def waiting(circuit, some):
    """One more time step after some of a round: the reset (0), four gates, and the measurement (5)."""
    result, step = stim.Circuit(), 0
    for operation in circuit:
        result.append(operation)
        if operation.name == "TICK":
            if step in some:
                result.append("TICK")
            step = (step + 1) % 6
    return result


def between_perfect(code, basis, rounds, noise, layers):
    """Rounds between perfect measurements of all checks and of a logical operator. Each round has these layers after the reset:
    the gates with a number, or a time step in which all qubits wait."""
    steps, checks = np.vstack(code.schedule), len(code.hx) + len(code.hz)
    of_x, data = np.arange(checks) < len(code.hx), steps.shape[1]
    ancillas, ((x,), (z,)) = data + np.arange(checks), code.logicals
    x, z = x * (basis != "Z"), z * (basis != "X")
    logical = "*".join(f"{'.XZY'[a + 2 * b]}{q}" for q, (a, b) in enumerate(zip(x, z)) if a or b)
    products = [
        "*".join(f"{'X' if kind else 'Z'}{q}" for q in np.flatnonzero(row))
        for kind, row in zip(of_x, steps)
    ]
    perfect = stim.Circuit(f"MPP {' '.join(products)}")
    ends = stim.Circuit(f"MPP {logical}\nOBSERVABLE_INCLUDE(0) rec[-1]")
    unchanged = stim.Circuit(
        "\n".join(f"DETECTOR rec[-{i}] rec[-{i + checks}]" for i in range(checks, 0, -1))
    )

    one = stim.Circuit()
    one.append("RX", ancillas[of_x])
    one.append("R", ancillas[~of_x])
    one.append("TICK")
    for layer in layers:
        for check, qubit in np.argwhere(steps == int(layer)) if layer != "-" else ():
            one.append("CX", [ancillas[check], qubit] if of_x[check] else [qubit, ancillas[check]])
        one.append("TICK")
    one.append("MX", ancillas[of_x])
    one.append("M", ancillas[~of_x])
    one += unchanged
    one.append("TICK")
    return ends + perfect + noise.apply(one * rounds) + perfect + unchanged + ends
