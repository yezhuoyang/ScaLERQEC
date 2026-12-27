"""The circuits of 2511.15177 as they were written before there was a language. The tests compare the new ones with them."""

import numpy as np
import stim

from scalerqec import SD6NoiseModel, codes


def rotated_toric_code(d):
    """d^2 qubits on a torus. The faces are X and Z checks in turn, as on a chessboard."""
    faces = [(i, j) for i in range(d) for j in range(d)]
    corners = [[(i + a) % d * d + (j + b) % d for a in (0, 1) for b in (0, 1)] for i, j in faces]
    checks = np.zeros((d * d, d * d), np.uint8)
    np.put_along_axis(checks, np.array(corners), 1, axis=1)
    is_x = np.array([(i + j) % 2 == 0 for i, j in faces])
    return codes.CheckMatrices(checks[is_x], checks[~is_x])


CODES = {"RT": rotated_toric_code, "UT": codes.toric_code}


def bit_flips(code, d, p):
    """One layer of Z errors, and perfect X checks."""
    return CODES[code](d).code_capacity(f"Z_ERROR({p})", basis="X")


def circuit_noise(code, d, p):
    """d noisy cycles of the surface code of Stim. BB is the circuit with which the row of Table 2 was counted."""
    if code == "BB":
        bicycle = codes.bicycle_code("[[72,12,6]]")
        circuit = bicycle.memory(d, "X", detectors="X", ideal="start end")
        return SD6NoiseModel(p).apply(circuit.flattened())
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    ).flattened()
    # The X checks are those that have a detector in the first round.
    places = circuit.get_detector_coordinates().values()
    x_checks = {(x, y) for x, y, t in places if t == 0}
    shown = stim.Circuit()
    for operation in circuit:
        if operation.name != "DETECTOR" or tuple(operation.gate_args_copy()[:2]) in x_checks:
            shown.append(operation)
    return shown
