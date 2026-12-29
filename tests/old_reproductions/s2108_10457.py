"""The circuits of 2108.10457 as they were written before they were programs in LogicalQ. The tests compare the new ones with them."""

import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel, codes


def surface(noise, d, basis, p):
    """The time steps of a round are the reset (0), four gates, and the measurement (5)."""
    waits, model = ((0, 4), SD6NoiseModel) if noise == "SD6" else ((0, 1, 3, 4), SI1000NoiseModel)
    start, circuit = stim.Circuit(), stim.Circuit("TICK\nTICK")
    for t, step in enumerate(
        str(
            codes.surface_code(d).memory(3 * d, basis, common_readout="two steps").flattened()
        ).split("TICK\n")
    ):
        if t:
            circuit += stim.Circuit("TICK\nTICK" if (t - 1) % 6 in waits else "TICK")
        for op in stim.Circuit(step):
            if op.name not in ("R", "RX", "M", "MX"):
                circuit.append(op)
                continue
            data, ancillas = (
                [q for q in op.targets_copy() if (q.value < d * d) == x] for x in (True, False)
            )
            if ancillas:
                circuit.append(op.name, ancillas)
            if data and op.name[0] == "R":
                start.append(op.name, data)
            elif data:
                circuit += stim.Circuit("TICK\nTICK")
                circuit.append(op.name, data)
    return model(p).apply(start + circuit)
