"""The circuits of 2302.02192 as they were written before they were programs in LogicalQ. The tests compare the new ones with them."""

import stim

from scalerqec import SD6NoiseModel, SI1000NoiseModel

from .rounds import mirrored, waiting


def square_grid(noise, basis, d, p):
    """The data are measured after the ancillas."""
    circuit = mirrored(d).memory(4 * d, basis, common_readout="two steps").flattened()
    pause = noise == "SI1000"
    result = stim.Circuit()
    for op in waiting(circuit, (0, 1, 3, 4) if pause else ()):
        targets = [target.value for target in op.targets_copy()]
        if op.name in ("M", "MX") and min(targets) < d * d:
            result.append(op.name, [q for q in targets if q >= d * d])
            result += stim.Circuit("TICK\n" * (1 + pause))
            result.append(op.name, [q for q in targets if q < d * d])
        else:
            result.append(op)
    return (SI1000NoiseModel if pause else SD6NoiseModel)(p).apply(result)
