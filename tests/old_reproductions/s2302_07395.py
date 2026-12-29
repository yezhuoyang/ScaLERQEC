"""The circuits of 2302.07395 as they were written before they were programs in LogicalQ. The tests compare the new ones with them."""

from scalerqec import SI1000NoiseModel

from .rounds import between_perfect, mirrored, waiting


def memory(basis, d, p):
    circuit = mirrored(d).memory(d, basis, common_readout="two steps").flattened()
    return SI1000NoiseModel(p).apply(waiting(circuit, (0, 1, 3, 4)))


def three_rounds(basis, d, p):
    return between_perfect(mirrored(d), basis, 3, SI1000NoiseModel(p), "-1-23-4-")
