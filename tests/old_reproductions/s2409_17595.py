"""The circuits of 2409.17595 as they were written before they were programs in LogicalQ. The tests compare the new ones with them."""

from scalerqec import NoiseModel, codes

from .rounds import between_perfect


def idling(d, p):
    noise = NoiseModel(p, p_idle=p, p_after_meas=p)
    return between_perfect(codes.surface_code(d), "Y", 3 * d, noise, "1234")
