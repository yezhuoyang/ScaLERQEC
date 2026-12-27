"""The circuits of 2204.13834 as they were written before there was a language. The tests compare the new ones with them."""

from scalerqec import NoiseModel, codes


def build(experiment, d, rounds, pm, pd):
    if experiment == "stability":
        circuit = codes.stability_patch(d).stability(rounds, "Z", common_readout="two steps")
    else:
        circuit = codes.surface_code(d).memory(rounds, "X", common_readout="two steps")
    return NoiseModel(pd, p_idle=pd, p_meas=pm, p_reset=pm).apply(codes.with_cz(circuit))


def memory(d, rounds, p):
    return build("memory", d, rounds, p, p)
