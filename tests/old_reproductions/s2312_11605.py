"""The circuits of 2312.11605 as they were written before they were programs in LogicalQ. The tests compare the new ones with them."""

from scalerqec import CustomNoiseModel, codes

from .rounds import waiting


def memory(experiment, d, rounds, p):
    circuit = codes.surface_code(d).memory(rounds, experiment[0], common_readout="two steps")
    wait = f"DEPOLARIZE1({p / 10})"
    after = {"two-qubit gate": f"DEPOLARIZE2({p})", "reset": wait, "measurement": wait}
    noise = CustomNoiseModel(after, wrong={"measurement": p}, idle=wait)
    return noise.apply(waiting(circuit.flattened(), (0, 1, 3, 4)))
