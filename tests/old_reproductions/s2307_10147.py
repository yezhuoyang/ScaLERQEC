"""The circuits of 2307.10147 as they were written before there was a language. The tests compare the new ones with them."""

import stim

from scalerqec import CustomNoiseModel, codes


def noise(p):
    wait = f"DEPOLARIZE1({p / 10})"
    after = {"two-qubit gate": f"DEPOLARIZE2({p})", "reset": wait, "measurement": wait}
    return CustomNoiseModel(after, wrong={"measurement": p}, idle=wait)


def default(basis, h, w, p):
    """The circuits of the authors are those of the library if the names X and Z are exchanged."""
    circuit, step = stim.Circuit(), 0
    for operation in (
        codes.surface_code(w, h)
        .memory(2, "Z" if basis == "X" else "X", common_readout="two steps")
        .flattened()
    ):
        circuit.append(operation)
        if operation.name == "TICK":
            if step % 6 in (0, 1, 3, 4):  # behind the reset and the gates 1, 3 and 4
                circuit.append("TICK")
            step += 1
    return noise(p).apply(circuit)
