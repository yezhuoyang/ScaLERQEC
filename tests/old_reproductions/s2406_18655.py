"""The circuits of 2406.18655 as they were written before there was a language. The tests compare the new ones with them."""

import stim

from scalerqec import CustomNoiseModel, codes

BICYCLES = {
    72: "[[72,12,6]]",
    90: "[[90,8,10]]",
    108: "[[108,8,10]]",
    144: "[[144,12,12]]",
    288: "[[288,12,18]]",
}


def bicycle_memory(code, rounds, p):
    """The circuit of Gong et al. (arXiv:2403.18901): that of Bravyi et al., but a data qubit is
    idle only once in a round.
    """
    once = f"DEPOLARIZE1({p})"
    noise = CustomNoiseModel(
        after={"two-qubit gate": f"DEPOLARIZE2({p})", "reset": f"FLIP({p})"},
        before={"measurement": f"FLIP({p})"},
        idle={"two-qubit gate": once, "any": ""},  # none in the step in which no gates happen
    )
    circuit = (
        codes.bicycle_code(BICYCLES[code])
        .memory(rounds, "Z", detectors="Z", ideal="end")
        .flattened()
    )
    noisy = noise.apply(circuit)
    # The authors write the second half of the idle noise into the beginning of the next round, so
    # the last round has none.
    noisy.pop(max(i for i, operation in enumerate(noisy) if operation.name == "DEPOLARIZE1"))
    return noisy


def surface_memory(d, p):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        after_reset_flip_probability=p,
        before_measure_flip_probability=p,
        before_round_data_depolarization=p,
    )
