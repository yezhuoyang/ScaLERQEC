"""The memory experiments with which "Stability experiments" are compared (Gidney 2022), also with
different noise for measurements and gates.

They are the usual ones on the rotated surface code. All circuits have CZ and H gates, and separate
time steps for reset, the four gates of a check, the layers of H gates between them, and
measurement. With `with_cz` and `common_readout="two steps"`, ScaLERQEC writes the same: the error
models agree with those of the published circuits, mechanism by mechanism. The experiment of the
title is `codes.stability_patch(d).stability(rounds)`: the patch has Z checks on all four sides, so
the product of all Z checks is +1.

Measurements and resets fail with probability pm. All gates, and all qubits that wait during a time
step, are depolarized with probability pd. In most figures both are p.
"""

from compare import Item, Study

from scalerqec import NoiseModel, codes


def build(experiment, d, rounds, pm, pd):
    if experiment == "stability":
        circuit = codes.stability_patch(d).stability(rounds, "Z", common_readout="two steps")
    else:
        circuit = codes.surface_code(d).memory(rounds, "X", common_readout="two steps")
    return NoiseModel(pd, p_idle=pd, p_meas=pm, p_reset=pm).apply(codes.with_cz(circuit))


def memory(d, rounds, p):
    return build("memory", d, rounds, p, p)


INTERNAL = (
    "The paper used an internal decoder of Google, matching with correlations. The matching with "
    "correlations in PyMatching is another "
    "implementation of this idea."
)
study = Study(
    paper="2204.13834",
    title="Stability experiments: the overlooked dual of memory experiments",
    authors="C. Gidney",
    journal="Quantum 6, 786 (2022)",
    others=1,
    items=[
        Item("Memory experiment", build=memory, decoder="correlated", tolerance=0.2, why=INTERNAL),
        Item(
            "Different noise for measurements and gates",
            build=build,
            decoder="correlated",
            tolerance=0.2,
            why=INTERNAL,
        ),
    ],
)
