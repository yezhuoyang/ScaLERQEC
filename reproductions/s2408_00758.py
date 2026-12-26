"""To reset the ancillas, or not to reset them (Geher et al. 2024): memory and stability experiments
with both.

Without a reset an ancilla keeps its last result, so the outcome of a check is the sum of two
results in a row. A wrong result then spoils two outcomes, two rounds apart. This matters little for
a memory, but it halves the distance in time: a stability experiment with n rounds has the distance
n with resets, and about n / 2 without.

A qubit that waits for the time t is depolarized as by T1 = T2 = 30 us for p = 0.01, and longer for
smaller p in proportion. The gates take 20 ns and 40 ns, a measurement 600 ns and a reset 500 ns.
The authors write their circuits with sqrt(X) gates, and here they have Hadamard gates instead, with
the same noise.

A memory fails with probability P = 1 - (1 - P_X) (1 - P_Z). Here the memories of logical X and
logical Z follow each other in one circuit, and a shot fails if either of them does. The authors'
circuits for logical X with resets have pairs of gates at the end that cancel each other. These are
left out here. Everything else is the same as in the published circuits.
"""

import math

import numpy as np
import stim
from compare import Item, Study

from scalerqec import CustomNoiseModel, codes


def noise(p):
    def waiting(nanoseconds):
        return f"DEPOLARIZE1({0.75 * (1 - math.exp(-nanoseconds / (30_000 * 0.01 / p)))})"

    return CustomNoiseModel(
        after={
            "one-qubit gate": f"DEPOLARIZE1({p / 10})",
            "two-qubit gate": f"DEPOLARIZE2({p})",
            "reset": f"FLIP({2 * p})",
            "measurement": "",
        },
        before={"measurement": f"FLIP({4 * p})"},
        wrong={"measurement": p},
        idle={
            "measurement": waiting(600),
            "reset": waiting(500),
            "two-qubit gate": waiting(40),
            "one-qubit gate": waiting(20),
        },
    )


def without_reset(circuit, checks, rounds):
    """The same experiment with resets only at the beginning.

    The outcome of a check is the sum of its last two results.
    """
    result, skip = stim.Circuit(), False
    for operation in circuit.flattened():
        records = result.num_measurements
        if operation.name == "R" and records:
            skip = True  # with its time step
        elif operation.name == "TICK" and skip:
            skip = False
        elif operation.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            now = {records + target.value for target in operation.targets_copy()}
            # the others are of the first round, or of data qubits
            before = {r - checks for r in now if checks <= r < checks * rounds}
            result.append(
                operation.name,
                [stim.target_rec(r - records) for r in sorted(now ^ before)],
                operation.gate_args_copy(),
            )
        else:
            result.append(operation)
    return result


def four_layers(circuit):
    """`with_cz` has a time step for Hadamard gates before, between and after the four CZ gates of a
    check, and the authors have none in the middle, between the second and the third. The few qubits
    with a gate there have no CZ gate before it, or none after it. So this gate can move to an
    earlier or a later time step.
    """
    steps = [[]]
    for operation in circuit.flattened():
        if operation.name == "TICK":
            steps.append([])
        else:
            steps[-1].append(operation)

    def qubits(step, *names):
        return {
            target.value
            for operation in steps[step]
            if operation.name in names
            for target in operation.targets_copy()
        }

    # 0 is a reset and 10 a measurement
    turned = {i: qubits(i, "H") for i in range(len(steps)) if i % 11 in (1, 3, 5, 7, 9)}
    for middle in range(5, len(steps), 11):
        earlier = turned[middle] - qubits(middle - 1, "CZ")
        turned[middle - 2] ^= earlier
        turned[middle + 2] ^= turned.pop(middle) - earlier

    result = stim.Circuit()
    for i, operations in enumerate(steps):
        if i % 11 == 5:
            continue
        if i:
            result.append("TICK")
        if i in turned:
            result.append("H", sorted(turned[i]))
        for operation in operations:
            if operation.name != "H":
                result.append(operation)
    return result


def build(circuit, code, rounds, p, reset):
    circuit = four_layers(codes.with_cz(circuit))
    if not reset:
        circuit = without_reset(circuit, len(code.hx) + len(code.hz), rounds)
    return noise(p).apply(circuit)


def one_memory(basis, d, p, reset):
    """The checks have their gates in the order of the library, but with left and right exchanged."""
    code = codes.surface_code(d)
    mirrored = (
        np.array([0, 3, 4, 1, 2])[code.schedule[0]],
        np.array([0, 2, 1, 4, 3])[code.schedule[1]],
    )
    code = codes.CheckMatrices(code.hx, code.hz, mirrored)
    return build(code.memory(d, basis, common_readout="two steps"), code, d, p, reset)


def memory(d, p, reset):
    second = str(one_memory("Z", d, p, reset)).replace(
        "OBSERVABLE_INCLUDE(0)", "OBSERVABLE_INCLUDE(1)"
    )
    return one_memory("X", d, p, reset) + stim.Circuit(second)


def stability(rounds, p, reset):
    code = codes.stability_patch(4)
    return build(code.stability(rounds, "Z", common_readout="two steps"), code, rounds, p, reset)


study = Study(
    paper="2408.00758",
    title="To reset, or not to reset -- that is the question",
    authors="G. P. Geher, M. Jastrzebski, E. T. Campbell, O. Crawford",
    journal="arXiv:2408.00758 (2024)",
    items=[
        Item("Quantum memory", build=memory, decoder="pymatching"),
        Item("Stability experiment", build=stability, decoder="pymatching"),
    ],
)
