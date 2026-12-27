"""The circuits of 2407.13826 as they were written before there was a language. The tests compare the new ones with them."""

import itertools

import numpy as np
import stim

from scalerqec import NoiseModel, SI1000NoiseModel, codes


def two_readouts(experiment, ancillas, d):
    """A memory experiment for logical Z, or a stability experiment for the product of all X checks."""
    if experiment == "memory":
        code = codes.surface_code(d)
        (observable,) = code.logicals[1]  # a set of data qubits
    else:  # a patch with four Z sides, after exchanging X and Z
        code = codes.stability_patch(d)
        code = codes.CheckMatrices(code.hz, code.hx, code.schedule[::-1])
    steps = np.vstack(code.schedule)
    checks, n = steps.shape
    of_x = np.arange(checks) < len(code.hx)
    first, second = n + np.arange(checks), n + checks + np.arange(checks)
    used = [first, second][:ancillas]
    ancilla, data = np.hstack(used), np.arange(n)
    # the ancillas of X checks begin and end with a Hadamard gate
    turned = np.hstack([a[of_x] for a in used])

    circuit, outcomes, count = stim.Circuit(), [[] for _ in range(checks)], 0
    circuit.append("R", [*data, *ancilla])
    for t in range(d):
        if t:
            circuit.append("R", ancilla)
        circuit.append("TICK")
        circuit.append("H", turned)
        circuit.append("TICK")
        for step in 1, 2, 3, 4:
            for check, qubit in np.argwhere(steps == step):
                circuit.append(
                    "CX", [first[check], qubit] if of_x[check] else [qubit, first[check]]
                )
            circuit.append("TICK")
        if ancillas == 2:
            for a, b, x in zip(first, second, of_x):
                circuit.append("CX", [b, a] if x else [a, b])
            circuit.append("TICK")
        circuit.append("H", turned)
        circuit.append("TICK")
        circuit.append("M", ancilla)
        for _i in range(ancillas):
            for check in range(checks):
                outcomes[check].append(count)
                count += 1
        if t < d - 1:
            circuit.append("TICK")
        if t == 0:
            if ancillas == 2:
                circuit.append("R", ancilla)
            circuit.append("TICK")
            circuit.append("TICK")
    circuit.append("M", data)
    results = count + data
    count += n

    def detector(*records):
        circuit.append("DETECTOR", [stim.target_rec(int(r) - count) for r in records])

    # At the end, the data are compared with the last readout of the first ancilla in a memory
    # experiment, and of the second one in a stability experiment.
    last = -ancillas if experiment == "memory" else -1
    for check, values in enumerate(outcomes):
        if not of_x[check]:  # it is known at the beginning and at the end
            detector(values[0])
            detector(values[last], *results[steps[check] > 0])
        for before, after in itertools.pairwise(values):
            detector(before, after)
    logical = (
        results[observable > 0]
        if experiment == "memory"
        else [outcomes[check][-ancillas] for check in np.flatnonzero(of_x)]
    )
    circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(int(r) - count) for r in logical], 0)
    return circuit


def biased(experiment, ancillas, d, p, bias):
    """All operations fail with probability p, also waiting for a time step, but measurements are
    `bias` times as noisy.
    """
    return NoiseModel(p, p_idle=p, p_meas=bias * p).apply(two_readouts(experiment, ancillas, d))


def superconducting(experiment, ancillas, d, p):
    return SI1000NoiseModel(p).apply(two_readouts(experiment, ancillas, d))
