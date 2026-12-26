"""The honeycomb code on a torus, and the rotated surface code next to it (Gidney, Newman, Fowler
and Broughton 2021).

The honeycomb code of the named distance d has d x 3d/2 data qubits. The pairs are measured directly
(the noise EM3; then the smallest number of faults that fails is only d/2), or with an ancilla on
every edge (SD6 and SI1000). Of the four logical operators the paper keeps one, V along a column or
H along a pair of rows, and a failure is an error of this one. An experiment has 3 d rounds, and the
result is the logical error rate of d rounds.

In the circuits of the surface code, the data qubits are prepared and turned before the ancillas are
reset. SD6 and SI1000 give an H gate the same noise as a qubit that waits. So this script writes CX
gates, and time steps in which all qubits wait where the authors have H gates.
"""

import stim
from compare import Item, Study
from s2202_11845 import Parts, of_a_cell

from scalerqec import EM3NoiseModel, SD6NoiseModel, SI1000NoiseModel, codes

STATE = {"H": "X", "V": "Z"}


def honeycomb(noise, d, basis, p):
    code, steps = codes.honeycomb_code(d, 3 * d // 2), 9 * d
    memory = one_observable(code, steps, basis)
    if noise == "EM3":
        return EM3NoiseModel(p, p_reset=p / 2, p_meas=p / 2).apply(memory)
    if noise == "SD6":
        return SD6NoiseModel(p).apply(with_cx(code, memory, steps, basis))
    return SI1000NoiseModel(p).apply(with_cz(code, memory, steps, basis))


def one_observable(code, steps, basis):
    """The memory experiment of the library has the operators of both logical qubits.

    Here is only the one of the paper: the pairs that lie on the path, and at the end some qubits of
    the path. (`steps` is a multiple of 6. Then the operator is the one of the start.)
    """
    circuit = code.memory(steps, STATE[basis], final=STATE[basis])
    path = {
        q for q, (x, y) in code.coordinates.items() if (x == 0 if basis == "V" else y in (2, 3))
    }
    results = [{q for q, _ in m} for t in range(steps) for m in code.layers[t % 3]] + [
        {q} for q in code.qubits
    ]
    end = (
        path
        if basis == "H"
        else {q for m in code.layers[0] if {q for q, _ in m} <= path for q, _ in m}
    )
    used = [
        f"rec[{i - len(results)}]"
        for i, m in enumerate(results)
        if m <= (path if len(m) == 2 else end)
    ]
    text = "\n".join(x for x in str(circuit).splitlines() if not x.startswith("OBSERVABLE"))
    return stim.Circuit(f"{text}\nOBSERVABLE_INCLUDE(0) {' '.join(used)}")


def with_cx(code, memory, steps, basis):
    """Two time steps for a layer: the second gates of its pairs are in one step with the first
    gates of the next layer.
    """
    c = Parts(code, memory)
    turn = [f"H {c.data}"] * (basis == "H")
    steps_of_time = [
        f"R {c.everything}",
        *turn,
        f"R {c.ancillas(0)}\nC_ZYX {c.half[0]}",
        f"CX {c.gates(0, 0)}",
    ]
    steps_of_time.append(f"R {c.ancillas(1)}\nC_ZYX {c.data}")
    for t in range(steps - 2):
        steps_of_time.append(f"CX {c.gates(t + 1, 0)} {c.gates(t, 1)}")
        steps_of_time.append(
            f"R {c.ancillas(t + 2)}\nC_ZYX {c.data}\nM {c.ancillas(t)}\n{c.detectors[t]}"
        )
    t = steps - 1
    steps_of_time += [
        f"CX {c.gates(t, 0)} {c.gates(t - 1, 1)}",
        f"M {c.ancillas(t - 1)}\n{c.detectors[t - 1]}",
        f"C_ZYX {c.half[1]}",
    ]
    steps_of_time += [
        f"CX {c.gates(t, 1)}",
        f"M {c.ancillas(t)}\n{c.detectors[t]}",
        *turn,
        f"M {c.data}\n{c.detectors[steps]}",
    ]
    return stim.Circuit(c.places + "\n" + "\nTICK\n".join(steps_of_time))


def with_cz(code, memory, steps, basis):
    """All resets of a round are at its beginning and all measurements at its end."""
    c = Parts(code, memory)
    turn = [f"H {c.data}"] * (basis == "H")
    steps_of_time = [f"R {c.everything}", *turn]
    for t in range(0, steps, 3):
        steps_of_time += [f"R {c.all_ancillas}"] * (t > 0) + [
            f"H {c.all_ancillas}\nC_ZYX {c.half[0]}"
        ]
        for u in t, t + 1, t + 2:
            steps_of_time.append(f"CZ {c.gates(u, 0)}\nC_ZYX {c.half[1]}")
            steps_of_time.append(f"CZ {c.gates(u, 1)}" + f"\nC_ZYX {c.half[0]}" * (u < t + 2))
        steps_of_time += [
            f"H {c.all_ancillas}",
            "\n".join(f"M {c.ancillas(u)}\n{c.detectors[u]}" for u in range(t, t + 3)),
        ]
    return stim.Circuit(
        c.places
        + "\n"
        + "\nTICK\n".join([*steps_of_time, *turn, f"M {c.data}\n{c.detectors[steps]}"])
    )


def surface(noise, d, basis, p):
    """The time steps of a round are the reset (0), four gates, and the measurement (5)."""
    waits, model = ((0, 4), SD6NoiseModel) if noise == "SD6" else ((0, 1, 3, 4), SI1000NoiseModel)
    start, circuit = stim.Circuit(), stim.Circuit("TICK\nTICK")
    for t, step in enumerate(
        str(
            codes.surface_code(d).memory(3 * d, basis, common_readout="two steps").flattened()
        ).split("TICK\n")
    ):
        if t:
            circuit += stim.Circuit("TICK\nTICK" if (t - 1) % 6 in waits else "TICK")
        for op in stim.Circuit(step):
            if op.name not in ("R", "RX", "M", "MX"):
                circuit.append(op)
                continue
            data, ancillas = (
                [q for q in op.targets_copy() if (q.value < d * d) == x] for x in (True, False)
            )
            if ancillas:
                circuit.append(op.name, ancillas)
            if data and op.name[0] == "R":
                start.append(op.name, data)
            elif data:
                circuit += stim.Circuit("TICK\nTICK")
                circuit.append(op.name, data)
    return model(p).apply(start + circuit)


def either(code, **point):
    return (honeycomb if code == "honeycomb" else surface)(**point)


study = Study(
    paper="2108.10457",
    title="A fault-tolerant honeycomb memory",
    authors="C. Gidney, M. Newman, A. Fowler, M. Broughton",
    journal="Quantum 5, 605 (2021)",
    items=[
        Item(
            "Honeycomb code, EM3, matching",
            build=honeycomb,
            decoder="pymatching",
            convert=of_a_cell,
        ),
        Item(
            "Honeycomb code, SD6, matching",
            build=honeycomb,
            decoder="pymatching",
            convert=of_a_cell,
        ),
        Item(
            "Honeycomb code, SI1000, matching",
            build=honeycomb,
            decoder="pymatching",
            convert=of_a_cell,
        ),
        Item(
            "Surface code, SD6 and SI1000, matching",
            build=surface,
            decoder="pymatching",
            convert=of_a_cell,
        ),
        Item(
            "Both codes, correlated matching",
            build=either,
            decoder="correlated",
            convert=of_a_cell,
            tolerance=0.25,
            why="The decoder of the paper is not public. PyMatching with correlations uses the same idea, but not the same rules.",
        ),
    ],
)
