"""An experiment that was a circuit in Python, and is now a program in LogicalQ, still has the same faults.

Here are the circuits as they were before. Each fault of the program flips the same detectors and the same observable, with the same
probability. So a published number is compared with the same experiment as before.
"""

import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import stim

sys.path.insert(0, str(Path(__file__).parents[1] / "reproductions"))

from run import load

from scalerqec import CustomNoiseModel, NoiseModel, SD6NoiseModel, SI1000NoiseModel, codes


def surface_2108_10457(noise, d, basis, p):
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


def mirrored(d):
    """The surface code, with the gates of the checks in the order of the library, but with left and right exchanged."""
    code = codes.surface_code(d)
    order = (
        np.array([0, 3, 4, 1, 2])[code.schedule[0]],
        np.array([0, 2, 1, 4, 3])[code.schedule[1]],
    )
    return codes.CheckMatrices(code.hx, code.hz, order)


def waiting(circuit, some):
    """One more time step after some of a round: the reset (0), four gates, and the measurement (5)."""
    result, step = stim.Circuit(), 0
    for operation in circuit:
        result.append(operation)
        if operation.name == "TICK":
            if step in some:
                result.append("TICK")
            step = (step + 1) % 6
    return result


def square_grid_2302_02192(noise, basis, d, p):
    """The data are measured after the ancillas."""
    circuit = mirrored(d).memory(4 * d, basis, common_readout="two steps").flattened()
    pause = noise == "SI1000"
    result = stim.Circuit()
    for op in waiting(circuit, (0, 1, 3, 4) if pause else ()):
        targets = [target.value for target in op.targets_copy()]
        if op.name in ("M", "MX") and min(targets) < d * d:
            result.append(op.name, [q for q in targets if q >= d * d])
            result += stim.Circuit("TICK\n" * (1 + pause))
            result.append(op.name, [q for q in targets if q < d * d])
        else:
            result.append(op)
    return (SI1000NoiseModel if pause else SD6NoiseModel)(p).apply(result)


def memory_2302_07395(basis, d, p):
    circuit = mirrored(d).memory(d, basis, common_readout="two steps").flattened()
    return SI1000NoiseModel(p).apply(waiting(circuit, (0, 1, 3, 4)))


def between_perfect(code, basis, rounds, noise, layers):
    """Rounds between perfect measurements of all checks and of a logical operator. Each round has these layers after the reset:
    the gates with a number, or a time step in which all qubits wait."""
    steps, checks = np.vstack(code.schedule), len(code.hx) + len(code.hz)
    of_x, data = np.arange(checks) < len(code.hx), steps.shape[1]
    ancillas, ((x,), (z,)) = data + np.arange(checks), code.logicals
    x, z = x * (basis != "Z"), z * (basis != "X")
    logical = "*".join(f"{'.XZY'[a + 2 * b]}{q}" for q, (a, b) in enumerate(zip(x, z)) if a or b)
    products = [
        "*".join(f"{'X' if kind else 'Z'}{q}" for q in np.flatnonzero(row))
        for kind, row in zip(of_x, steps)
    ]
    perfect = stim.Circuit(f"MPP {' '.join(products)}")
    ends = stim.Circuit(f"MPP {logical}\nOBSERVABLE_INCLUDE(0) rec[-1]")
    unchanged = stim.Circuit(
        "\n".join(f"DETECTOR rec[-{i}] rec[-{i + checks}]" for i in range(checks, 0, -1))
    )

    one = stim.Circuit()
    one.append("RX", ancillas[of_x])
    one.append("R", ancillas[~of_x])
    one.append("TICK")
    for layer in layers:
        for check, qubit in np.argwhere(steps == int(layer)) if layer != "-" else ():
            one.append("CX", [ancillas[check], qubit] if of_x[check] else [qubit, ancillas[check]])
        one.append("TICK")
    one.append("MX", ancillas[of_x])
    one.append("M", ancillas[~of_x])
    one += unchanged
    one.append("TICK")
    return ends + perfect + noise.apply(one * rounds) + perfect + unchanged + ends


def three_rounds_2302_07395(basis, d, p):
    return between_perfect(mirrored(d), basis, 3, SI1000NoiseModel(p), "-1-23-4-")


def idling_2409_17595(d, p):
    noise = NoiseModel(p, p_idle=p, p_after_meas=p)
    return between_perfect(codes.surface_code(d), "Y", 3 * d, noise, "1234")


def one_patch_2312_04522(d, compare):
    """One patch without a yoke is written with Stim for the other experiments of this paper."""
    return import_module("s2312_04522").yoked(1, 0, d, 4 * d, compare)


def memory_2312_11605(experiment, d, rounds, p):
    circuit = codes.surface_code(d).memory(rounds, experiment[0], common_readout="two steps")
    wait = f"DEPOLARIZE1({p / 10})"
    after = {"two-qubit gate": f"DEPOLARIZE2({p})", "reset": wait, "measurement": wait}
    noise = CustomNoiseModel(after, wrong={"measurement": p}, idle=wait)
    return noise.apply(waiting(circuit.flattened(), (0, 1, 3, 4)))


BEFORE = {
    ("2302.02192", "Square grid"): (
        square_grid_2302_02192,
        [
            {"noise": noise, "basis": basis, "d": d, "p": 0.001}
            for noise in ("uniform", "SI1000")
            for basis in "XZ"
            for d in (3, 5)
        ],
    ),
    ("2302.07395", "Memory of logical X and Z"): (
        memory_2302_07395,
        [{"basis": basis, "d": d, "p": 0.001} for basis in "XZ" for d in (3, 5)],
    ),
    ("2302.07395", "Three rounds between perfect measurements"): (
        three_rounds_2302_07395,
        [{"basis": basis, "d": d, "p": 0.001} for basis in "XYZ" for d in (3, 5)],
    ),
    ("2312.04522", "Logical errors of one patch, plain matching"): (
        one_patch_2312_04522,
        [{"d": 3, "compare": compare} for compare in ("X", "Z", "XZ")],
    ),
    ("2312.11605", "Quantum memory"): (
        memory_2312_11605,
        [{"experiment": e, "d": d, "rounds": d + 1, "p": 0.003} for e in "XZ" for d in (3, 5)],
    ),
    ("2409.17595", "Idling surface code"): (idling_2409_17595, [{"d": 3, "p": 0.001}]),
    ("2108.10457", "Surface code, SD6 and SI1000, matching"): (
        surface_2108_10457,
        [
            {"noise": noise, "d": d, "basis": basis, "p": p}
            for noise in ("SD6", "SI1000")
            for basis in "XZ"
            for d, p in ((3, 0.002), (5, 0.0007))
        ],
    ),
}


def faults(circuit: stim.Circuit) -> dict[tuple[str, ...], float]:
    """Which detectors and observables are flipped together, and how likely an odd number of these faults is."""
    found: dict[tuple[str, ...], float] = {}
    for e in circuit.detector_error_model().flattened():
        if e.type == "error":
            flips, p = tuple(sorted(map(str, e.targets_copy()))), e.args_copy()[0]
            q = found.get(flips, 0.0)
            found[flips] = p + q - 2 * p * q
    return found


@pytest.mark.parametrize(
    ("paper", "name", "known"),
    [(*key, x) for key, (_, some) in BEFORE.items() for x in some],
    ids=str,
)
def test_the_program_has_the_faults_of_the_circuit(paper, name, known):
    item = next(x for x in load(paper).items if x.name == name)
    before, now = BEFORE[paper, name][0](**known), item.circuit(known)
    assert (before.num_detectors, before.num_observables) == (
        now.num_detectors,
        now.num_observables,
    )
    old, new = faults(before), faults(now)
    assert old.keys() == new.keys() and len(old) > 100
    assert new == pytest.approx(old, rel=1e-9)


@pytest.mark.parametrize("kind", ["paths", "loops"])
@pytest.mark.parametrize("r", [1, 2, 3])
def test_the_codes_with_holes_have_the_graph_of_1308_6270(kind, r):
    """Before, every data qubit was written as an edge between the two checks that see it, or from one check to a hole."""
    p, study = 0.01, load("1308.6270")
    script = sys.modules["s1308_6270"]
    data, checks, logical = script.lattice(r, kind)
    sites = [(2 * i, 2 * j) for j in range(9 * r - 1) for i in range(9 * r - 1)]
    order = sites if kind == "loops" else sorted(checks["Z"], key=lambda q: (q[1], q[0]))
    number = {q: k for k, q in enumerate(order)}
    old = {}
    for q in data:
        seen = [
            f"D{number[c]}" for c in script.neighbors(q, checks["Z" if kind == "paths" else "X"])
        ]
        if len(seen) == 2 or kind == "paths" and script.at_a_hole(r, q, 4 * r):
            old[tuple(sorted(seen + ["L0"] * (q in logical)))] = p
    item = next(x for x in study.items if x.name == f"Perfect syndromes, {kind}")
    assert faults(item.circuit({"r": r, "p": p})) == pytest.approx(old, rel=1e-9)
    assert len(old) > 100
