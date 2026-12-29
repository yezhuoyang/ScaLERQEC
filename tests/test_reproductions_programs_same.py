"""An experiment that was a circuit in Python, and is now a program in LogicalQ, still has the same faults.

Here are the circuits as they were before. Each fault of the program flips the same detectors and the same observable, with the same
probability. So a published number is compared with the same experiment as before.
"""

import re
import sys
from importlib import import_module
from pathlib import Path

import numpy as np
import pytest
import stim

sys.path.insert(0, str(Path(__file__).parents[1] / "reproductions"))

from noises import noise_of
from run import load

from scalerqec import (
    CustomNoiseModel,
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    codes,
    logical_error_rate,
)
from scalerqec.feedback.text import from_text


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


STEANE = [(0, 1, 3, 5), (1, 2, 3, 4), (3, 4, 5, 6)]
"""The checks as `p2208_05601` measures them: they are the numbers 1, 0 and 2 of `Color(3)`, and 3 more for Z."""


@pytest.mark.parametrize("basis", "XZ")
def test_the_round_with_cat_states_is_that_of_2208_05601(basis):
    p, study = 0.01, import_module("s2208_05601")
    code = codes.color_code(3).hx
    to = [0, 1, 2, 5, 3, 4, 6]  # the numbers of the qubits in the program
    assert [sorted(to[q] for q in np.flatnonzero(row)) for row in code] == [*map(list, STEANE)]
    groups = [(b, [to[q] for q in np.flatnonzero(row)]) for b in "ZX" for row in code]
    products = ["*".join(f"{b}{q}" for q in face) for b, face in groups]
    look = f"MPP {' '.join(products)} {'*'.join(f'{basis}{q}' for q in range(3))}"
    text = [look, *study.one_round(groups, 7, p), look]
    before, after = {}, {}
    for k, number in enumerate((4, 3, 5, 1, 0, 2)):  # 7 results, then 4 for each check, then 7
        result = " ".join(f"rec[{i - 38}]" for i in range(7 + 4 * k, 11 + 4 * k))
        before[number] = f"DETECTOR rec[{k - 38}] {result}"
        after[number] = f"DETECTOR {result} rec[{k - 7}]"
    text += [some[i] for some in (before, after) for i in range(6)]
    old = faults(stim.Circuit("\n".join([*text, "OBSERVABLE_INCLUDE(0) rec[-32] rec[-1]"])))
    noise = noise_of("2208.05601", "d = 3")(p=p, data=range(7))
    of = import_module("p2208_05601").ShorRound.trial(observables=basis, unproved=True)
    new = faults(of.circuit(noise))
    assert old.keys() == new.keys() and len(old) == 99
    assert new == pytest.approx(old, rel=1e-9)


def fails(bits):
    """Whether two corrections of at most one qubit, by the results of the program and then by the checks of the state, flip
    an odd number of qubits."""
    used, now = bits[:, :3], bits[:, 3:]
    return used.any(axis=1) ^ (used != now).any(axis=1)


@pytest.mark.parametrize(
    "rule, exact", [("AdaptiveWeak", 4.17511e-4), ("AdaptiveStrong", 1.66242e-3)]
)
def test_the_rules_of_2208_05601_have_their_rates(rule, exact):
    """The program with its decisions runs as a dynamic circuit, with the noise of the paper. The exact rate is from the distribution
    of the error on the data and of the last syndrome, round by round, for p = 0.001. The circuits of the study have it, too."""
    p, made = 0.001, getattr(import_module("p2208_05601"), rule).compile(unproved=True)
    text = str(made.program)
    for old, new in (
        (r"^( *)H (\d+)$", rf"\1H \2\n\1DEPOLARIZE1({p}) \2"),
        (r"^( *)(C[XZ]) (\d+) ([0-6])$", rf"\1\2 \3 \4\n\1DEPOLARIZE2({p}) \3 \4"),
        (r"= MX (\d+)$", rf"= MX({p}) \1"),
    ):
        text, n = re.subn(old, new, text, flags=re.MULTILINE)
        assert n % 24 == 0 < n
    checks = ["*".join(f"{b}{q}" for q in face) for b in "ZX" for face in STEANE]
    logical = "*".join(f"Z{q}" for q in range(7))
    zero = stim.Tableau.from_stabilizers(map(stim.PauliString, [*checks, logical])).to_circuit()
    ends = [f"LET u{i} = {made.bits['u'][k]}" for i, k in enumerate((4, 3, 5))]
    ends += [f"w{i} = MPP {check}" for i, check in enumerate(checks[:3])]
    ends += [f"l = MPP {logical}", "f = CALL fails u0 u1 u2 w0 w1 w2", "OBSERVABLE_INCLUDE(0) l f"]
    of = from_text("\n".join([str(zero), text, *ends]), {"fails": fails})
    found = logical_error_rate(of, rel_err=0.03, seconds=30, seed=1)
    assert found.ler == pytest.approx(exact, rel=0.08)
