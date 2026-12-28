"""The reader of circuits decides what a theorem is about, so it is compared with Stim itself."""

import json
from fractions import Fraction

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.certify import _lean as lean
from scalerqec.certify._model import (
    Edge,
    Program,
    Unsupported,
    circuit_text,
    effects,
    error_model,
    matching_graph,
    plain_model,
    read_circuit,
)
from scalerqec.certify._strip import edge_prices, find_strip

UNITARY = {name: data for name, data in stim.gate_data().items() if data.is_unitary}
ONE = [name for name, data in UNITARY.items() if data.is_single_qubit_gate]
TWO = [name for name, data in UNITARY.items() if data.is_two_qubit_gate]
RESET = ["R", "RX", "RY"]
MEASURE = ["M", "MX", "MY", "MR", "MRX", "MRY"]
PRODUCT = ["MXX", "MYY", "MZZ"]


def random_circuit(rng: np.random.Generator, qubits: int, length: int) -> stim.Circuit:
    """Gates and measurements at random, with single faults ``E(1/8)`` in between. Every result is a
    detector.
    """
    out = stim.Circuit()
    for _ in range(length):
        a, b = (int(q) for q in rng.permutation(qubits)[:2])
        kind = rng.integers(8)
        before = out.num_measurements
        if kind <= 1:
            out.append(str(rng.choice(ONE)), [a])
        elif kind <= 3:
            out.append(str(rng.choice(TWO)), [a, b])
        elif kind == 4:
            out.append(str(rng.choice(RESET if rng.random() < 0.3 else MEASURE)), [a])
        elif kind == 5:
            out.append(str(rng.choice(PRODUCT)), [a, b])
        elif kind == 6:
            k = int(rng.integers(1, qubits + 1))
            factors = [f"{rng.choice(list('XYZ'))}{q}" for q in rng.permutation(qubits)[:k]]
            name = str(rng.choice(["MPP", "SPP", "SPP_DAG"]))
            out += stim.Circuit(
                f"{name} " + ("!" if rng.random() < 0.5 else "") + "*".join(factors)
            )
        else:
            fault = [
                f"{rng.choice(list('XYZ'))}{q}"
                for q in rng.permutation(qubits)[: rng.integers(1, 3)]
            ]
            out += stim.Circuit("E(0.125) " + " ".join(fault))
        for i in range(out.num_measurements - before):
            out += stim.Circuit(f"DETECTOR rec[{-1 - i}]")
    return out


def flips_in_stim(circuit: stim.Circuit) -> list[int]:
    """For each fault the measurement results that it inverts, by Stim's frame simulator.

    After a reset, Stim may leave the operator in the frame that stabilizes the fresh state. This
    has no effect on the state, and it could only be seen in results that are random anyway. Our
    frames are clean after a reset, so we remove it.
    """
    faults = sum(ins.name == "E" for ins in circuit)
    sim = stim.FlipSimulator(
        batch_size=max(1, faults),
        disable_stabilizer_randomization=True,
        num_qubits=circuit.num_qubits,
    )
    seen = 0
    for ins in circuit:
        if ins.name == "E":
            for t in ins.targets_copy():
                mask = np.zeros((sim.num_qubits, sim.batch_size), dtype=bool)
                mask[t.value, seen] = True
                sim.broadcast_pauli_errors(pauli=t.pauli_type, mask=mask)
            seen += 1
        else:
            sim.do(ins)
            if ins.name in RESET or ins.name in ("MR", "MRX", "MRY"):
                for q in ins.targets_copy():
                    for k in range(sim.batch_size):
                        sim.set_pauli_flip(0, qubit_index=q.value, instance_index=k)
    flips = sim.get_measurement_flips()
    return [sum(1 << m for m in range(flips.shape[0]) if flips[m, k]) for k in range(faults)]


def test_faults_spread_as_in_stim():
    rng = np.random.default_rng(5)
    used = set()
    for _ in range(300):
        circuit = random_circuit(rng, int(rng.integers(2, 6)), 60)
        used |= {ins.name for ins in circuit}
        program = read_circuit(circuit)
        # detector k is the single result order[k]
        order = [members[0] for members in program.detectors]
        ours = [e for _, e in effects(program, [1 << m for m in order])]
        assert list(reversed(ours)) == flips_in_stim(circuit)
    assert used == {
        *ONE,
        *TWO,
        *RESET,
        *MEASURE,
        *PRODUCT,
        "MPP",
        "SPP",
        "SPP_DAG",
        "E",
        "DETECTOR",
    }


@pytest.mark.parametrize("name", ["PAULI_CHANNEL_2", "DEPOLARIZE2"])
def test_two_qubit_channels(name):
    """With Bell pairs every Pauli operator on the qubits 0 and 1 has its own symptom."""
    ps = [0.001 * (i + 1) for i in range(15)] if name == "PAULI_CHANNEL_2" else [0.15]
    circuit = stim.Circuit("R 0 1 2 3\nH 0 1\nCX 0 2 1 3")
    circuit.append(name, [0, 1], ps)
    circuit += stim.Circuit(
        "CX 0 2 1 3\nH 0 1\nM 0 1 2 3" + "".join(f"\nDETECTOR rec[{-4 + i}]" for i in range(4))
    )
    compare_with_stim(circuit)


@pytest.mark.parametrize(
    "noise",
    [
        "X_ERROR(0.01)",
        "Y_ERROR(0.02)",
        "Z_ERROR(0.03)",
        "PAULI_CHANNEL_1(0.01,0.02,0.03)",
        "DEPOLARIZE1(0.03)",
        "E(0.1)",
    ],
)
def test_one_qubit_channels(noise):
    line = "E(0.1) Y0" if noise == "E(0.1)" else noise + " 0"
    compare_with_stim(
        stim.Circuit(
            f"R 0 1\nH 0\nCX 0 1\n{line}\nCX 0 1\nH 0\nM(0.005) 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]"
        )
    )


def symptoms(circuit: stim.Circuit) -> dict[int, float]:
    """Total probability of the faults behind each symptom, by our reader."""
    program = read_circuit(circuit)
    sets = len(program.detectors) + len(program.observables)
    out: dict[int, Fraction] = {}
    for p, e in effects(program, [1 << k for k in range(sets)]):
        out[e] = out.get(e, Fraction(0)) + p
    return {e: float(p) for e, p in out.items() if e}


def compare_with_stim(circuit: stim.Circuit, tolerance: float = 1e-9) -> None:
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    theirs: dict[int, float] = {}
    for ins in model.flattened():
        if ins.type == "error":
            effect = 0
            for t in ins.targets_copy():
                effect ^= 1 << (
                    t.val if t.is_relative_detector_id() else model.num_detectors + t.val
                )
            theirs[effect] = theirs.get(effect, 0.0) + ins.args_copy()[0]
    ours = symptoms(circuit)
    assert set(ours) == set(theirs)
    for effect, p in ours.items():
        # Stim merges faults with the same symptom, and it turns depolarizing noise into independent
        # faults
        assert abs(p - theirs[effect]) <= tolerance + 3 * p * sum(ours.values())


@pytest.mark.parametrize(
    "task",
    [
        "surface_code:rotated_memory_x",
        "surface_code:unrotated_memory_z",
        "repetition_code:memory",
        "color_code:memory_xyz",
    ],
)
def test_generated_circuits(task):
    p = 1e-4
    compare_with_stim(
        stim.Circuit.generated(
            task,
            distance=3,
            rounds=3,
            after_clifford_depolarization=p,
            before_round_data_depolarization=p,
            before_measure_flip_probability=p,
            after_reset_flip_probability=p,
        )
    )


def test_probabilities_are_exact_decimals():
    program = read_circuit(
        stim.Circuit("R 0\nX_ERROR(0.1) 0\nDEPOLARIZE1(1e-05) 0\nM 0\nDETECTOR rec[-1]")
    )
    noise = [f.p for op in program.ops if op[0] == "noise" for f in op[1]]
    assert noise == [Fraction(1, 10)] + [Fraction(1, 300000)] * 3


@pytest.mark.parametrize(
    "text, reason",
    [
        ("M 0\nCX rec[-1] 1", "targets of CX"),
        ("MPP X0*Z0*Y1", "^MPP with two factors on the same qubit$"),
        ("HERALDED_ERASE(0.1) 0", "HERALDED_ERASE"),
        ("E(0.1) X0\nELSE_CORRELATED_ERROR(0.1) X1", "ELSE_CORRELATED_ERROR"),
        ("M 0\nOBSERVABLE_INCLUDE(0) Z0", "^OBSERVABLE_INCLUDE with Pauli targets$"),
    ],
)
def test_unknown_instructions_are_refused(text, reason):
    with pytest.raises(Unsupported, match=reason):
        read_circuit(stim.Circuit(text))


def test_constant_results():
    circuit = stim.Circuit(
        "R 0\nX_ERROR(0.25) 0\nM 0\nMPAD(0.125) 0 1\nDETECTOR rec[-1] rec[-3]\nDETECTOR rec[-2]"
    )
    assert symptoms(circuit) == {1: 0.375, 2: 0.125}


def test_all_digits_are_kept():
    """``str(circuit)`` rounds probabilities to six digits, and a proof must not be about the
    rounded circuit.
    """
    p = 0.001 / 3
    circuit = stim.Circuit()
    circuit.append("R", [0, 1])
    circuit.append("X_ERROR", [0], p)
    circuit.append("PAULI_CHANNEL_1", [1], [p, 1e-07, 0])
    circuit += stim.Circuit(
        "REPEAT 3 {\n    M[note](0.0625) 0 1\n    DETECTOR(1, 2) rec[-1]\n}\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    text = circuit_text(circuit)
    assert repr(p) in text and repr(p) not in str(circuit)
    again = stim.Circuit(text)
    assert circuit_text(again) == text
    assert [i.gate_args_copy() for i in again.flattened()] == [
        i.gate_args_copy() for i in circuit.flattened()
    ]
    noise = [f.p for op in read_circuit(circuit).ops if op[0] == "noise" for f in op[1]]
    # no fault of probability zero
    assert noise[:3] == [Fraction(repr(p)), Fraction(repr(p)), Fraction(1, 10**7)]


def test_impossible_circuits():
    detector = "\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    with pytest.raises(Unsupported, match="non-deterministic"):
        plain_model(stim.Circuit("RX 0\nZ_ERROR(0.1) 0\nM 0" + detector))
    with pytest.raises(Unsupported, match="more than one"):
        circuit = stim.Circuit("R 0\nM 0" + detector)
        circuit.insert(1, stim.CircuitInstruction("PAULI_CHANNEL_1", [0], [0.4, 0.3, 0.3000001]))
        read_circuit(circuit)


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_z", "repetition_code:memory"])
@pytest.mark.parametrize("noise", [1e-3, 3e-2])
def test_the_graph_is_the_one_of_pymatching(task, noise):
    """Every edge has PyMatching's detectors and observables, and our integers add up to
    PyMatching's solution weights.
    """
    circuit = stim.Circuit.generated(
        task,
        distance=5,
        rounds=4,
        after_clifford_depolarization=noise,
        before_measure_flip_probability=noise / 3,
        after_reset_flip_probability=noise / 7,
    )
    model = circuit.detector_error_model(decompose_errors=True)
    theirs = pymatching.Matching.from_detector_error_model(model)
    ours = matching_graph(model)
    boundary = theirs.boundary
    seen = {
        frozenset(x for x in (a, b) if x is not None and x not in boundary): (
            d["weight"],
            tuple(sorted(d["fault_ids"])),
        )
        for a, b, d in theirs.edges()
    }
    assert seen.keys() == {frozenset(e.detectors) for e in ours}
    scale = (2**24 - 1) / max(w for w, _ in seen.values())
    for e in ours:
        weight, observables = seen[frozenset(e.detectors)]
        assert observables == e.observables
        assert abs(weight * scale - e.weight) <= 0.5 + 1e-6
    again = pymatching.Matching()
    for e in ours:
        if len(e.detectors) == 2:
            again.add_edge(*e.detectors, weight=e.weight, fault_ids=set(e.observables))
        else:
            again.add_boundary_edge(e.detectors[0], weight=e.weight, fault_ids=set(e.observables))
    x, _ = circuit.compile_detector_sampler(seed=3).sample(300, separate_observables=True)
    assert (again.decode_batch(x) == theirs.decode_batch(x)).mean() > 0.99


@pytest.mark.parametrize("change", ["weight", "observable", "edge"])
def test_another_graph_in_pymatching(change, monkeypatch):
    """There is no theorem if the installed PyMatching does not work on the graph that the theorem
    would be about.
    """
    model = stim.DetectorErrorModel("error(0.1) D0\nerror(0.1) D0 D1\nerror(0.2) D1 L0")
    edges = pymatching.Matching.edges

    def other(self):
        *rest, (a, b, data) = edges(self)
        data = (
            {**data, "weight": 1.001 * data["weight"]}
            if change == "weight"
            else {**data, "fault_ids": {0, 1}}
        )
        return rest if change == "edge" else [*rest, (a, b, data)]

    assert len(matching_graph(model)) == 3
    monkeypatch.setattr(pymatching.Matching, "edges", other)
    with pytest.raises(Unsupported, match="another graph"):
        matching_graph(model)


def test_decomposition_with_wrong_observables():
    """In a code of distance two, Stim may split a fault into edges that do not flip the same
    observables.
    """
    p = 0.001
    c = stim.Circuit("R 0 1 2 3 4 5")
    for r in range(2):
        for a in range(4):
            c.append("CX", [a, 4])
            c.append("DEPOLARIZE2", [a, 4], p)
        c.append("H", [5])
        for a in range(4):
            c.append("CX", [5, a])
            c.append("DEPOLARIZE2", [5, a], p)
        c.append("H", [5])
        c.append("MR", [4, 5], p)
        c += stim.Circuit("DETECTOR rec[-2]" + (" rec[-4]\nDETECTOR rec[-1] rec[-3]" if r else ""))
    c += stim.Circuit(
        "M(0.001) 0 1 2 3\nDETECTOR rec[-1] rec[-2] rec[-3] rec[-4] rec[-6]\n"
        "OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(1) rec[-1] rec[-3]"
    )
    model, remark = error_model(c)
    assert remark.startswith("Stim's decomposition")
    # what PyMatching gets as well
    assert str(model) == str(c.detector_error_model(decompose_errors=True))
    surface = stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=3, rounds=2, after_clifford_depolarization=p
    )
    model, remark = error_model(surface)
    assert not remark and "^" in str(model)


def test_without_a_decomposition():
    triple = stim.Circuit(
        "X_ERROR(0.1) 0\nM 0\n" + "DETECTOR rec[-1]\n" * 3 + "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    model, remark = error_model(triple)
    assert str(model) == str(plain_model(triple))
    assert "without decomposition" in remark


EVERYTHING = """
R 0 1 2 3 # a comment { with a brace
RX 4 5
RY 6
QUBIT_COORDS(1, 2) 0
@ONE@
@TWO@
DEPOLARIZE2[a tag (with) signs](0.015) 0 1 2 3
PAULI_CHANNEL_2(0.01,0.02,0.03,0.04,0.05,0.01,0.02,0.03,0.04,0.05,0,0,0.01,0.02,0.03) 2 3
SPP X0*!Y1*Z2
SPP_DAG Y3
tick
R 0 1 2 3 4 5 6
REPEAT 2 {
    X_ERROR(1e-3) 0 1
    Y_ERROR(5e-05) 2
    Z_ERROR(0.25) 3
    REPEAT 3 {
        DEPOLARIZE1(0.03) 0
        PAULI_CHANNEL_1(0, 0.1, 0.2) 1
    }
    E(0.3) X0 Y1 Z2
    CORRELATED_ERROR(0.3) !X0
    MZ(0.01) 0 !1
    MR 2
    MRZ(0.02) 3
    MPAD(0.125) 0 1
    MZZ(0.01) 0 1
    MPP(0.01) Z0*!Z1 Z2
    DETECTOR(1, 2) rec[-1]
    DETECTOR rec[-1] rec[-9]
    SHIFT_COORDS(0, 1)
}
RX 0 1
RY 2 3
MX(0.01) 0 1
MXX 0 1
DETECTOR rec[-1]
MRX 0
MY 2 3
MYY(0.5) 2 3
MRY(0.1) 2
OBSERVABLE_INCLUDE(1) rec[-1] rec[-2]
OBSERVABLE_INCLUDE(1) rec[-1]
"""

REFUSED = {
    "REPEAT 0 {\nM 0\n}": "zero times",
    "REPEAT 2 {\nM 0": "without an end",
    "M 0\n}": "closing brace",
    "REPEAT 2\nM 0\n}": "bad REPEAT",
    "R 0 { 1": "brace",
    "M(0.1 0": "bad arguments",
    "M[tag 0": "a tag without an end",
    "PAULI_CHANNEL_1(0.5,0.3,0.3) 0": "more than one",
    "X_ERROR(1.5) 0": "more than one",
    "X_ERROR(-0.1) 0": "bad number",
    "RX 0\nM 0\nDETECTOR rec[-1]": "detector 0 is random",
    "MX 0\nOBSERVABLE_INCLUDE(1) rec[-1]": "observable 1 is random",
    "M 0\nDETECTOR rec[-2]": "bad target",
    "M 0\nCX rec[-1] 1": "is not supported",
    "MPP X0*Z0": "same qubit",
    "CX 0 1 2": "odd number",
    "ELSE_CORRELATED_ERROR(0.1) X0": "is not supported",
    "H(0.1) 0": "has no arguments",
}


@pytest.mark.usefixtures("library")
def test_lean_reads_the_same(tmp_path):
    """The two readers have nothing in common, and the theorem is about what Lean has read."""
    one = "\n".join(f"{name} {i % 7}" for i, name in enumerate(ONE))
    two = "\n".join(f"{name} {i % 7} {(i + 3) % 7}" for i, name in enumerate(TWO))
    text = EVERYTHING.replace("@ONE@", one).replace("@TWO@", two)
    circuit = stim.Circuit(text)
    (tmp_path / "raw.stim").write_text(text, encoding="utf8")
    (tmp_path / "tidy.stim").write_text(circuit_text(circuit), encoding="utf8")
    lines = ["import LerProof.Task", "open DecoderProof LerProof"]
    for name in ("raw", "tidy"):
        lines += [f'stim_circuit {name} "{name}.stim"', f'show_statement {name} "{name}.txt"']
    lines.append(
        'def said (s : String) : String := match Stim.readStim s with | .ok _ => "read" | .error e => e'
    )
    lines += [f"#eval said {json.dumps(bad)}" for bad in REFUSED]
    lines.append('#eval said "X_ERROR(0.5) 0\\nREPEAT 1 {\\nM 0\\n}\\nDETECTOR rec[-1]"')
    (tmp_path / "Read.lean").write_text("\n".join(lines) + "\n", encoding="utf8")
    said = lean.compile_file(tmp_path, "Read").messages
    program = read_circuit(circuit)
    assert len(program.ops) > 200 and len(program.detectors) == 5 and len(program.observables) == 2
    assert lean.differences(tmp_path / "raw.txt", program, None) == []
    assert lean.differences(tmp_path / "tidy.txt", program, None) == []
    # the fingerprint does not depend on the way in which the circuit is written
    own = lean.fingerprints(program)
    assert lean.stated_fingerprints(tmp_path / "raw.txt") == own
    assert lean.stated_fingerprints(tmp_path / "tidy.txt") == own
    assert own["circuit"] in said[0]
    other = read_circuit(stim.Circuit(text.replace("0.03", "0.04")))
    assert lean.fingerprints(other) != own
    assert lean.differences(tmp_path / "raw.txt", other, None)
    # Lean's circuit has one more
    fewer = Program(program.ops, program.detectors, program.observables[:-1], program.results)
    assert any(
        "one more line" in wrong for wrong in lean.differences(tmp_path / "raw.txt", fewer, None)
    )
    assert said[-1] == '"read"'
    for message, reason in zip(said[-1 - len(REFUSED) : -1], REFUSED.values()):
        assert reason in message


def edge(detectors, *observables):
    return Edge(1, tuple(detectors), observables)


@pytest.mark.parametrize(
    ("graph", "reason"),
    [
        ([edge([0]), edge([0, 1])], "no edge of the matching graph flips an observable"),
        ([edge([0], 0), edge([0], 1)], "more than one observable"),
        ([edge([0], 0), edge([1], 0), edge([0]), edge([1])], "more than one component"),
        ([edge([0]), edge([0], 0), edge([1, 2])], "no boundary can be reached from detector 1"),
        ([edge([0]), edge([0, 1], 0), edge([0, 1]), edge([1])], "not a cut between two boundaries"),
        ([edge([0], 0), edge([0, 1])], "it is a function of the syndrome"),
    ],
)
def test_graphs_without_two_sides(graph, reason):
    """The theorems are about an observable that divides the graph into two sides."""
    with pytest.raises(Unsupported, match=reason):
        find_strip(graph)


def test_a_graph_with_two_sides():
    strip = find_strip([edge([0], 0), edge([0, 1]), edge([1]), edge([2])])
    assert strip.detectors == [0, 1] and len(strip.edges) == 3
    assert [e.detectors for e in strip.rest] == [(2,)]


def test_a_flip_without_a_detector():
    """No decoder can see it, and the prices of the edges do not count it."""
    text = "R 0 1\nX_ERROR(0.1) 0\nM(0.01) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    circuit = stim.Circuit(text)
    strip = find_strip([edge([0], 0), edge([0])])
    with pytest.raises(Unsupported, match="flips the observable without any detector"):
        edge_prices(strip, read_circuit(circuit))
