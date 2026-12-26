"""The Lean side of the Clifford engine: the gate table against Stim; the verified checker against
the C++ compiler, against Stim's own frame simulator, and against corrupted certificates; and the
definitions of quantum mechanics that the theorems are about against a state-vector simulation.

The tests that need the checker are skipped unless `lake build` has run in verified/core.
"""

import collections
import functools
import itertools
import pathlib
import random
import re
import shutil
import subprocess
import sys

import numpy as np
import pytest
import stim

ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "verified" / "tools"))
import certify  # noqa: E402

GATES_LEAN = ROOT / "verified" / "core" / "ScalerCore" / "Gates.lean"
GATES_H = ROOT / "QEPG" / "engine" / "scaler_gates.h"
UNITARY = sorted(
    name
    for name, data in stim.gate_data().items()
    if data.is_unitary and name not in ("SPP", "SPP_DAG")
)


# ---- the gate table ----


def lean_table():
    """name -> (qubits, scale, matrix, image, negative), read from the source of Gates.lean."""
    rows = re.findall(
        r'⟨"(\w+)", (\d), (\d), (\[\[.*\]\]), (\[[\d, ]+\]), (\d+)⟩',
        GATES_LEAN.read_text(encoding="utf-8"),
    )
    return {
        n: (int(q), int(s), np.array(eval(m, {"I": 1j}), dtype=complex), eval(im), int(neg))
        for n, q, s, m, im, neg in rows
    }


def test_the_table_has_all_of_stims_unitary_gates():
    assert list(lean_table()) == UNITARY and len(UNITARY) == 46


@pytest.mark.parametrize("name", UNITARY)
def test_matrices_are_stims_up_to_a_phase(name):
    _, scale, matrix, _, _ = lean_table()[name]
    ours, theirs = matrix / np.sqrt(scale), np.array(stim.gate_data(name).unitary_matrix)
    phase = np.vdot(theirs, ours) / len(ours)
    assert abs(phase) == pytest.approx(1, abs=1e-6)
    np.testing.assert_allclose(ours, phase * theirs, atol=1e-6)


@pytest.mark.parametrize("name", UNITARY)
def test_rows_are_stims_tableaus(name):
    qubits, _, _, image, negative = lean_table()[name]
    tableau = stim.gate_data(name).tableau
    outputs = [f(k) for k in range(qubits) for f in (tableau.x_output, tableau.z_output)]
    for i, p in enumerate(outputs):
        xs, zs = p.to_numpy()
        assert image[i] == sum(int(xs[k]) << 2 * k | int(zs[k]) << 2 * k + 1 for k in range(qubits))
        assert (negative >> i & 1) == (p.sign == -1)
    assert len(image) == len(outputs) and negative < 1 << len(outputs)


def test_the_c_header_has_the_same_rows():
    rows = re.findall(
        r'\{"(\w+)", (\d), \{(\d+), (\d+), (\d+), (\d+)\}, (\d+)\}', GATES_H.read_text()
    )
    table = lean_table()
    assert [r[0] for r in rows] == list(table)
    for name, q, *image, negative in rows:
        qubits, _, _, ours, minus = table[name]
        assert (int(q), [int(x) for x in image], int(negative)) == (
            qubits,
            (ours + [0, 0])[:4],
            minus,
        )


# ---- the checker ----


@pytest.fixture(scope="module")
def exe():
    if shutil.which("lake") is None or not (certify.CORE / ".lake").exists():
        pytest.skip("this needs Lean and `lake build` in verified/core")
    return certify.checker()


@pytest.fixture(scope="module")
def engine():
    return pytest.importorskip("scalerqec._engine")


def test_lean_prints_the_c_header(exe, tmp_path):
    subprocess.run(
        ["lake", "build", "emit"], cwd=certify.CORE, check=True, stdout=subprocess.DEVNULL
    )
    subprocess.run(
        [exe.with_name(exe.name.replace("check", "emit")), "--gates", tmp_path / "gates.h"],
        check=True,
    )
    assert (tmp_path / "gates.h").read_text() == GATES_H.read_text()


NOISE_ARGS = {
    "X_ERROR": 1,
    "Y_ERROR": 1,
    "Z_ERROR": 1,
    "DEPOLARIZE1": 1,
    "DEPOLARIZE2": 1,
    "PAULI_CHANNEL_1": 3,
    "PAULI_CHANNEL_2": 15,
    "HERALDED_ERASE": 1,
    "HERALDED_PAULI_CHANNEL_1": 4,
    "I_ERROR": 1,
    "II_ERROR": 1,
}


def random_circuit(seed, qubits=5, length=45):
    """A random circuit with all kinds of instructions, most of them with several targets."""
    rng = random.Random(seed)
    records = 0  # so far

    # targets for one or two applications of a k-qubit gate; a qubit may be used by both
    def some(k=1):
        return sum((rng.sample(range(qubits), k) for _ in range(rng.randint(1, 2))), [])

    def paulis(invert):
        qs = rng.sample(range(qubits), rng.randint(1, 3))
        return [
            ("!" if invert and rng.random() < 0.3 else "") + rng.choice("XYZ") + str(q) for q in qs
        ]

    def lookbacks(limit):
        return [
            f"rec[-{rng.randint(1, records)}]" for _ in range(rng.randint(0, min(limit, records)))
        ]

    def flat(size):
        nonlocal records
        lines = []
        for _ in range(size):
            kind = rng.choice(
                ["gate"] * 6
                + ["noise"] * 3
                + ["measure"] * 3
                + [
                    "reset",
                    "MPP",
                    "SPP",
                    "chain",
                    "MPAD",
                    "pair",
                    "detector",
                    "observable",
                    "feedback",
                    "feedback",
                    "note",
                ]
            )
            words = None
            if kind == "gate":
                name = rng.choice(UNITARY)
                words = [name] + some(
                    stim.gate_data(name).num_qubits
                    if hasattr(stim.gate_data(name), "num_qubits")
                    else len(stim.gate_data(name).tableau)
                )
            elif kind == "noise":
                name, n = rng.choice(list(NOISE_ARGS.items()))
                pair = name in ("DEPOLARIZE2", "PAULI_CHANNEL_2", "II_ERROR")
                words = [f"{name}({','.join(['0.01'] * n)})"] + some(2 if pair else 1)
                records += (len(words) - 1) * name.startswith("HERALDED")
            elif kind == "measure":
                name = rng.choice(["M", "MX", "MY", "MR", "MRX", "MRY"])
                words = [name + rng.choice(["", "(0.01)"])] + [
                    rng.choice(["", "!"]) + str(q) for q in some()
                ]
                records += len(words) - 1
            elif kind == "reset":
                words = [rng.choice(["R", "RX", "RY"])] + some()
            elif kind == "pair":
                words = [rng.choice(["MXX", "MYY", "MZZ"])] + [
                    rng.choice(["", "!"]) + str(q) for q in some(2)
                ]
                records += (len(words) - 1) // 2
            elif kind in ("MPP", "SPP"):
                n = rng.randint(1, 2)
                words = [rng.choice(["SPP", "SPP_DAG"]) if kind == "SPP" else "MPP"] + [
                    "*".join(paulis(True)) for _ in range(n)
                ]
                records += n * (kind == "MPP")
            elif kind == "chain":
                lines.append(" ".join(["E(0.1)"] + paulis(False)))
                if rng.random() < 0.6:
                    words = ["ELSE_CORRELATED_ERROR(0.2)"] + paulis(False)
            elif kind == "MPAD":
                words = ["MPAD"] + [rng.randint(0, 1) for _ in range(rng.randint(1, 2))]
                records += len(words) - 1
            elif kind == "detector":
                words = ["DETECTOR"] + lookbacks(4)
            elif kind == "observable":
                words = (
                    [f"OBSERVABLE_INCLUDE({rng.randint(0, 2)})"]
                    + lookbacks(2)
                    + (paulis(False) if rng.random() < 0.4 else [])
                )
            elif kind == "feedback" and records:
                bit = rng.choice([f"rec[-{rng.randint(1, records)}]"] * 4 + ["sweep[3]"])
                name = rng.choice(["CX", "CY", "CZ", "CZ", "XCZ", "YCZ"])
                sides = [bit, str(rng.randrange(qubits))]
                words = [name] + (
                    sides[::-1]
                    if name in ("XCZ", "YCZ") or name == "CZ" and rng.random() < 0.5
                    else sides
                )
            elif kind == "note":
                words = [rng.choice(["TICK", "SHIFT_COORDS(1, 2)", "QUBIT_COORDS(3) 1"])]
            if words:
                lines.append(" ".join(map(str, words)))
        return lines

    lines = flat(length // 3) + [f"REPEAT {rng.randint(1, 3)} {{"] + flat(length // 3) + ["}"]
    # the block may have run more than once
    records = stim.Circuit("\n".join(lines)).num_measurements
    lines += flat(length // 3) + [f"M {' '.join(map(str, range(qubits)))}"]
    records += qubits
    return stim.Circuit(
        "\n".join(
            lines
            + [f"DETECTOR rec[-{k + 1}] rec[-{rng.randint(1, records)}]" for k in range(qubits)]
            + [f"OBSERVABLE_INCLUDE(1) rec[-{rng.randint(1, records)}]"]
        )
    )


def stim_claims(circuit):
    """What `_engine.sensitivities` should return, computed by Stim: every fault gets its own
    instance of the frame simulator.
    """
    whole = ("E", "ELSE_CORRELATED_ERROR", "DETECTOR", "OBSERVABLE_INCLUDE")

    def steps():
        """(name, targets, instruction) for each application of a gate, without the noise of
        measurements.
        """
        for inst in circuit.flattened():
            name, groups = inst.name, inst.target_groups()
            if name in whole:
                groups = [[t for g in groups for t in g]]
            for g in groups:
                noisy = stim.gate_data(name).produces_measurements and name not in certify.NOISE
                targets = stim.target_combined_paulis(g) if name in ("MPP", "SPP", "SPP_DAG") else g
                yield (
                    name,
                    g,
                    stim.CircuitInstruction(name, targets, [] if noisy else inst.gate_args_copy()),
                )

    n, places, faults = circuit.num_qubits, [], []
    anticommuting = {"X": "Z", "Y": "X", "Z": "X"}
    sim = None
    for simulate in (False, True):  # first find out how many faults there are
        size, serial, atom = max(len(faults), 1), iter(range(10**9)), 0
        if simulate:  # with one more qubit, whose measurements stand for results without a qubit
            sim = stim.FlipSimulator(
                batch_size=size, num_qubits=n + 1, disable_stabilizer_randomization=True
            )

        def error(k, factors):
            for p, q in factors if simulate else ():
                m = np.zeros((n + 1, size), dtype=bool)
                m[q, k] = True
                sim.broadcast_pauli_errors(pauli=p, mask=m)

        def fault(kind, factors):
            k = next(serial)
            if not simulate:
                faults.append(kind)
            error(k, factors)
            return k

        for q in range(n):
            fault("coin", [("Z", q)])
        for name, group, inst in steps():
            qubits = [t.value for t in group]
            if name in certify.NOISE:
                for q in qubits:
                    if not simulate:
                        places.append((atom, q))
                    fault("x", [("X", q)])
                    fault("z", [("Z", q)])
                atom += 1
                if not name.startswith("HERALDED"):
                    continue
            if name in certify.NOTHING_HAPPENS:
                continue
            data = stim.gate_data(name)
            basis = {"M": "Z", "R": "Z", "MR": "Z", "MZZ": "Z"}.get(name, name[-1])
            factors = [(t.pauli_type if name == "MPP" else basis, t.value) for t in group]
            if name == "MPAD" or name in certify.NOISE:
                inst, factors = stim.CircuitInstruction("M", [n]), [("Z", n)]
            # flip the result only: an error before, undone afterwards
            if data.produces_measurements:
                flipper = [(anticommuting[factors[0][0]], factors[0][1])]
                k = fault("rec", flipper)
            if simulate:
                sim.do(inst)
            if data.produces_measurements and not data.is_reset:
                error(k, flipper)
                if factors != [("Z", n)]:
                    fault("coin", factors)
            # Stim keeps the part of a frame that stabilizes the reset qubit; we drop it
            if data.is_reset:
                if simulate:
                    xs, zs, *_ = sim.to_numpy(output_xs=True, output_zs=True)
                    for p, table in ("X", xs), ("Z", zs):
                        m = np.zeros((n + 1, size), dtype=bool)
                        m[qubits[0]] = table[qubits[0]]
                        sim.broadcast_pauli_errors(pauli=p, mask=m)
                fault("coin", factors)

    flips = np.concatenate([sim.get_detector_flips(), sim.get_observable_flips()])
    sets = {
        kind: [np.flatnonzero(flips[:, k]).tolist() for k, f in enumerate(faults) if f == kind]
        for kind in ("x", "z", "rec", "coin")
    }
    sets["coin"] = [list(s) for s in sorted({tuple(s) for s in sets["coin"] if s})]
    claims = {
        "atom": np.array([a for a, _ in places], dtype=np.uint32),
        "qubit": np.array([q for _, q in places], dtype=np.uint32),
    }
    for kind, s in sets.items():
        claims[kind + "_start"] = np.cumsum([0] + [len(x) for x in s])
        claims[kind + "_bits"] = np.array([i for x in s for i in x], dtype=np.uint32)
    return claims


def accept(exe, circuit, claims):
    ok, message = certify.run_checker(exe, certify.certificate(circuit, claims)[0])
    assert ok, f"{message}\n{circuit}"


@pytest.mark.parametrize(
    "task,distance",
    [
        ("repetition_code:memory", 5),
        ("surface_code:rotated_memory_x", 3),
        ("surface_code:rotated_memory_z", 5),
        ("surface_code:unrotated_memory_x", 3),
        ("surface_code:unrotated_memory_z", 3),
        ("color_code:memory_xyz", 5),
    ],
)
def test_compiler_is_right_on_stims_code_circuits(exe, engine, task, distance):
    circuit = stim.Circuit.generated(
        task,
        distance=distance,
        rounds=4,
        after_clifford_depolarization=0.001,
        before_round_data_depolarization=0.001,
        before_measure_flip_probability=0.001,
        after_reset_flip_probability=0.001,
    )
    accept(exe, circuit, engine.sensitivities(str(circuit)))
    if distance == 3:
        accept(exe, circuit, stim_claims(circuit))


@pytest.mark.parametrize("seed", range(40))
def test_random_circuits(exe, engine, seed):
    """The compiler's claims and Stim's are both accepted: Lean's frame simulation, Stim's, and the
    C++ compiler agree.
    """
    circuit = random_circuit(seed)
    accept(exe, circuit, engine.sensitivities(str(circuit)))
    accept(exe, circuit, stim_claims(circuit))


def test_random_circuits_use_everything():
    used = {inst.name for seed in range(40) for inst in random_circuit(seed).flattened()}
    assert used | {"SHIFT_COORDS", "REPEAT"} >= set(stim.gate_data()) - {"MPAD"} and "MPAD" in used


def test_strange_products(exe, engine):
    """Products that name a qubit twice, and an observable that includes Pauli operators."""
    circuit = stim.Circuit("""
        MPP X0*X0*Z1 !Z0*Z0 X1*Y1*Z1*X0*Y0*Z0*X2
        SPP X0*Z2*X0 !Z1
        X_ERROR(0.1) 0 1 2
        OBSERVABLE_INCLUDE(3) rec[-1] X1 Z1 Z0
        M 0 1 2
        DETECTOR rec[-1] rec[-2] rec[-1]
        DETECTOR rec[-6] rec[-5] rec[-4]
        DETECTOR""")
    accept(exe, circuit, engine.sensitivities(str(circuit)))


def test_large_surface_code(exe, engine):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x", distance=11, rounds=11, after_clifford_depolarization=0.001
    )
    accept(exe, circuit, engine.sensitivities(str(circuit)))


@pytest.mark.parametrize("seed", range(6))
def test_wrong_claims_are_refused(exe, engine, seed):
    """Change one claimed set in any way: the checker names exactly that line."""
    rng = random.Random(seed)
    circuit = random_circuit(100 + seed)
    lines, _ = certify.certificate(circuit, engine.sensitivities(str(circuit)))
    outputs = circuit.num_detectors + circuit.num_observables
    claimed = [k for k, line in enumerate(lines) if line.split()[0] in ("site", "result")]
    for k in rng.sample(claimed, 12):
        words = lines[k].split()
        # the set behind this colon
        colon = rng.choice([i for i, w in enumerate(words) if w == ":"])
        end = next((i for i in range(colon + 1, len(words)) if words[i] == ":"), len(words))
        # add or remove one output
        s = {int(w) for w in words[colon + 1 : end]} ^ {rng.randrange(outputs)}
        wrong = " ".join(words[: colon + 1] + [str(i) for i in sorted(s)] + words[end:])
        ok, message = certify.run_checker(exe, lines[:k] + [wrong] + lines[k + 1 :])
        assert not ok and message.startswith(f"refused, line {k + 1}: "), message


def test_other_corruptions_are_refused(exe):
    """A small certificate written by hand, and what must not be accepted instead."""
    good = [
        "R Z0",
        "R X1",
        "CX 1 0",
        "site 0 : 0 :",
        "site 1 : 0 1 : 2",
        "M Z0 Z1",
        "result : 0 1",
        "IF 1 X0",
        "M X1",
        "result : 2",
        "DETECTOR 2",
        "M - Z0",
        "result : 1",
        "DETECTOR 1",
        "OBSERVABLE 0 2",
        "coin : 1",
        "coin : 2",
    ]
    ok, message = certify.run_checker(exe, good)
    assert ok, message

    def refused(lines):
        ok, message = certify.run_checker(exe, lines)
        return not ok and message.startswith("refused")

    def replaced(old, *new):
        assert old in good
        return [y for x in good for y in (new if x == old else [x])]

    assert refused(replaced("coin : 1"))  # a gauge set is missing
    assert refused(replaced("coin : 1", "coin : 1", "coin : 1"))
    assert refused(replaced("coin : 1", "coin : 1", "coin : 0"))
    assert refused(replaced("coin : 1", "coin : 1", "coin :"))
    assert refused(replaced("result : 0 1", "result : 1 0"))  # not increasing
    assert refused(replaced("result : 0 1", "result : 0 0 1"))
    assert refused(replaced("CX 1 0", "CX 0 1"))  # another circuit
    assert refused(replaced("CX 1 0"))
    assert refused(replaced("R X1", "R Z1"))
    assert refused(replaced("IF 1 X0"))
    assert refused(replaced("DETECTOR 2", "DETECTOR 1"))
    assert refused(replaced("DETECTOR 2", "DETECTOR 3"))  # behind the start of the record
    assert refused(replaced("DETECTOR 2", "DETECTOR 0"))
    assert refused(replaced("CX 1 0", "CX 1 1"))
    assert refused(replaced("M Z0 Z1", "M Z0 Z0"))
    assert refused(["result :"])  # no result yet


@pytest.mark.parametrize(
    "line",
    [
        "",
        " ",
        "CX 1",
        "H 1 2",
        "H",
        "CX 1 2 3",
        "NOPE 1",
        "h 1",
        "H -1",
        "H 1_0",
        "H 99999999999",
        "H 16777216",
        "M 1",
        "M W1",
        "R",
        "R X1 X2",
        "PAD 2",
        "site 1 : 2",
        "site : 1 : 2",
        "result 1",
        "coin 1",
        "coin : 16777216",
        "DETECTOR x",
        "OBSERVABLE",
        "OBSERVABLE 16777216",
        "# comment",
        "H  1",
    ],
)
def test_malformed_certificates(exe, line):
    ok, message = certify.run_checker(exe, ["R Z0", line, "R Z1"])
    assert not ok and message.startswith("malformed certificate, line 2")


def test_disagreement_about_the_circuit_is_noticed(engine):
    """Translation compares the noise locations and the number of results with Stim's view of the
    circuit.
    """
    circuit = stim.Circuit("X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1]")
    for other in (
        "X_ERROR(0.1) 1 0\nM 0 1",
        "X_ERROR(0.1) 0\nM 0 1",
        "X_ERROR(0.1) 0 1 1\nM 0 1",
        "X_ERROR(0.1) 0 1\nM 0",
        "X_ERROR(0.1) 0 1\nM 0 1 1",
    ):
        with pytest.raises(ValueError):
            certify.certificate(circuit, engine.sensitivities(other))


def test_the_script(exe, engine, tmp_path):
    (tmp_path / "c.stim").write_text("REPEAT 3 {\nX_ERROR(0.1) 0\nMR 0\nDETECTOR rec[-1]\n}\n")
    p = subprocess.run(
        [sys.executable, certify.__file__, tmp_path / "c.stim", "-o", tmp_path / "c.txt"],
        capture_output=True,
        text=True,
    )
    assert (p.returncode, p.stdout.splitlines(), p.stderr) == (
        0,
        [
            "what faults flip: ok: 15 lines (3 noise locations, 3 measurement results, 0 gauge "
            "sets)",
            "fault table: ok: 3 columns with the rates of the noise",
            "samplers: ok: two chunks of 1024 shots are, bit for bit, those that the theorems are "
            "about",
        ],
        "",
    )
    assert (tmp_path / "c.txt").read_text().splitlines()[:5] == [
        "site 0 : 0 :",
        "M Z0",
        "result : 0",
        "R Z0",
        "DETECTOR 1",
    ]


def test_the_script_names_the_instruction_of_a_wrong_claim(
    exe, engine, tmp_path, monkeypatch, capsys
):
    text = "R 0\nH 0\nMX 0\nDETECTOR rec[-1]"
    (tmp_path / "c.stim").write_text(text)
    wrong = engine.sensitivities(text) | {
        "rec_start": np.array([0, 0]),
        "rec_bits": np.array([], dtype=np.uint32),
    }
    monkeypatch.setattr(engine, "sensitivities", lambda _: wrong)
    monkeypatch.setattr(sys, "argv", ["certify.py", str(tmp_path / "c.stim")])
    with pytest.raises(SystemExit) as end:
        certify.main()
    assert end.value.code == 1
    assert capsys.readouterr().out.splitlines() == [
        "what faults flip: refused, line 4: the result recorded last flips the outputs [0], but "
        "the claim is []",
        "that line comes from: MX 0",
    ]


def test_the_script_notices_a_wrong_fault_table(exe, engine, tmp_path, monkeypatch, capsys):
    """The checker sees what faults flip, but not the table that the compiler makes of it."""
    text = "R 0\nY_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]"
    (tmp_path / "c.stim").write_text(text)
    empty = engine.compile_circuit(text.replace("0.1", "0"))
    monkeypatch.setattr(engine, "compile_circuit", lambda _: empty)
    monkeypatch.setattr(sys, "argv", ["certify.py", str(tmp_path / "c.stim")])
    with pytest.raises(SystemExit) as end:
        certify.main()
    assert end.value.code == 1
    assert capsys.readouterr().out.splitlines() == [
        "what faults flip: ok: 5 lines (1 noise locations, 1 measurement results, 0 gauge sets)",
        "fault table: wrong for 1 sets of outputs, such as a fault of Y_ERROR(0.1): rate 0 "
        "instead of 0.111571775657",
    ]


def test_the_script_says_what_it_cannot_judge(exe, engine, tmp_path, monkeypatch, capsys):
    (tmp_path / "c.stim").write_text(
        "R 0 1\nH 0\nCX 0 1\nDEPOLARIZE1(0.9) 0\nMXX 0 1\nMZZ 0 1\nDETECTOR rec[-1]\nDETECTOR "
        "rec[-2]"
    )
    monkeypatch.setattr(sys, "argv", ["certify.py", str(tmp_path / "c.stim")])
    with pytest.raises(SystemExit) as end:
        certify.main()
    assert end.value.code == 1
    assert "fault table: not checked: this program cannot judge" in capsys.readouterr().out


@pytest.mark.parametrize("function", ["sampler_pattern", "render_pattern"])
def test_the_script_notices_samplers_that_do_something_else(
    exe, engine, tmp_path, monkeypatch, capsys, function
):
    """Here one of the two samplers and the function in its theorem differ by a bit."""
    monkeypatch.syspath_prepend(certify.CORE.parent / "prob")
    import pattern

    rows = getattr(pattern, function)
    monkeypatch.setattr(pattern, function, lambda *given: [row & ~1 for row in rows(*given)])
    (tmp_path / "c.stim").write_text(
        "R 0 1\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1]\nDETECTOR rec[-2]"
    )
    monkeypatch.setattr(sys, "argv", ["certify.py", str(tmp_path / "c.stim")])
    with pytest.raises(SystemExit) as end:
        certify.main()
    assert end.value.code == 1
    assert capsys.readouterr().out.splitlines()[1:] == [
        "fault table: ok: 2 columns with the rates of the noise",
        "samplers: wrong: the samplers do not give the shots that the theorems are about",
    ]


def test_circuits_that_make_no_sense_have_no_weights(exe, tmp_path):
    (tmp_path / "c.txt").write_text("H 2\n", newline="\n")
    codes = [
        subprocess.run([exe, "--weights", n, tmp_path / "c.txt"], capture_output=True).returncode
        for n in ("3", "2", "x")
    ]
    assert codes == [0, 1, 2]


# ---- quantum mechanics ----


def small_circuit(seed):
    """A random circuit on three qubits with at most 2^12 courses of events.

    The quantum part of the proofs excludes observables that include Pauli operators.
    """
    while True:
        circuit = stim.Circuit()
        for inst in random_circuit(seed, qubits=3, length=18).flattened():
            if not (
                inst.name == "OBSERVABLE_INCLUDE"
                and any(
                    t.is_x_target or t.is_y_target or t.is_z_target for t in inst.targets_copy()
                )
            ):
                circuit.append(inst)
        resets = sum(
            len(inst.targets_copy()) for inst in circuit if stim.gate_data(inst.name).is_reset
        )
        if circuit.num_measurements + resets <= 12:
            return circuit
        seed += 1000


def state_vector_simulation(circuit):
    """{(results that are 1, outputs that are 1): probability} for the circuit without its noise,
    with Stim's unitary matrices.
    """
    size = 2**circuit.num_qubits

    def on(qubits, small):
        """The matrix `small` acts on these qubits; the first one is the low bit of its row and
        column numbers.
        """
        big = np.zeros((size, size), dtype=complex)
        for column in range(size):
            for r in range(len(small)):
                row = column
                for k, q in enumerate(qubits):
                    row = row & ~(1 << q) | (r >> k & 1) << q
                big[row, column] = small[r][
                    sum((column >> q & 1) << k for k, q in enumerate(qubits))
                ]
        return big

    def pauli(factors):
        return functools.reduce(
            np.matmul, [on([q], stim.gate_data(p).unitary_matrix) for p, q in factors], np.eye(size)
        )

    # state (its length squared is the probability), results, outputs that are 1
    branches = [(np.eye(size)[0], (), frozenset())]

    def split(P, flip=0, correction=None):
        """Measure P, and either append the result (inverted if `flip`) or, in a reset, correct the
        state if it is -1.
        """
        nonlocal branches
        new = []
        for psi, results, outputs in branches:
            plus, minus = (psi + P @ psi) / 2, (psi - P @ psi) / 2
            if correction is None:
                new += [(plus, results + (flip,), outputs), (minus, results + (1 - flip,), outputs)]
            else:
                new += [(plus, results, outputs), (correction @ minus, results, outputs)]
        branches = [b for b in new if np.vdot(b[0], b[0]).real > 1e-9]

    def record(value):
        nonlocal branches
        branches = [(psi, results + (value,), outputs) for psi, results, outputs in branches]

    def apply(U, condition=lambda results: True):
        nonlocal branches
        branches = [
            (U @ psi if condition(results) else psi, results, outputs)
            for psi, results, outputs in branches
        ]

    def output(i, records):
        nonlocal branches
        branches = [
            (psi, results, outputs ^ {i} if sum(results[r] for r in records) % 2 else outputs)
            for psi, results, outputs in branches
        ]

    detector = 0
    for inst in circuit.flattened():
        name, args = inst.name, inst.gate_args_copy()
        if name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            output(
                detector if name == "DETECTOR" else circuit.num_detectors + int(args[0]),
                [t.value for t in inst.targets_copy()],
            )
            detector += name == "DETECTOR"
            continue
        if (
            name in certify.NOTHING_HAPPENS
            or name in certify.NOISE
            and not name.startswith("HERALDED")
        ):
            continue
        for group in inst.target_groups():
            q = [t.value for t in group]
            flip = sum(t.is_inverted_result_target for t in group) % 2
            # of M, MX, MY, MR, MRX, MRY, R, RX, RY, MXX, MYY, MZZ
            basis = name[-1] if name[-1] in "XY" else "Z"
            if name.startswith("HERALDED"):
                record(0)
            elif name == "MPAD":
                record(q[0])
            elif name == "MPP":
                split(pauli([(t.pauli_type, t.value) for t in group]), flip)
            elif name in ("SPP", "SPP_DAG"):  # a phase i or -i for the eigenvalue -1
                P = (-1) ** flip * pauli([(t.pauli_type, t.value) for t in group])
                apply(
                    (np.eye(size) + P) / 2 + (1j if name == "SPP" else -1j) * (np.eye(size) - P) / 2
                )
            elif name in ("M", "MX", "MY", "MR", "MRX", "MRY", "MXX", "MYY", "MZZ"):
                split(pauli([(basis, x) for x in q]), flip)
                if name.startswith("MR"):
                    split(
                        pauli([(basis, q[0])]),
                        correction=pauli([("Z" if basis == "X" else "X", q[0])]),
                    )
            elif name in ("R", "RX", "RY"):
                split(
                    pauli([(basis, q[0])]), correction=pauli([("Z" if basis == "X" else "X", q[0])])
                )
            # a Pauli gate that a result or a sweep bit controls; sweep bits are 0
            elif any(not t.is_qubit_target for t in group):
                target = {"CX": "X", "XCZ": "X", "CY": "Y", "YCZ": "Y", "CZ": "Z"}[name]
                for t in group:
                    if t.is_measurement_record_target:
                        apply(
                            pauli([(target, x.value) for x in group if x.is_qubit_target]),
                            lambda results: results[t.value],
                        )
            else:
                apply(on(q, stim.gate_data(name).unitary_matrix))

    law = collections.Counter()
    for psi, results, outputs in branches:
        law[frozenset(np.flatnonzero(results).tolist()), outputs] += np.vdot(psi, psi).real
    return law


def compare_quantum_mechanics(exe, engine, folder, circuit):
    """What Lean calls quantum mechanics is quantum mechanics; and the outputs are uniform over what
    the compiler's coins generate. (Stim's matrices have single precision.)
    """
    law = state_vector_simulation(circuit)

    lines = [line for line, _ in certify.translate(circuit) if isinstance(line, str)]
    (folder / "circuit.txt").write_text("".join(line + "\n" for line in lines), newline="\n")
    p = subprocess.run(
        [exe, "--weights", str(circuit.num_qubits), folder / "circuit.txt"],
        capture_output=True,
        text=True,
        check=True,
    )
    lean = collections.Counter()
    for line in p.stdout.splitlines():
        weight, results, outputs = line.split(":")
        lean[frozenset(map(int, results.split())), frozenset(map(int, outputs.split()))] += int(
            weight
        )
    total = sum(lean.values())
    assert lean.keys() == law.keys()
    assert all(lean[event] / total == pytest.approx(law[event], rel=1e-5) for event in law)

    probability = collections.Counter()
    for (_, outputs), w in law.items():
        probability[outputs] += w
    claims = engine.sensitivities(str(circuit))
    start, bits = claims["coin_start"].tolist(), claims["coin_bits"].tolist()
    possible = {next(iter(probability))}
    for a, b in itertools.pairwise(start):
        possible |= {o ^ frozenset(bits[a:b]) for o in possible}
    assert probability.keys() == possible
    assert all(w == pytest.approx(1 / len(possible), rel=1e-5) for w in probability.values())


@pytest.mark.parametrize("seed", range(40))
def test_quantum_mechanics(exe, engine, tmp_path, seed):
    compare_quantum_mechanics(exe, engine, tmp_path, small_circuit(seed))


def test_quantum_mechanics_of_strange_products(exe, engine, tmp_path):
    """X*Y*Z is i, so products that name qubits repeatedly have signs: here -X2, -Z2, and -Z0 again."""
    circuit = stim.Circuit("""
        RX 2
        MPP X1*Y1*Z1*X0*Y0*Z0*X2 !X0*Y0*Z0*X1*Y1*Z1*X2 X0*X0*Z1 !Z0*Z0
        SPP X0*Y0*Z0*X1*Y1*Z1*Z2
        MY 2
        RX 0
        SPP_DAG !Z0*X2*Y2*Z2*X1*Y1*Z1*X1*X1
        MY 0
        H 1
        MPP Y1*X1*Z1*Z2*Y2*X2*X0*Z1
        M 1
        DETECTOR rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(0) rec[-1]""")
    compare_quantum_mechanics(exe, engine, tmp_path, circuit)


@pytest.mark.parametrize(
    "gate", ["T 0", "S[T] 0", "S_DAG[T ideal] 0", "R_X(0.1) 0", "LEAKAGE(0.1) 0"]
)
def test_the_script_refuses_what_the_theorems_do_not_cover(tmp_path, monkeypatch, gate):
    """This needs no Lean: the script ends before it runs the checker."""
    path = tmp_path / "circuit.stim"
    path.write_text(f"R 0\nX_ERROR(0.1) 0\n{gate}\nM 0\nDETECTOR rec[-1]")
    monkeypatch.setattr(sys, "argv", ["certify.py", str(path)])
    with pytest.raises(SystemExit, match="not checked: certify.py needs a Clifford circuit"):
        certify.main()
    if gate.startswith("S"):  # also for somebody who uses it as a module
        with pytest.raises(ValueError, match="The theorems are about Clifford circuits only"):
            [*certify.translate(stim.Circuit(path.read_text()))]


def test_the_script_says_that_noise_is_missing(exe, engine, tmp_path, monkeypatch, capsys):
    (tmp_path / "c.stim").write_text("R 0\nM 0\nDETECTOR rec[-1]")
    monkeypatch.setattr(sys, "argv", ["certify.py", str(tmp_path / "c.stim")])
    with pytest.raises(SystemExit) as end:
        certify.main()
    assert end.value.code == 0
    assert capsys.readouterr().out.splitlines()[-1].startswith("This circuit has no noise")
