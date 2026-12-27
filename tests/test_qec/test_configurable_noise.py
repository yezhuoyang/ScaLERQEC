"""Noise models: the published tables, loops, and everything that Stim can write.

The reference in these tests is `by_hand`: it unrolls the circuit, cuts it at the TICKs and
applies the rules of arXiv:2108.10457 (tables 1 and 2) to one operation after the other. It
shares no code with the package.
"""

import copy
import pickle
import random
import time
import warnings
from itertools import product

import numpy as np
import pytest
import stim

from scalerqec.codes import surface_code
from scalerqec.logicalq import noise
from scalerqec.logicalq._walk import steps_on_purpose
from scalerqec.QEC import (
    CustomNoiseModel,
    EM3NoiseModel,
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    SIDNoiseModel,
    noisemodel,
)
from scalerqec.Stratified import LinearNoiseModel

P = 0.001
# Rates of table 2, in units of p: CX or CZ, AnyClifford1, Init, M, Idle, ResonatorIdle.
SD6 = dict(two=1, one=1, init=1, meas=1, idle=1, resonator=0)
SI1000 = dict(two=1, one=1 / 10, init=2, meas=5, idle=1 / 10, resonator=2)
NOTES = {"DETECTOR", "OBSERVABLE_INCLUDE", "QUBIT_COORDS", "SHIFT_COORDS", "MPAD"}
CHANNELS = {"X_ERROR", "Z_ERROR", "DEPOLARIZE1", "DEPOLARIZE2", "E", "HERALDED_ERASE"}


def is_classical(target):
    return target.is_measurement_record_target or target.is_sweep_bit_target


def by_hand(circuit, *, two, one, init, meas, idle, resonator=0, after_meas=None, p=P):
    """The noisy circuit according to the published rules, one operation at a time."""
    flat = circuit.flattened()
    everyone = set()
    for op in flat:
        if op.name not in NOTES | CHANNELS | {"TICK"}:
            for group in op.target_groups():
                if not any(map(is_classical, group)):
                    everyone |= {t.value for t in group}
    noisy, used, measured = stim.Circuit(), set(), set()

    def add(name, targets, rate):
        if rate:
            noisy.append(name, targets, rate * p)

    def operate(op):
        for group in op.target_groups():
            joined = [x for t in group for x in (t, stim.target_combiner())][:-1]
            alone = stim.CircuitInstruction(
                op.name,
                joined if op.name in ("MPP", "SPP", "SPP_DAG") else group,
                op.gate_args_copy(),
                tag=op.tag,
            )
            if any(map(is_classical, group)):
                noisy.append(alone)
                continue
            qubits = list(dict.fromkeys(t.value for t in group))
            if op.name in ("SPP", "SPP_DAG") and len(qubits) > 2:
                pieces = stim.Circuit()
                pieces.append(alone)
                for piece in pieces.decomposed():
                    operate(piece)
                continue
            used.update(qubits)
            basis = "Z_ERROR" if op.name in ("RX", "MX", "MRX") else "X_ERROR"
            if op.name in ("R", "RX", "RY"):
                measured.update(qubits)
                noisy.append(alone)
                add(basis, qubits, init)
            elif op.name in ("M", "MX", "MY"):
                measured.update(qubits)
                if after_meas is None:
                    add(basis, qubits, meas)
                    noisy.append(alone)
                else:
                    noisy.append(op.name, group, meas * p, tag=op.tag)
                    add("DEPOLARIZE1", qubits, after_meas)
            elif op.name in ("MR", "MRX", "MRY"):
                measured.update(qubits)
                add(basis, qubits, meas)
                noisy.append(alone)
                add(basis, qubits, init)
            elif op.name in ("MPP", "MXX", "MYY", "MZZ"):
                measured.update(qubits)
                noisy.append(op.name, alone.targets_copy(), meas * p, tag=op.tag)
                add(f"DEPOLARIZE{len(qubits)}", qubits, after_meas)
            elif len(qubits) == 2:
                noisy.append(alone)
                add("DEPOLARIZE2", qubits, two)
            else:
                noisy.append(alone)
                add("DEPOLARIZE1", qubits, one)

    for op in flat:
        if op.name == "TICK":
            for q in everyone - used:
                add("DEPOLARIZE1", [q], idle)
            for q in everyone - measured if measured else ():
                add("DEPOLARIZE1", [q], resonator)
            used.clear()
            measured.clear()
            noisy.append(op)
        elif op.name in NOTES | CHANNELS:
            noisy.append(op)
        else:
            operate(op)
    return noisy


def timelines(circuit):
    """What happens to every qubit and to the record, in order, with loops unrolled.

    Two circuits with equal timelines differ only in the order of operations on different
    qubits inside a time step.
    """
    lines, notes, count, step = {}, [], 0, 0
    for op in circuit.flattened():
        if op.name == "TICK":
            step += 1
            continue
        groups = [op.targets_copy()] if op.name in NOTES | {"E"} else op.target_groups()
        for group in groups:
            names = tuple(
                f"m{count + t.value}" if t.is_measurement_record_target else str(t) for t in group
            )
            event = (
                step,
                op.name,
                op.tag,
                tuple(np.round(op.gate_args_copy(), 15)),
                names,
            )
            if op.name in NOTES:
                notes.append(event)
                count += len(group) if op.name == "MPAD" else 0
                continue
            for q in {t.value for t in group if not is_classical(t)}:
                lines.setdefault(q, []).append(event)
            if stim.gate_data(op.name).produces_measurements:
                lines.setdefault("record", []).append(event)
                count += 1
    return lines, notes


def assert_same(a, b):
    (lines_a, notes_a), (lines_b, notes_b) = timelines(a), timelines(b)
    assert notes_a == notes_b
    assert lines_a.keys() == lines_b.keys()
    for q in lines_a:
        assert lines_a[q] == lines_b[q], q


# ---------------------------------------------------------------- the published tables


def test_presets_on_a_circuit_worked_out_by_hand():
    circuit = stim.Circuit("R 0 1 2\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nM 1\nTICK\nH 0\nTICK\nM 0 1 2")
    # Written down from tables 1 and 2 of the paper, not computed.
    sd6 = stim.Circuit("""
        R 0 1 2
        X_ERROR(0.001) 0 1 2
        TICK
        H 0
        DEPOLARIZE1(0.001) 0 1 2
        TICK
        CX 0 1
        DEPOLARIZE2(0.001) 0 1
        DEPOLARIZE1(0.001) 2
        TICK
        X_ERROR(0.001) 1
        M 1
        DEPOLARIZE1(0.001) 0 2
        TICK
        H 0
        DEPOLARIZE1(0.001) 0 1 2
        TICK
        X_ERROR(0.001) 0 1 2
        M 0 1 2""")
    si1000 = stim.Circuit("""
        R 0 1 2
        X_ERROR(0.002) 0 1 2
        TICK
        H 0
        DEPOLARIZE1(0.0001) 0 1 2
        TICK
        CX 0 1
        DEPOLARIZE2(0.001) 0 1
        DEPOLARIZE1(0.0001) 2
        TICK
        X_ERROR(0.005) 1
        M 1
        DEPOLARIZE1(0.0001) 0 2
        DEPOLARIZE1(0.002) 0 2
        TICK
        H 0
        DEPOLARIZE1(0.0001) 0 1 2
        TICK
        X_ERROR(0.005) 0 1 2
        M 0 1 2""")
    assert SD6NoiseModel(P).apply(circuit) == sd6
    assert SI1000NoiseModel(P).apply(circuit) == si1000
    assert_same(by_hand(circuit, **SD6), sd6)
    assert_same(by_hand(circuit, **SI1000), si1000)


@pytest.mark.parametrize(
    "task",
    [
        "surface_code:rotated_memory_z",
        "surface_code:rotated_memory_x",
        "surface_code:unrotated_memory_z",
        "repetition_code:memory",
        "color_code:memory_xyz",
    ],
)
@pytest.mark.parametrize("distance, rounds", [(3, 2), (3, 5), (5, 3)])
def test_presets_follow_the_published_tables_on_stim_circuits(task, distance, rounds):
    ideal = stim.Circuit.generated(task, distance=distance, rounds=rounds)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # Stim's circuits use a qubit once per step
        for model, table in [
            (SD6NoiseModel(P), SD6),
            (SI1000NoiseModel(P), SI1000),
            (SI1000NoiseModel(P, p_after_meas=P), {**SI1000, "after_meas": 1}),
            (NoiseModel(P), {**SD6, "idle": 0}),
        ]:
            noisy = model.apply(ideal)
            assert_same(noisy, by_hand(ideal, **table))
            assert timelines(noisy.without_noise()) == timelines(ideal)


@pytest.mark.parametrize("task", ["rotated_memory_z", "rotated_memory_x"])
def test_generic_model_equals_the_noise_that_stim_generates(task):
    """Stim's generator is a second implementation of everything but the idle noise."""
    size = {"distance": 3, "rounds": 4}
    ideal = stim.Circuit.generated(f"surface_code:{task}", **size)
    stims = stim.Circuit.generated(
        f"surface_code:{task}",
        **size,
        after_clifford_depolarization=0.001,
        before_measure_flip_probability=0.005,
        after_reset_flip_probability=0.002,
    )
    ours = NoiseModel(0.001, p_meas=0.005, p_reset=0.002).apply(ideal)
    assert_same(ours, stims)


def test_number_of_noise_locations_of_a_surface_code_round():
    """Table 2 on Stim's d = 3 code, 3 rounds: 17 qubits, 22 steps, 21 of them closed."""
    ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=3)

    def count(circuit, name, p):
        return sum(
            len(op.targets_copy())
            for op in circuit.flattened()
            if op.name == name and op.gate_args_copy() == [pytest.approx(p)]
        )

    # Per round 24 CX and 8 H (4 X checks); idle: all qubits of all closed steps that do
    # nothing else.
    busy = 17 + 3 * (8 + 2 * 24) + 2 * 8
    sd6 = SD6NoiseModel(P).apply(ideal)
    assert count(sd6, "DEPOLARIZE2", P) == 2 * 3 * 24
    assert count(sd6, "DEPOLARIZE1", P) == 3 * 8 + (21 * 17 - busy)
    si = SI1000NoiseModel(P).apply(ideal)
    assert count(si, "X_ERROR", 2 * P) == 17 + 3 * 8
    assert count(si, "X_ERROR", 5 * P) == 3 * 8 + 9
    assert count(si, "DEPOLARIZE1", 2 * P) == 2 * 9  # data qubits, two closed MR steps


# ---------------------------------------------------------------- loops


def random_body(rng, records, depth, qubits=5):
    """Random instructions; ``records``: measurements that surely exist already."""
    text = []
    for _ in range(rng.randint(1, 7)):
        a, b, c = rng.sample(range(qubits), 3)
        r = rng.random()
        if r < 0.25:
            text.append("TICK")
        elif r < 0.4 and depth:
            body, _ = random_body(rng, records, depth - 1, qubits)
            text.append(f"REPEAT[loop] {rng.randint(1, 3)} {{\n{body}\n}}")
        elif r < 0.45 and records:
            text.append(f"DETECTOR(0, 1) rec[-{rng.randint(1, records)}]")
        elif r < 0.5 and records:
            text.append(f"CX rec[-{rng.randint(1, records)}] {a} {b} {c}")
        elif r < 0.53:
            text.append("SHIFT_COORDS(0, 1)")
        elif r < 0.56:
            text.append(f"X_ERROR(0.25) {a} {b}")
        elif r < 0.68:
            text.append(f"{rng.choice(['H', 'S', 'C_XYZ', 'I'])}[t] {a} {b}")
        elif r < 0.8:
            text.append(f"{rng.choice(['CX', 'ISWAP', 'SWAPCX', 'II'])} {a} {b} {b} {c}")
        elif r < 0.84:
            text.append(f"SPP X{a} X{a}*Y{b} !Z{a}*X{b}*Y{c}")
        elif r < 0.9:
            text.append(f"{rng.choice(['R', 'RX', 'RY'])} {a} {b}")
        else:
            name = rng.choice(["M", "MX", "MY", "MR", "MRX", "MRY", "MPAD", "MPP", "MZZ"])
            if name == "MPP":
                text.append(f"MPP X{a}*X{b} !Z{c}")
            elif name == "MPAD":
                text.append("MPAD 0 1")
            else:
                text.append(f"{name} !{a} {b}")
            records += 1 if name == "MZZ" else 2
    return "\n".join(text), records


@pytest.mark.filterwarnings("ignore:.*between two TICKs", "ignore:Qubits have gates")
def test_noise_in_loops_equals_noise_on_the_unrolled_circuit():
    rng = random.Random(5)
    kept = 0
    models = [
        (NoiseModel(P, p_idle=P, p_resonator_idle=2 * P), {**SD6, "resonator": 2}),
        (NoiseModel(P, p_1q=0, p_reset=0, p_idle=P), {**SD6, "one": 0, "init": 0}),
        (NoiseModel(P, p_after_meas=P / 2, p_idle=P), {**SD6, "after_meas": 0.5}),
        (NoiseModel(P), {**SD6, "idle": 0}),
    ]
    for trial in range(200):
        text, _records = random_body(rng, 0, depth=3)
        circuit = stim.Circuit(text)
        model, table = models[trial % len(models)]
        noisy = model.apply(circuit)
        assert_same(noisy, by_hand(circuit, **table))
        assert circuit == stim.Circuit(text)  # the input is not touched
        kept += "REPEAT" in str(noisy)
    assert kept > 50


@pytest.mark.filterwarnings("ignore:Qubits have gates")
def test_loops_are_rotated_to_whole_time_steps():
    circuit = stim.Circuit("""
        R 0 1
        TICK
        REPEAT[rounds] 5 {
            H 0
            TICK
            CX 0 1
            TICK
            MR 1
        }
        M 0""")
    noisy = NoiseModel(0, p_idle=0.01, p_resonator_idle=0.02).apply(circuit)
    assert noisy == stim.Circuit("""
        R 0 1
        TICK
        H 0
        DEPOLARIZE1(0.01) 1
        TICK
        REPEAT[rounds] 4 {
            CX 0 1
            TICK
            MR 1
            H 0
            DEPOLARIZE1(0.02) 0
            TICK
        }
        CX 0 1
        TICK
        MR 1
        M 0""")


def test_work_and_size_do_not_depend_on_the_number_of_rounds():
    def build(rounds):
        ideal = stim.Circuit.generated("surface_code:rotated_memory_z", distance=5, rounds=rounds)
        start = time.process_time()
        noisy = SI1000NoiseModel(P).apply(ideal)
        return noisy, time.process_time() - start

    short, long = (
        build(100)[0],
        min((build(10**6) for _ in range(3)), key=lambda r: r[1]),
    )
    assert len(str(long[0])) <= len(str(short)) + 20
    assert long[1] < 1  # flattening would need hours
    assert long[0].num_measurements == 24 * 10**6 + 25


# ---------------------------------------------------------------- idle time


def test_a_qubit_used_twice_in_a_time_step_gives_a_warning():
    for text in [
        "H 0\nCX 0 1\nTICK\nM 0 1",
        "R 0 1\nTICK\nCX 0 1 1 2\nTICK\nM 0 1 2",
        "R 0 1\nTICK\nREPEAT 2 {\nH 0\n}\nTICK\nM 0 1",
        "R 0\nH 0\nM 0",  # no TICK at all
        "R 0\nTICK\nM 0\nR 0",  # also in the last, open step
    ]:
        circuit = stim.Circuit(text)
        with pytest.warns(UserWarning, match="between two TICKs"):
            SD6NoiseModel(P).apply(circuit)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            NoiseModel(P).apply(circuit)  # no idle noise, no question of time


def test_a_readout_next_to_gates_gives_a_warning():
    """Only where it costs something: while a qubit has a gate, the noise of the wait hits it, too."""
    gates_go_on = [
        "R 0 1 2\nTICK\nM 0\nCX 1 2\nTICK\nM 1 2",
        "R 0 1 2\nTICK\nREPEAT 3 {\nCX 1 2\nTICK\nH 1\nMR 0\nTICK\n}\nM 1 2",
        "R 0 1 2\nTICK\nREPEAT 3 {\nCX 1 2\nTICK\nMR 0\n}\nTICK\nM 1 2",  # behind the loop's border
    ]
    all_wait = [
        "R 0 1 2\nTICK\nM 0\nTICK\nCX 1 2\nTICK\nM 1 2",
        "R 0 1 2\nTICK\nM 0\nCX rec[-1] 2\nTICK\nM 1 2",  # only in software
        "R 0 1 2\nTICK\nCX 1 2\nTICK\nM 0 1\nH 2",  # the last step has no noise of this kind
        "MPP[ideal] X1*X2\nR 0\nTICK\nCX 0 1\nTICK\nM 0 1 2",  # an ideal operation is no gate
    ]

    def heard(model, text):
        with warnings.catch_warnings(record=True) as found:
            warnings.simplefilter("always")
            model.apply(stim.Circuit(text))
        return [str(w.message) for w in found]

    for text in gates_go_on:
        (message,) = heard(SI1000NoiseModel(P), text)
        assert "p_resonator_idle = 0.002" in message and "common_readout=True" in message
        assert message.startswith(
            "Qubits have gates (for example qubit 1) while others are measured or reset"
        )
        assert not heard(SD6NoiseModel(P), text)  # it does not matter here what the others do
        assert not heard(NoiseModel(P, p_idle=P, p_resonator_idle=P), text)
    for text in all_wait:
        assert not heard(SI1000NoiseModel(P), text)


def test_idle_tracking_includes_pauli_targets_and_repeat_boundaries():
    original = stim.Circuit("R 0 1 2\nTICK\nREPEAT 2 {\nMPP X0*X1\nTICK\n}")
    noisy = NoiseModel(0, p_idle=0.03).apply(original)
    assert noisy == stim.Circuit(
        "R 0 1 2\nTICK\nREPEAT 2 {\nMPP X0*X1\nDEPOLARIZE1(0.03) 2\nTICK\n}"
    )


def test_what_counts_as_an_operation():
    """Feedback, existing noise and MPAD take no time and use no qubit."""
    model = NoiseModel(0, p_idle=0.01, p_resonator_idle=0.02)
    before, after = "R 0 1 2\nTICK\nM 0\nTICK\n", "\nTICK\nM 1 2"
    for nothing in ["CX rec[-1] 1", "CZ 1 sweep[0]", "X_ERROR(0.2) 0", "MPAD 0 1"]:
        noisy = model.apply(stim.Circuit(before + nothing + after))
        expected = "DEPOLARIZE1(0.01) 1 2\nDEPOLARIZE1(0.02) 1 2\nTICK\n"
        assert noisy == stim.Circuit(
            f"R 0 1 2\nTICK\nM 0\n{expected}{nothing}\nDEPOLARIZE1(0.01) 0 1 2{after}"
        )
    # MPAD arguments are bits, not qubits
    noisy = model.apply(stim.Circuit("R 5 6\nTICK\nMPAD 0 1\nTICK\nM 5 6"))
    assert "DEPOLARIZE1(0.01) 5 6" in str(noisy) and " 0 1 5" not in str(noisy)


# ---------------------------------------------------------------- everything Stim can write


def test_every_stim_instruction_has_a_class():
    for name, gate in stim.gate_data().items():
        if name == "REPEAT":
            continue
        kind = noisemodel._CLASS[name]
        if gate.is_unitary:
            assert kind in (noisemodel.GATE1, noisemodel.GATE2, noisemodel.ROTATION)
        assert (kind == noisemodel.RESET) == (gate.is_reset and not gate.produces_measurements)
        measures = {noisemodel.MEASURE, noisemodel.MEASURE_RESET, noisemodel.PARITY}
        if kind in measures:
            assert gate.produces_measurements
        elif gate.produces_measurements:
            assert name == "MPAD" or name.startswith("HERALDED")


def test_unknown_instructions_are_refused(monkeypatch):
    monkeypatch.delitem(noisemodel._CLASS, "ISWAP")
    for model in NoiseModel(P), SD6NoiseModel(P), SIDNoiseModel(P):
        with pytest.raises(ValueError, match="ISWAP"):
            model.apply(stim.Circuit("ISWAP 0 1"))


@pytest.mark.parametrize(
    "gate",
    [
        g.name
        for g in stim.gate_data().values()
        if g.is_unitary and (g.is_single_qubit_gate or g.is_two_qubit_gate)
    ],
)
def test_all_stim_unitary_gate_types_get_the_correct_channel(gate):
    data = stim.gate_data(gate)
    targets = [0, 1] if data.is_two_qubit_gate else [0]
    original = stim.Circuit()
    original.append(gate, targets, tag="source")
    saved = original.copy()
    noisy = NoiseModel(0.01, p_1q=0.002, p_2q=0.03).apply(original)
    assert original == saved
    assert noisy[0] == original[0]
    assert noisy[1].name == ("DEPOLARIZE2" if len(targets) == 2 else "DEPOLARIZE1")
    assert noisy[1].gate_args_copy() == [0.03 if len(targets) == 2 else 0.002]
    assert noisy[1].targets_copy() == original[0].targets_copy()


def test_bases_of_resets_and_measurements():
    """A flip must be visible: Z in the X basis, X in the Z and Y bases."""
    for basis, flip in ("", "X"), ("X", "Z"), ("Y", "X"):
        noisy = NoiseModel(0.5, p_reset=0.1, p_meas=0.2).apply(
            stim.Circuit(f"R{basis} 0\nTICK\nMR{basis} 0\nTICK\nM{basis} !0")
        )
        assert noisy == stim.Circuit(f"""
            R{basis} 0
            {flip}_ERROR(0.1) 0
            TICK
            {flip}_ERROR(0.2) 0
            MR{basis} 0
            {flip}_ERROR(0.1) 0
            TICK
            {flip}_ERROR(0.2) 0
            M{basis} !0""")
        noisy.append("DETECTOR", [stim.target_rec(-2)])
        noisy.append("DETECTOR", [stim.target_rec(-1)])
        model = noisy.detector_error_model()
        assert {tuple(e.targets_copy()): e.args_copy()[0] for e in model if e.type == "error"} == {
            (stim.target_relative_detector_id(0),): pytest.approx(0.1 * 0.8 + 0.9 * 0.2),
            (stim.target_relative_detector_id(1),): pytest.approx(0.1 * 0.8 + 0.9 * 0.2),
        }


def test_repeat_tags_and_sequential_overlapping_pairs():
    circuit = stim.Circuit("REPEAT[loop] 2 {\nISWAP[tag] 0 1 1 2\n}")
    expected = stim.Circuit(
        "REPEAT[loop] 2 {\nISWAP[tag] 0 1\nDEPOLARIZE2(.1) 0 1\n"
        "ISWAP[tag] 1 2\nDEPOLARIZE2(.1) 1 2\n}"
    )
    assert NoiseModel(0.1).apply(circuit) == expected


@pytest.mark.parametrize("measurement", ["MPP X0*X1 Z0*Z1", "MXX 0 1", "MYY 0 1", "MZZ 0 1"])
def test_parity_readout_noise_has_no_quantum_backaction(measurement):
    circuit = stim.Circuit(measurement)
    noisy = NoiseModel(0.01, p_meas=0.2).apply(circuit)
    assert noisy.without_noise() == circuit
    assert [op.gate_args_copy() for op in noisy] == [[0.2]] * len(noisy)
    twice = noisy + circuit
    twice.append(
        "DETECTOR",
        [stim.target_rec(-1), stim.target_rec(-1 - circuit.num_measurements)],
    )
    bits = twice.compile_detector_sampler(seed=8).sample(40000)
    assert abs(bits.mean() - 0.2) < 0.015
    with pytest.raises(ValueError, match="not linear"):
        NoiseModel(0.01).apply(noisy)


def test_measurement_convention_with_depolarization_afterwards():
    """Table D.1 of arXiv:2302.02192: M(p, q) and MPP(p, q)."""
    circuit = stim.Circuit("M !0 1\nMX 2\nMPP X0*Z1 Y2\nMZZ 0 1\nMR 3")
    model = SI1000NoiseModel(P, p_idle=0, p_resonator_idle=0, p_after_meas=P)
    assert model.apply(circuit) == stim.Circuit("""
        M(0.005) !0 1
        DEPOLARIZE1(0.001) 0 1
        MX(0.005) 2
        DEPOLARIZE1(0.001) 2
        MPP(0.005) X0*Z1
        DEPOLARIZE2(0.001) 0 1
        MPP(0.005) Y2
        DEPOLARIZE1(0.001) 2
        MZZ(0.005) 0 1
        DEPOLARIZE2(0.001) 0 1
        X_ERROR(0.005) 3
        MR 3
        X_ERROR(0.002) 3""")
    assert NoiseModel(P, p_after_meas=0).apply(stim.Circuit("M 0")) == stim.Circuit("M(0.001) 0")
    with pytest.raises(ValueError, match="two-qubit measurements"):
        NoiseModel(P, p_after_meas=P).apply(stim.Circuit("MPP X0*X1*X2"))


def test_operations_outside_the_published_gate_sets_are_refused():
    for model in SD6NoiseModel(P), SI1000NoiseModel(P):
        for parity in "MPP X0*X1", "MXX 0 1", "MPP Z0":
            with pytest.raises(ValueError, match="parity measurement"):
                model.apply(stim.Circuit(parity))
    with pytest.raises(ValueError, match="two-qubit gate"):
        EM3NoiseModel(P).apply(stim.Circuit("CX 0 1"))
    with pytest.raises(ValueError, match="one or two qubits"):
        EM3NoiseModel(P).apply(stim.Circuit("MPP X0*X1*X2"))


def test_feedback_is_an_ideal_pauli_frame_update():
    circuit = stim.Circuit("M 0\nCX rec[-1] 1\nCZ sweep[0] 2")
    assert NoiseModel(0.1, p_meas=0).apply(circuit) == circuit
    mixed = NoiseModel(0.1, p_meas=0).apply(stim.Circuit("M 0\nCX rec[-1] 1 0 1"))
    assert mixed == stim.Circuit("M 0\nCX rec[-1] 1 0 1\nDEPOLARIZE2(0.1) 0 1")


@pytest.mark.parametrize("gate", ["SPP", "SPP_DAG"])
def test_pauli_rotations(gate):
    """One or two qubits: a Clifford gate like any other. More: Stim's decomposition."""
    circuit = stim.Circuit(f"{gate} X0*Y1*Z2")
    assert NoiseModel(0).apply(circuit) == circuit
    model = NoiseModel(0.01)
    noisy = model.apply(circuit)
    assert noisy == model.apply(circuit.decomposed())
    assert noisy.without_noise().to_tableau() == circuit.to_tableau()
    small = stim.Circuit(f"{gate} X0*Y1 Z2")
    assert model.apply(small) == stim.Circuit(
        f"{gate} X0*Y1\nDEPOLARIZE2(0.01) 0 1\n{gate} Z2\nDEPOLARIZE1(0.01) 2"
    )


def test_all_zero_channels_are_disabled_and_existing_noise_is_preserved():
    circuit = stim.Circuit("R 0\nH 0\nX_ERROR(.03) 0\nHERALDED_ERASE(0.1) 0\nM(0.1) 0")
    assert NoiseModel(0.01, p_1q=0, p_2q=0, p_meas=0, p_reset=0, p_idle=0).apply(circuit) == circuit
    noisy = NoiseModel(0.01).apply(circuit)
    for channel in "X_ERROR(0.03) 0", "HERALDED_ERASE(0.1) 0", "M(0.1) 0":
        assert channel in str(noisy)
    with pytest.raises(TypeError):
        NoiseModel(0.01).apply("H 0")


# ---------------------------------------------------------------- EM3


def outcome_distribution(circuit):
    """Exact distribution of the detectors of a small circuit with independent errors."""
    n = circuit.num_detectors
    dist = np.zeros(2**n)
    dist[0] = 1
    for e in circuit.detector_error_model().flattened():
        if e.type == "error":
            flips = sum(1 << t.val for t in e.targets_copy())
            p = e.args_copy()[0]
            dist = (1 - p) * dist + p * dist[np.arange(2**n) ^ flips]
    return dist


@pytest.mark.parametrize("pauli", ["XX", "YY", "ZZ", "XZ", "Y"])
@pytest.mark.parametrize("p", [0.3, 1e-3])
def test_em3_parity_error_is_the_32_case_error_of_the_paper(pauli, p):
    """Play all errors {I,X,Y,Z}^2 x {right, wrong} through, before and after the
    measurement, on halves of Bell pairs, where every error leaves its own pattern."""
    n = len(pauli)
    pairs = " ".join(f"{q} {q + n}" for q in range(n))
    bell = f"H {' '.join(map(str, range(n)))}\nCX {pairs}\n"
    measure = "MPP " + "*".join(f"{x}{q}" for q, x in enumerate(pauli))
    checks = []  # the Bell stabilizers P x P that the measurement does not disturb
    for letters in product("IXYZ", repeat=n):
        same = [f"{x}{q}*{x}{q + n}" for q, x in enumerate(letters) if x != "I"]
        if same and stim.PauliString(letters).commutes(stim.PauliString(pauli)):
            checks.append("*".join(same))
    records = 2 + len(checks)
    tail = f"\n{measure}\nMPP {' '.join(checks)}\nDETECTOR rec[-{records}] rec[-{records - 1}]"
    tail += "".join(f"\nDETECTOR rec[-{k}]" for k in range(records - 2, 0, -1))

    def pattern(middle):
        circuit = stim.Circuit(bell + middle + tail)
        row = circuit.compile_sampler(seed=1).sample(1)[0]
        return np.array([row[0] ^ row[1], *row[2:]])

    right = pattern(measure)
    # The note keeps the model from taking a twin as its extra qubit.
    noisy = EM3NoiseModel(p).apply(stim.Circuit(f"QUBIT_COORDS {2 * n - 1}\n{measure}"))
    ours = outcome_distribution(stim.Circuit(bell) + noisy + stim.Circuit(tail))
    for before in True, False:
        expected = np.zeros(2 ** (records - 1))
        expected[0] = 1 - p
        for paulis in product("IXYZ", repeat=n):
            for wrong in "", "!":
                error = "".join(f"\n{x} {q}\n" for q, x in enumerate(paulis))
                ideal = measure.replace(" ", f" {wrong}")
                flips = pattern(error + ideal if before else ideal + error) ^ right
                expected[sum(int(b) << k for k, b in enumerate(flips))] += p / 4**n / 2
        assert (expected > 0).sum() == 4**n
        np.testing.assert_allclose(ours, expected, atol=1e-12)


def test_em3_errors_of_two_measurements_in_a_row():
    """A wrong first result must not make the second one wrong; an error on the pair does."""
    p = 0.1
    circuit = "R 0 1\nTICK\nMZZ 0 1\nTICK\nMZZ 0 1\nDETECTOR rec[-2]\nDETECTOR rec[-1]"
    noisy = EM3NoiseModel(p, p_reset=0).apply(stim.Circuit(circuit))
    # Half of the 16 Pauli errors flip the parity, and half of all errors the result.
    cases = {(0, 0): 1 - p + p / 4, (0, 1): p / 4, (1, 0): p / 4, (1, 1): p / 4}
    expected = np.zeros(4)
    for (flip1, wrong1), (flip2, wrong2) in product(cases, repeat=2):
        weight = cases[flip1, wrong1] * cases[flip2, wrong2]
        expected[(flip1 ^ wrong1) + 2 * (flip1 ^ flip2 ^ wrong2)] += weight
    np.testing.assert_allclose(outcome_distribution(noisy), expected, atol=1e-12)


def test_em3_rates_and_time_steps():
    circuit = stim.Circuit("R 0 1 2\nTICK\nMZZ 0 !1\nTICK\nH 2\nTICK\nMX 0\nM 1 2")
    noisy = EM3NoiseModel(P).apply(circuit)
    assert noisy.num_qubits == 4 and noisy.num_measurements == 4
    text = str(noisy)
    assert "X_ERROR(0.001) 0 1 2" in text  # InitZ(p), and MZ(p) in front of M
    # Idle(p): qubit 3 is not a device qubit.
    assert "DEPOLARIZE1(0.001) 2\nTICK\nH 2" in text
    assert "MPP Z3*Z0*!Z1" in text
    assert text.count("E(") == 31
    # The version of arXiv:2202.11845 has half the error on resets and measurements.
    half = EM3NoiseModel(P, p_reset=P / 2, p_meas=P / 2).rates
    assert half["p_reset"] == half["p_meas"] == P / 2 and half["p_parity"] == P
    assert EM3NoiseModel(0).apply(circuit) == circuit


# ---------------------------------------------------------------- rates


@pytest.mark.parametrize(
    "name",
    ["p_1q", "p_2q", "p_meas", "p_reset", "p_idle", "p_resonator_idle", "p_after_meas"]
    + ["error_rate"],
)
@pytest.mark.parametrize("value", [-0.1, 1.1, np.inf, np.nan])
def test_invalid_probabilities_fail_early(name, value):
    args = {"error_rate": 0.01, name: value}
    with pytest.raises(ValueError, match="finite probability"):
        NoiseModel(**args)


def test_generic_matches_explicit_preset_overrides():
    args = {"p_1q": 0.002, "p_2q": 0.01, "p_meas": 0.05, "p_reset": 0, "p_idle": 0}
    circuit = stim.Circuit("RX 0\nH 1\nTICK\nCX 0 1\nTICK\nMRX 0\nM 1")
    assert NoiseModel(0.01, **args).apply(circuit) == SI1000NoiseModel(
        0.01, **args, p_resonator_idle=0
    ).apply(circuit)
    # The order of SI1000's arguments is part of the interface.
    assert SI1000NoiseModel(0.01, 0.1, 0.2, 0.3, 0.4, 0.5).rates == {
        "p_reset": 0.1,
        "p_meas": 0.2,
        "p_1q": 0.3,
        "p_2q": 0.4,
        "p_idle": 0.5,
        "p_resonator_idle": 0.02,
    }


@pytest.mark.parametrize("cls", [NoiseModel, SD6NoiseModel, SI1000NoiseModel, SIDNoiseModel])
def test_setting_the_error_rate_equals_building_the_model_anew(cls):
    circuit = stim.Circuit("R 0 1 2\nTICK\nH 0\nTICK\nCX 0 1\nTICK\nMR 1\nTICK\nM 0 1 2")
    model = cls(0.001)
    model.error_rate = 0.01
    assert model.error_rate == 0.01
    assert model.apply(circuit) == cls(0.01).apply(circuit) != cls(0.001).apply(circuit)
    with pytest.raises(ValueError, match="finite probability"):
        model.error_rate = 1.5
    assert model.error_rate == 0.01
    for name in ("p_meas", "p_1q", "p_reset"):  # this changed nothing, without a word
        with pytest.raises(AttributeError):
            setattr(model, name, 0.3)
    assert (
        pickle.loads(pickle.dumps(model)).apply(circuit)
        == copy.deepcopy(model).apply(circuit)
        == model.apply(circuit)
    )


def test_default_rates_follow_base_rate_setter_but_explicit_overrides_do_not():
    noise = NoiseModel(0.01, p_1q=0.002)
    noise.error_rate = 0.02
    assert noise.error_rate == 0.02
    assert noise.apply(stim.Circuit("H 0\nCX 0 1")) == stim.Circuit(
        "H 0\nDEPOLARIZE1(.002) 0\nCX 0 1\nDEPOLARIZE2(.02) 0 1"
    )
    with pytest.raises(ValueError):
        noise.error_rate = float("nan")
    with pytest.raises(ValueError, match="p_meas"):
        SI1000NoiseModel(0.25)  # 5p > 1


def test_disable_error():
    circuit = stim.Circuit("R 0 1\nH 0\nS 0\nS_DAG 0\nX 0\nY 0\nZ 0\nCX 0 1\nCZ 0 1\nMR 0\nM 1")
    names = ["RESET", "H", "P", "X", "Y", "Z", "CNOT", "CZ", "MEASUREMENT"]
    for cls in NoiseModel, SIDNoiseModel:
        everything = cls(0.01).apply(circuit)
        model = cls(0.01)
        for name in names:
            only = cls(0.01)
            only.disable_error(name)
            nothing_to_disable = name == "RESET" and cls is SIDNoiseModel
            assert (only.apply(circuit) == everything) == nothing_to_disable
            assert only.apply(circuit) != circuit
            model.disable_error(name)
        assert model.apply(circuit) == circuit
    quiet = NoiseModel(0.01)
    quiet.disable_error("CNOT")
    assert quiet.apply(stim.Circuit("CX 0 1\nCZ 0 1")) == stim.Circuit(
        "CX 0 1\nCZ 0 1\nDEPOLARIZE2(0.01) 0 1"
    )
    with pytest.raises(ValueError, match="Unknown error type"):
        quiet.disable_error("typo")


def test_scaled_locations_have_expected_rates_and_weight_two_mass():
    circuit = NoiseModel(0.01, p_1q=0.002, p_2q=0.01, p_meas=0.05, p_reset=0).apply(
        stim.Circuit("R 0 1\nS 0\nCX 0 1\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]")
    )
    model = LinearNoiseModel(circuit, 0.01)
    np.testing.assert_allclose(sorted(set(model.rates)), [0.2, 1, 5])
    dep2 = model._factors[1]
    assert dep2.probabilities(0.01)[dep2.weights == 2].sum() == pytest.approx(0.006)


def test_deprecated_clifford_bridge_obeys_the_same_gate_rates():
    from scalerqec.Clifford.clifford import CliffordCircuit

    circuit = CliffordCircuit(2)
    circuit.add_hadamard(0)
    circuit.add_cnot(0, 1)
    circuit.add_measurement(1)
    noise = NoiseModel(0.01, p_1q=0.002, p_2q=0.03, p_meas=0.05)
    result = noise.reconstruct_clifford_circuit(circuit)
    assert result.stimcircuit == noise.apply(circuit.stimcircuit)
    assert noise.inject_noise(circuit.stimcircuit) == noise.apply(circuit.stimcircuit)


# ---------------------------------------------------------------- SID


def test_sid_puts_noise_in_front_of_every_gate_and_measurement():
    """All operations that Stim knows; feedback, sweep bits and inverted targets included."""
    for name in stim.gate_data():
        kind = noisemodel._CLASS.get(name)
        if name == "REPEAT" or kind in (noisemodel.NOTE, noisemodel.NOISE):
            continue
        targets = "X0*Y1*Z2" if name in ("MPP", "SPP", "SPP_DAG") else "0 1"
        qubits = "0 1 2" if "*" in targets else "0 1"
        circuit = stim.Circuit(f"{name} {targets}")
        noise = "" if kind == noisemodel.RESET else f"DEPOLARIZE1(0.1) {qubits}\n"
        assert SIDNoiseModel(0.1).apply(circuit) == stim.Circuit(noise) + circuit
    circuit = stim.Circuit("CX rec[-1] 1 0 1 1 2\nCZ sweep[0] 1\nM !0\nX_ERROR(0.5) 0")
    assert SIDNoiseModel(0.1).apply(stim.Circuit("M 3") + circuit) == stim.Circuit("""
        DEPOLARIZE1(0.1) 3
        M 3
        CX rec[-1] 1
        DEPOLARIZE1(0.1) 0 1
        CX 0 1
        DEPOLARIZE1(0.1) 1 2
        CX 1 2
        CZ sweep[0] 1
        DEPOLARIZE1(0.1) 0
        M !0
        X_ERROR(0.5) 0""")


def test_no_warning_for_qubits_that_have_no_noise_while_they_are_idle():
    """Two operations in one time step matter only for a qubit with idle noise."""
    model = noise("""
        noise SomeWait (p : ℝ) (data : Set 𝒬) ≔
          gate₁ ↦ depolarize(p) after ;
          reset ↦ nothing ;
          idle(q) if q ∈ data ↦ depolarize(p) ;
          idle ↦ nothing""")
    circuit = stim.Circuit("R 0\nH 0\nTICK\nH 1")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        noisy = model(p=0.01, data=[1]).apply(circuit)
    noisy_steps = "R 0\nH 0\nDEPOLARIZE1(0.01) 0 1\nTICK\nH 1\nDEPOLARIZE1(0.01) 1"
    assert noisy == stim.Circuit(noisy_steps)
    with pytest.warns(UserWarning, match="1 qubits .for example 0. have several"):
        model(p=0.01, data=[0, 1]).apply(circuit)


def test_a_measurement_and_a_reset_in_one_time_step():
    """In a circuit a TICK may be missing between them. A program of LogicalQ says what a time step is, so there they are one
    operation, as in MR. Nothing else may be there, too.
    """
    noise, circuit = NoiseModel(0.001, p_idle=0.001), stim.Circuit("H 1\nTICK\nM 0\nR 0\nTICK\nH 0")
    with pytest.warns(UserWarning, match="1 qubits .for example 0. have several"):
        noise.apply(circuit)
    with warnings.catch_warnings(), steps_on_purpose():
        warnings.simplefilter("error")
        apart = noise.apply(circuit)
    once = noise.apply(stim.Circuit("H 1\nTICK\nMR 0\nTICK\nH 0"))
    assert apart == stim.Circuit(str(once).replace("MR 0", "M 0\nR 0"))
    assert str(apart).count("DEPOLARIZE1(0.001) 1") >= 2, "the other qubit waits"
    for more in ("M 0\nR 0\nR 0", "H 0\nM 0\nR 0", "R 0\nM 0", "M 0\nR 0\nH 0", "M 0\nM 0\nR 0"):
        with (
            pytest.warns(UserWarning, match="1 qubits .for example 0. have several"),
            steps_on_purpose(),
        ):
            noise.apply(stim.Circuit(f"H 1\nTICK\n{more}"))


def test_sid_does_not_depend_on_how_a_gate_is_written():
    """The same ZZ check written with CX and with XCZ has the same noise."""
    text = "R 0 1 2\nCX 0 2 1 2\nM 2 0 1\nDETECTOR rec[-3]\nDETECTOR rec[-3] rec[-2] rec[-1]"
    a = SIDNoiseModel(0.01).apply(stim.Circuit(text))
    b = SIDNoiseModel(0.01).apply(stim.Circuit(text.replace("CX 0 2 1 2", "XCZ 2 0 2 1")))
    assert a.detector_error_model().approx_equals(b.detector_error_model(), atol=1e-12)
    assert a.detector_error_model().num_errors > 0


@pytest.mark.parametrize("ideal", ["start", "end", "start end"])
def test_ideal_operations_take_no_time(ideal, recwarn):
    """A perfect preparation can stand between the same TICKs as a real operation on the qubit.

    Two real ones cannot.
    """
    noise = NoiseModel(0.001, p_idle=0.001)
    noise.apply(surface_code(3).memory(3, ideal=ideal))
    noise.apply(stim.Circuit("R[ideal] 0 1\nH 0 1\nTICK\nCX 0 1\nM[ideal] 0 1"))
    assert not [w for w in recwarn if "between two TICKs" in str(w.message)]
    with pytest.warns(UserWarning, match="between two TICKs"):
        noise.apply(stim.Circuit("R[ideal] 0 1\nH 0 1\nCX 0 1\nTICK\nM 0 1"))


@pytest.mark.parametrize(
    "make",
    [
        lambda: SI1000NoiseModel(0.001),
        lambda: CustomNoiseModel(
            {"R": "", "H": "", "CX": "", "M": ""},
            idle={"M": "Z_ERROR(0.1)", "any": "X_ERROR(0.01)"},
        ),
    ],
)
def test_only_some_qubits_have_idle_noise(make):
    """The noise of the others is as before, in loops, too."""
    circuit = stim.Circuit(
        "R 0 1 2 3\nTICK\nREPEAT 3 {\nCX 0 1\nTICK\nM 1\nTICK\n}\nH 2\nTICK\nM 0 1 2 3"
    )
    idle = {"DEPOLARIZE1", "X_ERROR", "Z_ERROR"}

    def noise_of(noisy, qubits):
        return [
            (i, op.name, op.gate_args_copy(), t.value)
            for i, part in enumerate(str(noisy.flattened()).split("TICK"))
            for op in stim.Circuit(part)
            if op.name in idle
            for t in op.targets_copy()
            if t.value in qubits
        ]

    everywhere, some = make().apply(circuit), make().apply(circuit, idle_qubits=[0, 3, 7])
    assert noise_of(some, {0, 3}) == noise_of(everywhere, {0, 3}) != []
    assert make().apply(circuit, idle_qubits=[0, 1, 2, 3]) == everywhere
    nobody = make().apply(circuit, idle_qubits=[])
    assert noise_of(some, {1, 2}) == noise_of(nobody, {1, 2}) != noise_of(everywhere, {1, 2})
