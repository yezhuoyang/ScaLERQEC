"""The circuits of the four schemes: do they measure the checks, and in proper time steps?

The main tool is Stim's flow checker: it decides whether a circuit measures an operator, and
what it does to all others (signed flows; false positive probability at most 2^-256).
"""

import random

import numpy as np
import pytest
import stim

from benchmark.fault_replay_oracle import ReplayOracle
from scalerqec.QEC import (
    NoiseModel,
    RepetitionCode,
    SI1000NoiseModel,
    StabCode,
    SurfaceCode,
)
from scalerqec.QEC.extraction import (
    ancilla_blocks,
    bell_record_parity,
    code_tableau,
    syndrome_round,
)
from scalerqec.QEC.schedule import support
from scalerqec.QEC.small import ShorCode, fivequbitCode, steaneCode
from scalerqec.Stratified import LinearNoiseModel

SCHEMES = ["Standard", "Flag", "Shor", "Knill"]
CHECKED = ["Standard", "Flag", "Shor"]  # the schemes that measure checks of the data


def text(pauli):
    return str(pauli)[1:].replace("_", "I")


def random_tableau(rng, n):
    """The Clifford of a random circuit. Stim's own random tableaus cannot be repeated."""
    circuit = stim.Circuit(f"I {n - 1}")
    for _ in range(6 * n):
        q, *other = rng.sample(range(n), min(n, 2))
        circuit.append(rng.choice(["H", "S", "SQRT_X"]), [q])
        if other:
            circuit.append(rng.choice(["CX", "CZ"]), [q, *other])
    return circuit.to_tableau()


def random_code(rng, n, k):
    """A random stabilizer code whose logical Z operators consist of Z only.

    Returns the code and generators of all operators that commute with its checks.
    """
    while True:
        t = random_tableau(rng, n)
        logical = [t.z_output(n - k + j) for j in range(k)]
        if k:  # turn every letter of the first logical Z into Z
            turn = stim.Circuit(f"I {n - 1}")
            for q, p in enumerate(logical[0]):
                if p in (1, 2):
                    turn.append("H" if p == 1 else "H_YZ", [q])
            logical = [p.after(turn) for p in logical]
        else:
            turn = stim.Circuit(f"I {n - 1}")
        if all(set(text(p)) <= set("IZ") for p in logical):
            break
    checks = [t.z_output(j).after(turn) for j in range(n - k)]
    code = StabCode(n, k, 1)
    for s in checks:
        code.add_stab(text(s))
    for j, p in enumerate(logical):
        code.set_logical_Z(j, text(p))
    commutant = checks + logical
    commutant += [t.x_output(n - k + j).after(turn) for j in range(k)]
    return code, commutant


def make_code(name, scheme="Standard", rounds=2, basis="Z"):
    if name == "odd_y":
        code = StabCode(2, 1, 1)
        code.add_stab("YI")
        code.set_logical_Z(0, "IZ")
    elif name == "negative_y":
        # The product of the others is -YYYYYY. Strings have no signs.
        code = StabCode(6, 4, 2)
        for letter in "YXZ":
            code.add_stab(letter * 6)
        for j in range(4):
            code.set_logical_Z(j, "I" * j + "ZZ" + "I" * (4 - j))
            code.set_logical_X(j, "X" * (j + 1) + "I" * (4 - j) + "XI"[j % 2])
    elif name == "two_logicals":
        code = StabCode(4, 2, 2)
        code.add_stab("XXXX")
        code.add_stab("ZZZZ")
        code.set_logical_Z(0, "ZZII")
        code.set_logical_Z(1, "ZIZI")
    else:
        code = {
            "repetition": lambda: RepetitionCode(3),
            "surface": lambda: SurfaceCode(3),
            "five": fivequbitCode,
            "steane": steaneCode,
            "shor": ShorCode,
        }[name]()
    code.scheme = scheme
    code.rounds = rounds
    code.basis = basis
    return code


def compiled(*args, **kwargs):
    code = make_code(*args, **kwargs)
    code.construct_circuit()
    return code


# ---------------------------------------------------------------- one round


@pytest.mark.parametrize("scheme", CHECKED)
def test_a_round_measures_the_checks_and_nothing_else(scheme):
    """On random codes with checks of all kinds; the scheduler interleaves the checks."""
    rng = random.Random(3)
    codes = [random_code(rng, n, k) for n in range(1, 7) for k in range(min(n, 3))]
    codes += [random_code(rng, rng.randint(2, 7), 1) for _ in range(15)]
    for code, commutant in codes:
        code.scheme = scheme
        code._build_cx_schedule()
        blocks = ancilla_blocks(code)
        round_ = stim.Circuit()
        round_.append("R", [a for block in blocks for a in block])
        round_ += syndrome_round(code)
        for s, check in enumerate(code.stabilizers):
            flow = stim.Flow(input=stim.PauliString(check), measurements=[s])
            assert round_.has_flow(flow)
        for operator in commutant:
            assert round_.has_flow(stim.Flow(input=operator, output=operator))
        for flag in range(len(blocks), round_.num_measurements):
            assert round_.has_flow(stim.Flow(measurements=[flag]))
        assert round_.num_detectors == round_.num_measurements - len(blocks)


@pytest.mark.parametrize("scheme", CHECKED)
@pytest.mark.parametrize("name", ["repetition", "surface", "steane", "shor"])
def test_which_ancilla_meets_which_data_qubit(name, scheme):
    """Shor: every data qubit has an ancilla of its own. Else the root meets all of them."""
    code = compiled(name, scheme, rounds=1)
    blocks = ancilla_blocks(code)
    check = {a: s for s, block in enumerate(blocks) for a in block}
    met = [[] for _ in blocks]
    for _, qubits in (gate for step in steps(code.stimcirc) for gate in step):
        if len(qubits) == 2 and min(qubits) < code.n:
            met[check[max(qubits)]].append((min(qubits), max(qubits)))
    for stab, block, pairs in zip(code.stabilizers, blocks, met):
        data, ancillas = zip(*pairs)
        assert sorted(data) == support(stab)
        assert sorted(ancillas) == (
            block if scheme == "Shor" else block[:1] * len(data)
        )


@pytest.mark.parametrize(
    "name, expected",
    [
        ("repetition", [(3, 5), (7, 7), (7, 7), (8, 11)]),
        ("surface", [(7, 17), (9, 25), (11, 33), (12, 35)]),
        ("steane", [(10, 13), (12, 19), (14, 31), (15, 27)]),
        ("shor", [(12, 17), (14, 25), (18, 33), (17, 35)]),
    ],
)
def test_time_steps_per_round_and_qubits(name, expected):
    """The table of docs/qstabir_noise_and_schemes.md. More steps mean more idle noise."""
    for scheme, numbers in zip(SCHEMES, expected):
        two, three = (compiled(name, scheme, rounds=r).stimcirc for r in (2, 3))
        assert (three.num_ticks - two.num_ticks, two.num_qubits) == numbers


def test_the_flag_sees_every_x_fault_on_the_ancilla_that_reaches_the_data():
    code = StabCode(4, 3, 1)
    code.add_stab("XXXX")
    code.scheme = "Flag"
    code._build_cx_schedule()
    round_ = stim.Circuit("R 4 5") + syndrome_round(code)
    faults = 0
    for i, op in enumerate(round_):
        if op.name == "CX" and op.targets_copy()[1].value < 4:
            faulty = round_[: i + 1] + stim.Circuit("X_ERROR(1) 4") + round_[i + 1 :]
            assert faulty.compile_detector_sampler().sample(1).all()
            faults += 1
    assert faults == 4


# ---------------------------------------------------------------- time steps


def steps(circuit):
    """The operations between the TICKs, one entry per gate: (name, qubits)."""
    result = [[]]
    for op in circuit.flattened():
        if op.name == "TICK":
            result.append([])
        elif op.name not in (
            "DETECTOR",
            "OBSERVABLE_INCLUDE",
            "QUBIT_COORDS",
            "SHIFT_COORDS",
        ):
            result[-1] += [
                (op.name, tuple(t.value for t in group)) for group in op.target_groups()
            ]
    return result


@pytest.mark.parametrize("separate_reset", [False, True])
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("name", ["repetition", "surface", "steane", "shor", "random"])
def test_no_qubit_is_used_twice_in_a_time_step(scheme, name, separate_reset):
    """Otherwise idle noise would be too small (QB-08)."""
    if name == "random":
        code = random_code(random.Random(1), 6, 1)[0]
        code.scheme, code.rounds = scheme, 3
    else:
        code = make_code(name, scheme, rounds=3)
    code.separate_reset = separate_reset
    code.construct_circuit()
    circuit = code.stimcirc
    for step in steps(circuit):
        used = [q for _, qubits in step for q in qubits]
        assert used and len(used) == len(set(used))
    # The noise model agrees: it warns if a qubit is used twice.
    noisy = NoiseModel(0.01, p_idle=0.01).apply(circuit)
    assert noisy.without_noise() == circuit


def places(circuit, name=lambda q: q):
    """Steps as sets, and detectors and observables as sets of (step, qubit) of outcomes."""
    layers = [
        {(g, tuple(map(name, qubits))) for g, qubits in s} for s in steps(circuit)
    ]
    outcomes, parities, t = [], [], 0
    for op in circuit.flattened():
        if op.name == "TICK":
            t += 1
        elif stim.gate_data(op.name).produces_measurements:
            outcomes += [(t, name(q.value)) for q in op.targets_copy()]
        elif op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            seen = frozenset(outcomes[t.value] for t in op.targets_copy())
            parities.append((op.name, seen))
    return layers, set(parities)


@pytest.mark.parametrize("basis", "ZX")
@pytest.mark.parametrize(
    "distance, rounds", [(2, 1), (3, 2), (4, 3), (5, 3), (6, 1), (7, 2)]
)
def test_surface_code_is_the_circuit_that_stim_generates(basis, distance, rounds):
    """Step by step, mirrored at the diagonal, with the same detectors and observable."""
    code = SurfaceCode(distance, rounds)
    code.basis = basis
    code.construct_circuit()
    reference = stim.Circuit.generated(
        f"surface_code:rotated_memory_{basis.lower()}", distance=distance, rounds=rounds
    )
    ours = code.stimcirc.get_final_qubit_coordinates()
    stims = reference.get_final_qubit_coordinates()
    a = places(code.stimcirc, lambda q: (ours[q][1] + 1, ours[q][0] + 1))
    b = places(reference, lambda q: tuple(stims[q]))
    assert a == b


@pytest.mark.parametrize("distance", [2, 3, 6])
def test_repetition_code_is_the_circuit_that_stim_generates(distance):
    code = RepetitionCode(distance, rounds=3)
    code.construct_circuit()
    reference = stim.Circuit.generated(
        "repetition_code:memory", distance=distance, rounds=3
    )
    ours = places(
        code.stimcirc, lambda q: 2 * q if q < distance else 2 * (q - distance) + 1
    )
    assert ours == places(reference)


@pytest.mark.parametrize("basis", "ZX")
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("name", ["surface", "steane", "two_logicals"])
def test_a_separate_reset_only_splits_the_measure_reset_step(name, scheme, basis):
    code = compiled(name, scheme, rounds=3, basis=basis)
    expected, measured = stim.Circuit(), []
    for op in code.stimcirc:
        if op.name == "MR":
            expected.append("M", op.targets_copy())
            measured.insert(0, op.targets_copy())
        else:
            expected.append(op)
            # A round of Knill's scheme measures the checks first, and then two blocks.
            if op.name == "TICK" and len(measured) == 1 + (scheme == "Knill"):
                expected.append("R", [q for some in measured for q in some])
                expected.append("TICK")
                measured = []
    code.separate_reset = True
    code.construct_circuit()
    assert code.stimcirc == expected
    assert expected.detector_error_model().num_errors == 0  # it stays deterministic
    code.separate_reset = False
    code.construct_circuit()
    assert "MR" in str(code.stimcirc)


def test_the_surface_code_cycle_of_the_paper_has_eight_steps():
    """arXiv:2108.10457, table 2. Under SI1000 the data qubits wait for R and for M."""
    code, p = SurfaceCode(3, rounds=4), 0.001
    code.separate_reset = True
    code.construct_circuit()
    cycle = [sorted({name for name, _ in step}) for step in steps(code.stimcirc)]
    assert cycle == [["R"], ["H"], ["CX"], ["CX"], ["CX"], ["CX"], ["H"], ["M"]] * 4
    waits = [
        t.value
        for op in SI1000NoiseModel(p).apply(code.stimcirc)
        if op.name == "DEPOLARIZE1" and op.gate_args_copy() == [2 * p]
        for t in op.targets_copy()
    ]
    # All qubits are reset in the first step and measured in the last one.
    assert sorted(waits) == sorted([q for q in range(9)] * 2 * 3)


# ---------------------------------------------------------------- whole experiments


@pytest.mark.parametrize("scheme", SCHEMES)
def test_random_codes_have_deterministic_detectors_and_observables(scheme):
    rng = random.Random(9)
    for _ in range(25):
        code, _ = random_code(rng, rng.randint(2, 7), rng.randint(0, 1))
        if len(code.stabilizers) > 1:  # one more, plus or minus the product of two others
            a, b = map(stim.PauliString, rng.sample(code.stabilizers, 2))
            code.add_stab(text(a * b))
        code.scheme, code.rounds = scheme, 3
        code.construct_circuit()
        circuit, checks = code.stimcirc, len(code.stabilizers)
        assert circuit.num_observables == code.k
        # Two detectors per check for the three rounds, more for checks of Z only.
        visible = sum(set(s) <= set("IZ") for s in code.stabilizers)
        flags = 0
        if scheme in CHECKED:
            flags = 3 * sum(len(block) - 1 for block in ancilla_blocks(code))
        assert circuit.num_detectors == 2 * checks + 2 * visible + flags
        # Stim refuses random detectors and observables here, and there is no noise.
        assert circuit.detector_error_model().num_errors == 0
        assert not circuit.reference_detector_and_observable_signs()[0].any()


@pytest.mark.parametrize("basis", "ZX")
@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize(
    "name", ["repetition", "surface", "steane", "shor", "two_logicals", "negative_y"]
)
def test_codes_compile_again_to_the_same_circuit_with_and_without_noise(
    name, scheme, basis
):
    if name == "repetition" and basis == "X":
        return  # refused, see test_qeccircuit.py
    code = compiled(name, scheme, basis=basis)
    ideal = code.stimcirc.copy()
    assert ideal.detector_error_model().num_errors == 0
    assert not any(
        bits.any() for bits in ideal.reference_detector_and_observable_signs()
    )
    code.construct_circuit()
    assert code.stimcirc == ideal
    noise = NoiseModel(0.01, p_1q=0.002, p_meas=0.05, p_reset=0.02, p_idle=0.001)
    code.noisemodel = noise
    for rate in (0.01, 0.01, 0.002):  # a second time must not add the noise again
        noise.error_rate = rate
        code.construct_circuit()
        assert code.stimcirc == noise.apply(ideal)
        assert f"DEPOLARIZE2({rate})" in str(code.stimcirc)
    code.noisemodel = None
    code.construct_circuit()
    assert code.stimcirc == ideal


@pytest.mark.parametrize("scheme", SCHEMES)
def test_x_memory_is_the_z_memory_of_the_code_with_x_and_z_exchanged(scheme):
    """Same detectors, same faults: the X basis is not a second-class citizen."""
    swap = str.maketrans("XZ", "ZX")
    for name in "surface", "shor":
        x = make_code(name, scheme, basis="X")
        z = StabCode(x.n, 1, x.d)
        for stab, order in zip(x.stabilizers, x._orders):
            z.add_stab(stab.translate(swap), order)
        z.set_logical_Z(0, x._logicalX[0].translate(swap))
        z.scheme, z.rounds = scheme, 2
        sizes = []
        for code in x, z:
            code.construct_circuit()
            noisy = NoiseModel(0.01).apply(code.stimcirc)
            sizes.append((noisy.num_detectors, noisy.num_measurements))
        assert sizes[0] == sizes[1]


def test_raw_scheme_ir_entry_points_compile_the_selected_scheme(capsys):
    for scheme, build, compile_method in [
        (
            "Standard",
            "construct_IR_standard_scheme",
            "compile_stim_circuit_from_IR_standard",
        ),
        ("Shor", "construct_IR_shor_scheme", "compile_stim_circuit_from_shor"),
        ("Shor", "construct_IR_shor_scheme", "compile_stim_circuit_from_shor_standard"),
        ("Flag", "construct_IR_flag_scheme", "compile_stim_circuit_from_flag"),
        ("Knill", "construct_IR_knill_scheme", "compile_stim_circuit_from_knill"),
    ]:
        code = make_code("repetition")
        with pytest.raises(RuntimeError, match="IR not compiled"):
            getattr(code, compile_method)()
        getattr(code, build)()
        assert getattr(code, compile_method)() == str(code.stimcirc)
        assert code.scheme.name == scheme.upper()
        assert code.stimcirc == compiled("repetition", scheme).stimcirc
        code.show_IR()
        assert ("Teleport[r=1]" in capsys.readouterr().out) == (scheme == "Knill")


# ---------------------------------------------------------------- Knill


def test_code_tableau_refuses_incomplete_and_dependent_definitions():
    for stabs, logicals, reason in [
        (["ZZI"], ["ZZZ"], "rank"),
        (["ZZI", "IZZ"], ["ZZI"], "independent"),
        (["ZZI", "IZZ"], ["XII"], "anticommute"),
    ]:
        with pytest.raises(ValueError, match=reason):
            code_tableau(stabs, logicals, 3)
    # Redundant checks are fine.
    _, rank = code_tableau(["ZZI", "IZZ", "ZIZ"], ["ZZZ"], 3)
    assert rank == 2


def knill_round(code):
    """One round, from the data block 0..n-1 to the block 2n..3n-1. The checks come first."""
    code.scheme, code.rounds = "Knill", 1
    code.construct_circuit()
    round_ = stim.Circuit()
    round_.append("R", range(code.n, code.stimcirc.num_qubits))
    for op in code.stimcirc[1:]:  # without the preparation of the data qubits
        if op.name == "M":
            return round_
        if op.name != "DETECTOR":
            round_.append(op)


@pytest.mark.parametrize(
    "name", ["repetition", "steane", "shor", "odd_y", "negative_y", "two_logicals"]
)
def test_teleportation_keeps_both_logical_operators_and_reports_the_checks(name):
    code = make_code(name)
    round_, n, m = knill_round(code), code.n, len(code.stabilizers)
    xs, zs = range(m, m + n), range(m + n, m + 2 * n)
    zeros = stim.PauliString(2 * n)
    logicals = [code._logicalZ[j] for j in range(code.k)]
    tableau, rank = code_tableau(code.stabilizers, logicals, n)
    for j in range(rank, n):
        for p in tableau.x_output(j), tableau.z_output(j):
            records = bell_record_parity(text(p), xs, zs)
            flow = stim.Flow(input=p, output=zeros + p, measurements=records)
            assert round_.has_flow(flow)
    for i, s in enumerate(code.stabilizers):
        p = stim.PauliString(s)
        records = [i, *bell_record_parity(s, xs, zs)]
        assert round_.has_flow(stim.Flow(input=p, measurements=records))
        assert round_.has_flow(stim.Flow(output=zeros + p, measurements=[i]))


def test_teleportation_of_random_codes():
    """Whatever commutes with the checks arrives, also for codes that mix X, Y and Z."""
    rng = random.Random(4)
    for _ in range(25):
        code, commutant = random_code(rng, rng.randint(2, 7), rng.randint(0, 1))
        round_, n, m = knill_round(code), code.n, len(code.stabilizers)
        xs, zs = range(m, m + n), range(m + n, m + 2 * n)
        zeros = stim.PauliString(2 * n)
        for i, p in enumerate(commutant):
            p = stim.PauliString(text(p))  # without its sign
            records = bell_record_parity(text(p), xs, zs)
            assert round_.has_flow(
                stim.Flow(input=p, output=zeros + p, measurements=records)
            )
            if i < m:
                assert text(p) == code.stabilizers[i]
                assert round_.has_flow(stim.Flow(output=zeros + p, measurements=[i]))
                assert not round_.has_flow(stim.Flow(output=zeros + p))


# ---------------------------------------------------------------- noise on the circuits


@pytest.mark.parametrize("scheme", SCHEMES)
def test_every_single_fault_matches_independent_instruction_replay(scheme):
    code = make_code("repetition", scheme, rounds=1)
    code.noisemodel = NoiseModel(0.01, p_1q=0.002, p_2q=0.01, p_meas=0.05, p_reset=0.01)
    model = LinearNoiseModel.from_stabcode(code, 0.01)
    oracle = ReplayOracle(model.circuit, 0.01)
    for j, factor in enumerate(model._factors):
        h = np.zeros(len(model._factors), dtype=int)
        for a in range(len(factor.weights)):
            h[j] = a
            np.testing.assert_array_equal(model._responses[j][a], oracle.bits(h))
