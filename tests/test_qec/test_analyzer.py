"""scalerqec.QEC.analyzer, checked against brute force and against simulated states."""

import itertools
import random

import pytest
import stim

from scalerqec.QEC import analyzer
from scalerqec.QEC.analyzer import (
    DistanceAnalyzer,
    IRAnalyzer,
    LogicalOperatorAnalyzer,
    StabilizerAnalyzer,
    gate_problem,
)
from scalerqec.QEC.noisemodel import NoiseModel
from scalerqec.QEC.qeccircuit import StabCode
from scalerqec.QEC.small import ShorCode, fivequbitCode, steaneCode
from scalerqec.QEC.surface import RepetitionCode, SurfaceCode
from scalerqec.util import multiply_pauli_strings

SMALL_CODES = [fivequbitCode, steaneCode, ShorCode, lambda: SurfaceCode(3)]


def make_code(stabs, logical_z=(), k=1, d=1):
    code = StabCode(len(stabs[0]), k, d)
    for stab in stabs:
        code.add_stab(stab)
    for j, z in enumerate(logical_z):
        code.set_logical_Z(j, z)
    return code


def four_two_two():
    return make_code(["XXXX", "ZZZZ"], ["ZZII", "ZIZI"], k=2, d=2)


def random_code(n, k, seed):
    """n - k random checks and k logical Z operators from a random Clifford circuit."""
    rng = random.Random(seed)
    circuit = stim.Circuit()
    for _ in range(6 * n):
        q, *other = rng.sample(range(n), min(n, 2))
        circuit.append(rng.choice(["H", "S", "SQRT_X"]), [q])
        if other:
            circuit.append(rng.choice(["CX", "CZ"]), [q, *other])
    tableau = (circuit + stim.Circuit(f"I {n - 1}")).to_tableau()
    paulis = [str(tableau.z_output(j))[1:].replace("_", "I") for j in range(n)]
    return make_code(paulis[k:], paulis[:k], k=k)


def group(stabs):
    """All products of the checks, without signs."""
    result = {"I" * len(stabs[0])}
    for s in stabs:
        result |= {multiply_pauli_strings(s, p) for p in result}
    return result


def commutes(p, q):
    return stim.PauliString(p).commutes(stim.PauliString(q))


# ---------------------------------------------------------------- commutation and distance


@pytest.mark.parametrize("make", SMALL_CODES)
def test_checks_commute(make):
    assert StabilizerAnalyzer(make()).verify_commutation() is True


def test_checks_that_do_not_commute_are_found():
    assert StabilizerAnalyzer(make_code(["XZ", "ZX"])).verify_commutation() is True
    assert StabilizerAnalyzer(make_code(["XI", "ZZ"])).verify_commutation() is False


@pytest.mark.parametrize(
    "make, distance",
    [
        (fivequbitCode, 3),
        (steaneCode, 3),
        (ShorCode, 3),
        (lambda: SurfaceCode(3), 3),
        (four_two_two, 2),
        (lambda: RepetitionCode(3), 1),  # one Z error is a logical error
        (lambda: make_code(["ZZI", "IZZ"], ["ZII"]), 1),
        (lambda: make_code(["XX", "ZZ"], k=0), 3),  # no logical operator: n + 1
        (lambda: StabCode(2, 2, 1), 1),  # no checks
    ],
)
def test_distance(make, distance):
    code = make()
    assert DistanceAnalyzer(code).compute_distance_bruteforce() == distance
    code._d = distance
    assert DistanceAnalyzer(code).verify_code_distance() is True
    for declared in (distance + 1, 99):
        code._d = declared
        assert DistanceAnalyzer(code).verify_code_distance() is False


def test_distance_of_random_codes_against_the_definition():
    seen = set()
    for seed in range(60):
        n = 2 + seed % 4
        code = random_code(n, 1 + seed % 2 if n > 2 else 1, seed)
        stabs, products = code.stabilizers, group(code.stabilizers)
        logical = [
            n - p.count("I")
            for p in map("".join, itertools.product("IXYZ", repeat=n))
            if all(commutes(p, s) for s in stabs) and p not in products
        ]
        assert DistanceAnalyzer(code).compute_distance_bruteforce() == min(logical)
        assert DistanceAnalyzer(code).compute_distance_bruteforce(min(logical) - 1) == n + 1
        seen.add(min(logical))
    assert len(seen) > 1


def test_there_is_no_method_that_only_repeats_the_declared_distance():
    """method="smt" used to return code.d (audit QB-17, TB-13)."""
    with pytest.raises(ValueError, match="Unsupported method 'smt'"):
        DistanceAnalyzer(fivequbitCode(), method="smt")


def test_a_redundant_check_may_be_minus_the_product_of_the_others():
    """X^6 Z^6 = -Y^6. The strings have no signs, and this is a valid code."""
    zs = ["ZZIIII", "ZIZIII", "ZIIZII", "ZIIIZI"]
    code = make_code(["YYYYYY", "XXXXXX", "ZZZZZZ"], zs, k=4, d=2)
    assert IRAnalyzer(code).validate()[0]
    xs = [LogicalOperatorAnalyzer(code).determine_logical_X(j) for j in range(4)]
    assert all(set(x) == {"I", "X"} for x in xs)
    for gate, wanted in ("X 0 1", "X 1 2 3"), ("S 0\nS_DAG 1", None):
        problem = gate_problem(
            stim.Circuit(gate), code.stabilizers, xs, zs, stim.Circuit(wanted or "I 0")
        )
        assert (problem is None) == (wanted is not None)


def test_circuit_level_distance():
    """Used to be True for every circuit (audit QB-17, TB-13)."""
    code = SurfaceCode(3)
    code.noisemodel = NoiseModel(0.001)
    code.construct_circuit()
    check = DistanceAnalyzer(code).verify_circuit_level_code_distance
    assert check(code.stimcirc) is True
    standard = steaneCode("Standard")  # code distance 3, circuit distance 2
    standard.noisemodel = NoiseModel(0.001)
    standard.construct_circuit()
    assert check(standard.stimcirc) is False
    with pytest.raises(ValueError, match="no noise"):
        check(code.stimcirc.without_noise())


@pytest.mark.parametrize(
    "bounds, answer",
    [
        ((3, 3), True),
        ((3, None), True),
        ((2, 2), False),
        ((1, 4), None),
        ((2, None), None),
    ],
)
def test_circuit_level_distance_is_not_guessed(monkeypatch, bounds, answer):
    monkeypatch.setattr(analyzer, "distance_bounds", lambda circuit: bounds)
    check = DistanceAnalyzer(SurfaceCode(3)).verify_circuit_level_code_distance
    if answer is None:
        with pytest.raises(RuntimeError, match="Not decided"):
            check(stim.Circuit())
    else:
        assert check(stim.Circuit()) is answer


# ---------------------------------------------------------------- logical operators


@pytest.mark.parametrize("make", [*SMALL_CODES, four_two_two])
def test_logical_z_of_the_small_codes(make):
    assert LogicalOperatorAnalyzer(make()).verify_logical_Z() is True


@pytest.mark.parametrize(
    "logical_z, problem",
    [
        ([], "not defined for logical qubit 0, 1"),
        (["ZZII"], "not defined for logical qubit 1"),
        (["ZZII", "ZIII"], "does not commute with stabilizer XXXX"),
        (["ZZII", "ZZZZ"], "is a product of stabilizers"),
        (["ZZII", "IIZZ"], "independent"),
        (["ZZII", "XIXI"], "do not commute"),
    ],
)
def test_wrong_logical_z_is_found(logical_z, problem):
    looked_at = LogicalOperatorAnalyzer(make_code(["XXXX", "ZZZZ"], logical_z, k=2))
    assert problem in looked_at.find_problem()
    assert looked_at.verify_logical_Z() is False
    with pytest.raises(ValueError, match=problem):
        looked_at.determine_logical_X(0)


def test_wrong_logical_x_is_found():
    code = four_two_two()
    code.set_logical_X(0, "XXII")  # commutes with logical Z 0 = ZZII
    assert "commutes with logical Z[0]" in LogicalOperatorAnalyzer(code).find_problem()
    code.set_logical_X(0, "XIXI")
    assert LogicalOperatorAnalyzer(code).find_problem() is None


def test_too_few_checks_are_found():
    assert "rank 1" in LogicalOperatorAnalyzer(make_code(["ZZI"], ["ZII"])).find_problem()


def test_a_single_qubit_is_a_code_without_checks():
    code = StabCode(1, 1, 1)
    code.set_logical_Z(0, "Z")
    looked_at = LogicalOperatorAnalyzer(code)
    assert looked_at.find_problem() is None and looked_at.determine_logical_X(0) == "X"
    assert looked_at.determine_logical_H(0) == stim.Circuit("H 0")
    assert looked_at.determine_logical_S(0) == stim.Circuit("S 0")


def test_is_logical_operator_against_the_definition():
    for seed in range(12):
        code = random_code(4, 1, seed)
        looked_at, products = LogicalOperatorAnalyzer(code), group(code.stabilizers)
        for p in map("".join, itertools.product("IXYZ", repeat=4)):
            commuting = all(commutes(p, s) for s in code.stabilizers)
            assert looked_at.is_logical_operator(p) is (commuting and p not in products)
    with pytest.raises(ValueError, match="length"):
        looked_at.is_logical_operator("ZZ")


def test_logical_x_of_random_codes():
    """Used to be X...X for a third of them, right or wrong (audit QB-18)."""
    for seed in range(200):
        n = 2 + seed % 4
        k = 1 + seed % (n - 1)
        code = random_code(n, k, seed)
        logical_z = [code._logicalZ[j] for j in range(k)]
        xs = [LogicalOperatorAnalyzer(code).determine_logical_X(j) for j in range(k)]
        for j, x in enumerate(xs):
            assert all(commutes(x, s) for s in code.stabilizers)
            assert [commutes(x, z) for z in logical_z] == [i != j for i in range(k)]
            assert all(commutes(x, other) for other in xs)


def test_logical_x_of_css_codes_has_only_x():
    code = four_two_two()
    for j in 0, 1:
        assert set(LogicalOperatorAnalyzer(code).determine_logical_X(j)) == {"I", "X"}
    code.set_logical_X(1, "YYZZ")  # a declared operator is taken as it is
    assert LogicalOperatorAnalyzer(code).determine_logical_X(1) == "YYZZ"
    assert LogicalOperatorAnalyzer(SurfaceCode(3)).determine_logical_X(0) == "XXXIIIIII"


def test_index_is_checked():
    looked_at = LogicalOperatorAnalyzer(steaneCode())
    for find in "XHS":
        for k in (-1, 1):
            with pytest.raises(ValueError, match="out of range"):
                getattr(looked_at, f"determine_logical_{find}")(k)


# ---------------------------------------------------------------- transversal gates


def reed_muller_code():
    """[[15, 1, 3]]: X checks of weight 8, Z checks of weight 4."""
    code = StabCode(15, 1, 3)
    points = range(1, 16)
    for bit in range(4):
        code.add_stab("".join("IX"[p >> bit & 1] for p in points))
        code.add_stab("".join("IZ"[p >> bit & 1] for p in points))
    for a, b in itertools.combinations(range(4), 2):
        code.add_stab("".join("IZ"[p >> a & p >> b & 1] for p in points))
    code.set_logical_Z(0, "Z" * 15)
    return code


def outcome(code, start, gate, end):
    """Expectation of the operator `end` after `gate` on the +1 state of `start`."""
    simulator = stim.TableauSimulator()
    paulis = [stim.PauliString(p) for p in (*code.stabilizers, start)]
    simulator.set_state_from_stabilizers(paulis, allow_redundant=True)
    simulator.do(gate)
    assert all(simulator.peek_observable_expectation(s) == 1 for s in paulis[:-1])
    return simulator.peek_observable_expectation(stim.PauliString(end))


@pytest.mark.parametrize("make", [steaneCode, reed_muller_code])
def test_logical_s_acts_on_states(make):
    """|+i> comes from |+>, not |-i>: Steane needs S_DAG on every qubit (audit TB-12)."""
    code = make()
    n, looked_at = code.n, LogicalOperatorAnalyzer(code)
    s = looked_at.determine_logical_S(0)
    assert s == stim.Circuit("S_DAG " + " ".join(map(str, range(n))))
    y = 1j * stim.PauliString("X" * n) * stim.PauliString("Z" * n)
    assert outcome(code, "X" * n, s, y) == 1
    assert outcome(code, "Z" * n, s, "Z" * n) == 1


def test_logical_h_acts_on_states():
    code = steaneCode()
    h = LogicalOperatorAnalyzer(code).determine_logical_H(0)
    assert h == stim.Circuit("H 0 1 2 3 4 5 6")
    assert outcome(code, "X" * 7, h, "Z" * 7) == 1
    assert outcome(code, "Z" * 7, h, "X" * 7) == 1


@pytest.mark.parametrize(
    "make, gate, reason",
    [
        (
            fivequbitCode,
            "H",
            "maps the check XZZXI to ZXXZI",
        ),  # used to give HHHHH (TB-12)
        (fivequbitCode, "S", "maps the check XZZXI to YZZYI"),
        (ShorCode, "H", "maps the check ZZIIIIIII to XXIIIIIII"),
        (reed_muller_code, "H", "not a product of checks"),
        (four_two_two, "H", "does not map logical X0 to Z"),  # H on both, and a swap
        (four_two_two, "S", "does not map logical X0 to Y"),
    ],
)
def test_gates_that_are_not_transversal_are_refused(make, gate, reason):
    find = getattr(LogicalOperatorAnalyzer(make()), f"determine_logical_{gate}")
    with pytest.raises(NotImplementedError, match=reason):
        find(0)


def test_gate_problem_sees_signs_and_the_other_logical_qubits():
    stabs, xs, zs = ("XXXX", "ZZZZ"), ("XIXI", "XXII"), ("ZZII", "ZIZI")

    def problem(gate, wanted):
        return gate_problem(stim.Circuit(gate), stabs, xs, zs, stim.Circuit(wanted))

    assert problem("H 0 1 2 3", "H 0 1\nSWAP 0 1") is None
    assert problem("H 0 1 2 3", "H 0 1") == "it does not map logical X0 to ZI"
    assert problem("S 0 1 2 3", "CZ 0 1\nZ 0 1") is None
    assert problem("S 0 1 2 3", "CZ 0 1") == "it does not map logical X0 to XZ"
    assert problem("X 0 2", "X 0") is None
    assert problem("X 0 2", "I 0") == "it does not map logical Z0 to ZI"
    assert problem("X 0 1", "I 0") == "it does not map logical Z1 to IZ"
    assert problem("Z 0 2", "I 0") == "it does not map logical X1 to IX"
    assert problem("SWAP 0 1", "CX 0 1") is None
    assert problem("SWAP 0 1", "CX 1 0") == "it does not map logical X0 to XI"
    assert (
        problem("X 0", "I 0") == "it maps the check ZZZZ to -ZZZZ, which is not a product of checks"
    )


# ---------------------------------------------------------------- all checks together


@pytest.mark.parametrize("make", SMALL_CODES)
def test_validate_accepts_the_small_codes(make):
    assert IRAnalyzer(make()).validate() == (
        True,
        [
            "[PASS] Commutation",
            "[PASS] Logical operators",
            "[PASS] Rounds",
            "[PASS] Distance",
        ],
    )
    assert len(IRAnalyzer(make()).validate(check_distance=False)[1]) == 3


def test_validate_does_not_pass_what_it_did_not_check():
    """Used to say "[PASS] Distance verified. Skipped" (audit QB-17)."""
    code = SurfaceCode(5)
    code._d = 25
    ok, lines = IRAnalyzer(code).validate()
    assert ok and lines[-1] == "[SKIP] Distance: not checked, n = 25 > 15"
    assert IRAnalyzer(code).verify_code_distance() == (None, "not checked, n = 25 > 15")


def test_validate_finds_what_is_wrong():
    ok, lines = IRAnalyzer(make_code(["XXXX", "ZZZZ"], k=2, d=3)).validate()
    assert not ok and lines == [
        "[PASS] Commutation",
        "[FAIL] Logical operators: Logical Z is not defined for logical qubit 0, 1.",
        "[PASS] Rounds",
        "[FAIL] Distance: Computed distance 2 != declared distance 3.",
    ]
    code = make_code(["XI", "ZZ"], ["ZI"], d=4)
    code.rounds = 2
    ok, lines = IRAnalyzer(code).validate()
    assert not ok and lines == [
        "[FAIL] Commutation: Stabilizers 0 (XI) and 1 (ZZ) do not commute.",
        "[FAIL] Logical operators: Logical Z[0] = ZI does not commute with stabilizer XI.",
        "[WARN] Rounds: Rounds (2) < distance (4).",
        "[SKIP] Distance: not checked, the stabilizers do not commute",
    ]
