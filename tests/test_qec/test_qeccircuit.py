"""StabCode: what it accepts, what it refuses, and the memory IR."""

import numpy as np
import pytest
import stim

from scalerqec.QEC import (
    NoiseModel,
    RepetitionCode,
    ShorCode,
    SurfaceCode,
    fivequbitCode,
    steaneCode,
)
from scalerqec.QEC.csscode import cssCode
from scalerqec.QEC.qeccircuit import SCHEME, StabCode
from scalerqec.QEC.schedule import build_schedule, verify_schedule

HAMMING = ["0001111", "0110011", "1010101"]


def three_qubits():
    code = StabCode(n=3, k=1, d=3)
    code.add_stab("ZZI")
    code.add_stab("IZZ")
    code.set_logical_Z(0, "ZZZ")
    code.scheme = "Standard"
    code.rounds = 2
    return code


# ---------------------------------------------------------------- the memory experiment


def test_memory_ir_and_circuit_of_the_three_qubit_code(capsys):
    """Written by hand. The IR is the one that README.md shows."""
    code = three_qubits()
    code.construct_circuit()
    code.show_IR()
    assert capsys.readouterr().out.splitlines() == [
        "c0 = Prop[r=0, s=0] ZZI",
        "d0 = Parity c0",
        "c1 = Prop[r=0, s=1] IZZ",
        "d1 = Parity c1",
        "c2 = Prop[r=1, s=0] ZZI",
        "d2 = Parity c0 c2",
        "c3 = Prop[r=1, s=1] IZZ",
        "d3 = Parity c1 c3",
        "DataMeasure Z",
        "d4 = Parity c2 m0 m1",
        "d5 = Parity c3 m1 m2",
        "o0 = Parity m0 m1 m2",
    ]
    assert code.stimcirc == stim.Circuit("""
        R 0 1 2 3 4
        TICK
        CX 1 3 2 4
        TICK
        CX 0 3 1 4
        TICK
        MR 3 4
        DETECTOR rec[-2]
        DETECTOR rec[-1]
        TICK
        CX 1 3 2 4
        TICK
        CX 0 3 1 4
        TICK
        MR 3 4
        DETECTOR rec[-4] rec[-2]
        DETECTOR rec[-3] rec[-1]
        M 0 1 2
        DETECTOR rec[-5] rec[-3] rec[-2]
        DETECTOR rec[-4] rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-3] rec[-2] rec[-1]""")


def test_x_memory_reads_logical_x_and_sees_the_x_checks_first():
    code = steaneCode()
    code.basis, code.rounds = "X", 1
    code.construct_circuit()
    lines = [str(i) for i in code._IRList]
    assert "d0 = Parity c0" in lines and "d2 = Parity c2" in lines  # X checks
    assert "DataMeasure X" in lines and "o0 = Parity m0 m1 m2 m3 m4 m5 m6" in lines
    assert code.stimcirc.num_detectors == 6
    text = str(code.stimcirc)
    assert text.startswith("RX 0 1 2 3 4 5 6\nR 7") and "\nMX 0 1 2 3 4 5 6" in text


def test_logical_x_of_a_css_code_follows_from_logical_z():
    """Two logical qubits, so that the operators must also commute across them."""
    code = StabCode(4, 2, 2)
    code.add_stab("XXXX")
    code.add_stab("ZZZZ")
    code.set_logical_Z(0, "ZZII")
    code.set_logical_Z(1, "ZIZI")
    code.basis = "X"
    x = [stim.PauliString(p) for p in code._logicals()]
    z = [stim.PauliString(code._logicalZ[j]) for j in (0, 1)]
    checks = [stim.PauliString(s) for s in code.stabilizers]
    for i in 0, 1:
        assert set(str(x[i])) <= set("+X_")
        assert all(x[i].commutes(s) for s in checks)
        assert [x[i].commutes(z[j]) for j in (0, 1)] == [i != 0, i != 1]
    code.construct_circuit()
    assert code.stimcirc.num_observables == 2
    code.set_logical_X(0, "IXII")  # does not commute with ZZZZ
    with pytest.raises(ValueError, match="anticommute"):
        code.construct_circuit()
    code.set_logical_X(0, "XXII")  # a logical operator, but of the other qubit
    with pytest.raises(ValueError, match="Logical X 0 .* commutes with logical Z 0"):
        code.construct_circuit()


def test_a_check_of_y_only_does_not_make_a_css_code():
    """Here logical X needs a Z part: XI and IX do not commute with YY."""
    code = StabCode(2, 1, 1)
    code.add_stab("YY")
    code.set_logical_Z(0, "ZZ")
    x = stim.PauliString(code.logical_X(0))
    assert x.commutes(stim.PauliString("YY")) and not x.commutes(stim.PauliString("ZZ"))
    code.basis = "X"
    with pytest.raises(ValueError, match="Logical X operator .* not defined"):
        code.construct_circuit()


def test_codes_whose_readout_is_not_protected_are_refused():
    """QB-16: a single readout error would flip the logical outcome unnoticed."""
    for scheme in "Standard", "Flag", "Shor", "Knill":
        code = fivequbitCode(scheme)  # no basis helps, because no check is pure
        with pytest.raises(ValueError, match="says nothing .* mix X, Y and Z, .* in Stim"):
            code.construct_circuit()
        assert code.stimcirc is None
    code = RepetitionCode(3)
    code.basis = "X"
    with pytest.raises(ValueError, match="set_logical_X|says nothing"):
        code.construct_circuit()
    # Only a part of the logical operator is covered.
    code = StabCode(3, 1, 2)
    code.add_stab("ZZI")
    code.add_stab("IIY")
    code.set_logical_Z(0, "ZII")
    code.construct_circuit()
    code = StabCode(3, 1, 2)
    code.add_stab("ZZX")
    code.add_stab("IIX")
    code.set_logical_Z(0, "ZII")
    with pytest.raises(ValueError, match="Data qubit 0 .* logical Z 0.* Use another basis"):
        code.construct_circuit()
    # The user says that there is no distance to protect.
    code._d = 1
    code.construct_circuit()
    assert code.stimcirc.num_observables == 1


def test_undefined_and_unsuitable_logical_operators_are_refused():
    code = StabCode(3, 1, 3)
    code.add_stab("ZZI")
    code.add_stab("IZZ")
    for method in code.construct_circuit, code.construct_IR_standard_scheme:
        with pytest.raises(ValueError, match="Logical Z operator .* 0 not defined"):
            method()
    with pytest.raises(ValueError, match="needs all k = 1 logical Z"):
        code.logical_X(0)
    code.set_logical_Z(0, "XXX")
    with pytest.raises(ValueError, match="Z-type logical Z"):
        code.construct_circuit()
    code.set_logical_Z(0, "ZZI")  # a stabilizer
    with pytest.raises(ValueError, match="independent"):
        code.construct_circuit()
    code.basis = "X"
    code.set_logical_Z(0, "ZZZ")
    code.set_logical_X(0, "XII")
    with pytest.raises(ValueError, match="anticommute"):
        code.construct_circuit()
    mixed = StabCode(2, 1, 1)
    mixed.add_stab("XZ")
    mixed.set_logical_Z(0, "IZ")
    mixed.basis = "X"
    with pytest.raises(ValueError, match="Logical X operator .* 0 not defined"):
        mixed.construct_circuit()
    with pytest.raises(ValueError, match="no checks"):
        StabCode(1, 1, 1).construct_circuit()


def test_checks_that_do_not_define_the_code_are_refused():
    code = StabCode(3, 1, 3)
    code.add_stab("ZZI")
    code.set_logical_Z(0, "ZZZ")
    with pytest.raises(ValueError, match="rank 1, but n - k is 2"):
        code.construct_circuit()
    code.add_stab("XII")
    with pytest.raises(ValueError, match="anticommute"):
        code.construct_circuit()
    # A redundant check is fine.
    code = three_qubits()
    code.add_stab("ZIZ")
    code.construct_circuit()
    assert code.stimcirc.num_detectors == 9


# ---------------------------------------------------------------- arguments


def test_invalid_operators_are_refused():
    code = StabCode(3, 1, 3)
    for bad in "ZZ", "ZZZZ", "ZZA", "zzi", "III", "":
        with pytest.raises(ValueError):
            code.add_stab(bad)
        with pytest.raises(ValueError):
            code.set_logical_Z(0, bad)
    for index in -1, 1:
        with pytest.raises(ValueError, match="no logical qubit"):
            code.set_logical_Z(index, "ZZZ")
    for order in [0], [0, 1, 1], [0, 2], [0, 1, 2]:
        with pytest.raises(ValueError, match="order"):
            code.add_stab("ZZI", order=order)
    assert code.stabilizers == ()


def test_invalid_settings_are_refused():
    code = three_qubits()
    for rounds in [0, -1, 1.5, True, "2"]:
        with pytest.raises(ValueError, match="positive integer"):
            code.rounds = rounds
        for family in RepetitionCode, SurfaceCode:  # QB-31
            with pytest.raises(ValueError, match="positive integer"):
                family(3, rounds=rounds)
    code.rounds = np.int64(4)
    assert code.rounds == 4 and type(code.rounds) is int
    for distance in 1, 0, 2.0, True:
        for family in RepetitionCode, SurfaceCode:
            with pytest.raises(ValueError, match="distance"):
                family(distance)
            assert type(family(np.int64(3)).n) is int
    for name, value in ("basis", "Y"), ("scheme", "Steane"):
        with pytest.raises(ValueError):
            setattr(code, name, value)
    code.scheme = SCHEME.FLAG
    assert code.scheme is SCHEME.FLAG
    # Without a distance there is no default for the number of rounds.
    code = StabCode(3, 1, 0)
    code.add_stab("ZZI")
    with pytest.raises(ValueError, match="rounds"):
        code.construct_circuit()


def test_stabilizers_cannot_be_changed_behind_the_back_of_the_compiler():
    """QB-32: appending to the returned list left an old circuit in place."""
    with pytest.raises(AttributeError):
        three_qubits().stabilizers.append("ZIZ")


CHANGES = {
    "add_stab": lambda code: code.add_stab("ZZIIIIIII"),
    "logical X": lambda code: code.set_logical_X(0, "XXXIIIIII"),
    "logical Z": lambda code: code.set_logical_Z(0, "ZIIZIIZII"),
    "rounds": lambda code: setattr(code, "rounds", 3),
    "scheme": lambda code: setattr(code, "scheme", SCHEME((code.scheme.value + 1) % 4)),
    "basis": lambda code: setattr(code, "basis", "Z"),
    "separate_reset": lambda code: setattr(code, "separate_reset", True),
    "noisemodel": lambda code: setattr(code, "noisemodel", NoiseModel(0.01)),
}


@pytest.mark.parametrize("scheme", ["Standard", "Flag", "Shor", "Knill"])
@pytest.mark.parametrize("name", CHANGES)
def test_every_change_discards_the_circuit(name, scheme):
    """The next circuit is that of a code which had the change from the start."""
    code, fresh = ShorCode(scheme), ShorCode(scheme)
    for c in code, fresh:
        c.basis, c.rounds = "X", 2
    code.construct_circuit()
    before = code.stimcirc
    CHANGES[name](code)
    assert code.stimcirc is None and code.circuit is None
    assert not code.is_IR_compiled() and not code.is_circuit_compiled()
    CHANGES[name](fresh)
    for c in code, fresh:
        c.construct_circuit()
    assert code.stimcirc == fresh.stimcirc
    # The experiment in the X basis does not read logical Z.
    assert (code.stimcirc == before) == (name == "logical Z")


# ---------------------------------------------------------------- code families


@pytest.mark.parametrize("distance", range(2, 8))
def test_families_define_codes_for_even_and_odd_distances(distance):
    """QB-27: Z on all qubits is a stabilizer of the repetition code for even d."""
    for code in RepetitionCode(distance), SurfaceCode(distance):
        code.construct_circuit()
        assert code.rounds == code.d == distance
        assert len(code.stabilizers) == code.n - 1
        z, x = (sum(set(s) <= {"I", p} for s in code.stabilizers) for p in "ZX")
        assert abs(z - x) <= 1 or isinstance(code, RepetitionCode)
        assert code._logicalZ[0].count("Z") in (1, distance)


def test_surface_code_layout():
    code = SurfaceCode(3)
    assert code.stabilizers == (
        "ZZIZZIIII",
        "IXXIXXIII",
        "IIIXXIXXI",
        "IIIIZZIZZ",
        "IZZIIIIII",
        "IIIIIIZZI",
        "XIIXIIIII",
        "IIIIIXIIX",
    )
    assert code._logicalZ[0] == "ZIIZIIZII" and code._logicalX[0] == "XXXIIIIII"
    assert len(code._qubit_coords) == 17
    assert len(set(code._qubit_coords.values())) == 17
    for s, stab in enumerate(code.stabilizers):  # an ancilla touches its data qubits
        x, y = code._qubit_coords[code.n + s]
        for q, p in enumerate(stab):
            dx, dy = (abs(a - b) for a, b in zip(code._qubit_coords[q], (x, y)))
            assert (p != "I") == (dx == dy == 1)


def test_css_code_from_binary_checks():
    code = cssCode(7, 1, 3)
    code.set_C1(HAMMING)
    code.set_C2(HAMMING)
    assert code.stabilizers == steaneCode().stabilizers
    with pytest.raises(ValueError, match="0 and 1"):
        code.set_C1(["01X0000"])


def test_parity_check_matrix():
    """QB-32: it kept the old circuit and made no stabilizers."""
    for code in fivequbitCode(), steaneCode(), ShorCode():
        matrix = code.get_parity_check_matrix()
        assert matrix.shape == (code.n - 1, 2 * code.n)
        again = three_qubits()
        again.construct_circuit()
        again.init_by_parity_check_matrix(matrix)
        assert again.stimcirc is None and again.stabilizers == code.stabilizers
        assert (again.n, again.k) == (code.n, code.k)
        with pytest.raises(ValueError, match="not defined"):
            again.construct_circuit()
    y = StabCode(1, 0, 1)
    y.add_stab("Y")
    assert y.construct_parity_check_matrix().tolist() == [[1, 1]]
    code = three_qubits()
    for bad in [[1, 1, 0]], [1, 1], [[2, 0]], [[1, 0], [0, 1]], [[0, 0]]:
        with pytest.raises(ValueError):
            code.init_by_parity_check_matrix(np.array(bad))
    # The rows of a redundant matrix are kept; k counts the independent ones.
    code.init_by_parity_check_matrix(np.array([[0, 0, 0, 1, 1, 0]] * 2))
    assert (code.n, code.k, len(code.stabilizers)) == (3, 2, 2)
    # Nothing of the old code is left, even if the new one has no checks.
    code = three_qubits()
    code.construct_circuit()
    assert code.is_circuit_compiled()
    code.init_by_parity_check_matrix(np.zeros((0, 10), int))
    assert code.n == 5 and not code.is_circuit_compiled()


# ---------------------------------------------------------------- the gate schedule


def test_explicit_orders_are_kept():
    """Shor's code gives an order for its X checks; all gates must follow it."""
    code = ShorCode()
    code.construct_circuit()
    for s, order in (6, [0, 3, 1, 4, 2, 5]), (7, [0, 6, 1, 7, 2, 8]):
        met = [q for layer in code._cx_schedule for a, q in layer if a == code.n + s]
        assert met == order


def test_schedules_that_would_give_wrong_outcomes_are_refused():
    stabs = ["XX", "ZZ"]
    good = [[(2, 0)], [(2, 1), (0, 3)], [(1, 3)]]
    verify_schedule(stabs, good)
    verify_schedule(stabs, build_schedule(stabs, [None, None]))
    for bad, reason in [
        ([[(2, 0), (1, 3)], [(2, 1), (0, 3)]], "random"),  # X first here, Z first there
        ([[(2, 0), (0, 3)], [(2, 1)], [(1, 3)]], "twice"),
        ([[(2, 0)], [(2, 1)], [(0, 3)]], "couples check 1"),
        ([*good, [(2, 0)]], "couples check 0"),
        ([[(0, 2)], *good[1:]], "exchanged"),
        ([[(0, 1)]], "not a pair"),
        ([[(0, 4)]], "not a pair"),
    ]:
        with pytest.raises(ValueError, match=reason):
            verify_schedule(stabs, bad)


def test_the_surface_code_has_orders_for_its_own_checks_only():
    """There used to be a KeyError. The general scheduler would not keep the distance."""
    extended, replaced = SurfaceCode(3), SurfaceCode(3)
    extended.add_stab("ZZIZZIIII")  # a check that is there already
    replaced.init_by_parity_check_matrix(steaneCode().get_parity_check_matrix())
    replaced.set_logical_Z(0, "ZZZZZZZ")
    for code in extended, replaced:
        with pytest.raises(ValueError, match="its own checks only"):
            code.construct_circuit()


def test_a_wrong_schedule_of_a_subclass_does_not_reach_the_circuit():
    """The order of commit 73c237b for all codes with coordinates, on the Steane code."""
    code = SurfaceCode(3)
    code._build_cx_schedule()
    code._cx_schedule[0][0], code._cx_schedule[1][0] = (
        code._cx_schedule[1][0],
        code._cx_schedule[0][0],
    )
    with pytest.raises(ValueError, match="schedule"):
        code.construct_circuit()


def test_the_scheduler_is_not_far_from_the_least_depth():
    """No round is shorter than the largest check, or the qubit with most checks."""
    for code, depth in (steaneCode(), 7), (fivequbitCode(), 6), (ShorCode(), 7):
        orders = [None] * len(code.stabilizers)
        assert len(build_schedule(list(code.stabilizers), orders)) <= depth


# ---------------------------------------------------------------- the old core


def test_circuit_for_the_old_core():
    code = three_qubits()
    assert code.circuit is None and code.legacy_backend_error is None
    code.construct_circuit()
    assert code.circuit.stimcircuit.num_detectors == 6
    assert code.legacy_backend_error is None
    # The noise places of the SID model: 2 rounds of 4 CX and 2 MR, and 3 data readouts.
    assert code.circuit.totalnoise == 2 * (4 * 2 + 2) + 3
    code.noisemodel = NoiseModel(0)
    code.construct_circuit()
    assert code.circuit.totalnoise == 0
    code.noisemodel = NoiseModel(0.01)
    code.construct_circuit()
    assert code.circuit.stimcircuit == code.stimcirc
    # One place for every target of a noise channel.
    places = sum(
        len(op.targets_copy()) for op in code.stimcirc if op.name.endswith(("ERROR", "1", "2"))
    )
    assert code.circuit.totalnoise == places
    two = StabCode(3, 2, 1)
    two.add_stab("ZZZ")
    two.set_logical_Z(0, "ZII")
    two.set_logical_Z(1, "IZI")
    two.construct_circuit()
    assert two.circuit is None and "observable" in two.legacy_backend_error
    assert two.stimcirc.num_observables == 2
