"""Programs of logical operations: what they do, what they detect, how many faults they survive, and
what they refuse.
"""

import collections
import re

import numpy as np
import pytest
import stim

from scalerqec import NoiseModel, Program, SD6NoiseModel, codes, logical_error_rate, same_experiment
from scalerqec.QEC import distance_bounds
from scalerqec.QEC.ldpc import CheckMatrices, logical_operators
from scalerqec.QEC.surgery import injection, joined

SD6 = SD6NoiseModel(0.001)
FOUR = codes.CheckMatrices(np.ones((1, 4), int), np.ones((1, 4), int))  # the [[4,2,2]] code


def distance(p, noise=SD6):
    """The number of faults that make a logical error without a detector."""
    low, high = distance_bounds(noise.apply(p.circuit()))
    assert low == high
    return low


def blocks(p, *some):
    return [p.block(code, state) for code, state in some]


# Rounds


def test_a_program_of_rounds_is_a_memory():
    code = codes.surface_code(3)
    p = Program()
    p.block(code)
    p.idle(4)
    assert same_experiment(SD6.apply(p.circuit()), SD6.apply(code.memory(4, "XZ")))
    assert p.flows() == ["X_q0 -> X_q0", "Z_q0 -> Z_q0"]


@pytest.mark.parametrize("state, basis", [("0", "Z"), ("+", "X")])
@pytest.mark.parametrize("readout", [False, True, "two steps"])
def test_a_block_that_is_prepared_and_measured(state, basis, readout):
    code = codes.surface_code(3)
    p = Program(common_readout=readout)
    a = p.block(code, state)
    p.idle(3)
    p.measure(a, basis)
    assert same_experiment(
        SD6.apply(p.circuit()), SD6.apply(code.memory(3, basis, common_readout=readout))
    )
    assert p.flows() == ["1 -> 1"] and not p.blocks and not a.open


def test_rounds_for_some_blocks():
    p = Program()
    a, b = blocks(p, (codes.surface_code(3), None), (codes.surface_code(3), None))
    p.idle(2, a)
    p.idle(1, b)
    p.idle(2)
    assert distance(p) == 3
    # every round of a block, and the perfect ones at the end
    assert p.circuit().num_detectors == 8 * (2 + 1 + 2 + 2 + 2)


# Transversal gates


@pytest.mark.parametrize(
    "code",
    [
        codes.surface_code(3),
        codes.color_code(3),
        codes.planar_code(2),
        codes.bicycle_code(3, 3, "1 + x", "1 + y"),
        FOUR,
    ],
    ids=["surface", "color", "planar", "bicycle", "422"],
)
def test_cnot(code):
    p = Program()
    a, b = blocks(p, (code, None), (code, None))
    p.idle(1)
    p.cx(a, b)
    p.idle(1)
    if a.k == 1:
        assert set(p.flows()) == {
            "X_q0 -> X_q0*X_q1",
            "X_q1 -> X_q1",
            "Z_q0 -> Z_q0",
            "Z_q1 -> Z_q0*Z_q1",
        }
    assert p.logical.num_qubits == 2 * a.k and "CX" in str(p.logical)


def test_a_circuit_that_does_something_else_is_refused():
    """The comparison with the program on perfect qubits, if somebody changes one of the two."""

    def program(change=None, logical=None):
        p = Program()
        a, b = blocks(p, (codes.surface_code(3), None), (codes.surface_code(3), None))
        p.idle(1)
        p.cx(a, b)
        gates = next(i for i in reversed(range(len(p._lines))) if p._lines[i].startswith("CX"))
        assert len(p._lines[gates].split()) == 1 + 2 * 9  # one gate for every pair of data qubits
        if change is not None:
            p._lines[gates : gates + 1] = new = change(p._lines[gates], a, b)
            # so that all later detectors still mean the same outcomes
            p._records += stim.Circuit("\n".join(new)).num_measurements
        p.idle(1)
        if logical is not None:
            p.logical = stim.Circuit(logical)
        return p

    def operator(block, pauli):
        return [
            f"{pauli}{q}"
            for q in block.qubits[
                np.flatnonzero(
                    logical_operators(block.code.hx, block.code.hz)["XZ".index(pauli)][0]
                )
            ].tolist()
        ]

    assert len(program().flows()) == 4
    for wrong in (
        "I 0 1",
        "CX 1 0",
        "CX 0 1\nH 0",
        "CX 0 1\nS 1",
        "CX 0 1\nMPP Z0*Z1",
        "CX 0 1\nM 0",
    ):
        with pytest.raises(RuntimeError, match="does not do what the program says"):
            program(logical=wrong).circuit()
    backwards = lambda line: " ".join(["CX", *reversed(line.split()[1:])])
    for change in (
        lambda line, a, b: [],
        lambda line, a, b: [line.rsplit(" ", 2)[0]],  # without the last gate
        lambda line, a, b: [backwards(line)],
        lambda line, a, b: [line, backwards(line)],
        lambda line, a, b: [line, f"H {a.qubits[4]}"],
        lambda line, a, b: [line, f"MR {b.qubits[0]}"],
    ):
        with pytest.raises(RuntimeError, match="not certain"):
            program(change).circuit()
    # An operator that commutes with all checks: a measurement of it is noticed, a Pauli operator is
    # not, because the signs are not compared
    with pytest.raises(RuntimeError, match="not certain"):
        program(lambda line, a, b: [line, "MPP " + "*".join(operator(a, "Z"))]).circuit()
    assert (
        len(
            program(
                lambda line, a, b: [line, *(f"{x[0]} {x[1:]}" for x in operator(a, "Z"))]
            ).flows()
        )
        == 4
    )


def test_a_cnot_keeps_the_distance_and_needs_rounds_against_readout_errors():
    p = Program()
    a, b = blocks(p, (codes.surface_code(3), None), (codes.surface_code(3), None))
    p.idle(2)
    p.cx(a, b)
    p.idle(2)
    assert distance(p) == 3


def test_hadamard_and_turn():
    p = Program()
    a = p.block(codes.surface_code(3), name="a")
    p.idle(2)
    p.h(a)
    assert np.array_equal(a.code.hx, codes.surface_code(3).hz)
    p.idle(2)
    assert p.flows() == ["X_a -> Z_a", "Z_a -> X_a"] and distance(p) == 3
    p.turn(a)
    assert np.array_equal(a.code.hx, codes.surface_code(3).hx)
    p.idle(2)
    assert p.flows() == ["X_a -> Z_a", "Z_a -> X_a"] and distance(p) == 3


def in_region(region, places=None, kind="ZZ", **more):
    p = Program()
    a, b = p.block(codes.surface_code(3), name="a"), p.block(codes.surface_code(3), name="b")
    p.idle(1)
    p.surgery(
        kind, a, b, rounds=2, **(dict(region=region, places=places) if region else {}), **more
    )
    p.idle(1)
    return p


def test_surgery_in_a_region_of_your_own():
    """The strip of the package, given by hand, is the same circuit.

    So it is with other numbers of the qubits, up to the names of the qubits.
    """
    usual, one = in_region(None, width=1), codes.surface_code(3)
    region = joined("Z", [one, one], [one.logicals[1][0]] * 2, 1).code
    assert in_region(region).circuit() == usual.circuit()
    # qubit i of the new one is order[i] of the old one
    order = np.random.default_rng(3).permutation(region.n)
    where = np.argsort(order)
    other = codes.CheckMatrices(
        region.hx[:, order],
        region.hz[:, order],
        tuple(s[:, order] for s in region.schedule),
        np.zeros((region.n + len(region.hx) + len(region.hz), 2)),
    )
    p = in_region(other, where[:18])
    assert p.flows() == usual.flows() and same_experiment(
        SD6NoiseModel(0.001).apply(p.circuit()), SD6NoiseModel(0.001).apply(usual.circuit())
    )
    assert p.circuit().num_qubits == usual.circuit().num_qubits and distance(p) == distance(usual)


def test_a_region_must_measure_the_product_and_nothing_else():
    one = codes.surface_code(3)
    region = joined("Z", [one, one], [one.logicals[1][0]] * 2, 1).code
    apart = codes.CheckMatrices(
        np.kron(np.eye(2, dtype=np.uint8), one.hx), np.kron(np.eye(2, dtype=np.uint8), one.hz)
    )
    x, z = region.logicals
    for problem, wrong, more in [
        ("does not measure the product: it is no product of its Z checks", apart, {}),
        ("does not measure the product: it is no product of its X checks", region, {"kind": "XX"}),
        (
            "measures more than the product: also Z on the qubits",
            codes.CheckMatrices(region.hx, np.vstack([region.hz, z])),
            {},
        ),
        (
            "measures more than the product: also X on the qubits",
            codes.CheckMatrices(np.vstack([region.hx, x]), region.hz),
            {},
        ),
        ("a different number below 21 for each of the 18", region, {"places": [0] * 18}),
        ("a different number below 21 for each of the 18", region, {"places": range(4, 22)}),
        ("has no width", region, {"width": 1}),
    ]:
        with pytest.raises(ValueError, match=problem):
            in_region(wrong, **more)
    p = Program()
    with pytest.raises(ValueError, match="places belong to a region"):
        p.surgery("ZZ", p.block(one), p.block(one), rounds=1, places=range(18))


@pytest.mark.parametrize(
    "code",
    [
        codes.surface_code(3, 4),
        codes.surface_code(4, 3),
        codes.surface_code(2, 5),
        codes.planar_code(3),
    ],
)
def test_surface_codes_that_can_be_turned(code):
    p = Program()
    a = p.block(code, name="a")
    p.idle(1)
    p.h(a)
    p.turn(a)
    p.idle(1)
    assert p.flows() == ["X_a -> Z_a", "Z_a -> X_a"] and p.logical == stim.Circuit("I 0\nH 0")
    assert code.n == 13 or a.code.n == code.n and {*map(int, a.code.hx.sum(axis=1))} == {2, 4}
    if code.n == 13:
        assert np.array_equal(a.code.hx, code.hx) and np.array_equal(a.code.hz, code.hz)


def test_even_surface_codes_cannot_be_turned():
    p = Program()
    a = p.block(codes.surface_code(4, 2))
    with pytest.raises(ValueError, match="4 x 2 data qubits looks different after a turn"):
        p.turn(a)


def test_phase_gates():
    for code in codes.color_code(3), codes.planar_code(3):
        p = Program()
        a = p.block(code, name="a")
        p.idle(1)
        p.s(a)
        p.idle(1)
        assert p.flows() == ["X_a -> Y_a", "Z_a -> Z_a"]
        p.s(a)
        p.idle(1)
        # two of them are a Pauli gate, which only changes signs
        assert p.flows() == ["X_a -> X_a", "Z_a -> Z_a"]
    p = Program()
    a, b = blocks(p, (codes.color_code(3), None), (codes.color_code(3), None))
    p.cz(a, b)
    p.idle(1)
    assert set(p.flows()) == {
        "X_q0 -> X_q0*Z_q1",
        "X_q1 -> Z_q0*X_q1",
        "Z_q0 -> Z_q0",
        "Z_q1 -> Z_q1",
    }


def test_other_gates():
    p = Program()
    a = p.block(FOUR, name="a")
    p.idle(1)
    p.apply("SWAP 0 1", a)  # exchanges qubits: a logical gate, whose name nobody has to know
    p.idle(1)
    flows = p.flows()
    assert len(flows) == 4 and any("*" in x for x in flows)
    p.apply("X 0 1", a)  # a Pauli gate changes only signs
    p.idle(1)
    assert p.flows() == flows


def test_a_qubit_can_be_there_twice_in_one_instruction():
    """Stim makes one instruction of equal lines, and the second gate acts after the first one."""
    p, qubits = Program(), " ".join(map(str, range(7)))
    a = p.block(codes.color_code(3))
    p.idle(1)
    same = ["X_q0 -> X_q0", "Z_q0 -> Z_q0"]
    p.apply(f"H {qubits}\nH {qubits}", a)  # the identity
    p.idle(1)
    assert p.flows() == same
    p.apply(f"S {qubits}\nS {qubits}", a)  # Z, which changes only signs
    p.idle(1)
    assert p.flows() == same
    p.apply("CZ 0 1 1 2 2 0 0 1 1 2 2 0", a)
    p.idle(1)
    assert p.flows() == same
    assert str(p.circuit()).count("CZ") == 6  # every pair has a qubit of the one before it


def test_a_program_without_rounds():
    """An ancilla that no round uses is not in the circuit, so it is in no part."""
    p = Program()
    a, b = blocks(p, (codes.surface_code(3), "0"), (codes.surface_code(3), "0"))
    p.cx(a, b)
    p.measure(a, "Z")
    p.measure(b, "Z")
    assert p.parts == {"q0": a.qubits.tolist(), "q1": b.qubits.tolist()}
    assert len(p.circuit().get_final_qubit_coordinates()) == 18


def test_a_program_with_nothing_to_test():
    p = Program()
    a = p.block(codes.surface_code(3), "0")
    p.idle(1)
    p.measure(a, "X")
    for some in p, Program():
        with pytest.raises(ValueError, match="this program has nothing to test"):
            logical_error_rate(some, noise=SD6)


def test_what_is_no_logical_operation_is_refused():
    p = Program()
    a, b, c = blocks(
        p, (codes.surface_code(3), None), (codes.color_code(3), None), (codes.planar_code(2), None)
    )
    p.idle(1)
    before = str(p.circuit())
    for error, message, action in [
        (
            ValueError,
            "no logical operation, because it maps the X check",
            lambda: p.apply("H 0", a),
        ),
        (ValueError, "9 and 7 data qubits", lambda: p.cx(a, b)),
        (ValueError, "is there twice", lambda: p.cx(a, a)),
        (ValueError, "only gates", lambda: p.apply("M 0", a)),
        (ValueError, "there is no qubit 9", lambda: p.apply("H 9", a)),
        (ValueError, "on which blocks", lambda: p.apply("H 0")),
        (ValueError, "fold must exchange", lambda: p.s(a, [1, 2, 0, 3, 4, 5, 6, 7, 8])),
        (ValueError, "no logical operation", lambda: p.s(c, range(5))),
        (ValueError, "once", lambda: p.turn(b, [0, 0, 1, 2, 3, 4, 5])),
        (ValueError, "no logical operation", lambda: p.turn(b, [1, 0, 2, 3, 4, 5, 6])),
        (ValueError, "rounds", lambda: p.idle(0)),
        (ValueError, "rounds", lambda: p.idle(True)),
        (ValueError, "basis", lambda: p.measure(a, "Y")),
        (TypeError, "expected a block", lambda: p.h("a")),
        (ValueError, "another program", lambda: Program().h(a)),
        (ValueError, "with the name q0 already", lambda: p.block(codes.surface_code(2), name="q0")),
        (ValueError, "the state of a block", lambda: p.block(codes.surface_code(2), "1")),
        (ValueError, "one letter for each factor", lambda: p.surgery("XZ", a, b, rounds=2)),
        (ValueError, "one letter for each factor", lambda: p.surgery("ZZZ", a, b, rounds=2)),
        (ValueError, "is there twice", lambda: p.surgery("ZZ", a, a, rounds=2)),
        (TypeError, "no logical qubit", lambda: p.surgery("ZZ", a, 3, rounds=2)),
        (ValueError, "post-selection is on", lambda: p.postselect("everything")),
        (IndexError, "logical qubits 0 to 0", lambda: a[1]),
    ]:
        with pytest.raises(error, match=message):
            action()
    assert str(p.circuit()) == before  # a refused operation leaves the program as it was
    with pytest.raises(ValueError, match="common_readout"):
        Program(common_readout="yes")
    with pytest.raises(ValueError, match="there is no block"):
        Program().idle(1)
    with pytest.raises(ValueError, match="no logical qubit"):
        Program().block(codes.CheckMatrices(np.array([[1, 1]]), np.array([[1, 1]])))
    p.measure(a, "Z")
    with pytest.raises(ValueError, match="measured before"):
        p.h(a)


def test_a_gate_with_another_meaning_than_its_name():
    """H on all qubits of the [[4,2,2]] code exchanges the two logical qubits, too, for these
    logical operators.
    """
    p = Program()
    a = p.block(FOUR)
    with pytest.raises(
        ValueError, match="but not H on every logical qubit. Program.apply takes it"
    ):
        p.h(a)
    p.apply("H 0 1 2 3", a)
    p.idle(1)
    assert len(p.flows()) == 4


# Surgery


@pytest.mark.parametrize(
    "kind, flows",
    [
        ("Z", {"Z_q0 -> Z_q0", "Z_q1 -> Z_q1", "X_q0*X_q1 -> X_q0*X_q1"}),
        ("X", {"X_q0 -> X_q0", "X_q1 -> X_q1", "Z_q0*Z_q1 -> Z_q0*Z_q1"}),
    ],
)
def test_surgery_of_surface_codes(kind, flows):
    p = Program()
    a, b = blocks(p, (codes.surface_code(3), None), (codes.surface_code(3), None))
    p.idle(1)
    p.surgery(2 * kind, a, b, rounds=3)
    p.idle(1)
    found = p.flows()
    assert (
        len(found) == 4
        and f"{kind}_q0*{kind}_q1 -> 1" in {re.sub("^1 -> (.*)$", r"\1 -> 1", x) for x in found}
        or flows <= set(found)
    )
    assert distance(p) == 3
    assert "MPP" in str(p.logical)


@pytest.mark.parametrize("kind", "XZ")
def test_surgery_of_surface_codes_without_a_schedule(kind):
    """While they are joined, they have the schedule of `surface_code`."""
    code = codes.surface_code(3)
    turned = CheckMatrices(code.hz, code.hx, code.schedule[::-1])
    for one in code, turned:
        plain, operator = CheckMatrices(one.hx, one.hz), one.logicals["XZ".index(kind)][0]
        wanted = joined(kind, [one, one], [operator] * 2).code
        found = joined(kind, [plain, plain], [operator] * 2).code
        assert all(np.array_equal(a, b) for a, b in zip(found.schedule, wanted.schedule))
        p = Program()
        a, b = blocks(p, (plain, None), (one, None))
        p.idle(1)
        p.surgery(2 * kind, a, b, rounds=3)
        p.idle(1)
        assert len(p.flows()) == 4  # the circuit is proved for this


def test_a_surgery_of_x_and_z_between_two_hadamards():
    p = Program()
    a, b = blocks(p, (codes.surface_code(3), None), (codes.surface_code(3), None))
    p.idle(3)
    p.h(a)
    p.surgery("ZZ", a, b, rounds=3)
    p.h(a)
    p.idle(3)
    assert "X_q0*Z_q1 -> 1" in p.flows() and distance(p) == 3


def test_a_strip_between_three_blocks_needs_two_columns_for_each_fault():
    def with_strip(width):
        p = Program()
        some = blocks(p, *[(codes.surface_code(3), None)] * 3)
        p.idle(1)
        p.surgery("ZZZ", *some, rounds=3, width=width)
        p.idle(1)
        return distance(p)

    assert [with_strip(width) for width in (1, 3, None)] == [1, 2, 3]


def test_a_cnot_by_two_surgeries():
    """The CNOT of control and target through an ancilla in the state +, as in arXiv:1111.4022."""
    p, code = Program(), codes.surface_code(3)
    control, target, between = (
        p.block(code, name="c"),
        p.block(code, name="t"),
        p.block(code, "+", name="a"),
    )
    p.idle(1)
    p.surgery("ZZ", control, between, rounds=3)
    p.surgery("XX", between, target, rounds=3)
    p.measure(between, "Z")
    p.idle(1)
    assert set(p.flows()) == {"X_c -> X_c*X_t", "X_t -> X_t", "Z_c -> Z_c", "Z_t -> Z_c*Z_t"}
    assert distance(p) == 3


def test_teleportation():
    p, code = Program(), codes.surface_code(3)
    a, b = p.block(code, name="a"), p.block(code, "0", name="b")
    p.surgery("XX", a, b, rounds=3)
    p.measure(a, "Z")
    p.idle(1)
    assert set(p.flows()) == {"X_a -> X_b", "Z_a -> Z_b"} and distance(p) == 3
    assert [b.name for b in p.blocks] == ["b"]


def test_surgeries_at_the_same_time_and_of_three_blocks():
    p, code = Program(), codes.surface_code(2)
    a, b, c, d, e = (p.block(code, name=x) for x in "abcde")
    p.surgery(("ZZ", a, b), ("XX", c, d), rounds=2)
    p.surgery("ZZZ", a, c, e, rounds=2)
    p.idle(1)
    measured = [op for op in p.logical if op.name == "MPP"]
    assert " ".join(map(str, measured)).replace("MPP ", "") == "Z0*Z1 X2*X3 Z0*Z2*Z4"
    assert {"surgery ZZ of a, b", "surgery XX of c, d", "surgery ZZZ of a, c, e"} <= set(p.parts)


def test_surgery_between_different_codes_and_single_logical_qubits():
    p = Program()
    bicycle = codes.bicycle_code(3, 3, "1 + x", "1 + y")
    a, b, c = (
        p.block(bicycle, name="a"),
        p.block(codes.color_code(3), name="b"),
        p.block(codes.surface_code(3), name="c"),
    )
    p.idle(1)
    with pytest.raises(TypeError, match="needs a number"):
        p.surgery("ZZ", a, b, rounds=2)
    p.surgery("ZZ", a[1], b, rounds=2)
    p.surgery("XX", a[0], c, rounds=2)
    p.surgery("Z", a[0], rounds=2)
    p.idle(1)
    assert str(p.logical).endswith("MPP Z1*Z2 X0*X3 Z0") and {
        "Z_a[1]*Z_b -> 1",
        "X_a[0]*X_c -> 1",
        "1 -> Z_a[0]",
    } <= {*p.flows()}


@pytest.mark.parametrize(
    "code",
    [codes.bicycle_code(3, 3, "1 + x", "1 + y"), codes.toric_code(6)],
    ids=["bicycle", "toric"],
)
@pytest.mark.parametrize("kind", "XZ")
def test_joined_codes(kind, code):
    """A joined code measures the product: it is a product of checks.

    All other logical operators remain.
    """
    x, z = logical_operators(code.hx, code.hz)
    rows = [x[0], x[1]] if kind == "X" else [z[0], z[1]]
    together, extra, old = joined(kind, [code, code], rows)
    checks = together.hx if kind == "X" else together.hz
    product = np.concatenate([*rows, np.zeros(extra, int)]) % 2
    span = np.concatenate([checks, [product]])

    def rank(m):
        m, r = m.copy() % 2, 0
        for c in range(m.shape[1]):
            pivot = np.flatnonzero(m[r:, c])
            if len(pivot):
                m[[r, r + pivot[0]]] = m[[r + pivot[0], r]]
                m[np.flatnonzero(m[:, c])[np.flatnonzero(m[:, c]) != r]] ^= m[r]
                r += 1
                if r == len(m):
                    break
        return r

    assert rank(span) == rank(checks)
    assert not (together.hx @ together.hz.T % 2).any() and len(old) == len(together.hx) + len(
        together.hz
    )
    # Logical operators of the joined code: one logical qubit less than the two codes had
    assert (
        together.n - rank(together.hx) - rank(together.hz)
        == 2 * (code.n - rank(code.hx) - rank(code.hz)) - 1
    )


def test_joined_codes_keep_the_distance():
    """The logical operators of the toric code of distance 6 are long lines, so a joined code needs
    more edges than the checks ask for.
    """
    code = codes.toric_code(6)
    _x, z = logical_operators(code.hx, code.hz)
    together = joined("Z", [code, code], [z[0], z[1]]).code
    memory = CheckMatrices(together.hx, together.hz).code_capacity("DEPOLARIZE1(0.01)", "XZ")
    low, high = distance_bounds(memory)
    assert high >= 6 and low <= high


def test_what_a_surgery_and_a_turn_need():
    p = Program()
    a, b = blocks(p, (codes.color_code(3), None), (codes.color_code(3), None))
    with pytest.raises(ValueError, match="only between surface codes there is a strip"):
        p.surgery("ZZ", a, b, rounds=2, width=3)
    with pytest.raises(ValueError, match="only a surface code can be turned by itself"):
        p.turn(a)
    p.turn(a, range(7))
    p.idle(1)
    assert len(p.flows()) == 4


# States


def test_a_state_is_brought_in_by_one_qubit():
    """The state S|+>: its operator Y is known in the end, and a phase error on the injected qubit
    is a logical error that nothing detects.
    """
    p = Program()
    a = p.block(codes.surface_code(3), "S", "a")
    assert injection(codes.surface_code(3)).count("Y") == 1
    p.idle(2)
    assert p.flows() == ["1 -> Y_a"]
    circuit = p.circuit()
    noisy = stim.Circuit(
        re.sub(r"(?m)^RY (.*)$", lambda m: f"{m[0]}\nZ_ERROR(0.125) {m[1]}", str(circuit))
    )
    assert logical_error_rate(noisy, seconds=2).ler == pytest.approx(0.125, rel=0.1)
    p.measure(a, "Z")
    assert p.flows() == []


@pytest.mark.parametrize("letters", ["ZZZZ", "XXXX", "YYYY", "XXZZ", "XZZX", "YZXY"])
def test_any_product_state(letters):
    p = Program()
    p.block(FOUR, letters)
    p.idle(2)
    assert len(p.flows()) == 2


# Post-selection and a whole protocol


def test_post_selection():
    p = Program()
    a = p.block(codes.surface_code(3), "0")
    p.idle(1)
    p.postselect("detectors")
    first = [*p.postselected]
    p.idle(2)
    p.measure(a, "Z")
    p.circuit()
    assert first == [*range(4)] and p.postselected == first  # only what came before the call
    alone = logical_error_rate(p, noise=SD6NoiseModel(0.004), seconds=2)
    p.postselect()
    assert "L0" in p.postselected and len(p.postselected) == p.circuit().num_detectors + 1
    assert 0.5 < alone.kept < 1


def distillation(code, rounds):
    """15-to-1 distillation of S states by measurements of products of Z: eleven of them, and four
    blocks with the checks (Litinski, arXiv:1808.02892).
    """
    p = Program()
    checks = [p.block(code, "S", f"c{i}") for i in range(4)]
    out = p.block(code, "+", "out")
    for v in np.ndindex(2, 2, 2, 2):
        if sum(v) >= 2:
            some = [b for b, on in zip([*checks, out], (*v, sum(v) % 2 == 0)) if on]
            magic = p.block(code, "S", "m")
            p.surgery("Z" * (len(some) + 1), *some, magic, rounds=rounds)
            p.measure(magic, "X")
    for b in checks:
        p.measure(b, "X")
    p.postselect("outcomes")
    return p


def test_distillation_suppresses_errors_to_the_third_order():
    """With errors q of the injected states alone, 35 q^3 of the kept results are wrong, and 1 - 15
    q of them are kept (Bravyi and Kitaev, quant-ph/0403025).
    """
    p = distillation(codes.surface_code(2), 1)
    circuit = p.circuit()
    assert p.postselected == [f"L{i}" for i in range(4)] and p.flows()[4:] == ["1 -> Y_out"]
    q = 0.01
    noisy = re.sub(r"(?m)^RY (.*)$", lambda m: f"{m[0]}\nZ_ERROR({q}) {m[1]}", str(circuit))
    assert (
        noisy.count("Z_ERROR") >= 1
        and sum(
            len(line.split()) - 1 for line in str(circuit).splitlines() if line.startswith("RY ")
        )
        == 15
    )
    found = logical_error_rate(noisy, postselect=p.postselected, seconds=20, rel_err=0.05)
    wrong = 35 * q**3 * (1 - q) ** 12  # up to higher orders
    assert found.ler * found.kept == pytest.approx(wrong, rel=0.25) and found.kept == pytest.approx(
        (1 + 15 * (1 - 2 * q) ** 8) / 16, rel=0.01
    )


# Random programs


FAMILIES = {
    "surface": [
        codes.surface_code(2),
        codes.surface_code(3),
        codes.surface_code(2, 3),
        codes.surface_code(3, 2),
    ],
    "mixed": [codes.surface_code(2), codes.color_code(3), codes.planar_code(2), FOUR],
}


def certain_sums(circuit):
    """The outcomes of every detector and observable as bits of a number."""
    detectors, observables, n = [], collections.defaultdict(int), 0
    for op in circuit.flattened():
        records = (
            sum(1 << (n + t.value) for t in op.targets_copy())
            if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE")
            else 0
        )
        if op.name == "DETECTOR":
            detectors.append(records)
        elif op.name == "OBSERVABLE_INCLUDE":
            observables[int(op.gate_args_copy()[0])] ^= records
        n += op.num_measurements
    return [*detectors, *observables.values()]


@pytest.mark.parametrize("letter", "ZX")
@pytest.mark.parametrize("detect", [True, False])
def test_a_check_of_an_input_that_a_surgery_has_measured(letter, detect):
    """After a ZZ surgery with a block in the state 0, the outcomes tell Z of the input. A check of
    Z has a certain outcome then, although no logical operator of the program alone says so.
    """
    p, code = Program(), codes.surface_code(3)
    a, b = p.block(code), p.block(code, "0")
    p.surgery("ZZ", a, b, rounds=3)
    p.check(letter, a, detect=detect)
    p.idle(1)
    circuit = p.circuit()
    assert circuit.detector_error_model().num_detectors == circuit.num_detectors


def test_a_block_that_never_was_in_the_code_is_no_bug_of_the_package():
    p = Program()
    p.measure(p.block(codes.surface_code(3), "S"), "Z")
    with pytest.raises(ValueError, match="q0 begin in states of their own, and only a round"):
        p.circuit()


def independent(numbers):
    pivots = {}
    for v in numbers:
        while v and v.bit_length() in pivots:
            v ^= pivots[v.bit_length()]
        if v:
            pivots[v.bit_length()] = v
    return len(pivots)


def with_unknown_inputs(circuit):
    """Entangle every input with a new qubit: Stim would take it for 0 otherwise."""
    first = {}
    for op in circuit.flattened():
        for t in op.targets_copy() if op.name != "QUBIT_COORDS" else ():
            if not t.is_combiner and not t.is_measurement_record_target:
                first.setdefault(t.value, op.name)
    n = circuit.num_qubits
    return (
        stim.Circuit(
            "".join(f"H {n + q}\nCX {n + q} {q}\n" for q, name in first.items() if name == "MPP")
        )
        + circuit
    )


@pytest.mark.parametrize("kind", FAMILIES)
@pytest.mark.parametrize("seed", range(12))
def test_random_programs(kind, seed):
    """`Program.circuit` compares the circuit with the logical program.

    Here, Stim counts all sums of outcomes that are certain: the detectors and observables must be
    independent of each other, and there must be no other certain sum.
    """
    rng, family = np.random.default_rng([seed, len(kind)]), FAMILIES[kind]
    p, ready = Program(common_readout=[False, True, "two steps"][seed % 3]), set()

    def new():
        code = family[rng.integers(len(family))]
        p.block(
            code,
            [None, "0", "+", "S", "".join("XYZ"[j] for j in rng.integers(3, size=code.n))][
                rng.integers(5)
            ],
        )

    new()
    for _ in range(8):
        b, r = p.blocks, int(rng.integers(1, 4))
        some = [b[i] for i in rng.permutation(len(b))[:2]]
        action = ["new", "idle", "part", "cx", "surgery", "h", "s", "measure"][rng.integers(8)]
        try:
            if action == "new" and len(b) < 3:
                new()
            elif action == "idle":
                p.idle(r)
                ready |= {*p.blocks}
            elif action == "part":
                p.idle(r, *some)
                ready |= {*some}
            elif action == "cx" and len(some) == 2:
                p.cx(*some)
            elif action == "surgery":
                p.surgery("XZ"[r % 2] * len(some), *(x[0] for x in some), rounds=r)
                ready |= {*p.blocks}
            elif action in ("h", "s"):
                getattr(p, action)(some[0])
            elif action == "measure" and len(b) > 1 and some[0] in ready:
                p.measure(some[0], "XZ"[r % 2])
        except ValueError as refused:
            assert (
                "logical operation" in str(refused)
                or "data qubits" in str(refused)
                or "exchanges" in str(refused)
                or "square" in str(refused)
                or "fold" in str(refused)
            ), refused
    p.idle(1)
    circuit = p.circuit()
    sums = certain_sums(circuit)
    assert (
        independent(sums)
        == len(sums)
        == with_unknown_inputs(circuit).count_determined_measurements()
    )


def test_noise_leaves_the_perfect_measurements_alone():
    p = Program()
    p.block(codes.surface_code(2))
    p.idle(1)
    noisy = SD6.apply(p.circuit())
    assert (
        isinstance(SD6, NoiseModel)
        and "MPP[ideal]" in str(noisy)
        and not re.search(r"MPP\[ideal\]\(", str(noisy))
    )
