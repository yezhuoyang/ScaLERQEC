"""Codes that grow, logical operators that are measured with cat states, and T states."""

import re
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import Program, SD6NoiseModel, codes, cultivate, gap_below, logical_error_rate
from scalerqec.auto import experiment
from scalerqec.QEC import distance_bounds
from scalerqec.QEC.growth import carried, growth, halves, self_dual, undo
from scalerqec.QEC.tracking import Tracker, operator_on
from scalerqec.rare import monte_carlo
from scalerqec.schemes import Gadgets, flag, shor

SD6 = SD6NoiseModel(0.001)
SMALL, LARGE = codes.color_code(3), codes.color_code(5)
FOUR = codes.CheckMatrices(np.ones((1, 4), int), np.ones((1, 4), int))  # the [[4,2,2]] code


def distance(p, noise=SD6):
    low, high = distance_bounds(noise.apply(p.circuit()))
    assert low == high
    return low


# Growth


def commute(a, b):
    return not (np.asarray(a, int) @ np.asarray(b, int).T % 2).any()


@pytest.mark.parametrize("small, large", [(3, 5), (3, 7), (5, 7), (3, 9)])
def test_color_codes_grow_with_bell_pairs(small, large):
    old, new = codes.color_code(small), codes.color_code(large)
    g = growth(old, new)
    assert len(g.pairs) == (new.n - old.n) // 2 and not len(g.x) and not len(g.z)
    assert sorted([*g.places, *g.pairs.ravel()]) == list(range(new.n))
    x, z = g.logicals
    assert commute(x, new.hz) and commute(z, new.hx) and (x @ z.T % 2).item() == 1
    if (small, large) == (3, 5):
        assert g.certain == 14  # of 18, and no other choice of pairs has more: all 158 were tried


@pytest.mark.parametrize(
    "small, large", [((3, 3), (5, 5)), ((2, 2), (3, 5)), ((3, 3), (3, 7)), ((3, 4), (6, 5))]
)
def test_surface_codes_grow_in_the_corner(small, large):
    old, new = codes.surface_code(*small), codes.surface_code(*large)
    g = growth(old, new)
    assert g.places.tolist() == [r * large[1] + c for r in range(small[0]) for c in range(small[1])]
    assert sorted([*g.places, *g.x, *g.z]) == list(range(new.n)) and not len(g.pairs)
    x, z = g.logicals
    assert (
        commute(x, new.hz)
        and commute(z, new.hx)
        and (x @ z.T % 2).item() == 1
        and g.certain > (new.n - old.n) // 2
    )


@pytest.mark.parametrize(
    "small, large",
    [
        (SMALL, LARGE),
        (codes.surface_code(3), codes.surface_code(5)),
        (codes.surface_code(3), codes.surface_code(3, 5)),
    ],
    ids=["color", "surface", "strip"],
)
def test_a_block_that_grows_keeps_its_logical_qubit(small, large):
    p = Program(scheme="superdense" if small is SMALL else "standard")
    a = p.block(small, name="a")
    p.idle(2)
    before = set(a.qubits.tolist())
    p.grow(a, large)
    assert (
        a.code is large
        and before < {*a.qubits.tolist()}
        and len(p.parts) == 1
        and {*p.parts["a"]} >= {*a.qubits.tolist()}
    )
    p.idle(2)
    assert p.flows() == ["X_a -> X_a", "Z_a -> Z_a"] and distance(p) == 3


def test_a_growth_is_as_weak_as_the_old_code_and_then_there_is_a_larger_one():
    """Three faults at the time of the growth are enough.

    After it, five are needed: with perfect rounds up to then, nothing else can fail.
    """
    p = Program()
    a = p.block(codes.surface_code(3), "0")
    p.grow(a, codes.surface_code(5))  # before any check was measured
    p.idle(4)
    p.measure(a, "Z")
    assert distance(p) == 3
    noisy, ticks = stim.Circuit(), 0
    for op in SD6.apply(p.circuit()).flattened():
        ticks += op.name == "TICK"
        if (
            ticks > 12
            or not stim.gate_data(op.name).is_noisy_gate
            or stim.gate_data(op.name).produces_measurements
        ):
            noisy.append(op)
    assert distance_bounds(noisy) == (5, 5)


def test_growth_in_any_code():
    """Two copies of [[4,2,2]] are no larger code of one of them, but three qubits more in the state
    0 are, and any order of the qubits is possible.
    """
    more = codes.CheckMatrices(
        np.array([[1, 0, 1, 1, 0, 1]]),
        np.array([[1, 0, 1, 1, 0, 1], [0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 1, 0]]),
    )
    p = Program()
    a = p.block(FOUR, name="a")
    p.idle(1)
    p.grow(a, more, places=[5, 0, 3, 2])
    p.idle(1)
    assert len(p.flows()) == 4 and all(
        re.fullmatch(r"(\w_a\[\d\]) -> \1", flow) for flow in p.flows()
    )
    with pytest.raises(ValueError, match="Give places="):
        growth(FOUR, more)
    for places in ([0, 1, 2], [0, 1, 2, 2], [0, 1, 2, 9]):
        with pytest.raises(ValueError, match="a different number of the 6 qubits"):
            growth(FOUR, more, places)
    with pytest.raises(ValueError, match="do not survive"):
        growth(FOUR, more, [1, 4, 0, 2])


def test_pairs_need_an_even_number():
    """A color code cannot grow by one qubit in pairs, so the new qubit begins alone."""
    more = codes.CheckMatrices(
        np.hstack([SMALL.hx, np.zeros((3, 1), int)]),
        np.vstack([np.hstack([SMALL.hx, np.zeros((3, 1), int)]), np.eye(8, dtype=int)[7]]),
    )
    g = growth(SMALL, more, range(7))
    assert g.z.tolist() == [7] and not len(g.pairs)
    alone = codes.CheckMatrices(np.array([[1, 1, 1, 1, 0, 0]]), np.array([[1, 1, 1, 1, 0, 0]]))
    assert growth(FOUR, alone, range(4)).pairs.shape == (0, 2)  # the two new qubits share no face


# What a T state needs


@pytest.mark.parametrize("d", [3, 5, 7, 9])
def test_where_a_transversal_t_gate_is_its_inverse(d):
    code = codes.color_code(d)
    inverse = halves(code)
    assert all(
        (len(face) // 2 - inverse[face].sum()) % 2 == 0 for face in map(np.flatnonzero, code.hx)
    )
    assert (code.n - 2 * inverse.sum()) % 4 == 1
    gates = "".join(f"{'S_DAG' if i else 'S'} {q}\n" for q, i in enumerate(inverse))
    for row in code.hx:  # with these signs S gates do not even change the signs of the checks
        x = stim.PauliString("".join("_X"[int(b)] for b in row))
        assert x.after(stim.Circuit(gates)) in (
            x * stim.PauliString("".join("_Z"[int(b)] for b in row)),
            stim.PauliString("".join("_Y"[int(b)] for b in row)),
        )


def test_codes_without_such_gates():
    assert self_dual(SMALL) and not self_dual(FOUR) and not self_dual(codes.surface_code(3))
    with pytest.raises(ValueError, match="a check of a T state needs a code"):
        halves(codes.surface_code(3))
    # Steane's code with a product of two checks as a check of its own: 4/2 and 4/2 want an even
    # number each, and so does their sum
    rows = np.vstack([SMALL.hx, SMALL.hx[0] ^ SMALL.hx[1]])
    assert halves(codes.CheckMatrices(rows, rows)).all()


def test_operators_that_change_one_check():
    x, z = SMALL.logicals
    for kind, logical in ("X", x), ("Z", z):
        rows = undo(SMALL, (x, z), kind, [0, 1, 2])
        assert (rows @ SMALL.hx.T % 2 == np.eye(3)).all() and commute(rows, logical)
    double = codes.CheckMatrices(np.vstack([SMALL.hx, SMALL.hx[:1]]), SMALL.hz)
    with pytest.raises(ValueError, match="depend on each other"):
        undo(double, (x, z), "X", [0])
    assert len(undo(double, (x, z), "X", [0], without=[3])) == 1


def test_operators_that_continue():
    x = np.array([[1, 0, 0]])
    assert carried(x, np.array([[0, 1, 0], [0, 0, 1]]), np.array([[1, 1, 0]])).tolist() == [
        [1, 1, 0]
    ]
    assert carried(x, np.array([[0, 0, 1]]), np.array([[1, 1, 0]])) is None


def test_the_tracker_answers_questions():
    t = Tracker()
    x, z = operator_on("X", [0]), operator_on("Z", [0])
    t.learn([(operator_on("X", [1]), frozenset([7]), None), (operator_on("X", [2]), None, None)])
    assert t.ask(x, frozenset([0])) is None  # it says something new
    assert t.ask(x, frozenset([1])) == {0, 1} and t.ask(
        operator_on("X", [0, 1]), frozenset([2])
    ) == {0, 2, 7}
    # the value of a check that nobody knows
    assert t.ask(operator_on("X", [0, 2]), frozenset([3])) is None and len(t.logic) == 1
    # X is not known any more
    assert t.ask(z, frozenset([4])) is None and [x.operator for x in t.logic] == [z]


# Checks by ancillas


@pytest.mark.parametrize(
    "scheme",
    ["shor", "flag", "standard", shor(2), flag(2)],
    ids=["shor", "flag", "standard", "shor(2)", "flag(2)"],
)
@pytest.mark.parametrize("product", ["X", "Y", "Z"])
def test_a_measurement_of_a_logical_operator(product, scheme):
    p = Program()
    a = p.block(SMALL, name="a")
    p.idle(1)
    p.check(product, a, scheme=scheme)
    p.idle(1)
    # and the others are gone
    assert set(p.flows()) == {f"{product}_a -> {product}_a", f"1 -> {product}_a"}


@pytest.mark.parametrize("product", ["ZZ", "XX", "XZ", "YX", "YY", "ZY"])
@pytest.mark.parametrize("code", [codes.surface_code(3), SMALL], ids=["surface", "color"])
def test_a_measurement_of_a_product(product, code):
    p = Program()
    a, b = p.block(code, name="a"), p.block(code, name="b")
    p.idle(1)
    p.check(product, a, b, times=2)
    p.idle(1)
    joint = f"{product[0]}_a*{product[1]}_b"
    # `Program.circuit` has compared all of them with the program on perfect qubits
    assert f"1 -> {joint}" in p.flows() and len(p.flows()) == 4
    assert str(p.circuit()).count("DETECTOR[check]") == 1  # the second outcome is the first one


def test_a_logical_qubit_of_a_block():
    p = Program()
    a = p.block(FOUR, name="a")
    p.idle(1)
    p.check("X", a[1])
    assert "1 -> X_a[1]" in p.flows()


def test_certain_outcomes_are_detectors_or_observables():
    for detect in (True, False):
        p = Program()
        a = p.block(SMALL, "0")
        p.idle(1)
        p.check("Z", a, detect=detect)
        p.measure(a, "X")
        circuit = p.circuit()
        assert (
            circuit.num_observables == (not detect)
            and str(circuit).count("DETECTOR[check]") == detect
        )


def test_programs_with_checks_find_all_single_faults_on_the_way():
    """The check of an S state, twice: neither a fault of the state nor two that hide it from one
    check are enough.
    """
    p = Program()
    cultivate(p, (3,), "S")
    low = [logical_error_rate(p, noise=SD6NoiseModel(q)) for q in (1e-4, 1e-5)]
    assert all(answer.method == "exact" for answer in low)
    assert low[0].ler / low[1].ler == pytest.approx(1000, rel=0.02)  # three faults


def test_what_cannot_be_checked():
    p = Program()
    a, b = p.block(SMALL, "S", "a"), p.block(FOUR, "0", "b")
    for arguments, error, words in [
        (("X", b), TypeError, "needs a number"),
        (("XX", a), ValueError, "one letter X, Y or Z for each factor"),
        (("Q", a), ValueError, "one letter X, Y or Z for each factor"),
        (("TT", a, b[0]), ValueError, "one letter X, Y or Z for each factor"),
        (("XX", a, a), ValueError, "there twice"),
        (("T", a), ValueError, 'began in the state "T"'),
    ]:
        with pytest.raises(error, match=words):
            p.check(*arguments)
    with pytest.raises(ValueError, match="times must be a positive integer"):
        p.check("X", a, times=0)
    with pytest.raises(ValueError, match="steane measures all checks"):
        p.check("X", a, scheme="steane")
    with pytest.raises(ValueError, match="a T state needs a code"):
        p.block(codes.surface_code(3), "T")
    c = p.block(SMALL, "T", "c")
    with pytest.raises(ValueError, match="measure the checks of c first"):
        p.check("T", c)


# T states


def test_a_t_state_can_grow_before_it_is_checked():
    """The signs of the small code are set before the growth. The state is still T|+>, and the
    error of its one physical qubit is all that the whole protocol leaves at low noise.
    """
    p = Program()
    a = p.block(SMALL, "T")
    with pytest.raises(ValueError, match="measure the checks of q0 first, with p.idle"):
        p.grow(a, codes.color_code(5))
    p.idle(2)
    p.grow(a, codes.color_code(5))
    p.idle(1)
    p.postselect("detectors", "end")
    assert p.flows() == ["1 -> (X+Y)_q0"] and p.circuit().num_observables == 1


def test_the_circuit_of_a_t_state():
    """T gates are S gates with a tag.

    `Program.circuit` has simulated the true ones, without noise.
    """
    p = Program()
    cultivate(p, (3, 5))
    text = str(p.circuit())
    gates = [len(line.split()) - 1 for line in text.split("\n") if "[T]" in line]
    # the injection, and one layer before and one after the check of every code
    assert sum(gates) == 1 + 2 * 7 + 2 * 19
    assert re.search(r"(?m)^C[XZ] rec\[", text) and p.flows() == ["1 -> (X+Y)_q0"]
    same = Program()
    cultivate(same, (3, 5), "S")
    assert (
        "[T" not in str(same.circuit())
        and "rec[" in str(same.circuit())
        and not re.search(r"(?m)^C[XZ] rec\[", str(same.circuit()))
    )
    assert (
        p.circuit().num_detectors == same.circuit().num_detectors
        and p.cost().qubits == same.cost().qubits
    )


def test_a_t_state_after_an_error():
    """An X or a Y error of the T state is a Z error in half of the cases, and Z always.

    So each of them fails with probability 1/2, 1/2 and 1.
    """
    p = Program()
    a = p.block(SMALL, "T")
    p.idle(1)
    circuit = str(p.circuit())
    logical = "*".join(f"X{q}" for q in a.qubits.tolist())
    where = circuit.index("MPP[ideal]")
    for error, expected in ("X", 0.5), ("Y", 0.5), ("Z", 1.0):
        line = f"E(0.1) {logical.replace('X', error)}\n"
        answer = logical_error_rate(
            circuit[:where] + line + circuit[where:],
            postselect=range(p.circuit().num_detectors),
            method="sectors",
        )
        assert answer.ler == pytest.approx(0.1 * expected, rel=1e-6), error


def test_t_states_without_the_right_corrections_are_refused():
    p = Program()
    a, b = p.block(SMALL, "T"), p.block(SMALL, "0")
    p.idle(1)
    # a T state next to another block
    assert set(p.flows()) == {"1 -> (X+Y)_q0", "1 -> Z_q1"}
    p.cx(a, b)
    p.idle(1)
    with pytest.raises(ValueError, match="none any more"):
        p.circuit()
    p = Program()
    p.h(p.block(SMALL, "T"))
    p.idle(1)
    # H keeps the operator Y of the S state, but not X + Y
    with pytest.raises(ValueError, match="random even without noise"):
        p.circuit()


def test_pauli_errors_between_t_gates():
    """A measurement prepares the cat state of this gadget, and its outcome says whether X has hit
    every second qubit. This is fine for S, but not for T.
    """
    odd = Gadgets(
        lambda w: (
            f"RX {w} {w + 1}\nMZZ {w} {w + 1}\nCX "
            + " ".join(f"{w + (q % 2)} {q}" for q in range(w))
            + f"\nMX {w} {w + 1}"
        ),
        name="odd",
    )
    for state in "ST":
        p = Program()
        a = p.block(SMALL, state)
        p.idle(1)
        if state == "S":
            p.check("Y", a, scheme=odd)
            assert p.flows() == ["1 -> Y_q0"]
        else:
            with pytest.raises(ValueError, match="between T gates"):
                p.check("T", a, scheme=odd)


@pytest.mark.parametrize("state", ["S", "T"])
def test_the_error_of_a_cultivated_state(state):
    """The sums over all faults, against plain sampling."""
    p = Program()
    cultivate(p, (3,), state)
    answer = logical_error_rate(
        p, noise=SD6NoiseModel(0.004), seconds=1000, method="exact" if state == "S" else "sectors"
    )
    e = experiment(p, noise=SD6NoiseModel(0.004))
    shots = monte_carlo(e, shots=4_000_000, seed=3)
    assert abs(shots.ler - answer.ler) < 4 * shots.std_err < 0.4 * answer.ler
    assert abs(float(shots.kept) - float(answer.kept)) < 0.002


def test_cultivate_refuses():
    with pytest.raises(ValueError, match='"S" or "T"'):
        cultivate(Program(), (3,), "0")
    with pytest.raises(ValueError, match="distances"):
        cultivate(Program(), (5, 3))


@pytest.mark.parametrize("way", ["growth", "surgery"])
def test_the_way_out(way):
    """After the cultivation, the state goes to a larger code, where errors are corrected, and a
    shot is discarded only if the decoder is not sure.
    """
    results = []
    for gap in (None, 20):
        p = Program()
        a = cultivate(p, (3,), "S", postselect=False)
        p.postselect("detectors")
        before = len(p.postselected)
        if way == "growth":
            p.grow(a, codes.color_code(5))
            p.idle(2, scheme="superdense")
        else:
            b = p.block(codes.surface_code(3), "+")
            p.surgery("ZZ", a, b, rounds=3)
            p.measure(a, "X")
        if gap:
            p.postselect(gap_below(gap))
        circuit = p.circuit()
        assert (
            before == 11
            and circuit.num_detectors > 40
            and p.flows() == [f"1 -> Y_q{int(way == 'surgery')}"]
        )
        results.append(
            monte_carlo(experiment(p, noise=SD6NoiseModel(0.003)), shots=100_000, seed=1)
        )
    everything, sure = results
    assert (
        everything.ler > 0.02
        and sure.ler < 0.35 * everything.ler
        and 0.4 * everything.kept < sure.kept < everything.kept
    )


def test_a_t_state_needs_post_selection():
    """A decoder could only change the sign of the last outcome, and this is not how a T state is
    corrected.
    """
    p = Program()
    a = cultivate(p, (3,), postselect=False)
    assert a.magic and not Program().block(SMALL, "S").magic
    p.postselect("detectors")
    with pytest.raises(
        ValueError,
        match="q0 is a T state, and a correction that a decoder finds would have to be applied before the last measurement",
    ):
        logical_error_rate(p, noise=SD6)
    p.postselect("end")
    assert experiment(p, noise=SD6).model.num_detectors == p.circuit().num_detectors
    p.measure(a, "Z")
    assert not a.magic


def test_the_end_that_the_guide_proposes():
    """docs/cultivation.md: with it, the published circuit has the published error rate."""
    root = Path(__file__).parents[2]
    page = (root / "docs" / "cultivation.md").read_text(encoding="utf-8")
    end = page[page.index("S_DAG[T ideal] 0 3") :].split("```")[0]
    path = root / "stimprograms" / "cultivation" / "unitary_t_d3_p0.001.stim"
    circuit = path.read_text(encoding="utf-8")
    begin, _, own_end = circuit.partition("MPP X0*X3*X7*X10")
    assert "OBSERVABLE" in own_end
    answer = logical_error_rate(
        begin + end, postselect="detectors", method="sectors", seconds=30, seed=1
    )
    # The interval is as wide as the time that a slow computer leaves. One 95 % interval in twenty may miss, so 1.7 times
    # its width is allowed: 3.3 standard deviations. Of 60 seeds, all intervals contained the exact value.
    below, above = answer.ler - answer.low, answer.high - answer.ler
    assert answer.ler - 1.7 * below <= 8.98279e-7 <= answer.ler + 1.7 * above
    assert 0.6e-6 < answer.low < answer.ler < 1.2e-6
