"""Circuits for CSS codes given by two matrices: against the paper, Stim and brute force."""

import pickle
from itertools import product

import numpy as np
import pytest
import stim
from scipy.sparse import csr_array, csr_matrix

from scalerqec import codes
from scalerqec.codes import color_code, surface_code, toric_code
from scalerqec.equivalence import protects
from scalerqec.QEC import (
    NoiseModel,
    SD6NoiseModel,
    SI1000NoiseModel,
    bicycle_code,
    circuit_distance,
    css_memory,
    hypergraph_product,
    ldpc,
    logical_operators,
)

# arXiv:2308.07915, table 3: l, m, the terms of A and of B. "x3" is x to the power 3.
PAPER = {
    "[[72,12,6]]": (6, 6, "x3 y1 y2", "y3 x1 x2"),
    "[[90,8,10]]": (15, 3, "x9 y1 y2", "x0 x2 x7"),
    "[[108,8,10]]": (9, 6, "x3 y1 y2", "y3 x1 x2"),
    "[[144,12,12]]": (12, 6, "x3 y1 y2", "y3 x1 x2"),
    "[[288,12,18]]": (12, 12, "x3 y2 y7", "y3 x1 x2"),
    "[[360,12,24]]": (30, 6, "x9 y1 y2", "y3 x25 x26"),
    "[[756,16,34]]": (21, 18, "x3 y10 y17", "y5 x3 x19"),
}
# Table 5: the CNOT gates of the time steps 1 to 8. "X-L A2" is a gate from X check i to the
# data qubit A2(i) on the left, "R-Z A1" one from the data qubit A1^T(i) on the right to
# Z check i.
TABLE_5 = [
    ["R-Z A1"],
    ["X-L A2", "R-Z A3"],
    ["X-R B2", "L-Z B1"],
    ["X-R B1", "L-Z B2"],
    ["X-R B3", "L-Z B3"],
    ["X-L A1", "R-Z A2"],
    ["X-L A3"],
    [],
]
STEANE = np.array([[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]])


def permutations(name):
    """The matrices A1, A2, A3 and B1, B2, B3 of a code in the paper."""
    l, m, *polynomials = PAPER[name]

    def shift(size, power):  # the i-th row has its 1 at the column i + power
        return np.roll(np.eye(size, dtype=int), power, axis=1)

    result = {}
    for which, terms in zip("AB", polynomials):
        for i, term in enumerate(terms.split(), 1):
            powers = {"x": 0, "y": 0, term[0]: int(term[1:])}
            matrix = np.kron(shift(l, powers["x"]), shift(m, powers["y"]))
            result[f"{which}{i}"] = matrix
    return result


def all_vectors(n):
    return np.array(list(product((0, 1), repeat=n)))


def random_css_code(rng):
    """A code with up to 9 qubits, also with dependent checks, equal ones, or none of a type."""
    while True:
        n = int(rng.integers(2, 10))
        hx = (rng.random((rng.integers(0, 5), n)) < rng.choice([0.3, 0.6])).astype(int)
        hx = hx[hx.any(axis=1)]
        vectors = all_vectors(n)
        commuting = vectors[1:][~(vectors[1:] @ hx.T % 2).any(axis=1)]
        chosen = rng.integers(0, 5) if len(commuting) else 0
        hz = commuting[rng.integers(0, max(len(commuting), 1), chosen)]
        if len(hx) + len(hz):
            return (hx, hz) if rng.random() < 0.5 else (hz, hx)


def number_of_sums(h):
    return len({tuple(v) for v in all_vectors(len(h)) @ h % 2})


def measured(circuit):
    """For every detector (coordinates): the outcomes that it compares, by their number."""
    result, done = {}, 0
    shift = np.zeros(3)
    for op in circuit.flattened():
        if op.name == "DETECTOR":
            key = tuple(np.add(op.gate_args_copy(), shift).astype(int).tolist())
            result[key] = [done + t.value for t in op.targets_copy()]
        done += op.num_measurements
    return result


# Codes


@pytest.mark.parametrize("name", PAPER)
def test_published_codes(name):
    n, k, _ = map(int, name.strip("[]").split(","))
    terms = permutations(name)
    a, b = (sum(terms[f"{which}{i}"] for i in (1, 2, 3)) for which in "AB")
    code = bicycle_code(name)
    np.testing.assert_array_equal(code.hx, np.hstack([a, b]))
    np.testing.assert_array_equal(code.hz, np.hstack([b.T, a.T]))
    lx, lz = logical_operators(code.hx, code.hz)
    assert lx.shape == lz.shape == (k, n)
    np.testing.assert_array_equal(lx.astype(int) @ lz.T % 2, np.eye(k))
    assert not (lx.astype(int) @ code.hz.T % 2).any()
    assert not (lz.astype(int) @ code.hx.T % 2).any()


def test_bicycle_codes_by_their_definition():
    published = bicycle_code("[[90,8,10]]")
    for a, b in [
        ("x^9 + y + y^2", "1 + x^2 + x^7"),
        ("x9+y1+y^-1", "y^3 + x^17 + x^-8"),  # the shifts have the orders 15 and 3
    ]:
        for ours, theirs in zip(bicycle_code(15, 3, a, b), published):
            np.testing.assert_array_equal(ours, theirs)
    # Products of powers, and any number of terms. Then there is no published schedule.
    code = bicycle_code(3, 5, "1 + x^2y", "x y^3 + y + x + x^2 y^4")
    assert code.schedule is None and code.hx.sum(axis=1).tolist() == [6] * 15
    assert np.flatnonzero(code.hx[0]).tolist() == [
        0,
        11,
        15 + 1,
        15 + 5,
        15 + 8,
        15 + 14,
    ]
    code.memory(3).detector_error_model()
    for arguments, message in [
        (("[[72,12,8]]",), r"'\[\[72,12,8\]\]' is unknown: the names are \[\[72,12,6"),
        ((6, 0, "x", "y"), "l and m must be positive integers, not 0"),
        ((6,), "l and m must be positive integers, not 0"),
        ((6, 6, "x^3 + z", "y"), "cannot read the term 'z' of"),
        ((6, 6, "", "y"), "cannot read the term '' of ''"),
        ((6, 6, "x^7 + x", "y"), "the same shift, and cancel"),
    ]:
        with pytest.raises(ValueError, match=message):
            bicycle_code(*arguments)


def test_logical_operators_of_random_codes():
    """k is the number that brute force finds, and the operators anticommute in pairs."""
    rng = np.random.default_rng(1)
    seen = set()
    for _ in range(300):
        hx, hz = random_css_code(rng)
        n = hx.shape[1]
        commuting = (~(all_vectors(n) @ hx.T % 2).any(axis=1)).sum()
        k = round(np.log2(commuting / number_of_sums(hz)))
        lx, lz = (h.astype(int) for h in logical_operators(hx, hz))
        assert lx.shape == lz.shape == (k, n)
        assert not (lx @ hz.T % 2).any() and not (lz @ hx.T % 2).any()
        np.testing.assert_array_equal(lx @ lz.T % 2, np.eye(k))
        seen.add(k)
    assert seen >= {0, 1, 2, 3, 4}


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("d", [2, 3, 5])
def test_surface_and_toric_code_as_products(d, ring):
    checks = np.eye(d, dtype=int) + np.roll(np.eye(d, dtype=int), 1, axis=1)
    if d == 2 and ring:
        checks = np.array([[1, 1], [1, 1]])
    checks = checks if ring else checks[:-1]
    code = hypergraph_product(checks, checks)
    n, k = (2 * d * d, 2) if ring else (d * d + (d - 1) ** 2, 1)
    assert code.hx.shape[1] == n and len(logical_operators(*code[:2])[0]) == k
    assert max(steps.max() for steps in code.schedule) == 4
    for basis in "XZ":
        noisy = SD6NoiseModel(0.001).apply(code.memory(d, basis, detectors=basis))
        assert circuit_distance(noisy) == d


def test_products_of_random_codes():
    """k follows from the ranks (Tillich and Zemor), the schedule is proven and short."""
    rng = np.random.default_rng(2)
    for _ in range(60):
        h1, h2 = (
            (rng.random(rng.integers(1, 6, 2)) < rng.choice([0.4, 0.7])).astype(int)
            for _ in range(2)
        )
        (r1, n1), (r2, n2) = h1.shape, h2.shape
        rank1, rank2 = (round(np.log2(number_of_sums(h))) for h in (h1, h2))
        k = (n1 - rank1) * (n2 - rank2) + (r1 - rank1) * (r2 - rank2)
        code = hypergraph_product(h1, h2)
        assert code.hx.shape == (r1 * n2, n1 * n2 + r1 * r2)
        assert code.hz.shape == (n1 * r2, n1 * n2 + r1 * r2)
        idle = [h[h.any(axis=1)] for h in (code.hx, code.hz)]
        steps = [s[s.any(axis=1)] for s in code.schedule]
        if len(idle[0]) + len(idle[1]) == 0:
            continue
        assert len(logical_operators(*idle)[0]) == k
        most1, most2 = (max(h.sum(axis=0).max(), h.sum(axis=1).max()) for h in (h1, h2))
        assert max(s.max(initial=0) for s in steps) <= most1 + most2 + most2 % 2
        if k:
            css_memory(*idle, 2, schedule=steps).detector_error_model()


# Schedules


def test_colours():
    """As few time steps as possible: the largest number of ones in a row or a column."""
    rng = np.random.default_rng(3)
    matrices = [rng.random(rng.integers(1, 12, 2)) < rng.random() for _ in range(400)]
    circulant = sum(np.roll(np.eye(30, dtype=int), i, axis=1) for i in (0, 1, 5, 7, 12))
    for h in [*matrices, circulant > 0, np.ones((9, 9), bool), np.zeros((0, 3), bool)]:
        colours = ldpc._colours(h)
        np.testing.assert_array_equal(colours > 0, h)
        for line in [*colours, *colours.T]:
            assert len(set(line[line > 0])) == (line > 0).sum()
        most = max(h.sum(axis=0).max(initial=0), h.sum(axis=1).max(initial=0))
        assert colours.max(initial=0) == most


def test_a_schedule_is_accepted_exactly_if_all_outcomes_are_right(monkeypatch):
    """Stim is the referee: with a wrong order of the gates, some detectors are random."""
    rng = np.random.default_rng(4)
    verdicts = []
    while len(verdicts) < 120:
        hx, hz = random_css_code(rng)
        if not len(logical_operators(hx, hz)[0]) or not len(hx) or not len(hz):
            continue
        both = np.vstack([hx, hz])
        steps = np.zeros(both.shape, int)
        steps[both > 0] = rng.permutation(both.sum()) + 1  # one gate at a time
        schedule = steps[: len(hx)], steps[len(hx) :]
        try:
            css_memory(hx, hz, 2, schedule=schedule)
            accepted = True
        except ValueError as error:
            i, j = next(
                (i, j)
                for i, x in enumerate(schedule[0])
                for j, z in enumerate(schedule[1])
                if ((x > 0) & (x < z)).sum() % 2
            )
            assert f"outcomes of X check {i} and Z check {j} random" in str(error)
            assert "each goes first on an odd number of the qubits" in str(error)
            accepted = False
        with monkeypatch.context() as m:
            m.setattr(ldpc, "_proven", lambda hx, hz, schedule: np.vstack(schedule))
            circuit = css_memory(hx, hz, 3, schedule=schedule)
        try:
            circuit.detector_error_model()
            right = True
        except ValueError:
            right = False
        assert accepted == right
        verdicts.append(right)
    assert 20 < sum(verdicts) < 100


def test_wrong_schedules():
    hx, hz, (x, z), _ = bicycle_code("[[72,12,6]]")
    # At qubit 0, Z check 3 is second, after X check 5. Move it behind X check 18.
    assert (x[5, 0], z[3, 0], x[18, 0], x[4, 0]) == (2, 3, 6, 7)
    late = 10 * z
    late[3, 0] = 65
    for schedule, message in [
        ((10 * x, late), "outcomes of X check 18 and Z check 3 random"),
        ((np.where(x == 7, 6, x), z), "X check 0 has two gates in the same time step"),
        ((np.where(x == 3, 1, x), z), "qubit 36 has two gates in the same time step"),
        ((x, x), "a time step 1, 2, ... at every 1 of hz, and 0 elsewhere"),
        ((x.T, z), "at every 1 of hx"),
        ((x.astype(float), z), "at every 1 of hx"),
        ((np.where(x == 2, -1, x.astype(int)), z), "at every 1 of hx"),
        ((np.where(x == 2, 0, x), z), "at every 1 of hx"),
        (x, "two matrices, for hx and for hz"),
    ]:
        with pytest.raises(ValueError, match=message):
            css_memory(hx, hz, 3, schedule=schedule)


# Circuits


@pytest.mark.parametrize("name", list(PAPER)[:5])
def test_a_round_is_table_5_of_the_paper(name):
    terms = permutations(name)
    half = len(terms["A1"])
    n = 2 * half
    begin = {"L": 0, "R": half, "X": n, "Z": n + half}
    expected = []
    for gates in TABLE_5:
        step = set()
        for gate in gates:
            matrix = terms[gate[-2:]]
            if gate[0] == "X":
                i, j = np.nonzero(matrix)
                pairs = begin["X"] + i, begin[gate[2]] + j
            else:
                i, j = np.nonzero(matrix.T)
                pairs = begin[gate[0]] + j, begin["Z"] + i
            step |= {("CX", *pair) for pair in np.stack(pairs, axis=1).tolist()}
        expected.append(step)
    x_ancillas = range(n, n + half)
    z_ancillas = range(n + half, 2 * n)
    expected[0] |= {("RX", q) for q in x_ancillas}
    expected[6] |= {("M", q) for q in z_ancillas}
    expected[7] |= {("MX", q) for q in x_ancillas} | {("R", q) for q in z_ancillas}

    circuit = bicycle_code(name).memory(5)
    (loop,) = (op for op in circuit if isinstance(op, stim.CircuitRepeatBlock))
    assert loop.repeat_count == 3
    steps = [set()]
    for op in loop.body_copy():
        if op.name == "TICK":
            steps.append(set())
        elif op.name not in ("DETECTOR", "SHIFT_COORDS"):
            steps[-1] |= {(op.name, *(t.value for t in group)) for group in op.target_groups()}
    assert steps.pop() == set() and len(steps) == 8
    assert steps[-1:] + steps[:-1] == expected  # our round begins in step 2
    # "3n CNOT gates per check type, and 2n idle locations": two for every data qubit.
    noisy = NoiseModel(0, p_idle=0.01).apply(loop.body_copy())
    waiting = [t.value for op in noisy if op.name == "DEPOLARIZE1" for t in op.targets_copy()]
    assert sorted(waiting) == sorted([*range(n)] * 2)


@pytest.mark.parametrize("kind", ["rotated", "unrotated"])
@pytest.mark.parametrize("basis", "ZX")
@pytest.mark.parametrize("d, rounds", [(3, 1), (3, 2), (5, 4)])
def test_same_error_model_as_the_surface_codes_of_stim(kind, basis, d, rounds):
    """The matrices and the schedule come from the circuit of Stim, the rest from us."""
    noise = {
        "before_round_data_depolarization": 0.003,
        "before_measure_flip_probability": 0.004,
        "after_reset_flip_probability": 0.005,
    }
    task = f"surface_code:{kind}_memory_{basis.lower()}"
    theirs = stim.Circuit.generated(task, distance=d, rounds=rounds, **noise)
    theirs = theirs.flattened()

    ops = [op for op in theirs if op.name in ("H", "CX", "TICK", "MR", "M", "MX")]
    first_round = ops[: [op.name for op in ops].index("MR") + 1]
    ancillas = [t.value for t in first_round[-1].targets_copy()]
    of_x = [t.value for t in next(op for op in ops if op.name == "H").targets_copy()]
    data = [t.value for t in ops[-1].targets_copy()]
    order = of_x + [q for q in ancillas if q not in of_x]
    steps, now = np.zeros((len(order), len(data)), int), 0
    for op in first_round:
        now += op.name == "CX"
        for pair in op.target_groups() if op.name == "CX" else []:
            ancilla, qubit = sorted((t.value for t in pair), key=data.__contains__)
            steps[order.index(ancilla), data.index(qubit)] = now
    assert now == 4
    x, z = steps[: len(of_x)], steps[len(of_x) :]
    ours = css_memory(x > 0, z > 0, rounds, basis, schedule=(x, z), common_readout=True)

    noisy = stim.Circuit()
    for op in ours.flattened():
        targets = [t.value for t in op.targets_copy()] if op.name in FLIPS else []
        if op.name in ("M", "MX", "MR", "MRX"):
            noisy.append(FLIPS[op.name], targets, 0.004)
        if op.name != "OBSERVABLE_INCLUDE":
            noisy.append(op)
        if op.name in ("R", "RX", "MR", "MRX"):
            noisy.append(FLIPS[op.name], targets, 0.005)
            if op.name in ("R", "MR") and min(targets) >= len(data):  # a round begins
                noisy.append("DEPOLARIZE1", range(len(data)), 0.003)
    # Both measure the data qubits last and in the same order.
    noisy.append(next(op for op in theirs if op.name == "OBSERVABLE_INCLUDE"))

    def model(circuit, place):
        gates = stim.Circuit()
        for op in circuit:
            gates.append(op)
            if op.name == "CX":
                gates.append("DEPOLARIZE2", op.targets_copy(), 0.002)
        where = {i: place(*map(int, c)) for i, c in gates.get_detector_coordinates().items()}
        assert len(set(where.values())) == gates.num_detectors
        return {
            frozenset(
                where[t.val] if t.is_relative_detector_id() else "logical"
                for t in error.targets_copy()
            ): error.args_copy()[0]
            for error in gates.detector_error_model()
            if error.type == "error"
        }

    corners = theirs.get_final_qubit_coordinates()
    our_model = model(
        noisy,
        lambda row, t, kind: (*corners[order[row + kind * len(of_x)]], t),
    )
    their_model = model(theirs, lambda x, y, t: (x, y, t))
    assert our_model.keys() == their_model.keys()
    for symptoms, probability in our_model.items():
        assert probability == pytest.approx(their_model[symptoms], rel=1e-9)


FLIPS = {"M": "X_ERROR", "MR": "X_ERROR", "R": "X_ERROR"}
FLIPS.update({"MX": "Z_ERROR", "MRX": "Z_ERROR", "RX": "Z_ERROR"})


@pytest.mark.parametrize("common", [False, True])
@pytest.mark.parametrize("basis", "ZX")
def test_circuits_of_random_codes_measure_the_checks(basis, common):
    """Without noise all is fixed, the first outcomes are those of the rows of hx and hz, and
    the last detectors and the observables compare them with the data qubits."""
    rng = np.random.default_rng(5)
    done = 0
    while done < 60:
        hx, hz = random_css_code(rng)
        operators = logical_operators(hx, hz)["XZ".index(basis)]
        if not len(operators):
            continue
        done += 1
        rounds = int(rng.integers(1, 5))
        circuit = css_memory(hx, hz, rounds, basis, common_readout=common)
        circuit.detector_error_model()  # an error if a detector or observable is random
        checks, kind, n = (hx, hz)["XZ".index(basis)], "XZ".index(basis), hx.shape[1]
        records = measured(circuit)
        expected = {(row, t, kind) for row in range(len(checks)) for t in range(rounds + 1)}
        others = (hx, hz)[1 - kind]
        expected |= {(row, t, 1 - kind) for row in range(len(others)) for t in range(1, rounds)}
        assert records.keys() == expected and circuit.num_observables == len(operators)

        size, total = circuit.num_qubits, circuit.num_measurements
        any_state = stim.Circuit()  # without the preparation of the data qubits
        ancillas = [t.value for t in circuit[0].targets_copy() if t.value >= n]
        any_state.append(circuit[0].name, ancillas)
        any_state += circuit[1:]
        for row, check in enumerate(checks):
            (outcome,) = records[row, 0, kind]
            operator = stim.PauliString(size)
            for q in np.flatnonzero(check).tolist():
                operator[q] = basis
            nothing = stim.PauliString(size)
            assert any_state.has_flow(
                stim.Flow(input=operator, output=nothing, measurements=[outcome])
            )
            final = {total - n + q for q in np.flatnonzero(check).tolist()}
            assert final <= set(records[row, rounds, kind])
            assert len(records[row, rounds, kind]) == len(final) + 1
        for i, operator in enumerate(operators):
            (included,) = (
                op
                for op in circuit
                if op.name == "OBSERVABLE_INCLUDE" and op.gate_args_copy() == [i]
            )
            qubits = {t.value + n for t in included.targets_copy()}
            assert qubits == set(np.flatnonzero(operator).tolist())


def test_detectors_of_one_type_are_the_same_as_among_both():
    code = bicycle_code("[[72,12,6]]")
    noise = SD6NoiseModel(0.001)
    both, one = (
        noise.apply(code.memory(3, detectors=which)).detector_error_model() for which in ("XZ", "Z")
    )
    places = both.get_detector_coordinates()
    number = {d: i for i, d in enumerate(sorted(d for d in places if places[d][2] == 1))}
    assert len(number) == one.num_detectors == 36 * 4
    summed = {}
    for error in both.flattened():
        if error.type == "error":
            symptoms = frozenset(
                (t.is_relative_detector_id(), number.get(t.val, t.val))
                for t in error.targets_copy()
                if not t.is_relative_detector_id() or t.val in number
            )
            p, q = error.args_copy()[0], summed.get(symptoms, 0)
            summed[symptoms] = p + q - 2 * p * q
    summed.pop(frozenset(), None)
    expected = {
        frozenset((t.is_relative_detector_id(), t.val) for t in e.targets_copy()): (
            e.args_copy()[0]
        )
        for e in one.flattened()
        if e.type == "error"
    }
    assert summed.keys() == expected.keys()
    for symptoms, probability in expected.items():
        assert summed[symptoms] == pytest.approx(probability, rel=1e-6)


def seen_by(circuit, kind, first, k):
    """The probability of every combination of symptoms among the detectors of one type
    of checks (named by their coordinates) and the k observables from the given one on."""
    dem = circuit.detector_error_model()
    places = dem.get_detector_coordinates()
    summed = {}
    for error in dem.flattened():
        if error.type == "error":
            symptoms = set()
            for t in error.targets_copy():
                if not t.is_relative_detector_id():
                    if first <= t.val < first + k:
                        symptoms.add(t.val - first)
                elif places[t.val][2] == kind:
                    symptoms.add(tuple(places[t.val]))
            p, q = error.args_copy()[0], summed.get(frozenset(symptoms), 0)
            summed[frozenset(symptoms)] = p + q - 2 * p * q
    summed.pop(frozenset(), None)
    return summed


@pytest.mark.parametrize("option", [{}, {"common_readout": True}, {"common_readout": "two steps"}])
@pytest.mark.parametrize("rounds", [1, 2, 5])
@pytest.mark.parametrize("name", ["surface", "toric", "colour", "bicycle"])
@pytest.mark.filterwarnings("ignore:Qubits have gates")
def test_both_bases_at_once_are_the_two_experiments(name, rounds, option):
    """With perfect ends, the Z checks and the logical Z operators of the basis "XZ" have
    the error model of the memory of the basis "Z", and those of X that of the basis "X"."""
    code = {
        "surface": lambda: surface_code(3),
        "toric": lambda: toric_code(3),
        "colour": lambda: color_code(5),
        "bicycle": lambda: bicycle_code("[[72,12,6]]"),
    }[name]()
    both = code.memory(rounds, "XZ", **option)
    checks = len(code.hx) + len(code.hz)
    assert both.num_detectors == (rounds + 1) * checks
    assert both.num_observables == 2 * code.k
    assert protects(both, code)
    for noise in SD6NoiseModel(0.003), SI1000NoiseModel(0.003):
        noisy = noise.apply(both)
        for i, basis in enumerate("XZ"):
            one = noise.apply(code.memory(rounds, basis, ideal="start end", **option))
            ours, expected = seen_by(noisy, i, i * code.k, code.k), seen_by(one, i, 0, code.k)
            assert ours.keys() == expected.keys() and len(ours) > checks
            assert all(ours[s] == pytest.approx(expected[s], rel=1e-9) for s in ours)


@pytest.mark.filterwarnings("ignore:Qubits have gates")
def test_reference_qubits_are_perfect():
    """They have nothing but ideal operations, so no noise model touches them."""
    code = bicycle_code("[[72,12,6]]")
    references = set(range(144, 144 + 2 * 12))
    circuit = code.memory(2, "XZ")
    assert circuit.num_qubits == 144 + 12
    for noise in SD6NoiseModel(0.01), SI1000NoiseModel(0.01), NoiseModel(0.01, p_idle=0.01):
        for op in noise.apply(circuit).flattened():
            if not op.tag and op.name not in (
                "DETECTOR",
                "OBSERVABLE_INCLUDE",
                "SHIFT_COORDS",
                "TICK",
            ):
                assert not references & {t.value for t in op.targets_copy() if t.is_qubit_target}
    first, last = (op for op in circuit if op.name == "MPP" and len(op.targets_copy()) > 500)
    assert first.tag == last.tag == "ideal"


def test_a_code_from_lists():
    """Numbers and text in nested lists, and matrices of scipy: the attributes are arrays."""
    lists = [[1, 1, 1, 1]]
    code = codes.CheckMatrices(lists, csr_array(np.ones((1, 4), int)))
    assert (code.n, code.k, code.hx.dtype) == (4, 2, np.uint8)
    assert repr(code) == "<CSS code with n = 4, k = 2, 1 X and 1 Z checks, no schedule>"
    same = codes.CheckMatrices(lists, lists, ([[1, 2, 3, 4]], [[5, 6, 7, 8]]), [[0, 0]] * 6)
    assert "8 steps" in repr(same) and same.memory(2).num_observables == 2
    assert pickle.loads(pickle.dumps(same)).memory(2) == same.memory(2)
    assert same._replace(schedule=None).schedule is None


def test_input():
    ours = css_memory(STEANE, STEANE, 3)
    assert css_memory(csr_matrix(STEANE), STEANE.tolist(), np.int64(3)) == ours
    x = np.where(STEANE, np.cumsum(STEANE).reshape(STEANE.shape), 0)
    one_by_one = [csr_matrix(x), csr_matrix(np.where(STEANE, 40 - x, 0))]
    circuit = css_memory(STEANE, STEANE, 3, schedule=one_by_one)
    circuit.detector_error_model()
    assert max(op.name == "CX" and len(op.targets_copy()) for op in circuit) == 2

    odd = STEANE.copy()
    odd[1, 0] = 1
    empty = np.vstack([STEANE, np.zeros(7, int)])
    for arguments, options, message in [
        ((STEANE, odd, 3), {}, "X check 0 and Z check 1 do not commute"),
        ((STEANE, STEANE[:, 1:], 3), {}, "hx has 7 columns and hz has 6"),
        ((2 * STEANE, STEANE, 3), {}, "hx must be a matrix of 0 and 1"),
        ((STEANE, STEANE[0], 3), {}, "hz must be a matrix of 0 and 1"),
        ((STEANE, empty, 3), {}, "Z check 3 acts on no qubit"),
        ((STEANE[:0], STEANE[:0], 3), {}, "this code has no checks"),
        ((np.eye(4), np.zeros((0, 4)), 3), {}, "this code has no logical qubit"),
        ((STEANE, STEANE, 0), {}, "rounds must be a positive integer, not 0"),
        ((STEANE, STEANE, 2.0), {}, "rounds must be a positive integer, not 2.0"),
        ((STEANE, STEANE, 3, "Y"), {}, 'basis must be "X", "Z" or "XZ", not \'Y\''),
        (
            (STEANE, STEANE, 3, "XZ"),
            {"detectors": "X"},
            'detectors must be "XZ" for both bases, not',
        ),
        ((STEANE, STEANE, 3, "X"), {"detectors": "Z"}, 'detectors must be "XZ" or "X"'),
    ]:
        with pytest.raises(ValueError, match=message):
            css_memory(*arguments, **options)
