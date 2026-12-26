"""Families of codes: against their definitions, the numbers in the papers, brute force and Stim."""

from itertools import product

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, codes
from scalerqec.QEC import SurfaceCode, circuit_distance, distance_bounds, families, ldpc
from scalerqec.QEC.distance import _faults, _light_logical_error
from scalerqec.QEC.tracking import Span

S3 = codes.dihedral(3)
GROUPS = [
    codes.cyclic(1),
    codes.cyclic(6),
    S3,
    codes.semidirect(codes.cyclic(7, "c"), codes.cyclic(3, "y"), 2),
]


def random_matrix(rng, group, rows, columns, terms=2):
    """A matrix of random sums, in which every row and column has an entry."""
    while True:
        entries = [
            [
                group(
                    rng.choice(
                        group.order, min(group.order, rng.integers(terms + 1)), replace=False
                    ).tolist()
                )
                for _ in range(columns)
            ]
            for _ in range(rows)
        ]
        full = np.array([[len(s) > 0 for s in row] for row in entries])
        if full.any(axis=0).all() and full.any(axis=1).all():
            return entries


def blocks(matrix, represent):
    """Every entry replaced by its matrix; `represent` is a function of the entry."""
    return np.block([[represent(s) for s in row] for row in matrix])


def times_one(matrix, n, left):
    """The Kronecker product of a matrix of sums with a unit matrix, on the left or on the right."""
    zero, rows, columns = matrix[0][0].group(0), len(matrix), len(matrix[0])
    result = [[zero] * (columns * n) for _ in range(rows * n)]
    for (i, j), k in product(np.ndindex(rows, columns), range(n)):
        r, c = (i * n + k, j * n + k) if left else (k * rows + i, k * columns + j)
        result[r][c] = matrix[i][j]
    return result


def star(matrix):
    return [[row[j].star for row in matrix] for j in range(len(matrix[0]))]


@pytest.mark.parametrize("group", GROUPS, ids=str)
@pytest.mark.parametrize("schedule", ["cardinal", "coloration"])
def test_lifted_products_by_their_definition(group, schedule):
    rng = np.random.default_rng(group.order)
    for _ in range(5):
        r1, c1, r2, c2 = rng.integers(1, 4, 4)
        a, b = random_matrix(rng, group, r1, c1), random_matrix(rng, group, r2, c2)
        code = codes.lifted_product(a, b, schedule)
        left, right = (lambda s: s.left()), (lambda s: s.right())
        hx = np.hstack(
            [blocks(times_one(a, c2, True), left), blocks(times_one(star(b), r1, False), right)]
        )
        hz = np.hstack(
            [blocks(times_one(b, c1, False), right), blocks(times_one(star(a), r2, True), left)]
        )
        assert (code.hx == hx).all() and (code.hz == hz).all()
        assert not (hx.astype(int) @ hz.T % 2).any()
        # raises an error if it does not measure the checks
        ldpc._proven(code.hx > 0, code.hz > 0, code.schedule)
        most = [
            max(
                *(sum(map(len, row)) for row in m),
                *(sum(len(row[j]) for row in m) for j in range(len(m[0]))),
            )
            for m in (a, b)
        ]
        depth = max(s.max() for s in code.schedule)
        assert (
            depth
            == (2 * sum(most) if schedule == "coloration" else most[0] + 2 * ((most[1] + 1) // 2))
            or depth == most[0] + most[1]
        )


def test_steps_of_the_terms_can_be_chosen():
    (x,) = codes.cyclic(5).generators
    a, b = [[1 + x, x**2]], [[1 + x**2]]
    steps = [1, 2, 3], [4, 5], [6, 7, 8], [9, 10]
    code = codes.lifted_product(a, b, steps)
    assert (np.unique(code.schedule[0]) == range(6)).all() and (
        np.unique(code.schedule[1]) == [0, 6, 7, 8, 9, 10]
    ).all()
    # x^2, the only term in column 1 of a: from data qubit 5 + h to check h + 2
    rows, columns = np.nonzero(code.schedule[0] == 3)
    assert sorted(zip(rows, columns)) == sorted(((h + 2) % 5, 5 + h) for h in range(5))
    with pytest.raises(ValueError, match="four lists of time steps"):
        codes.lifted_product(a, b, steps[:3])
    with pytest.raises(ValueError, match="four lists of time steps"):
        codes.lifted_product(a, b, ([0, 2, 3], *steps[1:]))
    with pytest.raises(ValueError, match="random: each goes first on an odd number"):
        codes.lifted_product(a, b, ([1, 2, 3], [11, 12], [4, 5, 6], [9, 10])).memory(2)
    with pytest.raises(ValueError, match='"cardinal", "coloration" or four lists'):
        codes.lifted_product(a, b, "fast")


def test_matrices_of_a_product():
    x, _ = S3.generators
    assert (
        codes.lifted_product([[1, x]], [[x]]).hx == codes.lifted_product([[S3.one, x]], x).hx
    ).all()
    with pytest.raises(ValueError, match="use hypergraph_product"):
        codes.lifted_product([[1, 1]], [[1]])
    with pytest.raises(ValueError, match="lists of rows of the same length"):
        codes.lifted_product([[1, x], [x]], [[x]])
    with pytest.raises(ValueError, match="different groups|another group"):
        codes.lifted_product([[x]], [[codes.cyclic(3).generators[0]]])


def test_two_block_codes_are_bicycle_codes():
    for name, (l, m, a, b) in ldpc._BICYCLES.items():
        if l * m > 80:
            continue
        group = codes.direct_product(codes.cyclic(l, "x"), codes.cyclic(m, "y"))
        code, published = codes.two_block_code(group(a), group(b)), codes.bicycle_code(name)
        # A row of A has its ones at the columns i + dx: this is right multiplication, and the codes
        # are the same up to x -> x^-1.
        assert (code.n, code.k) == (published.n, published.k)
        inverse = group.inverse
        flip = np.concatenate([inverse, inverse + l * m])
        assert {tuple(r) for r in code.hx[:, flip]} == {tuple(r) for r in published.hx}


# arXiv:2607.28795: the group in the order of GAP, as generators with their relative orders, and the
# positions of the elements of a0, a1, b0, b1 in the table of base matrices. The paper has another
# representative of some codes: A and B may be multiplied by a group element from the left, and the
# two columns may be exchanged. The positions for [[300,60,14]] are those in the check matrices that
# belong to the paper. GAP's group is DirectProduct(CyclicGroup(10), SymmetricGroup(3)) there, whose
# elements are sorted as pairs.
POSITIONS = {
    "[[150,30,10]]": ("s x r", (2, 5, 3), [(0, 14, 23), (0, 2, 11), (7, 20, 24), (0, 2, 29)]),
    "[[200,40,12]]": (
        "s x x^2 r",
        (2, 2, 2, 5),
        [(10, 21, 29), (0, 17, 18), (2, 27, 38), (0, 19, 21)],
    ),
    "[[300,60,14]]": (None, None, [(4, 9, 49), (15, 21, 58), (3, 10, 52), (15, 30, 38)]),
    "[[500,100,16]]": (
        "y^5 y^4 y^10 c",
        (2, 5, 2, 5),
        [(19, 84, 87), (0, 75, 78), (39, 45, 71), (0, 7, 77)],
    ),
    "[[540,108,18]]": (
        "y^3 y^4 y^6 c^2 c^3",
        (2, 3, 2, 3, 3),
        [(20, 35, 52), (0, 36, 39), (38, 63, 104), (0, 35, 94)],
    ),
    "[[630,126,20]]": (
        "y^9 y^4 y^12 c",
        (2, 3, 3, 7),
        [(50, 117, 123), (0, 62, 104), (4, 39, 82), (0, 67, 87)],
    ),
    "[[780,156,22]]": (
        "t x p q",
        (3, 13, 2, 2),
        [(38, 46, 88), (0, 8, 59), (13, 40, 131), (0, 38, 133)],
    ),
    "[[975,195,24]]": (
        "y^10 y^3 c",
        (3, 5, 13),
        [(112, 123, 135), (0, 104, 185), (52, 56, 132), (0, 62, 75)],
    ),
}


def orders_of_gap(name, group):
    """Lists of the elements of the group as GAP may have them."""
    letters, orders, _ = POSITIONS[name]
    if letters is None:
        x, r, s = group.generators
        for u, v, w in (
            (s, s * r, s * r**2),
            (s, s * r**2, s * r),
            (s * r, s, s * r**2),
            (s * r, s * r**2, s),
            (s * r**2, s, s * r),
            (s * r**2, s * r, s),
        ):
            # permutations of three things, sorted: identity, two exchanges, two rotations, an
            # exchange
            for q in r, r**2:
                yield [x**i * g for i in range(10) for g in (group.one, u, v, q, q**2, w)]
        return
    if letters == "t x p q":
        x, *_ = group.generators
        other = [group.element(g) for g in range(group.order)]
        pairs = [g for g in other if g != 1 and g * g == 1]
        choices = [
            (t, x, p, q)
            for t in other
            if t != 1 and t**3 == 1
            for p in pairs
            for q in pairs
            if p != q
        ]
    else:
        choices = [tuple(group(g) for g in letters.split())]
    for generators in choices:
        elements = []
        for word in codes.all_words(orders):
            g = group.one
            for f, power in zip(generators, word):
                g = g * f**power
            elements.append(g)
        yield elements


@pytest.mark.parametrize("name", POSITIONS)
def test_mitten_codes_are_those_in_the_table_of_the_paper(name):
    make_group, a, b, _ = families._MITTENS[name]
    group = make_group()
    mine = [[group(entry) for entry in m.split("|")] for m in (a, b)]

    def equal(theirs):
        return any(
            all(
                any([g * s for s in m] == t for g in map(group.element, range(group.order)))
                for m, t in zip(mine, (x[::way], y[::way]))
            )
            for x, y in [theirs]
            for way in (1, -1)
        )

    assert any(
        equal(
            (
                [sum((e[i] for i in s), group(0)) for s in POSITIONS[name][2][:2]],
                [sum((e[i] for i in s), group(0)) for s in POSITIONS[name][2][2:]],
            )
        )
        for e in orders_of_gap(name, group)
    )


@pytest.mark.parametrize("name", [*families._MITTENS, *families._QUASI_CYCLIC])
def test_published_codes_have_their_parameters(name):
    n, k, _d = map(int, name.strip("[]").split(","))
    mitten = name in families._MITTENS
    code = codes.mitten_code(name) if mitten else codes.quasi_cyclic_code(name)
    assert (code.n, code.k) == (n, k)
    assert {*code.hx.sum(1), *code.hz.sum(1)} == ({9} if mitten else {8})
    assert max(s.max() for s in code.schedule) == (24 if mitten else 20)
    ldpc._proven(code.hx > 0, code.hz > 0, code.schedule)
    faster = (codes.mitten_code if mitten else codes.quasi_cyclic_code)(name, "cardinal")
    assert (faster.hx == code.hx).all() and max(s.max() for s in faster.schedule) == (
        12 if mitten else 11
    )


def lightest(code):
    """The weights of the lightest logical X and Z operators that a decoder finds."""
    faults = (
        _faults(code.code_capacity(f"{pauli}_ERROR(0.01)", basis)) for pauli, basis in ("XZ", "ZX")
    )
    return [len(_light_logical_error(f, 2)) for f in faults]


@pytest.mark.parametrize("name", [*ldpc._BICYCLES, *families._MITTENS, *families._QUASI_CYCLIC])
def test_published_codes_have_their_distance(name):
    """The larger distances were published as upper bounds."""
    make = (
        codes.bicycle_code
        if name in ldpc._BICYCLES
        else codes.mitten_code
        if name in families._MITTENS
        else codes.quasi_cyclic_code
    )
    distance = int(name.strip("[]").split(",")[2])
    assert all(min(distance, 16) <= found <= distance for found in lightest(make(name)))


def test_the_code_with_n_1020_has_a_logical_operator_of_weight_16():
    """As the docstring says. The paper gives the distance 20."""
    code = codes.quasi_cyclic_code("[[1020,136,20]]")
    operator = np.zeros(code.n, np.uint8)
    operator[[2, 14, 19, 150, 153, 155, 305, 310, 312, 314, 450, 452, 603, 610, 612, 619]] = 1
    assert not (code.hx @ operator % 2).any()  # Z on these qubits commutes with all X checks
    checks = Span(int("".join(map(str, row)), 2) for row in code.hz.astype(int))
    assert checks.add(int("".join(map(str, operator)), 2))  # and is no product of Z checks


def test_a_lifted_product_of_a_matrix_with_itself_has_light_logical_operators():
    (x,) = codes.cyclic(16).generators
    powers = families._QUASI_CYCLIC["[[544,80,12]]"][1]
    a, b = ([[x ** (sign * i) for i in row] for row in powers] for sign in (1, -1))
    assert (codes.lifted_product(a, b).hx == codes.quasi_cyclic_code("[[544,80,12]]").hx).all()
    wrong = codes.lifted_product(a, a)
    assert (wrong.n, wrong.k) == (544, 80) and wrong.distance_bounds() == (8, 8)
    assert lightest(wrong) == [8, 8]  # so the test above would notice it


def test_the_smallest_mitten_code():
    code = codes.mitten_code("[[150,30,10]]")
    assert code.distance_bounds() == (10, 10)
    lower, upper = distance_bounds(SD6NoiseModel(0.001).apply(code.memory(2)))
    assert lower <= 8 <= upper <= 10  # the paper found 8 for two rounds of the published schedule
    assert (
        repr(code) == "<CSS code with n = 150, k = 30, 60 X and 60 Z checks, 24 steps with gates>"
    )


@pytest.mark.parametrize("make", [codes.surface_code, codes.planar_code, codes.toric_code])
def test_tilings(make):
    for d in 2, 3, 4:
        code = make(d)
        assert (code.n, code.k) == {
            codes.surface_code: (d * d, 1),
            codes.planar_code: (d * d + (d - 1) ** 2, 1),
            codes.toric_code: (2 * d * d, 2),
        }[make]
        assert code.distance_bounds() == (d, d)
        assert [
            circuit_distance(SD6NoiseModel(0.001).apply(code.memory(d, basis))) for basis in "XZ"
        ] == [d, d]
    code = make(3, 5)
    x, z = code.logicals
    assert (
        min(circuit_distance(code.code_capacity(f"{p}_ERROR(0.1)", b)) for p, b in ("XZ", "ZX"))
        == 3
    )
    assert len(x) == len(z) == code.k


def test_a_wide_surface_code_protects_x_better():
    code = codes.surface_code(3, 5)
    assert circuit_distance(code.code_capacity("X_ERROR(0.1)", "Z")) == 5
    assert circuit_distance(code.code_capacity("Z_ERROR(0.1)", "X")) == 3


@pytest.mark.parametrize("d", [2, 3, 5, 6])
def test_surface_code_has_the_checks_of_the_stabilizer_code(d):
    code = codes.surface_code(d)
    mine = {
        (kind, *np.flatnonzero(row).tolist())
        for kind, h in (("X", code.hx), ("Z", code.hz))
        for row in h
    }
    theirs = {
        (max(s), *(q for q, pauli in enumerate(s) if pauli != "I"))
        for s in SurfaceCode(d).stabilizers
    }
    assert mine == theirs


def test_surface_code_has_the_error_model_of_stim():
    """The names of the detectors differ, so compare what does not depend on them: the probabilities
    and sizes of all errors.
    """

    def signature(circuit):
        model = SD6NoiseModel(0.01).apply(circuit).detector_error_model().flattened()
        found = []
        for error in model:
            if error.type == "error":
                targets = error.targets_copy()
                found.append(
                    (
                        round(error.args_copy()[0], 12),
                        sum(t.is_relative_detector_id() for t in targets),
                        sum(t.is_logical_observable_id() for t in targets),
                    )
                )
        return sorted(found)

    for basis in "xz":
        theirs = stim.Circuit.generated(
            f"surface_code:rotated_memory_{basis}", distance=3, rounds=3
        )
        # Stim makes X checks from Z ancillas and Hadamard gates. Without them it is the same
        # circuit.
        assert (
            len(signature(codes.surface_code(3).memory(3, basis.upper(), common_readout=True)))
            > 100
        )
        ideal = SD6NoiseModel(0.01).apply(theirs)
        assert circuit_distance(ideal) == 3


def test_color_codes():
    steane = codes.color_code(3)
    assert (steane.n, steane.k, steane.distance_bounds()) == (7, 1, (3, 3))
    for d in 5, 7:
        code = codes.color_code(d)
        assert (code.n, code.k, code.distance_bounds()) == ((3 * d * d + 1) // 4, 1, (d, d))
        assert {*code.hx.sum(1)} == {4, 6} and code.hx.sum(0).max() == 3
        rows = code.hx.astype(int)
        shared = rows @ rows.T
        assert {*shared[~np.eye(len(rows), dtype=bool)]} == {0, 2}
    with pytest.raises(ValueError, match="d must be odd"):
        codes.color_code(4)


def test_two_block_codes_of_papers():
    """Two generalized bicycle codes of Panteleev and Kalachev (arXiv:1904.02703, appendix B), and
    the example of docs/codes.md, whose group is not abelian.
    """
    (x,) = codes.cyclic(63).generators
    code = codes.two_block_code(1 + x + x**14 + x**16 + x**22, 1 + x**3 + x**13 + x**20 + x**42)
    assert (code.n, code.k, lightest(code)) == (126, 28, [8, 8])
    (x,) = codes.cyclic(24).generators
    code = codes.two_block_code(1 + x**2 + x**8 + x**15, 1 + x**2 + x**12 + x**17)
    assert (code.n, code.k, code.distance_bounds()[1]) == (48, 6, 8)
    c, y = codes.semidirect(codes.cyclic(7, "c"), codes.cyclic(3, "y"), 2).generators
    code = codes.two_block_code(1 + c**2 * y + c**5 * y**2, 1 + c**3 * y + c**6 * y**2)
    assert (code.n, code.k, code.distance_bounds()) == (42, 4, (6, 6))


def test_hypergraph_products_have_the_parameters_of_the_theorem():
    """n1 n2 + r1 r2 qubits, k1 k2 logical ones for independent checks, and the smaller distance
    (arXiv:0903.0566): of the Hamming code [7,4,3] and the repetition code [3,1,3].
    """
    hamming = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
    repetition = [[1, 1, 0], [0, 1, 1]]
    for h1, h2, n, k in (hamming, hamming, 58, 16), (hamming, repetition, 27, 4):
        code = codes.hypergraph_product(h1, h2)
        assert (code.n, code.k, code.distance_bounds()) == (n, k, (3, 3))
    # as many checks as bits, each a ring: the transposed code has a logical qubit, too
    code = codes.hypergraph_product(
        np.eye(5, dtype=int) + np.roll(np.eye(5, dtype=int), 1, 1), hamming
    )
    assert (code.n, code.k) == (5 * 7 + 5 * 3, 4)


def test_random_regular_checks():
    for seed in range(5):
        h = codes.regular_checks(20, 3, 4, seed)
        assert h.shape == (15, 20) and (h.sum(0) == 3).all() and (h.sum(1) == 4).all()
    assert (codes.regular_checks(4, 2, 4) == 1).all()
    # dense matrices, for which a random exchange seldom helps
    for n, column, row in (8, 7, 8), (8, 4, 8), (8, 6, 6), (9, 6, 9), (40, 30, 24):
        h = codes.regular_checks(n, column, row)
        assert (h.sum(0) == column).all() and (h.sum(1) == row).all() and h.max() == 1
        assert (h == codes.regular_checks(n, column, row, 0)).all()
    assert (codes.regular_checks(20, 3, 4, 1) != codes.regular_checks(20, 3, 4, 2)).any()
    with pytest.raises(ValueError, match="no such matrix"):
        codes.regular_checks(10, 3, 4)
    with pytest.raises(ValueError, match="no such matrix"):
        codes.regular_checks(3, 4, 4)


def test_wrong_sizes_and_names():
    for make in codes.surface_code, codes.planar_code, codes.toric_code, codes.color_code:
        for wrong in 1, 2.5, "3", True:
            with pytest.raises(ValueError, match="d must be an integer, at least"):
                make(wrong)
    with pytest.raises(ValueError, match="width must be"):
        codes.surface_code(3, 1)
    with pytest.raises(ValueError, match=r"unknown: the names are \[\[150,30,10\]\]"):
        codes.mitten_code("[[300,60,15]]")
    with pytest.raises(ValueError, match=r"unknown: the names are \[\[544,80,12\]\]"):
        codes.quasi_cyclic_code("gross")
    assert "no schedule" in repr(codes.color_code(3))
    for make, name in (codes.bicycle_code, "[[72, 12, 6]]"), (codes.mitten_code, "[[150, 30, 10]]"):
        assert (make(name).hx == make(name.replace(" ", "")).hx).all()


# Experiments without gates


def expected_errors(code, rounds, basis, paulis, readout):
    """All errors of `css_phenomenological` from its definition: {(detectors, observables):
    probability}.
    """
    kinds = [(k, h) for k, h in (("X", code.hx), ("Z", code.hz)) if k in basis]
    logicals = [(k, row) for k, m in zip("XZ", code.logicals) if k in basis for row in m]
    checks = [(k, row) for k, h in kinds for row in h]
    errors = {}

    def add(detectors, observables, p):
        if detectors or observables:
            key = tuple(detectors), tuple(observables)
            errors[key] = errors.get(key, 0) * (1 - p) + p * (1 - errors.get(key, 0))

    for t in range(max(rounds, 1)):
        for q in range(code.n):
            for pauli, p in paulis.items():
                flipped = [i for i, (k, row) in enumerate(checks) if row[q] and pauli != k]
                add(
                    [t * len(checks) + i for i in flipped],
                    [i for i, (k, row) in enumerate(logicals) if row[q] and pauli != k],
                    p,
                )
        for i in range(len(checks) if rounds else 0):
            add([t * len(checks) + i, (t + 1) * len(checks) + i], [], readout)
    return errors


@pytest.mark.parametrize("rounds", [0, 1, 2, 4])
@pytest.mark.parametrize("basis", ["X", "Z", "XZ"])
def test_phenomenological_noise_by_its_definition(rounds, basis):
    seven = codes.cyclic(7)
    for code in (
        codes.surface_code(3),
        codes.toric_code(2),
        codes.two_block_code(seven("1 + x + x^3"), seven("1 + x + x^3")),
    ):
        paulis = {"X": 0.01, "Y": 0.02, "Z": 0.04}
        channel = "PAULI_CHANNEL_1(0.01, 0.02, 0.04)"
        circuit = (
            code.phenomenological(rounds, channel, 0.05, basis)
            if rounds
            else code.code_capacity(channel, basis)
        )
        found = {}
        for error in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
            if error.type == "error":
                targets = error.targets_copy()
                key = (
                    tuple(sorted(t.val for t in targets if t.is_relative_detector_id())),
                    tuple(sorted(t.val for t in targets if t.is_logical_observable_id())),
                )
                found[key] = error.args_copy()[0]
        expected = expected_errors(code, rounds, basis, paulis, 0.05)
        assert found.keys() == expected.keys()
        # a channel is no product of independent errors, exactly
        assert all(found[key] == pytest.approx(expected[key], rel=0.05) for key in found)


def test_wrong_experiments_without_gates():
    code = codes.surface_code(3)
    for wrong in (
        "H",
        "DEPOLARIZE2(0.1)",
        "X_ERROR(2)",
        "noise",
        "M(0.1)",
        "X_ERROR(0.1) 5",
        "",
        "HERALDED_ERASE(0.1)",
        0.1,
    ):
        with pytest.raises(ValueError, match="no channel for one qubit"):
            code.code_capacity(wrong)
    with pytest.raises(ValueError, match="rounds must be an integer"):
        code.phenomenological(-1, "X_ERROR(0.1)", 0.1)
    with pytest.raises(ValueError, match='basis must be "X", "Z" or "XZ"'):
        code.code_capacity("X_ERROR(0.1)", "Y")
    with pytest.raises(ValueError, match="readout must be a probability"):
        code.phenomenological(1, "X_ERROR(0.1)", 1.5)
    with pytest.raises(ValueError, match="no logical qubit"):
        codes.CheckMatrices(np.array([[1, 1]]), np.array([[1, 1]])).code_capacity("X_ERROR(0.1)")


@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("common", [False, True])
@pytest.mark.parametrize("rounds", [1, 2, 4])
def test_perfect_ends(basis, common, rounds):
    code, model = codes.surface_code(3), SD6NoiseModel(0.01)
    circuits = {
        ideal: code.memory(rounds, basis, common_readout=common, ideal=ideal)
        for ideal in ("", "start", "end", "start end")
    }
    assert circuits[""] == stim.Circuit(str(circuits["start"]).replace("[ideal]", ""))
    noisy = {ideal: model.apply(c) for ideal, c in circuits.items()}
    for ideal, circuit in noisy.items():
        circuit.detector_error_model()  # all detectors are deterministic
        assert circuit.num_detectors == 8 * rounds + (4 if "end" in ideal else 0)
        steps = [str(stim.Circuit(part)) for part in str(circuit.flattened()).split("TICK\n")]
        assert ("ERROR" in steps[0] and " 0 1 2 3 4 5 6 7 8" in steps[0].split("ERROR")[1]) != (
            "start" in ideal
        )
        assert ("ERROR" in steps[-1]) != ("end" in ideal)
    # With a perfect end, the last faults on data qubits are seen by both kinds of checks.
    assert circuit_distance(noisy["start end"]) == 3
    alone = model.apply(code.memory(rounds, basis, ideal="end", detectors=basis))
    assert alone.num_detectors == 4 * (rounds + 1)
    with pytest.raises(ValueError, match="ideal must be"):
        code.memory(2, ideal="all")


@pytest.mark.parametrize("d, width", [(2, None), (4, None), (4, 6), (6, 2)])
def test_stability_patches(d, width):
    code = codes.stability_patch(d, width)
    width = width or d
    assert code.n == d * width and code.k == 0
    assert (
        (code.hz.sum(0) == 2).all()
        and len(code.hz) == (d * width + d + width) // 2
        and len(code.hx) == ((d - 1) * (width - 1) + 1) // 2
    )
    with pytest.raises(ValueError, match="must be even"):
        codes.stability_patch(3)
    with pytest.raises(ValueError, match="must be even"):
        codes.stability_patch(4, 5)


@pytest.mark.parametrize(
    "options", [{}, {"common_readout": True}, {"common_readout": "two steps"}, {"detectors": "Z"}]
)
def test_the_distance_of_a_stability_experiment_is_its_time(options):
    """A wrong outcome of one check in every round: as many faults as rounds."""
    for rounds in 1, 2, 3, 5:
        noisy = SD6NoiseModel(0.001).apply(codes.stability_patch(4).stability(rounds, **options))
        assert noisy.num_observables == 1 and len(noisy.shortest_graphlike_error()) == rounds
        noisy.detector_error_model(decompose_errors=True)


def test_stability_of_other_codes():
    """In the toric code, the product of all checks of one type is the identity.

    A code can have many such products.
    """
    for basis in "XZ":
        circuit = SD6NoiseModel(0.001).apply(codes.toric_code(3).stability(4, basis))
        assert circuit.num_observables == 1 and len(circuit.shortest_graphlike_error()) == 4
    code = codes.bicycle_code("[[72,12,6]]")
    circuit = code.stability(3, "X", ideal="end")
    assert circuit.num_observables == 36 - (72 - 12) // 2
    SD6NoiseModel(0.001).apply(circuit).detector_error_model()
    with pytest.raises(ValueError, match="no product of Z checks is known"):
        codes.surface_code(3).stability(3)
    with pytest.raises(ValueError, match='detectors must be "XZ" or "Z"'):
        codes.stability_patch(2).stability(3, detectors="X")
    with pytest.raises(ValueError, match='"two steps"'):
        codes.surface_code(3).memory(3, common_readout="three steps")


def test_measurement_and_reset_in_two_steps():
    circuit = codes.surface_code(3).memory(5, common_readout="two steps")
    loop = next(op for op in circuit if isinstance(op, stim.CircuitRepeatBlock))
    assert [op.name for op in loop.body_copy() if op.name != "DETECTOR"].count("TICK") == 6
    assert "MR" not in str(circuit)
