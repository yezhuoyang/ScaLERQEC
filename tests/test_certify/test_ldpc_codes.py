"""The codes of ``families``: the parameters that the sources state, computed again.

The numbers of qubits and of logical qubits are computed for every code. Distances are computed
where it takes seconds: of the classical codes by enumeration, and of some quantum codes by the
search of the cluster route (a lower bound, which is the distance if the search finds an operator)
and by random information sets (an upper bound that does not use the search). The larger distances
are in the report of the measurements, not here.
"""

import numpy as np
import pytest

from scalerqec.certify import cluster, codes
from scalerqec.certify import ldpc_codes as families
from scalerqec.certify.ldpc_codes import EVIDENCE, STATED

SMALL = ["gb48", "gb46", "ga40", "ga64", "hgp98", "gb126", "hgp450"]
"""Codes whose distance the search finds within seconds."""


@pytest.mark.parametrize("name", families.names())
def test_qubits_and_logical_qubits(name):
    code, _ = families.code(name)
    assert families.parameters(code) == (STATED[name].n, STATED[name].k)
    assert len(code.logicals) == STATED[name].k
    assert not (code.HX.astype(int) @ code.HZ.T.astype(int) % 2).any()
    assert not (code.HX.astype(int) @ code.logicals.T.astype(int) % 2).any()
    # the logical operators are independent of each other and of the checks of type Z
    assert (
        families.rank(np.vstack([code.HZ, code.logicals]))
        == families.rank(code.HZ) + STATED[name].k
    )


def test_every_code_has_a_source_entry_and_evidence():
    families.register()
    assert set(families.names()) | set(codes.BICYCLE) == set(STATED)
    assert set(families.names()) | {"bb288"} == set(EVIDENCE)
    for name, stated in STATED.items():
        assert stated.least <= stated.most
        if name in EVIDENCE:
            # what was found here does not contradict the source, and an operator of the least size
            # is an upper bound
            found = EVIDENCE[name]
            assert found.least <= found.most <= stated.most and stated.least <= found.most
            assert (found.operators > 0) <= (
                found.least == found.most
            ) and found.least <= found.size + 2


def rank_of_integers(matrix):
    """The rank over the field with two elements, by another program than ``families.rank``: rows
    are integers.
    """
    lead = {}
    for row in matrix:
        x = int("".join(map(str, row.tolist())), 2)
        while x and x.bit_length() in lead:
            x ^= lead[x.bit_length()]
        if x:
            lead[x.bit_length()] = x
    return len(lead)


@pytest.mark.parametrize("name", STATED)
def test_logical_qubits_by_another_elimination(name):
    code, _ = families.code(name)
    assert (
        code.HX.shape[1] - rank_of_integers(code.HX) - rank_of_integers(code.HZ) == STATED[name].k
    )


def degree_of_gcd(*polynomials):
    """The degree of the greatest common divisor of polynomials over the field with two elements,
    given as bits of integers.
    """
    a = 0
    for b in polynomials:
        while b:
            while a.bit_length() >= b.bit_length():
                a ^= b << (a.bit_length() - b.bit_length())
            a, b = b, a
    return a.bit_length() - 1


@pytest.mark.parametrize("name", families.BICYCLES)
def test_generalized_bicycles_by_the_formula_of_the_source(name):
    """Panteleev and Kalachev, proposition 1: ``k = 2 deg gcd(a(x), b(x), x^l - 1)``. No matrix is
    involved.
    """
    order, a, b = families.BICYCLES[name]
    bits = [sum(1 << e for e in polynomial) for polynomial in (a, b, (0, order))]
    assert STATED[name][:2] == (2 * order, 2 * degree_of_gcd(*bits))


def test_more_published_products():
    """Parameters of other published codes from the same functions."""
    # surface codes are products of repetition codes: [[d^2 + (d - 1)^2, 1, d]]; toric codes are
    # those of closed ones
    for d in (3, 5):
        surface = families.hypergraph_product(
            np.eye(d - 1, d, dtype=np.uint8) + np.eye(d - 1, d, 1, dtype=np.uint8)
        )
        assert families.parameters(surface) == (d * d + (d - 1) ** 2, 1)
        assert families.searched_distance(surface, d)[0] == d
        toric = families.hypergraph_product(families.circulant(d, (0, 1)))
        assert families.parameters(toric) == (2 * d * d, 2)
        assert families.searched_distance(toric, d)[0] == d
    # code C1 of Panteleev and Kalachev, [[7938, 578, 16]], from the classical cyclic code
    H = families.circulant(63, (0, 3, 34, 41, 57))
    k = 63 - families.rank(H)
    assert (2 * 63**2, 2 * k * k, families.classical_distance(H)) == (7938, 578, 16)
    # code B3 of Panteleev and Kalachev, [[1270, 28]]
    A = [
        [(0,), (), (51,), (52,), ()],
        [(), (0,), (), (111,), (20,)],
        [(0,), (), (98,), (), (122,)],
        [(0,), (80,), (), (119,), ()],
        [(), (0,), (5,), (), (106,)],
    ]
    assert families.parameters(families.generalized_product(127, A, (0, 1, 7))) == (1270, 28)


@pytest.mark.parametrize("length, k", [(2, 6), (3, 2), (4, 14), (5, 2)])
def test_cubic_code_at_other_lengths(length, k):
    """Haah, arXiv:1101.1962: ``k = 4 L - 2`` if the length is a power of two, and 2 for these odd
    lengths.
    """
    assert families.parameters(families.cubic(length, *families.CUBIC["haah1024"][1:])) == (
        2 * length**3,
        k,
    )


@pytest.mark.parametrize("name", ["bb72", "bb144", "bb288", "bb360", "bb756"])
def test_bivariate_bicycles_as_group_codes(name):
    """The same matrices from another function: the product of the two cyclic groups with ``x = s``
    and ``y = r``.
    """
    code, _ = families.code(name)
    order_x, order_y, a, b = codes.BICYCLE[name]
    families.GROUPS["test"] = ("abelian", order_x, order_y)
    try:
        other = families.group_algebra("test", a, b)
    finally:
        del families.GROUPS["test"]
    assert (other.HX == code.HX).all() and (other.HZ == code.HZ).all()


@pytest.mark.parametrize("name", STATED)
def test_phase_flips_are_bit_flips_in_another_order(name):
    code, _ = families.code(name)
    order = families.exchange(name)
    if order is None:
        assert name in families.TWO_SIDED
        return
    assert sorted(order.tolist()) == list(range(code.HX.shape[1]))
    assert sorted(row.tobytes() for row in code.HX[:, order]) == sorted(
        row.tobytes() for row in code.HZ
    )


@pytest.mark.parametrize("name", families.LIGHT)
def test_light_operators(name):
    """An operator on so few qubits is an upper bound for the distance; this does not use any
    search.
    """
    code, _ = families.code(name)
    qubits = families.LIGHT[name]
    assert len(set(qubits)) == EVIDENCE[name].most and families.is_logical(code, qubits)
    word = np.zeros((1, code.HX.shape[1]), dtype=np.uint8)
    word[0, list(qubits)] = 1
    # it is not a product of checks
    assert families.rank(np.vstack([code.HX, word])) == families.rank(code.HX) + 1


@pytest.mark.parametrize("name", EVIDENCE)
def test_rounding_up_to_an_even_distance(name):
    """Where no operator was found, the stated lower bound is the size of the search plus one, or
    plus two if all are even.
    """
    found = EVIDENCE[name]
    if found.size and not found.operators:
        assert found.least == found.size + (2 if families.only_even(families.code(name)[0]) else 1)


@pytest.mark.parametrize(
    "name, trials", [("gb180", 40), ("ga72b", 30), ("ga96b", 30), ("lp544", 10), ("lp714", 10)]
)
def test_upper_bounds_by_information_sets(name, trials):
    upper, word = families.light_logical(families.code(name)[0], trials, seed=1)
    assert families.is_logical(families.code(name)[0], np.flatnonzero(word))
    assert EVIDENCE[name].most <= upper <= EVIDENCE[name].most + 2


def test_the_table(capsys):
    assert families.main(["gb48", "lp1020", "--states", "10000"]) == 0
    text = capsys.readouterr().out
    assert "gb48      [[48, 6]]" in text and "search repeated: the same" in text
    assert "at least 16" not in text and "lp1020    [[1020, 136]]" in text


@pytest.mark.parametrize("name", families.GROUPS)
def test_groups(name):
    assert families.is_group(name)


def test_groups_are_the_ones_of_the_source():
    """Orders of elements and commutativity tell the semidirect products from the direct ones."""
    for name, abelian in (
        ("C36", True),
        ("C14xC2", True),
        ("D16", False),
        ("C9:C4", False),
        ("C3:C16", False),
        ("C5:C8", False),
    ):
        _, times, number = families.group_product(name)
        r, s = number((0, 1)), number((1, 0))
        assert (times(r, s) == times(s, r)) == abelian
    _, times, number = families.group_product("C3:C16")
    r, s = number((0, 1)), number((1, 0))
    r_inverse = number((0, 15))
    assert times(times(r_inverse, s), r) == number((2, 0))  # r^-1 s r = s^-1
    _, times, number = families.group_product("C12:C4")
    r, s = number((0, 1)), number((1, 0))
    assert times(times(number((3, 0)), r), s) == number((0, 11))  # s^-1 r s = r^-1


@pytest.mark.parametrize(
    "name, bits, k, d",
    [("hgp625", 20, 5, 8), ("hgp900", 24, 6, 10), ("hgp1225", 28, 7, 10), ("hgp1600", 32, 8, 10)],
)
def test_regular_codes(name, bits, k, d):
    H = families.classical(name)
    assert H.shape == (bits * 3 // 4, bits)
    assert (H.sum(0) == 3).all() and (H.sum(1) == 4).all()
    shared = H.astype(int) @ H.T.astype(int)
    np.fill_diagonal(shared, 0)
    assert shared.max() == 1  # no cycle of length four
    # so the transposed code has no words, and the product has k^2 logical qubits
    assert families.rank(H) == H.shape[0]
    assert bits - families.rank(H) == k
    assert families.classical_distance(H) == d
    assert STATED[name] == (bits**2 + H.shape[0] ** 2, k * k, d, d)


@pytest.mark.parametrize("name, k, d", [("hgp98", 3, 4), ("hgp450", 4, 8), ("hgp1922", 5, 16)])
def test_cyclic_codes(name, k, d):
    H = families.classical(name)
    n = H.shape[1]
    assert n - families.rank(H) == k
    assert families.classical_distance(H) == d
    # the transposed code of a circulant is the code of the reversed polynomial
    assert families.classical_distance(H.T) == d
    assert STATED[name] == (2 * n * n, 2 * k * k, d, d)


def test_regular_code_generator_is_reproducible():
    H = families.regular_code(20, 15, 3, 4, 70)
    assert H is not None and (H == families.classical("hgp625")).all()


def test_lifted_product_is_the_product_of_the_source():
    """Equation (4) of Xu et al. with both matrices equal, written out for the binary matrices."""
    order, exponents = families.LIFTED["lp544"]
    B = families.lift(order, [[(e,) for e in row] for row in exponents])
    r, c = len(exponents), len(exponents[0])
    assert B.shape == (r * order, c * order)

    def kron(blocks_left, blocks_right, left_is_ring):
        """The Kronecker product of a matrix of circulant blocks with an identity, in the order
        (outer index, inner index, shift).
        """
        if left_is_ring:  # M (x) 1_size
            M, size = blocks_left, blocks_right
            rows, columns = M.shape[0] // order, M.shape[1] // order
            out = np.zeros((rows * size * order, columns * size * order), dtype=np.uint8)
            for i in range(rows):
                for j in range(columns):
                    for t in range(size):
                        out[
                            (i * size + t) * order : (i * size + t + 1) * order,
                            (j * size + t) * order : (j * size + t + 1) * order,
                        ] = M[i * order : (i + 1) * order, j * order : (j + 1) * order]
            return out
        size, M = blocks_left, blocks_right  # 1_size (x) M
        return np.kron(np.eye(size, dtype=np.uint8), M)

    HX = np.hstack([kron(B, c, True), kron(r, B.T, False)])
    HZ = np.hstack([kron(c, B, False), kron(B.T, r, True)])
    code, _ = families.code("lp544")
    assert (HX == code.HX).all() and (HZ == code.HZ).all()


@pytest.mark.parametrize("name", SMALL)
def test_distance_by_search_and_by_information_sets(name):
    code, _ = families.code(name)
    for side in (code, families.dual(code)):
        found = families.searched_distance(side, STATED[name].most, 200_000)
        assert found is not None
        d, count = found
        assert d == STATED[name].most and count > 0
        upper, word = families.light_logical(side, 30, seed=1)
        assert upper >= d
        assert (
            not (side.HZ.astype(int) @ word % 2).any()
            and (side.logicals.astype(int) @ word % 2).any()
        )
        if name != "gb126":  # 28 logical qubits and 126 qubits: thirty trials do not always reach 8
            assert upper == d


def test_bicycle_codes_are_registered():
    families.register()
    assert codes.BICYCLE["bb756"][0:2] == (21, 18)
    circuit = codes.capacity(*families.code("bb360")[0], 1e-3)
    assert cluster.cluster_graph(circuit).observables == 12
