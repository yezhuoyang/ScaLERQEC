"""Finite groups and their algebra over GF(2), against permutations, matrices and the definitions."""

import pickle
from itertools import permutations

import numpy as np
import pytest

from scalerqec.QEC.groups import (
    Group,
    all_words,
    alternating,
    cyclic,
    dihedral,
    direct_product,
    permutation_group,
    semidirect,
    symmetric,
)

GROUPS = {
    "trivial": lambda: cyclic(1),
    "C7": lambda: cyclic(7),
    "C4 x C6": lambda: direct_product(cyclic(4), cyclic(6, "y")),
    "D5": lambda: dihedral(5),
    "C5 x S3": lambda: direct_product(cyclic(5), symmetric(3)),
    "C9 : C12": lambda: semidirect(cyclic(9, "c"), cyclic(12, "y"), 5),
    "A4": lambda: alternating(4),
    "S4": lambda: symmetric(4),
}


@pytest.fixture(params=GROUPS, scope="module")
def group(request):
    return GROUPS[request.param]()


def some_sums(group, count=6):
    rng = np.random.default_rng(7)
    return [
        group(
            rng.choice(
                group.order, size=rng.integers(0, min(5, group.order) + 1), replace=False
            ).tolist()
        )
        for _ in range(count)
    ]


def test_orders():
    assert [GROUPS[name]().order for name in GROUPS] == [1, 7, 24, 10, 30, 108, 12, 24]
    assert [name for name in GROUPS if GROUPS[name]().is_abelian] == ["trivial", "C7", "C4 x C6"]


def test_the_matrices_represent_the_algebra(group):
    """left(a b) = left(a) left(b), the same for right; both turn + into + and star into the
    transposed matrix.
    """
    sums = some_sums(group)
    for a in sums:
        for b in sums:
            assert ((a * b).left() == a.left() @ b.left() % 2).all()
            assert ((a * b).right() == a.right() @ b.right() % 2).all()
            assert ((a + b).left() == a.left() ^ b.left()).all()
        assert (a.star.left() == a.left().T).all() and (a.star.right() == a.right().T).all()


def test_left_commutes_with_right(group):
    """The property that all lifted products rest on."""
    for a in some_sums(group):
        for b in some_sums(group):
            assert (a.left() @ b.right() % 2 == b.right() @ a.left() % 2).all()


def test_the_matrices_are_those_of_the_paper(group):
    """arXiv:2607.28795, definition of the regular representations: L(a)[y, x] = a(y x^-1) and
    R(a)[y, x] = a(y^-1 x).
    """
    a = some_sums(group)[-1]
    for y in range(group.order):
        for x in range(0, group.order, 5):
            gy, gx = group.element(y), group.element(x)
            assert a.left()[y, x] == ((gy * gx**-1).terms[0] in a.terms)
            assert a.right()[y, x] == ((gy**-1 * gx).terms[0] in a.terms)


def test_text_and_symbols_mean_the_same():
    G = semidirect(cyclic(9, "c"), cyclic(12, "y"), 5)
    c, y = G.generators
    assert y * c * y**-1 == c**5 and c**9 == 1 and y**12 == 1
    assert (
        G("c^8 + y^7") == c**8 + y**7 and G("c^2*y + 1") == c**2 * y + 1 and G("y c y^-1") == c**5
    )
    assert G("0") == 0 == c + c and G("1 + 1") == 0 and G(1) == G.one == 1 and G([0, 3]) == 1 + y**3
    assert len(c + y + c) == 1 and {str(g) for g in 1 + c**2 * y} == {"1", "c^2 y"}
    for g in range(G.order):
        assert G(str(G.element(g))) == G.element(g)


def test_symmetric_and_alternating_groups_are_the_permutations():
    p = {"r": [1, 2, 3, 0], "s": [1, 0, 2, 3]}
    assert {len(symmetric(n).words) for n in (1, 2, 3, 4)} == {1, 2, 6, 24}
    G = permutation_group(p)
    r, s = G.generators
    # r s applies s first: 0 -> 1 -> 2
    as_permutation = {G.one: (0, 1, 2, 3)}
    for g, word in G.words.items():
        image = list(range(4))
        for name in reversed(word):
            image = [p[name][i] for i in image]
        as_permutation[G.element(g)] = tuple(image)
    assert set(as_permutation.values()) == set(permutations(range(4)))
    assert as_permutation[r * s][0] == 2
    even = [
        q
        for q in permutations(range(4))
        if sum(q[i] > q[j] for i in range(4) for j in range(i + 1, 4)) % 2 == 0
    ]
    assert alternating(4).order == len(even) == 12


def test_dihedral():
    r, s = dihedral(5).generators
    assert r**5 == s**2 == 1 and s * r * s == r**-1 and r * s != s * r


def test_names_of_products():
    assert [*direct_product(cyclic(2), cyclic(3)).names] == ["x1", "x2"]
    assert [*direct_product(cyclic(2), cyclic(3), cyclic(5)).names] == ["x1", "x2", "x3"]
    G = direct_product(cyclic(2), cyclic(3, "y"))
    assert G("x y^2").terms == (1 * 3 + 2,)


def test_words_in_the_order_of_gap():
    """What GAP 4 prints for Elements(SmallGroup(6, 1)) and Elements(SmallGroup(8, 3))."""
    assert all_words([2, 3]) == [(0, 0), (1, 0), (0, 1), (1, 1), (0, 2), (1, 2)]
    assert all_words([2, 2, 2]) == [
        (0, 0, 0),
        (1, 0, 0),
        (0, 1, 0),
        (0, 0, 1),
        (1, 1, 0),
        (1, 0, 1),
        (0, 1, 1),
        (1, 1, 1),
    ]


def test_pickle():
    G = dihedral(4)
    again = pickle.loads(pickle.dumps(G))
    assert (again.table == G.table).all() and again.names == G.names


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: Group([[0, 1], [1, 1]], {"x": 1}), "exactly once"),
        (lambda: Group([[1, 0], [0, 1]], {"x": 1}), "identity"),
        (lambda: Group([[0, 1, 2]], {}), "square"),
        (lambda: Group([[0.0]], {}), "square"),
        (lambda: Group(cyclic(6).table, {"x": 2}), "generate only 3 of 6"),
        (lambda: Group(cyclic(6).table, {"x^2": 1}), "name of a generator"),
        # a Latin square with an identity that is no group: the smallest such loop has 5 elements
        (
            lambda: Group(
                [
                    [0, 1, 2, 3, 4],
                    [1, 0, 3, 4, 2],
                    [2, 4, 0, 1, 3],
                    [3, 2, 4, 0, 1],
                    [4, 3, 1, 2, 0],
                ],
                {"x": 1, "y": 2},
            ),
            "not associative",
        ),
        (lambda: cyclic(0), "positive integer"),
        (direct_product, "at least one"),
        (lambda: alternating(2), "at least 3"),
        (lambda: semidirect(cyclic(9), cyclic(4, "y"), 5), "order 4"),
        (lambda: semidirect(cyclic(9), cyclic(6, "y"), 3), "not an automorphism"),
        (lambda: semidirect(cyclic(9), symmetric(3), 5), "must be cyclic"),
        (lambda: semidirect(cyclic(9), cyclic(6, "y"), lambda a: a + 1), "single group element"),
        (lambda: permutation_group({"a": [0, 2]}), "permutation"),
        (lambda: cyclic(5)("x^2 + z"), "cannot read the term 'z'"),
        (lambda: cyclic(5)(2), "only numbers"),
        (lambda: cyclic(5)(cyclic(5).one), "another group"),
        (lambda: cyclic(5).one + cyclic(5).one, "different groups"),
        (lambda: cyclic(5)("1 + x") ** -1, "is a sum"),
        (lambda: cyclic(5).element(5), "numbers 0 to 4"),
    ],
)
def test_refusals(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_wrong_operands():
    (x,) = cyclic(5).generators
    for wrong in (lambda: x + "1", lambda: "1" * x, lambda: x * 0.5, lambda: x**0.5):
        with pytest.raises(TypeError):
            wrong()
    assert (
        x != "x"
        and hash(x) == hash(x * 1)
        and repr(x**2 + 1) == "1 + x^2"
        and "order 5" in repr(x.group)
    )
