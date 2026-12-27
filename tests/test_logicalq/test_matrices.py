"""Codes whose checks are the rows of matrices, and hypergraph products. Nothing here needs Lean."""

import itertools

import numpy as np
import pytest

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.logicalq import _algebra, _product, code, product
from scalerqec.logicalq._matrices import Table
from scalerqec.logicalq._syntax import parse

from .test_codes import lightest

HAMMING = [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]]
RING = [[1, 1, 0], [0, 1, 1], [1, 0, 1]]
PATH = [[1, 1, 0], [0, 1, 1]]
WRITTEN = """code Mine ⊨ ⟦30, 4, 3⟧, weight ≤ 6, CSS ≔
  ⟨X: [h ⊗ 1[7] | 1[3] ⊗ gᵀ], Z: [1[3] ⊗ g | hᵀ ⊗ 1[3]]⟩
  where h = [110, 011, 101],
        g = [1010101, 0110011, 0001111]"""


def array(t):
    return np.array([[r >> j & 1 for j in range(t.cols)] for r in t.rows]).reshape(t.shape)


def random_matrix(rng, most=5):
    return rng.integers(0, 2, rng.integers(1, most, 2))


def test_the_signs_mean_what_they_mean_in_numpy():
    rng = np.random.default_rng(1)
    for _ in range(50):
        a, b = random_matrix(rng), random_matrix(rng)
        c, d = rng.integers(0, 2, a.shape), rng.integers(0, 2, (len(a), 3))
        A, B, C, D = map(Table.of, (a, b, c, d))
        assert (array(A) == a).all() and A.shape == a.shape
        assert (array(A.turned) == a.T).all()
        assert (array(A.kron(B)) == np.kron(a, b)).all()
        assert (array(A.plus(C)) == (a + c) % 2).all()
        assert (array(A.beside(D)) == np.hstack([a, d])).all()
        assert (array(A.turned.times(D)) == a.T @ d % 2).all()
        n = int(rng.integers(6))
        assert (
            array(D.times(D.turned).power(n)) == np.linalg.matrix_power(d @ d.T % 2, n) % 2
        ).all()
    assert (array(Table.one(4)) == np.eye(4)).all()
    assert (array(Table.shift(4)) == np.roll(np.eye(4), 1, axis=1)).all()
    with pytest.raises(ValueError, match="rows of the same length, with 0 and 1"):
        Table.of([[0, 1], [2, 0]])


def test_the_text_of_a_product():
    """It has the two matrices, and it says what can be promised. The same text can be written by hand."""
    mine = product(RING, np.array(HAMMING), "Mine")
    assert str(mine.definition) == WRITTEN and code(WRITTEN).sheet == mine.sheet
    assert mine.program == WRITTEN.split("≔\n")[1].replace("\n  ", "\n").strip()
    assert "every row of [h ⊗ 1[7] | 1[3] ⊗ gᵀ] is a product of X" in mine.review
    # one name if both are the same
    assert "where h = [110, 011, 101]" in str(product(RING, RING).definition)
    assert "g" not in str(product(RING, RING).definition.where)


def test_polynomials_are_those_of_the_circuits():
    """The rows are the ones of codes.bicycle_code, one by one, for the codes of Bravyi et al. (2024)."""
    for (l, m, a, b), size in [
        ((6, 6, "x³ + y + y²", "y³ + x + x²"), (72, 12, 6)),
        ((15, 3, "x⁹ + y + y²", "1 + x² + x⁷"), (90, 8, 10)),
        ((12, 6, "x³ + y + y²", "y³ + x + x²"), (144, 12, 12)),
    ]:
        n, k, d = size
        text = f"""code Bicycle ⊨ ⟦{n}, {k}, {d}⟧, weight ≤ 6, degree ≤ 6, CSS ≔
          ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩ where x, y ∈ ℤ[{l}] × ℤ[{m}], a = {a}, b = {b}"""
        new, old = code(text), codes.bicycle_code(f"[[{n},{k},{d}]]")
        assert (array(new.matrices["X"]) == old.hx).all()
        assert (array(new.matrices["Z"]) == old.hz).all()
        assert not new.proof.gap and "C-branch" in new.proof.text


def test_matrices_in_rows_and_columns():
    """A lifted product (arXiv:2012.04068) over ℤ₃₀, with the matrices of arXiv:2308.08648, as in codes.quasi_cyclic_code."""
    made = code("""code Quasi ⊨ ⟦1020, 0⟧, weight ≤ 8, CSS ≔ ⟨X: [a | 1[3] ⊗ c], Z: [1[5] ⊗ b | d]⟩
      where x ∈ ℤ₃₀, y = xᵀ, e = 1[5] ⊗ 1, u = 1[5] ⊗ y, f = 1[3] ⊗ 1, v = 1[3] ⊗ x,
            a = [e | e | e | e | e, e | u² | u¹⁴ | u²⁴ | u²⁵, e | u¹⁶ | u¹¹ | u¹⁴ | u¹³],
            b = [1 | 1 | 1 | 1 | 1, 1 | y² | y¹⁴ | y²⁴ | y²⁵, 1 | y¹⁶ | y¹¹ | y¹⁴ | y¹³], c = bᵀ,
            d = [f | f | f, f | v² | v¹⁶, f | v¹⁴ | v¹¹, f | v²⁴ | v¹⁴, f | v²⁵ | v¹³]""")
    old = codes.quasi_cyclic_code("[[1020,136,20]]")
    assert (array(made.matrices["X"]) == old.hx).all()
    assert (array(made.matrices["Z"]) == old.hz).all()
    with pytest.raises(
        LanguageError,
        match="they do not fit: a has 1 row and 2 columns and b has 1 row and 3 columns",
    ):
        _ = code("code A ⊨ ⟦2, 0⟧ ≔ ⟨X: [a, b]⟩ where a = [11], b = [111]").matrices


def test_the_generators_commute_and_have_their_order():
    x, y, z = (Table.generator((4, 3, 2), i) for i in range(3))
    assert x.times(y) == y.times(x) and x.times(z) == z.times(x) and y.times(z) == z.times(y)
    one = Table.one(24)
    assert x.power(4) == y.power(3) == z.power(2) == one
    assert len({x.power(i).times(y.power(j)).rows for i in range(4) for j in range(3)}) == 12
    assert x.turned.times(x) == one


def test_products_are_those_of_the_circuits():
    rng = np.random.default_rng(2)
    for _ in range(20):
        a, b = random_matrix(rng), random_matrix(rng)
        old, new = codes.hypergraph_product(a, b), product(a, b)
        rows = [("X", r) for r in old.hx] + [("Z", r) for r in old.hz]
        found = [
            ("Z" if letter else "X", np.array([w >> q & 1 for q in range(old.hx.shape[1])]))
            for letter, w in [
                (0, p.x) if i < len(old.hx) else (1, p.z) for i, p in enumerate(new.sheet.checks)
            ]
        ]
        assert len(rows) == len(found)
        assert all(k == l and (r == s).all() for (k, r), (l, s) in zip(rows, found))
        assert not new.sheet.wrong


def test_the_words_of_a_classical_code():
    rng = np.random.default_rng(3)
    for _ in range(100):
        h = random_matrix(rng, 7)
        table, found = Table.of(h), _product.words(Table.of(h))
        every = [v for v in itertools.product((0, 1), repeat=table.cols) if not (h @ v % 2).any()]
        assert len(every) == 2 ** len(found.words)
        assert found.least == min((sum(v) for v in every if any(v)), default=0)
        for q, rows in enumerate(found.sums):  # what the rule C-word compares
            of_rows = [r for i, r in enumerate(table.rows) if rows >> i & 1]
            total = np.bitwise_xor.reduce([0, *of_rows])
            assert total == 1 << q ^ sum(1 << p for w, p in found.words if w >> q & 1)


def test_the_distance_is_the_promised_one():
    """Compared with the definition: all errors."""
    rng, both = np.random.default_rng(4), 0
    for a, b in [(RING, PATH), (PATH, PATH), *(2 * [random_matrix(rng, 4)] for _ in range(30))]:
        c = product(a, b)
        assert not c.proof.gap or not c.sheet.k
        ends = {x.sign: x.value for x in c.claims if x.what == "distance"}
        if c.sheet.k and c.sheet.n <= 13:
            d = lightest(c.sheet)
            assert ends["≥"] <= d <= ends["≤"]
            both += ends["≥"] == ends["≤"]
            light = next(_product.operators(*map(Table.of, (a, b))))
            assert _algebra.weight(light) == ends["≤"]
    assert both > 5


def test_two_ends_of_the_distance():
    """hᵀ has a word on one bit, but it does not become a logical operator, because gᵀ has no word but 0."""
    c = product([[1, 1, 0], [0, 1, 1], [0, 0, 0]], PATH)
    assert "⟦15, 1⟧, distance ≥ 1, distance ≤ 3" in c.spec and lightest(c.sheet) == 3
    assert "C-product" in c.proof.text and "OPEN" not in c.review
    # the search knows more than the theorem about products
    more = code(str(c.definition).replace("distance ≥ 1", "distance ≥ 3"))
    assert not more.proof.gap and "C-product" not in more.proof.text


def test_a_product_has_no_larger_distance():
    wrong = code(WRITTEN.replace("⟦30, 4, 3⟧", "⟦30, 4, 4⟧"))
    assert "is on 3 qubits, no check sees it, and it changes a logical qubit" in wrong.proof.gap


def test_the_text_for_lean():
    lean = product(RING, HAMMING).proof.lean
    assert "import LogicalQ.library.Hypergraph" in lean
    assert "def Given.h : Table := (⟨3, [0x3, 0x6, 0x5]⟩ : Table)" in lean
    # the matrices stand there as in the text, and Lean multiplies them
    assert (
        "def rowsX : Table := ((Given.h.kron (Table.one (7))).beside "
        "((Table.one (3)).kron (Given.g.turned)))"
    ) in lean
    # the code has these checks, and people get them written out
    assert "def code : Code 30 4 := (Sheet.of (listed.withRows rowsX rowsZ 30) 4 [" in lean
    assert "theorem rows_right : listed.withRows rowsX rowsZ 30 = rows.words :=" in lean
    assert "theorem given : code.Rows rowsX rowsZ :=" in lean
    # other matrices need no theorem about products
    other = code(
        "code Pair (n : ℕ) ⊨ ⟦n, 0⟧ ≔ ⟨X: [11], Z: a + b⟩ where a = [10], b = [[0] | 1[n − 1]]"
    )
    text = other(2).proof.lean
    assert "import LogicalQ.TableProof" in text and "def Given.n : ℕ := 2" in text
    assert "(Given.a.plus Given.b)" in text and "(Table.one (Given.n - 1))" in text
    assert other(2).sheet.checks == code("code P ⊨ ⟦2, 0⟧ ≔ ⟨XX, ZZ⟩").sheet.checks


@pytest.mark.parametrize(
    "checks, message",
    [
        ("⟨X: a⟩", "no matrix a is known here: write where a = …"),
        ("⟨X: a⟩ where a = b, b = [111]", "no matrix b is known here"),
        ("⟨X: a⟩ where a = [111], a = [110]", "a has a meaning already"),
        ("⟨X: a⟩ where a = [111, 10]", "the rows of [111, 10] have different lengths"),
        ("⟨X: [111] + [11]⟩", "[111] has 1 row and 3 columns and [11] has 1 row and 2 columns"),
        ("⟨X: [[1] | 1[2]]⟩", "[1] has 1 row and 1 column and 1[2] has 2 rows and 2 columns"),
        ("⟨X: [11]⟩", "n is 3, and the matrix for X has 2 columns"),
        ("⟨X: 1[2 − 3]⟩", "1[-1] is no matrix"),
        ("⟨X: 1⟩", "1 needs its number of rows here: 1[n]"),
        ("⟨X: [110]²⟩", "[110]² needs as many rows as columns: [110] has 1 row and 3 columns"),
        ("⟨X: 1[3]^(1 − 2)⟩", "a power is a number from 0 to 10000"),
        ("⟨X: a·a⟩ where a = [110]", "a has 1 row and 3 columns and a has 1 row and 3 columns"),
        ("⟨X: x⟩ where x, y ∈ ℤ₃", "one name for each cyclic group, and one group"),
        ("⟨X: x⟩ where x, x ∈ ℤ₃ × ℤ₁", "one name for each cyclic group, and one group"),
        ("⟨X: x⟩ where x ∈ ℤ₃, y ∈ ℤ₂", "one name for each cyclic group, and one group"),
        ("⟨X: x⟩ where x ∈ ℤ₀", "a group has at least one element"),
        ("⟨X: x⟩ where x ∈ ℤ₃, x = [110]", "x has a meaning already"),
    ],
)
def test_mistakes_in_matrices(checks, message):
    with pytest.raises(LanguageError) as error:
        _ = code(f"code A ⊨ ⟦3, 1⟧ ≔ {checks}").sheet
    assert message in str(error.value)


def test_a_matrix_can_be_very_wide():
    row = "10" * 30
    (tree,) = parse(f"code A ⊨ ⟦60, 59⟧ ≔ ⟨X: [{row}]⟩")
    assert tree.checks[0].of.rows == (row,)
