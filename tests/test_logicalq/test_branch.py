"""The search for a smallest error that no check sees. Nothing here needs Lean."""

import random

import pytest

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.logicalq import _algebra, _branch, code, library
from scalerqec.logicalq._algebra import Word
from scalerqec.QEC import ldpc

from .test_codes import code_of, lightest, random_code


def search(sheet, d):
    return _branch.branches(sheet.n, d, sheet.S, [*sheet.X, *sheet.Z])


def is_an_error(e, sheet, d):
    """No check sees it, it changes a logical qubit, and it is on fewer than d qubits."""
    assert isinstance(e, Word) and _algebra.weight(e) < d
    assert all(e.commutes(s) for s in sheet.S)
    assert not all(e.commutes(p) for p in (*sheet.X, *sheet.Z))


def test_the_distance_of_random_codes():
    """A certificate is found exactly if the claim is true. Compared with all errors, one by one."""
    rng, seen = random.Random(6), []
    while len(seen) < 40:
        n = rng.randrange(4, 9)
        k = rng.randrange(1, 3)
        sheet = code_of(n, k, random_code(rng, n, k, css=True))
        if not any(s.x for s in sheet.S) or not any(s.z for s in sheet.S):
            assert search(sheet, 2) is None  # there is nothing to search for one kind of errors
            continue
        d = lightest(sheet)
        seen.append(d)
        for claim in range(2, n + 1):
            found = search(sheet, claim)
            if claim <= d:
                assert isinstance(found, _branch.Branches) and found.d == claim
            else:
                is_an_error(found, sheet, claim)
    assert set(seen) >= {1, 2}


BICYCLE = {
    (72, 12, 6): "x, y ∈ ℤ₆ × ℤ₆, a = x³ + y + y², b = y³ + x + x²",
    (90, 8, 10): "x, y ∈ ℤ₁₅ × ℤ₃, a = x⁹ + y + y², b = 1 + x² + x⁷",
    (108, 8, 10): "x, y ∈ ℤ₉ × ℤ₆, a = x³ + y + y², b = y³ + x + x²",
    (144, 12, 12): "x, y ∈ ℤ₁₂ × ℤ₆, a = x³ + y + y², b = y³ + x + x²",
}


def bicycle(size):
    n, k, d = size
    return code(
        f"code Bicycle ⊨ ⟦{n}, {k}, {d}⟧ ≔ ⟨X: [a | b], Z: [bᵀ | aᵀ]⟩ where {BICYCLE[size]}"
    )


@pytest.mark.parametrize("size", BICYCLE)
def test_bicycle_codes_have_the_distance_of_the_paper(size):
    """Both ends: no error on fewer qubits, and one on d qubits (Bravyi et al. 2024, table 3)."""
    c = bicycle(size)
    assert not c.proof.gap
    assert isinstance(c.proof.evidence, _branch.Branches)
    assert _algebra.weight(c.proof.lightest) == size[2]
    # the shifts leave two orbits, and Z errors are X errors on other places
    assert len(c.proof.evidence.x.starts) == 2 and not isinstance(c.proof.evidence.z, _branch.Kind)
    assert "The code has symmetries, so 2 of the qubits are enough" in str(c.proof.evidence)


def test_the_symmetries_are_symmetries():
    """A move gives another place to each qubit, and a check becomes a product of checks."""
    c = bicycle((72, 12, 6))
    sheet, x = c.sheet, c.proof.evidence.x
    group = _algebra.Group(72, sheet.S)
    assert len(x.moves) == 2
    for move in x.moves:
        assert sorted(move.there) == list(range(72))
        assert all(move.back[move.there[q]] == q for q in range(72))
        for s in sheet.S:
            z = sum(1 << move.there[q] for q in range(72) if s.z >> q & 1)
            assert group._reduced(Word(0, 0, z))[0] == 0
    first = [q for q, _ in x.starts]
    assert [x.orbit[q] for q in first] == [0, 1]
    assert all(x.orbit[q] == x.orbit[move.there[q]] for q in range(72) for move in x.moves)


def test_a_symmetry_of_the_x_checks_alone_is_none():
    """Exchanging the qubits 0 and 1, and 2 and 3, keeps the X check, but not the Z checks: Z on qubit 2 is a product of
    checks, and Z on qubit 3 is a logical operator. It must not be missed.
    """
    c = code("code Four ⊨ ⟦4, 1⟧ ≔ ⟨XXII, ZZZZ, ZZIZ⟩")
    assert not c.sheet.wrong and lightest(c.sheet) == 1
    is_an_error(search(c.sheet, 2), c.sheet, 2)


@pytest.mark.parametrize("d, places", [(3, 100), (5, 400), (7, 4_000), (9, 40_000)])
def test_color_codes(d, places):
    old = codes.color_code(d)
    c = code(f"⟦{old.n}, 1, {d}⟧, CSS, weight ≤ 6")(lambda: old)
    sheet = c.sheet
    found = search(sheet, d)
    assert isinstance(found, _branch.Branches) and found.places < places
    is_an_error(search(sheet, d + 1), sheet, d + 1)
    assert not c.proof.gap


def test_the_parts_are_the_whole_search():
    """All ends of the plan are in one of the parts, and no part is much too long."""
    for size, parts in (((72, 12, 6), 1), ((144, 12, 12), 15)):
        x = bicycle(size).proof.evidence.x
        assert len(x.parts) >= parts and x.places > (len(x.parts) - 1) * _branch.PART / 2
        lean = bicycle(size).proof.lean
        assert lean.count("theorem part0_") == len(x.parts)
        done = 0
        for j, count in enumerate(x.parts):
            assert f"theorem part0_{j} : ((plan0.drop {done}).take {count}).all" in lean
            done += count
        assert f"theorem end0 : (plan0.drop {done}).all" in lean


def test_a_search_that_is_too_long(monkeypatch):
    monkeypatch.setattr(_branch, "MOST", 100)
    c = bicycle((72, 12, 6))
    assert search(c.sheet, 6) is None
    assert "no proof was found that the distance is at least 6" in c.proof.gap


def test_a_check_with_x_and_z_is_not_for_this_search():
    five = code("code Five ⊨ ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")
    assert search(five.sheet, 3) is None and not five.proof.gap


def test_a_wrong_distance_is_refused():
    n, k, d = size = (72, 12, 6)
    text = str(bicycle(size).definition).replace(f"{n}, {k}, {d}", f"{n}, {k}, {d + 1}")
    assert (
        "is on 6 qubits, no check sees it, and it changes a logical qubit" in code(text).proof.gap
    )


# The function `bicycle`: the text with everything that can be promised


@pytest.mark.parametrize("name", ldpc.BICYCLES)
def test_the_function_and_the_code_of_the_circuits(name):
    """The rows are those of ``codes.bicycle_code``, so all circuits are the same, too."""
    new, old = library.bicycle(name), codes.bicycle_code(name)
    for kind, matrix in (("X", old.hx), ("Z", old.hz)):
        table = new.matrices[kind]
        rows = [sum(1 << int(q) for q in row.nonzero()[0]) for row in matrix]
        assert (table.cols, list(table.rows)) == (matrix.shape[1], rows)
    n, k, d = map(int, name.strip("[]").split(","))
    said = {str(claim): claim.assumed for claim in new.claims if claim.what == "distance"}
    if n < 150:
        assert f"⊨ ⟦{n}, {k}, {d}⟧, weight ≤ 6, degree ≤ 6, CSS" in new.spec and not any(
            said.values()
        )
    else:
        # the search is too long, so the distance is what the paper says, and this is an assumption
        sign = "=" if n == 288 else "≤"
        assert f"⊨ ⟦{n}, {k}⟧, assume distance {sign} {d}, weight ≤ 6, degree ≤ 6" in new.spec
        assert all(said.values())
    assert new.sheet.k == k and not new.proof.gap


def test_a_bicycle_code_by_its_definition():
    new = library.bicycle(6, 6, "x^3 + y + y^2", "y³ + x + x²", name="Mine")
    assert str(new).startswith("code Mine ⊨ ⟦72, 12, 6⟧, weight ≤ 6, degree ≤ 6, CSS")
    assert new.sheet.checks == library.bicycle("[[72, 12, 6]]").sheet.checks
    # a check with more terms, and no logical qubit
    assert (
        "⊨ ⟦24, 0⟧, weight ≤ 7, degree ≤ 7, CSS"
        in library.bicycle(4, 3, "1 + x + y + x·y", "1 + x² + y²").spec
    )
    wrong = library.bicycle(6, 6, "x³ + y + y²", "y³ + x + x²", d=7)
    assert "it changes a logical qubit" in wrong.proof.gap


def test_wrong_bicycle_codes():
    with pytest.raises(
        ValueError, match=r"'\[\[73,12,6\]\]' is unknown: the names are \[\[72,12,6\]\]"
    ):
        library.bicycle("[[73,12,6]]")
    with pytest.raises(LanguageError):
        library.bicycle(6, 6, "x³ +", "y")
