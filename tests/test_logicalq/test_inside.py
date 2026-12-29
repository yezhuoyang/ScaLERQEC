"""Codes inside codes: ``Outer ∘ Inner``. What Lean says about their proofs is in `test_lean`."""

import random
import re

import pytest

from scalerqec import codes
from scalerqec.language import LanguageError
from scalerqec.language.forms import Unread
from scalerqec.logicalq import (
    Code,
    Iceberg,
    ParityY,
    Qubits,
    Surface,
    SurfacePatches,
    Unproved,
    YokedSurface,
    YokedSurfaceY,
    _algebra,
    _code_text,
    code,
    concatenated,
)
from scalerqec.logicalq._algebra import Word
from scalerqec.logicalq._check import Refused
from scalerqec.logicalq._syntax import parse
from scalerqec.logicalq.library import LIBRARY

from .test_codes import FIVE, STEANE, code_of, lightest, random_code

# The same three codes, with every operator written down

PATCHES = """
code SurfacePatches (k d : ℕ)
  ⊨ ⟦k·d², k, d⟧,
    X̄ = ⟨∏ j ∈ {0..d − 1}, X[d²·p + j] | p ∈ {0..k − 1}⟩,
    Z̄ = ⟨∏ i ∈ {0..d − 1}, Z[d²·p + d·i] | p ∈ {0..k − 1}⟩ ≔
  ⟨∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ d − 1, X[d²·p + d·i + j]
     | p ∈ {0..k − 1}, r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
   ∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, ∏ j ∈ {c − 1..c}, Z[d²·p + d·i + j]
     | p ∈ {0..k − 1}, r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0⟩

code YokedSurface (m d : ℕ)
  ⊨ ⟦(2·m + 2)·d², 2·m, 2·d⟧,
    X̄ = ⟨(∏ j ∈ {0..d − 1}, X[j])·(∏ j ∈ {0..d − 1}, X[d²·(p + 1) + j]) | p ∈ {0..2·m − 1}⟩,
    Z̄ = ⟨(∏ i ∈ {0..d − 1}, Z[d²·(p + 1) + d·i])·(∏ i ∈ {0..d − 1}, Z[d²·(2·m + 1) + d·i]) | p ∈ {0..2·m − 1}⟩ ≔
  ⟨∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ d − 1, X[d²·p + d·i + j]
     | p ∈ {0..2·m + 1}, r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
   ∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, ∏ j ∈ {c − 1..c}, Z[d²·p + d·i + j]
     | p ∈ {0..2·m + 1}, r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0,
   ∏ p ∈ {0..2·m + 1}, ∏ j ∈ {0..d − 1}, X[d²·p + j],
   ∏ p ∈ {0..2·m + 1}, ∏ i ∈ {0..d − 1}, Z[d²·p + d·i]⟩

code YokedSurfaceY (k d : ℕ)
  ⊨ ⟦(k + 1)·d², k, ≥ d⟧,
    X̄ = ⟨(∏ j ∈ {0..d − 1}, X[d²·p + j])·(∏ j ∈ {0..d − 1}, X[d²·k + j]) | p ∈ {0..k − 1}⟩,
    Z̄ = ⟨Y[d²·p]·(∏ j ∈ {1..d − 1}, X[d²·p + j])·(∏ i ∈ {1..d − 1}, Z[d²·p + d·i]) | p ∈ {0..k − 1}⟩ ≔
  ⟨∏ i ∈ {r − 1..r}, ∏ j ∈ {c − 1..c} with 0 ≤ j ≤ d − 1, X[d²·p + d·i + j]
     | p ∈ {0..k}, r ∈ {1..d − 1}, c ∈ {0..d} with (r + c) % 2 = 1,
   ∏ i ∈ {r − 1..r} with 0 ≤ i ≤ d − 1, ∏ j ∈ {c − 1..c}, Z[d²·p + d·i + j]
     | p ∈ {0..k}, r ∈ {0..d}, c ∈ {1..d − 1} with (r + c) % 2 = 0,
   ∏ p ∈ {0..k}, Y[d²·p]·(∏ j ∈ {1..d − 1}, X[d²·p + j])·(∏ i ∈ {1..d − 1}, Z[d²·p + d·i])⟩
"""


@pytest.mark.parametrize("name", ["SurfacePatches", "YokedSurface", "YokedSurfaceY"])
def test_it_is_the_code_with_every_operator_written_down(name):
    written = {c.name: Code(c) for c in parse(PATCHES)}[name]
    for a in range(1, 4):
        for d in range(1, 6):
            one, two = LIBRARY[name](a, d).sheet, written(a, d).sheet
            assert not one.wrong and not one.chosen and not one.others
            assert set(one.checks) == set(two.checks) and len(one.checks) == len(two.checks)
            assert (one.n, one.k, one.X, one.Z) == (two.n, two.k, two.X, two.Z)


def test_the_distance_by_its_definition():
    assert lightest(SurfacePatches(3, 2).sheet) == 2
    assert lightest(YokedSurface(1, 2).sheet) == 4
    # only the lower end d is proved for this one
    assert lightest(YokedSurfaceY(2, 2).sheet) == 3


def test_random_codes():
    """The operators commute as they should, and the distance is at least the product of the two distances."""
    rng, seen = random.Random(7), set()
    for number in range(40):
        m, n = rng.choice([(2, 2), (2, 3), (3, 2), (3, 3), (2, 4), (4, 2), (4, 3), (2, 5)])
        k = rng.randrange(1, m)
        outer = code_of(m, k, random_code(rng, m, k, css=rng.random() < 0.5))
        if number % 5 == 0 and n < 4:
            m, k, outer = 4, 2, Iceberg(1).sheet
        inner = code_of(n, 1, random_code(rng, n, 1, css=rng.random() < 0.5))
        parts = [
            Code(name, n=c.n, k=c.k, d=lightest(c), checks=[*map(c.text, c.checks)],
                 x=[*map(c.text, c.X)], z=[*map(c.text, c.Z)])
            for name, c in (("A", outer), ("B", inner))
        ]  # fmt: skip
        found = concatenated(*parts)
        sheet, (c, d) = found.sheet, (p.claims[0].value for p in parts)
        assert (sheet.n, sheet.k) == (m * n, k) and not sheet.wrong and not sheet.others
        least = lightest(sheet)
        assert least >= c * d and not found.proof.gap
        assert ("≥" in found.spec.split("⟧")[0]) == (least > c * d or _long(sheet, c * d))
        assert found.proof.again == "" and "C-inside" in found.proof.text
        seen.add((c, d))
    assert seen >= {(1, 1), (1, 2), (2, 1)}


def _long(sheet, d):
    """Whether no operator that is written down is on up to d qubits."""
    return all(_algebra.weight(p) > d for p in (*sheet.X, *sheet.Z))


def test_products_on_a_block_keep_their_sign():
    """Y is i·X·Z, so Ȳ of a block is i·X̄·Z̄, also if X̄ and Z̄ meet on several qubits."""
    five = code(FIVE)
    outer = code("code One ⊨ ⟦2, 1⟧, X̄ = YI, Z̄ = −ZZ ≔ ⟨−YY⟩")
    sheet = concatenated(outer, five).sheet
    assert not sheet.wrong
    x, z = five.sheet.X[0], five.sheet.Z[0]
    y = Word(1, 0, 0) * x * z
    assert sheet.X == (y,)
    second = Word(y.a, y.x << 5, y.z << 5)
    assert sheet.checks[-1] == Word(2, 0, 0) * y * second
    assert sheet.Z == (Word(2, 0, 0) * z * Word(z.a, z.x << 5, z.z << 5),)


def test_how_it_is_written():
    text = "code Yoked (m d : ℕ) ⊨ ⟦(2·m + 2)·d², 2·m, 2·d⟧, CSS ≔ Iceberg(m) ∘ Surface(d)"
    yoked = code(text)
    typed = (
        "code Yoked (m d : Nat) |= [[(2*m + 2)*d^2, 2*m, 2*d]], CSS := Iceberg(m) <o> Surface(d)"
    )
    assert yoked == code(typed) and str(yoked.definition) == str(code(typed).definition)
    assert (yoked.program, parse(str(yoked.definition))) == (
        "Iceberg(m) ∘ Surface(d)",
        (yoked.definition,),
    )
    assert yoked(2, 3).sheet.checks == YokedSurface(2, 3).sheet.checks
    assert str(yoked(2, 3).inside) == "Iceberg(m) ∘ Surface(d)"
    assert "in the place of every qubit of Iceberg(m) is a block of Surface(d)" in yoked.review
    assert "of Iceberg(2) is a block of Surface(3)" in yoked(2, 3).review
    # X̄ and Z̄ are not in the text, so the specification says where they come from
    note = "  -- X̄ and Z̄ are not in the text. They follow from Iceberg(1) and Surface(2):"
    small = yoked(1, 2)
    assert small.spec.split("\n")[1:] == [note, "  -- 4 operators, which .review shows"]
    assert "Iceberg(1) and Surface(2):\n    X̄[0] = XXIIXXIIIIIIIIII\n" in small.review
    assert "to be proved, it needs" not in yoked.text


@pytest.mark.parametrize(
    ("text", "why"),
    [
        ("⟦36, 2⟧ ≔ Icebarg(1) ∘ Surface(3)", "Icebarg is no code that is known here"),
        ("⟦36, 2⟧ ≔ Iceberg ∘ Surface(3)", "Iceberg needs 1 number, for m"),
        ("⟦36, 2⟧ ≔ Iceberg(1, 2) ∘ Surface(3)", "Iceberg needs 1 number, for m"),
        ("⟦35, 2⟧ ≔ Iceberg(1) ∘ Surface(3)", "has 4 blocks of 9 qubits"),
        ("⟦36, 3⟧ ≔ Iceberg(1) ∘ Surface(3)", "n − k is 33, and there are 34"),
        ("⟦16, 2⟧ ≔ Iceberg(1) ∘ Iceberg(1)", "A code that stands behind ∘ has one"),
        (
            "⟦36, 2⟧, X̄ = ⟨X[0], X[1]⟩, Z̄ = ⟨Z[0], Z[1]⟩ ≔ Iceberg(1) ∘ Surface(3)",
            "So they are not in the text",
        ),
        ("⟦36, 2⟧ ≔ Iceberg(1) ∘ Surface(3) ∘ Surface(2)", "needs a name for one part"),
        ("⟦36, 2⟧ ≔ Iceberg(1) ∘", "a type"),
        ("⟦36, 2⟧ ≔ Iceberg(1) ∘ ⟨ZZ⟩", "a type"),
    ],
)
def test_what_cannot_be_read(text, why):
    with pytest.raises((LanguageError, Unproved)) as error:
        c = code("code C ⊨ " + text)
        _ = c.sheet, c.proof.lean
    assert why in str(error.value)


def test_a_distance_that_does_not_follow():
    text = "code C ⊨ ⟦{}⟧ ≔ Iceberg(1) ∘ Surface({})"
    assert not code(text.format("16, 2, 4", 2)).proof.gap
    assert "so distance ≥ 5 does not hold" in code(text.format("16, 2, ≥ 5", 2)).proof.gap
    assert "distance is larger than 3" in code(text.format("16, 2, ≤ 3", 2)).proof.gap
    assert "is on 18 qubits" in code(text.format("324, 2, ≥ 19", 9)).proof.gap
    # this is true, but it does not follow
    more = code("code C ⊨ ⟦243, 2, ≥ 17⟧ ≔ ParityY(2) ∘ Surface(9)").proof.gap
    assert "From ParityY(2) ∘ Surface(9) follows distance ≥ 9" in more
    # one part does not meet its own specification
    bad = "code Bad ⊨ ⟦2, 1, 2⟧ ≔ ⟨ZZ⟩\ncode C ⊨ ⟦8, 2⟧ ≔ Iceberg(1) ∘ Bad"
    assert "Bad is not proved: the error" in code(bad).proof.gap
    # for every size, the library must know both ends
    every = "code C (k d : ℕ) ⊨ ⟦(k + 1)·d², k, {}⟧{} ≔ ParityY(k) ∘ Surface(d)"
    assert "write ≥ d" in code(every.format("d", "")).proof.gap
    assert not code(every.format("≥ d", "")).proof.gap
    assert "no proof of CSS for every k and d" in code(every.format("≥ d", ", CSS")).proof.gap
    own = "code Own (n : ℕ) ⊨ ⟦n, 1, 1⟧ ≔ ⟨Z[i]·Z[i + 1] | i ∈ {0..n − 2}⟩\n"
    own += "code C (n : ℕ) ⊨ ⟦2·n, 1, 1⟧ ≔ Own(n) ∘ Own(2)"
    assert "Own has no proof for every size, so C needs a value for n" in code(own).proof.gap
    assert not code(own)(3).proof.gap


def size(c):
    return c.spec.split("⟦")[1].split("⟧")[0]


def test_in_python():
    yoked = concatenated(Iceberg(1), Surface(3), "Yoked")
    assert size(yoked) == "36, 2, 6" and yoked.name == "Yoked" and "CSS" in yoked.spec
    assert yoked.sheet.checks == YokedSurface(1, 3).sheet.checks
    assert "≥ 3" in concatenated(ParityY(2), Surface(3)).spec
    assert "CSS" not in concatenated(ParityY(2), Surface(3)).spec
    five, steane = code(FIVE), code(STEANE)
    assert size(concatenated(five, steane)) == "35, 1, ≥ 9"
    again = concatenated(five, concatenated(five, five, "Two"), "Three")
    assert size(again) == "125, 1, ≥ 27" and not again.proof.gap
    assert again.proof.again == "" and not again.proof.long

    @code("⟦d², 1, d⟧, CSS")
    def Own(d):
        return codes.surface_code(d)

    assert size(concatenated(Qubits(2), Own(3))) == "18, 2, 3"
    with pytest.raises(ValueError, match="Surface needs a value for d"):
        concatenated(Iceberg(1), Surface)
    with pytest.raises(LanguageError, match="Iceberg\\(1\\) has 2 logical qubits"):
        concatenated(Surface(3), Iceberg(1))
    with pytest.raises(Unproved, match="Bad"):
        concatenated(Iceberg(1), code("code Bad ⊨ ⟦2, 1, 2⟧ ≔ ⟨ZZ⟩"))


def test_the_text_for_lean():
    """The proofs of the two parts are in it, and for a family their theorems."""
    lean = YokedSurface(1, 3).proof.lean
    assert "namespace Outer\n" in lean and "def rows : Rows where" in lean
    assert "theorem rows_right : Outer.rows.over Inner.rows = rows.words" in lean
    assert "same ▸ inside ▸ Code.AtLeast.inside Outer.lower Inner.lower (by decide) _" in lean
    # in `theorem lower` of an inner code, Lean would take Inner.lower for this theorem itself
    assert not re.search(r"theorem (\w+) [^\n]*:=\n[^\n]*Inner[.]\1\b", lean)
    assert lean.count("import LogicalQ.library.Surface\n") == 1
    outer, inner = map(_code_text.read, _code_text.parts(_code_text.read(lean).given))
    assert (outer.name, inner.name) == ("Iceberg(1)", "Surface(3)")
    every = YokedSurface.proof.lean
    assert "abbrev code (m d : ℕ) (h : 0 < m) (h' : 0 < d) :=" in every
    assert ".AtMost (2 * d)" in every and "#print axioms numbers" in every
    assert "36 qubits with 2" not in lean


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("AtLeast 6", "AtLeast 7"),
        ("AtMost 6", "AtMost 5"),
        ("Outer.lower Inner.lower", "Outer.lower Inner.upper"),
        ("Outer.lower Inner.lower", "Outer.lower Outer.lower"),
        ("sound.2.1", "sound.2.2"),
        ("same ▸ inside ▸ Concatenated.sound", "same ▸ sorry ▸ Concatenated.sound"),
        ("Outer.rows.over Inner.rows", "Inner.rows.over Outer.rows"),
        ("Iceberg(1) ∘ Surface(3), multiplied", "Iceberg(2) ∘ Surface(3), multiplied"),
        ("end Inner\n", "end Inner\ntheorem more : 1 = 2 := sorry\n"),
        ("end Outer\n", "axiom wrong : False\nend Outer\n"),
    ],
)
def test_the_second_checker_refuses(old, new):
    lean = YokedSurface(1, 3).proof.lean
    assert old in lean
    text = new.join(lean.rsplit(old, 1))
    with pytest.raises((Refused, Unread)):
        _code_text.check(_code_text.read(text))


def test_the_printed_proof():
    text = YokedSurface(1, 3).proof.text
    assert "distance ≥ 6" in text and "by C-inside\n" in text
    assert "an error on fewer than 3 qubits of a block that no check sees" in text
    assert "Here these are Iceberg(m) and Surface(d)" in YokedSurface.proof.text
    assert "C-inside, C-library (Iceberg.valid, Surface.valid)" in YokedSurface.proof.text
    assert "distance ≥ c·d" in YokedSurface(1, 3).proof.rules
