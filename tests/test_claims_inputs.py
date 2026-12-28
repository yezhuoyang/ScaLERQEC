"""ℙ[L ≠ x]: the result is not the bit that went in."""

import pytest
import stim

from scalerqec import NoiseModel, test
from scalerqec.claims import CONFIRMED, REFUTED
from scalerqec.language import LanguageError
from scalerqec.logicalq import program

SEND = program(
    "def Send (n : ℕ) (x : 𝔹^n) : (L : 𝔹^n, c : 𝔹) ⊨ (−1)^x[i] ↦ (−1)^L[i] | i ∈ {0..n − 1}, 1 ↦ (−1)^c ≔\n"
    "  a ← |0⟩ ; c ← M(Z(a)) ; for i ∈ {0..n − 1} { q[i] ← |0⟩ ; if x[i] { X(q[i]) } ; L[i] ← M(Z(q[i])) } ; return L, c"
)
ONE = program(
    "def One (x : 𝔹) : (L c : 𝔹) ⊨ (−1)^x ↦ (−1)^L, 1 ↦ (−1)^c ≔\n"
    "  a ← |0⟩ ; c ← M(Z(a)) ; q ← |0⟩ ; if x { X(q) } ; L ← M(Z(q)) ; return L, c"
)
OTHER = program(
    "def Other (x y : 𝔹) : (L c : 𝔹) ⊨ (−1)^x ↦ (−1)^L, (−1)^y ↦ (−1)^c ≔\n"
    "  q ← |0⟩ ; if x { X(q) } ; L ← M(Z(q)) ; r ← |0⟩ ; if y { X(r) } ; c ← M(Z(r)) ; return L, c"
)
WAIT = program(
    "def Wait (q : 𝒬) : (q : 𝒬, c : 𝔹) ⊨ Z(q) ↦ Z(q), 1 ↦ (−1)^c ≔ a ← |0⟩ ; c ← M(Z(a)) ; return q, c"
)


def of(claims, source, unproved=True):
    errors = NoiseModel(0.01)
    return test(
        f"test T ⊨ {claims} ≔ Source | Errors", Source=source, Errors=errors, unproved=unproved
    )


@pytest.mark.parametrize(
    "source, value, line",
    [
        (ONE, 0.0198, "(−1)^x ↦ (−1)^L"),
        (SEND(2), 1 - (1 - 0.0198) ** 2, "(−1)^x[i] ↦ (−1)^L[i]"),
        (OTHER.trial(observables=["L"]), 0.0198, "(−1)^x ↦ (−1)^L"),
    ],
)
def test_the_result_is_not_the_bit_that_went_in(source, value, line):
    """One of two errors has to happen, each with p = 0.01, and nothing sees it: 2·p·(1 − p) for each bit."""
    one = of("P[L != x] <= 1/20 by measure, P[L ≠ x] ≥ 1/20 by measure", source).measure()
    assert str(one).startswith("test T ⊨\n  ℙ[L ≠ x] ≤ 1/20 by measure,")
    assert [x.word for x in one.outcomes] == [CONFIRMED, REFUTED]
    assert one.found["ℙ[L ≠ x]"] == one.found["ℙ[fail]"]
    assert one.found["ℙ[L ≠ x]"] == pytest.approx(value, rel=1e-9)
    assert one.how["ℙ[L ≠ x]"].startswith(
        f"the same as ℙ[fail], because {line} is the only line that can fail. The input"
    )
    assert one.size == 1  # two names of one number
    assert one.claim("P[fail] <= 1/20 by measure").word == CONFIRMED and one.size == 1
    page = " ".join(str(one.review).split())
    assert page.count("set without noise") == 2 and "8. ℙ[L ≠ x] = 0.0" in page


@pytest.mark.parametrize(
    "source, line",
    [
        (ONE, "x = 0, set"),
        (SEND(2), "x = 0, set"),
        (OTHER.trial(observables=["L"]), "x = 0, y = 0, set"),
        (WAIT, ""),
        (stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"), ""),
    ],
)
def test_the_text_says_which_bits_went_in(source, line):
    """A theorem speaks about every x and about the noise of the gate that sets it. A measurement does not."""
    wanted = [f"-- input: {line} without noise"] * bool(line)
    one = of("P[fail] <= 1/20 by measure", source)
    for _ in "before the measurement", "after it":
        for text in str(one), one.brief:
            assert [x for x in text.splitlines() if x.startswith("-- input")] == wanted
        one.measure()


def test_the_text_of_a_family_says_which_bits_went_in():
    many = test(
        "test T (n : ℕ) (p : ℝ) ⊨ ℙ[fail] ≤ 1/20 for n ∈ {1, 2}, p = 1/100 by measure ≔ Send(n) | E(p)",
        Send=SEND,
        E=NoiseModel,
        unproved=True,
    )
    assert "\n-- input: x = 0, set without noise\n" in many.brief
    assert "\n-- input: x = 0, set without noise\n" in many.measure().brief


def test_a_claim_that_comes_later():
    one = of("P[fail] <= 1/20 by measure", ONE)
    assert "nobody has measured it" in one.claim("P[L != x] <= 1/30 by measure").why
    assert one.measure().claim("P[L != x] <= 1/50 by measure").word == CONFIRMED
    one = of("P[fail] <= 1/20 by measure", OTHER).measure()
    with pytest.raises(ValueError, match="can. Write"):
        one.claim("P[L != x] <= 1/50 by measure")


def test_in_a_family_and_at_a_crossing():
    text = "test T (n : ℕ) (p : ℝ) ⊨ {} by measure ≔ Source(n) | NoiseModel(p)"
    claims = "P[L != x] <= 1/20 for n in {1, 2}, p = 1/100 by measure, P[L != x] = 1/50 at p = 1/99 ± 1 % for n = 1"
    one = test(text.format(claims), Source=SEND, unproved=True).measure()
    assert [x.word for x in one.outcomes] == [CONFIRMED, CONFIRMED]
    assert one.size == 3
    (name, where), case = *one.cases[2].found.items(), one.cases[2]
    assert 2 * where * (1 - where) == pytest.approx(1 / 50, rel=1e-6)
    assert case.how[name].startswith(
        "computed. ℙ[L ≠ x] is the same as ℙ[fail], because (−1)^x[i] ↦"
    )
    text = "test T (p : ℝ) ⊨ P[L != x] = 1/50 at p = 1/99 ± 1 % by measure ≔ Source | NoiseModel(p)"
    with pytest.raises(ValueError, match="is the one line of the specification that can fail"):
        test(text, Source=OTHER, unproved=True).measure()


@pytest.mark.parametrize(
    "claim, source, error, message",
    [
        ("P[L != x] <= 1", OTHER, ValueError, r"Here, \(−1\)\^x ↦ \(−1\)\^L and .* can. Write"),
        ("P[c != x] <= 1", ONE, ValueError, r"Write ℙ\[fail\], or test only .*observables=\['c'\]"),
        ("P[L != c] <= 1", ONE, ValueError, r"known only if \(−1\)\^c ↦ \(−1\)\^L is the one line"),
        (
            "P[L != x] <= 1",
            stim.Circuit("M 0\nOBSERVABLE_INCLUDE(0) rec[-1]"),
            ValueError,
            "with a specification",
        ),
        ("P[L != ] <= 1", ONE, LanguageError, "expected the name of the bit that goes in"),
        ("P[!= x] <= 1", ONE, LanguageError, "expected what it is about"),
        ("P[L] <= 1", ONE, LanguageError, r"ℙ\[L\] is not known: .* and ℙ\[L ≠ x\] for a result L"),
        ("E[L != x] <= 1", ONE, LanguageError, "expected ']'"),
    ],
)
def test_what_is_not_known(claim, source, error, message):
    with pytest.raises(error, match=message):
        of(f"{claim} by measure", source, not isinstance(source, stim.Circuit)).measure()
