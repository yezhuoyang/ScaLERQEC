"""Blocks whose checks are not all 1: ``q : Rep[s]`` and ``q : Rep[?]``."""

import pytest

from scalerqec.language.source import LanguageError
from scalerqec.logicalq import Program, S, Xbar, Z, Zbar, code, program
from scalerqec.logicalq import _proof_text as text
from scalerqec.logicalq._check import Refused, check

from .reference import holds

REP = "code Rep ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩\n"
RING = "code Ring ⊨ ⟦3, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ, ZIZ⟩\n"
SYNDROME = """
def Syndrome (q : Rep[?]) : (q : Rep[s], s : 𝔹^2)
  ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^s[i] | i ∈ {0..1} ≔
  s ← ⟨M(Z(q[0])·Z(q[1])), M(Z(q[1])·Z(q[2]))⟩ ; return q, s
"""
FIX = "if s[0] ∧ ¬s[1] { X(q[0]) } ; if s[0] ∧ s[1] { X(q[1]) } ; if ¬s[0] ∧ s[1] { X(q[2]) }"
FIXED = (
    "def P (q : Rep[?]) : (q : Rep, s : 𝔹^2) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q) ; %s ; return q, s"
)
ERROR = "def P (q : Rep) : (q : Rep[s], s : 𝔹^2) ⊨ X̄(q) ↦ X̄(q) ≔ X(q[%d]) ; s[0] ← %d ; s[1] ← %d ; return q, s"
MEMORY = """
def Memory : (s : 𝔹^2, t : 𝔹^2, m : 𝔹^3)
  ⊨ 1 ↦ (−1)^(s[i] ⊕ t[i]) | i ∈ {0..1}, 1 ↦ (−1)^(t[i] ⊕ m[i] ⊕ m[i + 1]) | i ∈ {0..1} ≔
  for i ∈ {0..2} { q[i] ← |+⟩ } ; q, s ← Syndrome(q) ; q, t ← Syndrome(q) ;
  m ← ⟨M(Z(q[i])) | i ∈ {0..2}⟩ ; return s, t, m
"""
RIGHT = {
    "a syndrome": REP + SYNDROME,
    # every check has its own bit, also one that is a product of others
    "a ring": RING
    + "def P (q : Ring[?]) : (q : Ring[s], s : 𝔹^3) ⊨ S[2](q) ↦ (−1)^s[2] ≔ "
    + "s ← ⟨M(Z(q[0])·Z(q[1])), M(Z(q[1])·Z(q[2])), M(Z(q[0])·Z(q[2]))⟩ ; return q, s",
    "a bit that is calculated": RING
    + "def P (q : Ring[?]) : (q : Ring[s], s : 𝔹^3) ⊨ S[2](q) ↦ (−1)^s[2] ≔ s[0] ← M(Z(q[0])·Z(q[1])) ; "
    + "s[1] ← M(Z(q[1])·Z(q[2])) ; s[2] ← s[0] ⊕ s[1] ; return q, s",
    "a correction": REP + SYNDROME + FIXED % FIX,
    "an error": REP + ERROR % (0, 1, 0),
    "nothing is promised": REP
    + "def P (q : Rep) : (q : Rep[?]) ⊨ X̄(q) ↦ YYX(q), Z̄(q) ↦ Z̄(q) ≔ CZ(q[0], q[1])",
    "one by one": REP
    + SYNDROME
    + "def P : (s : 𝔹^2, t : 𝔹^2) ⊨ 1 ↦ (−1)^s[0], 1 ↦ (−1)^(s[1] ⊕ t[1]) ≔ "
    + "for i ∈ {0..2} { q[i] ← |0⟩ } ; q, s ← Syndrome(q) ; q, t ← Syndrome(q) ; return s, t",
    "the signs of two blocks": REP
    + SYNDROME
    + "def P (a b : Rep[?]) : (b : Rep[t], a : Rep[s], s t : 𝔹^2) ⊨ X̄(a) ↦ X̄(a) ≔ "
    + "a, s ← Syndrome(a) ; b, t ← Syndrome(b) ; return b, a, s, t",
    "every number": REP
    + "def P (n : ℕ) (q : Rep[?]) : (q : Rep[?]) ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q) ≔ "
    + "match n { 0 ⇒ skip | n + 1 ⇒ m ← M(Z(q[0])·Z(q[1])) ; P(n, q) }",
    "two rounds": REP + SYNDROME + MEMORY,
}
"""Programs that keep their promises"""
SWAPPED = "s[0] ← M(Z(q[1])·Z(q[2])) ; s[1] ← M(Z(q[0])·Z(q[1]))"
WRONG = {
    "the bits are exchanged": (
        f"def P (q : Rep[?]) : (q : Rep[s], s : 𝔹^2) ⊨ X̄(q) ↦ X̄(q) ≔ {SWAPPED} ; return q, s",
        "for s[0] = 1, s[1] = 0: (−1)^s[0]·S[0](q) is −1",
    ),
    "the bits of another error": (ERROR % (1, 1, 0), "(−1)^s[1]·S[1](q) is −1"),
    "the bits of an earlier round": (
        SYNDROME
        + "def P (q : Rep[?]) : (q : Rep[s], s : 𝔹^2) ⊨ Z̄(q) ↦ −Z̄(q) ≔ "
        + "q, s ← Syndrome(q) ; X(q[0]) ; q, t ← Syndrome(q) ; return q, s",
        "for s[0] = 0, s[1] = 0, t[0] = 1, t[1] = 0: (−1)^s[0]·S[0](q) is −1",
    ),
    "a correction is missing": (
        "def P (q : Rep[?]) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ skip",
        "S[0](q) is not certain, it can be 1 or −1",
    ),
    "a wrong correction": (
        SYNDROME + FIXED % FIX.replace("X(q[2])", "X(q[1])"),
        "for s[0] = 0, s[1] = 1: S[0](q) is −1",
    ),
    "the correction changes a logical operator": (
        SYNDROME + FIXED.replace("X̄", "Z̄") % FIX,
        "for s[0] = 1, s[1] = 0: Z̄(q) becomes −Z̄(q)",
    ),
    "the first round is not certain": (
        SYNDROME + MEMORY.replace("1 ↦ (−1)^(s[i] ⊕ t[i])", "1 ↦ (−1)^s[i]"),
        "for s[0] = 1, t[0] = 1, m[1] = 1, m[2] = 1, all others 0: (−1)^s[0] is −1",
    ),
}
"""Programs that break a promise, and what is said about them"""
RETURNED = "def P (q : Rep) : (q : %s) ⊨ X̄(q) ↦ X̄(q) ≔ %s"
NOTHING = "def I (q : Rep) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ skip\n"
NO_BITS = "Rep[s] needs a result s : 𝔹^2, with a bit for each check"
ERRORS = [
    (RETURNED % ("Rep[s]", "return q"), NO_BITS),
    (RETURNED % ("Rep[s]", "s ← ⟨0, 0⟩ ; return q"), NO_BITS),
    (RETURNED % ("Rep[s], s : 𝔹^3", "s ← ⟨0, 0, 0⟩ ; return q, s"), NO_BITS),
    (RETURNED % ("Rep[s], s : 𝔹", "s ← 0 ; return q, s"), NO_BITS),
    (RETURNED % ("Rep[s], s : 𝒬^2", "s[0] ← |0⟩ ; s[1] ← |0⟩ ; return q, s"), NO_BITS),
    ("def P (q : Rep[s]) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ skip", "say Rep[?] here"),
    (RETURNED % ("Rep, b : 𝔹[?]", "b ← 0 ; return q, b"), "expected ')'"),
    (
        NOTHING + "def P (q : Rep[?]) : (q : Rep[?]) ⊨ X̄(q) ↦ X̄(q) ≔ q ← I(q)",
        "the checks of q have to be 1 for the type Rep, and here they are not known",
    ),
    (
        SYNDROME
        + NOTHING
        + "def P (q : Rep[?]) : (q : Rep[?]) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q) ; q ← I(q)",
        "the checks of q have to be 1 for the type Rep, and here they are (−1)^s[i]",
    ),
    (
        SYNDROME
        + "code Phase ⊨ ⟦3, 1⟧, X̄ = XII, Z̄ = ZZZ ≔ ⟨XXI, IXX⟩\n"
        + "def P (q : Phase) : (q : Phase) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q)",
        "q has to be a block of the code Rep",
    ),
]


@pytest.mark.parametrize("name", RIGHT)
def test_programs_that_keep_their_promises(name):
    made = program(RIGHT[name])
    assert made.proof._open == ""
    assert made.proof.again == ""
    assert program(made.text, **made.library).definition == made.definition


@pytest.mark.parametrize("name", [name for name in RIGHT if name != "every number"])
def test_random_states_agree(name):
    """Stim runs the circuits. Nothing of the proof is used."""
    holds(program(RIGHT[name]), 40)


@pytest.mark.parametrize("name", WRONG)
def test_programs_that_break_a_promise(name):
    source, message = WRONG[name]
    made = program(REP + source)
    assert made.proof._open.endswith(message)
    assert made.proof.gap.endswith(message)


@pytest.mark.parametrize("source, message", ERRORS)
def test_errors_say_what_is_missing(source, message):
    with pytest.raises(LanguageError) as error:
        assert program(REP + source).cases
    assert message in str(error.value)


def test_the_same_program_in_python():
    rep = code(REP)
    t = Program("Syndrome")
    q = t.input("q", rep["?"])
    for i in range(2):
        t.measure(Z(q[i]) * Z(q[i + 1]), name=f"s[{i}]")
    s = t["s"]
    t.returns((q, rep["s"]), s)
    t.ensures(Xbar(q) >> Xbar(q), Zbar(q) >> Zbar(q), *(S[i](q) >> (-1) ** s[i] for i in range(2)))
    assert t.proof._open == ""
    text = "s[0] ← M(Z(q[0])·Z(q[1])) ; s[1] ← M(Z(q[1])·Z(q[2])) ; return q, s"
    head = SYNDROME[: SYNDROME.index("S[i]")]
    lines = "S[0](q) ↦ (−1)^s[0], S[1](q) ↦ (−1)^s[1]"
    assert t == program(f"{head}{lines} ≔ {text}", Rep=rep)
    assert t != program(f"{head}{lines} ≔ {text}".replace("[?]", ""), Rep=rep)
    other = Program("Other")
    with pytest.raises(LanguageError, match=r"say Rep\[\?\] here"):
        other.returns(other.input("q", rep["s"]))


def test_the_review_says_what_is_known_about_the_checks():
    review = str(program(RIGHT["a syndrome"]).review)
    assert "The checks of q can have every value at the beginning." in review
    assert "The check S[i](q) is at the end (−1)^s[i]." in review
    assert "Nothing is promised about the checks" not in review
    review = str(program(RIGHT["nothing is promised"]).review)
    assert "q is at the beginning a state of the code: all its checks are 1." in review
    assert "Nothing is promised about the checks of q at the end." in review


OTHERS = [
    (", signs := .any", ""),
    (", signs := .any", ", signs := .bits 1"),
    (", signs := .bits 1", ""),
    (", signs := .bits 1", ", signs := .any"),
    (", signs := .bits 1", ", signs := .bits 0"),
    ('"q : Rep[?] =', '"q : Rep ='),
    ('"q : Rep[s] =', '"q : Rep[?] ='),
    ("theorem sign2 :", "theorem check2 :"),
    ("mem_cons.2 ⟨sign2", "mem_cons.2 ⟨sign1"),
]
"""Changes of the text for Lean. Lean refuses them, too: see test_lean.py."""


def test_a_proof_with_other_checks_is_another_proof():
    right = program(RIGHT["a syndrome"]).proof._written
    assert check(text.read(right))
    for old, new in OTHERS:
        assert old in right, old
        with pytest.raises((Refused, text.Unread)):
            check(text.read(right.replace(old, new, 1)))
