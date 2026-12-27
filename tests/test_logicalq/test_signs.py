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
CORRECT = "def Correct (q : Rep[s]) (s : 𝔹^2) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ %s ; return q\n"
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
    "bits go in": REP
    + "def P (q : Rep[s]) (s : 𝔹^2) : (q : Rep[t], t d : 𝔹^2) ⊨ X̄(q) ↦ X̄(q), 1 ↦ (−1)^d[i] | i ∈ {0..1}, "
    + "(−1)^s[0] ↦ (−1)^t[0], S[1](q) ↦ (−1)^t[1], (−1)^(¬s[1])·S[1](q) ↦ −1, (−1)¹·S[0](q) ↦ −(−1)^t[0] ≔ "
    + "t ← ⟨M(Z(q[0])·Z(q[1])), M(Z(q[1])·Z(q[2]))⟩ ; for i ∈ {0..1} { d[i] ← s[i] ⊕ t[i] } ; return q, t, d",
    "a correction by bits": REP + CORRECT % FIX,
    "an and of bits": REP
    + "def P (q : Rep[s]) (s : 𝔹^2) : (q : Rep, b : 𝔹) "
    + "⊨ X̄(q) ↦ X̄(q), (−1)^(s[0] ∧ s[1]) ↦ (−1)^b ≔ "
    + f"{FIX} ; b ← s[0] ∧ s[1] ; return q, b",
    "from one program to the other": REP
    + SYNDROME
    + CORRECT % FIX
    + "def P (q : Rep[?]) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q) ; q ← Correct(q, s)",
    "bits of two blocks": REP
    + "def P (a : Rep[s]) (s t : 𝔹^2) (b : Rep[t]) : (a : Rep[s], b : Rep[u], s u : 𝔹^2) "
    + "⊨ X̄(a) ↦ X̄(a)·X̄(b), Z̄(b) ↦ Z̄(a)·Z̄(b), (−1)^t[0] ↦ (−1)^(s[0] ⊕ u[0]) ≔ "
    + "for i ∈ {0..2} { CX(a[i], b[i]) } ; for i ∈ {0..1} { u[i] ← s[i] ⊕ t[i] } ; return a, b, s, u",
    "a bit for a product of checks": RING
    + "def P (q : Ring[s]) (s : 𝔹^3) : (q : Ring[t], t : 𝔹^3) "
    + "⊨ 1 ↦ (−1)^(t[0] ⊕ t[1] ⊕ t[2]), (−1)^(¬s[0] ⊕ s[1]) ↦ (−1)^t[2] ≔ "
    + "X(q[0]) ; t[0] ← ¬s[0] ; t[1] ← s[1] ; t[2] ← ¬s[2] ; return q, t",
    "shots are discarded by bits": REP
    + "def P (q : Rep[s]) (s : 𝔹^2) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ if s[0] ∨ s[1] { abort }",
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
    "a wrong correction by bits": (
        CORRECT % FIX.replace("X(q[2])", "X(q[1])"),
        "for s[0] = 0, s[1] = 1: S[0](q) is −1",
    ),
    "a missing correction by bits": (CORRECT % "skip", "for s[0] = 1, s[1] = 0: S[0](q) is −1"),
    "a bit is not forgotten": (
        "def P (q : Rep[s]) (s : 𝔹^2) : (q : Rep[?], s : 𝔹^2) ⊨ (−1)^s[0] ↦ 1 ≔ return q, s",
        "for s[0] = 1, s[1] = 0: (−1)^s[0] becomes 1, not −1",
    ),
    "the bits stay the same after an error": (
        "def P (q : Rep[s]) (s : 𝔹^2) : (q : Rep[s], s : 𝔹^2) ⊨ X̄(q) ↦ X̄(q) ≔ X(q[0]) ; return q, s",
        "for s[0] = 0, s[1] = 0: (−1)^s[0]·S[0](q) is −1",
    ),
}
"""Programs that break a promise, and what is said about them"""
RETURNED = "def P (q : Rep) : (q : %s) ⊨ X̄(q) ↦ X̄(q) ≔ %s"
NOTHING = "def I (q : Rep) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ skip\n"
NO_BITS = "Rep[s] needs a result s : 𝔹^2, with a bit for each check"
NO_BIT = "Rep[s] needs a parameter s : 𝔹^2, with a bit for each check"
GIVEN = "def P (q : Rep[s]) %s : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ skip"
ERRORS = [
    (RETURNED % ("Rep[s]", "return q"), NO_BITS),
    (RETURNED % ("Rep[s]", "s ← ⟨0, 0⟩ ; return q"), NO_BITS),
    (RETURNED % ("Rep[s], s : 𝔹^3", "s ← ⟨0, 0, 0⟩ ; return q, s"), NO_BITS),
    (RETURNED % ("Rep[s], s : 𝔹", "s ← 0 ; return q, s"), NO_BITS),
    (RETURNED % ("Rep[s], s : 𝒬^2", "s[0] ← |0⟩ ; s[1] ← |0⟩ ; return q, s"), NO_BITS),
    (GIVEN % "", NO_BIT),
    (GIVEN % "(s : 𝔹^3)", NO_BIT),
    (GIVEN % "(s : 𝒬^2)", NO_BIT),
    (GIVEN % "(s : 𝔹^2) (a : Rep[s])", "s is the sign of two blocks"),
    (
        SYNDROME
        + CORRECT % FIX
        + "def P (q : Rep[?]) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q) ; q, t ← Syndrome(q) ; "
        + "q ← Correct(q, s)",
        "the checks of q have to be (−1)^s[0], (−1)^s[1] for the type Rep[s], and here they are "
        "(−1)^t[0], (−1)^t[1]",
    ),
    (
        CORRECT % FIX
        + "def P (q : Rep[?]) : (q : Rep) ⊨ X̄(q) ↦ X̄(q) ≔ s ← ⟨0, 0⟩ ; q ← Correct(q, s)",
        "the checks of q have to be 1, 1 for the type Rep[s], and here they are not known",
    ),
    (
        "def P (n : ℕ) (q : Rep[s]) (s : 𝔹^2) : (q : Rep[?]) ⊨ X̄(q) ↦ X̄(q) ≔ "
        "match n { 0 ⇒ skip | n + 1 ⇒ P(n, q, s) }",
        "bits go in, and then n needs a value",
    ),
    (RETURNED % ("Rep, b : 𝔹[?]", "b ← 0 ; return q, b"), "expected ')'"),
    (
        NOTHING + "def P (q : Rep[?]) : (q : Rep[?]) ⊨ X̄(q) ↦ X̄(q) ≔ q ← I(q)",
        "the checks of q have to be 1 for the type Rep, and here they are not known",
    ),
    (
        SYNDROME
        + NOTHING
        + "def P (q : Rep[?]) : (q : Rep[?]) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q) ; q ← I(q)",
        "the checks of q have to be 1 for the type Rep, and here they are (−1)^s[0], (−1)^s[1]",
    ),
    (
        SYNDROME
        + "code Phase ⊨ ⟦3, 1⟧, X̄ = XII, Z̄ = ZZZ ≔ ⟨XXI, IXX⟩\n"
        + "def P (q : Phase) : (q : Phase) ⊨ X̄(q) ↦ X̄(q) ≔ q, s ← Syndrome(q)",
        "q has to be a block of the code Rep",
    ),
    (
        "def P (q : Rep[s]) (s : 𝔹^2) : (q : Rep[s], s : 𝔹^2) ⊨ X(q[0]) ↦ X(q[0]) ≔ return q, s",
        "X(q[0]) changes the value of S[0](q), and the type of q says what this value is. With the type Rep[?] "
        "it says nothing about the checks",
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
        assert program(REP + source).flows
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
    with pytest.raises(LanguageError, match=r"Rep\[s\] needs a parameter s : 𝔹\^2"):
        other.returns(other.input("q", rep["s"]))
    other = Program("Correct")
    q, s = other.input("q", rep["s"]), other.input("s", "𝔹^2")
    for i, when in enumerate((s[0] & ~s[1], s[0] & s[1], ~s[0] & s[1])):
        with other.when(when):
            other.x(q[i])
    other.returns((q, rep))
    other.ensures(Xbar(q) >> Xbar(q))
    assert other.proof._open == ""
    assert other == program(CORRECT % FIX, Rep=rep)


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
GIVEN_BITS = [
    ("  known := 2\n", ""),
    ("  known := 2\n", "  known := 1\n"),
    ("  known := 2\n", "  known := 3\n"),
    (", signs := .bits 1", ""),
    (", signs := .bits 1", ", signs := .any"),
    (", signs := .bits 1", ", signs := .bits 0"),
    ("(.sum 0b1), (.sum 0b10)", "(.sum 0b10), (.sum 0b1)"),
    ("(.sum 0b1), (.sum 0b10)", "(.sum 0b1), (.sum 0b11)"),
    ("(.sum 0b1), (.sum 0b10)", "(.sum 0b1), (.sum 0b100)"),
    ("(.sum 0b1), (.sum 0b10)", "(.sum 0b1), .no"),
    ('"s = s[0], s[1]"', '"s = s[1], s[0]"'),
    ('(1, "s[1]")] ["q', '(1, "s[0]")] ["q'),
    ('["q : Rep = 0, 1, 2"] 2', '["q : Rep = 0, 1, 2"] 0'),
    ('  "}"] 2', '  "}"] 1'),
    ("measured start circuit", "circuit"),
    ("measured start circuit", "measured [] circuit"),
    ("  ⟨0, 0x0#3, 0x3#3⟩,\n  ⟨0, 0x0#3, 0x6#3⟩]\n/-- These", "  ⟨0, 0x0#3, 0x3#3⟩]\n/-- These"),
    ("def start : List (Word 3) := [\n  ⟨0,", "def start : List (Word 3) := [\n  ⟨2,"),
    ("def given : List (Word 3) := []", "def given : List (Word 3) := [⟨0, 0x0#3, 0x3#3⟩]"),
    ("Program.meets_whole", "Program.meets"),
]
"""The same for a program that takes bits."""


def test_a_proof_with_other_checks_is_another_proof():
    right = program(RIGHT["a syndrome"]).proof._written
    assert check(text.read(right))
    given = program(RIGHT["a correction by bits"]).proof._written
    assert check(text.read(given))
    for proof, some in ((right, OTHERS), (given, GIVEN_BITS)):
        for old, new in some:
            assert old in proof, old
            with pytest.raises((Refused, text.Unread)):
                check(text.read(proof.replace(old, new, 1)))
