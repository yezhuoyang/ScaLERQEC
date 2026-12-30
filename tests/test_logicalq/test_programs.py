import html
import json
import re

import numpy as np
import pytest

from scalerqec.language import LanguageError, clifford, lean, rules
from scalerqec.logicalq import Code, Surface, Unproved, _proof, program
from scalerqec.logicalq._algebra import Word
from scalerqec.logicalq._lean import RULES

from .examples import FAULT, RIGHT, TELEPORT, TRY, TWO, WRONG
from .reference import agrees, holds

pytestmark = pytest.mark.usefixtures("without_lean")


@pytest.mark.parametrize("name", RIGHT)
def test_every_line_of_a_right_program_is_found(name):
    q = program(RIGHT[name])
    assert not q.proof.wrong
    assert not q.proof.empty
    assert q.proof.lean.count("theorem flow") == len(q.flows)


@pytest.mark.parametrize("name", WRONG)
def test_a_wrong_program_is_refused(name):
    text, why = WRONG[name]
    q = program(text)
    assert why in q.proof.gap
    assert str(q.proof.status).startswith("✗ NOT PROVED")
    with pytest.raises(Unproved):
        _ = q.proof.lean
    if not q.missing:
        with pytest.raises(Unproved):
            q.compile()


@pytest.mark.parametrize("name", RIGHT)
def test_the_specification_holds_in_every_shot(name):
    """The circuit that comes out, run by Stim. Nothing of the proof is used."""
    q = program(RIGHT[name])
    q = q(n=4) if q.missing else q
    rules.check(q.compile(unproved=True).program)
    holds(q, 60)


def test_a_proof_by_cases(monkeypatch):
    """No line has one operator that is right for both results. For each result alone there is a derivation."""
    proof = program(TWO).proof
    assert not proof.wrong and "for m = 1:" in proof.text and "for m = 0:" in proof.text
    monkeypatch.setattr(_proof, "MOST_CASES", 1)
    assert program(TWO).proof.gap.endswith(
        "but it is true in every course, only a derivation is missing. "
        "The search was given up: a proof needs more than 1 cases"
    )


def test_a_flag_is_certain_exactly_for_the_dangerous_faults():
    """A fault Z on the ancilla spreads to two or more qubits only between the two gates with the flag."""
    assert [k for k in range(6) if not program(FAULT)(k).proof.wrong] == [2, 3, 4]


def test_a_sign_that_is_no_sum():
    q = program(RIGHT["sign that is no sum"])
    before, _ = q.flows[0]
    assert agrees(q, before, before, lambda b: b["m"] and b["n"], 3, 60, 1) == (True, 60)
    assert not agrees(q, before, before, lambda b: b["m"], 3, 60, 1)[0]


BODIES = [
    ("CX(a, a)", "a is there twice"),
    ("CX(a)", "CX is for 2 qubits"),
    ("H(a, b)", "H is for 1 qubit"),
    ("CX(a, c)", "there is no c here"),
    ("T(a)", "no gate and no program with the name T"),
    ("X(b)^y", "there is no y here"),
    ("x ← M(XX(a))", "XX is for 2 qubits, and 1 is given"),
    ("m ← M(X(a)) ; x ← M((−1)^m·X(a))", "cannot depend on results"),
    ("m ← M(X(a)·Z(a))", "its square is −1"),
    ("X(a)·Z(a)", "its square is −1"),
    ("if a { }", "a is not a bit"),
    ("x ← M(Z(a)) ; if x { m ← M(X(a)) } ; X(a)^m", "only one branch of 'if x' gives it a value"),
    ("m ← M(X(a)) ; if m { c ← |0⟩ } ; H(c)", "only one branch of 'if m' gives it a value"),
    ("a, b ← |0⟩", "|0⟩ is one qubit"),
    ("H ← |0⟩", "H has a meaning already"),
    ("X ← |0⟩", "X has a meaning already"),
    ("a[1] ← |0⟩", "a has the parts 0 to 0, and no 1"),
    ("s[0] ← M(X(a)) ; s ← M(X(b))", "s has parts already"),
    ("for i ∈ {0..3} { H(q[i]) }", "there is no q[0] here"),
    ("q[0] ← |0⟩ ; H(q[2])", "there is no q[2] here"),
    ("X(a)^2", "2 is not a bit"),
    ("for i ∈ {0..3} with 0 ≠ i ≠ 2 { skip }", "0 ≠ i ≠ 2 can be read in two ways"),
    ("m ← M(X(a)) ; for i ∈ {0..3} with m { skip }", "m is not only about numbers"),
    ("m ← M(X(a)) ; if m = 2 { X(a) }", "2 is not a bit"),
    ("m ← M(X(a)) ; if m ≤ 1 { X(a) }", "m is not a number"),
    ("if a = 1 { X(a) }", "a is not a number"),
    ("if 1 { return a }", "return stands at the end"),
    ("H(a)^b", "write 'if b { H(a) }'"),
    ("for i ∈ {0..99999999} { skip }", "turns are too many"),
    ("A(a, b)", "too many programs or decisions inside of each other"),
    ("a ← b", "a is a qubit already"),
]


PUT = "def Put (a : 𝒬) : (q : 𝒬^2) ⊨ Z(a) ↦ Z(q[0]) ≔ q[0] ← a ; q[1] ← |0⟩ ; return q\n"
NAMES = [
    # used afterwards
    ("(a : 𝒬) : (q : 𝒬^2)", "q[0] ← a ; q[1] ← |0⟩ ; H(a) ; return q", "it is q[0] now"),
    # twice, or two in one place
    ("(a : 𝒬) : (q : 𝒬^2)", "q[0] ← a ; q[1] ← a ; return q", "it is q[0] now"),
    ("(a : 𝒬) : (q : 𝒬^2)", "q[0] ← a ; q[0] ← a ; return q", "it is q[0] now"),
    ("(a b : 𝒬) : (q : 𝒬^1)", "q[0] ← a ; q[0] ← b ; return q", "q[0] is a qubit already"),
    # in one branch, or in both with other qubits
    ("(a g : 𝒬) : (q : 𝒬^1)", "m ← M(Z(g)) ; if m { q[0] ← a } ; return q", "only one branch"),
    ("(a g : 𝒬) : (a : 𝒬)", "m ← M(Z(g)) ; if m { q[0] ← a } ; return a", "it is q[0] now"),
    (
        "(a b g : 𝒬) : (q : 𝒬^2)",
        "m ← M(Z(g)) ; if m { q[0] ← a ; q[1] ← b } else { q[0] ← b ; q[1] ← a } ; return q",
        "it is something else in each branch",
    ),
    # in a loop
    ("(a : 𝒬) : (q : 𝒬^3)", "for i ∈ {0..2} { q[i] ← a } ; return q", "it is q[0] now"),
    # both are returned
    ("(a : 𝒬) : (a : 𝒬, q : 𝒬^2)", "q[0] ← a ; q[1] ← |0⟩ ; return a, q", "it is q[0] now"),
    ("(a : 𝒬) : (a : 𝒬, q : 𝒬^2)", "q[0] ← a ; q[1] ← |0⟩", "it is q[0] now"),
    # another program has done it
    ("(a : 𝒬) : (a : 𝒬, q : 𝒬^2)", "q ← Put(a) ; return a, q", "Put has taken it"),
    ("(a : 𝒬) : (q : 𝒬^2)", "q ← Put(a) ; CX(a, q[0]) ; return q", "Put has taken it"),
    ("(a : 𝒬) : (q r : 𝒬^2)", "q ← Put(a) ; r ← Put(a) ; return q, r", "Put has taken it"),
    # a part of a register, or all of it
    ("(b : 𝒬^2) : (b : 𝒬^2)", "c ← b[0] ; return b", "b[0] cannot get another name"),
    ("(b : 𝒬^2) : (c : 𝒬^2)", "c ← b ; return c", "b cannot get another name"),
]


@pytest.mark.parametrize("head, body, message", NAMES)
def test_a_qubit_never_has_two_names(head, body, message):
    with pytest.raises(LanguageError) as error:
        _ = program(PUT + f"def A {head} ≔ {body}").cases
    assert message in str(error.value)


def test_after_another_name_the_old_one_is_free():
    """The new a is another qubit, and not q[0]."""
    q = program(
        "def A (a : 𝒬) : (a : 𝒬, q : 𝒬^2) ⊨ X(a) ↦ X(q[0]), Z(a) ↦ Z(q[0]), 1 ↦ Z(a) ≔ "
        "q[0] ← a ; q[1] ← |0⟩ ; a ← |0⟩ ; return a, q"
    )
    assert not q.proof.gap and len(q.cases[0].qubits) == 3


@pytest.mark.parametrize("body, message", BODIES)
def test_programs_without_a_meaning(body, message):
    q = program(f"def A (a b : 𝒬) : (a b : 𝒬) ≔ {body}")
    with pytest.raises(LanguageError) as error:
        _ = q.cases
    assert message in str(error.value)


@pytest.mark.parametrize(
    "text, message",
    [
        ("def A (a a : 𝒬) : (a : 𝒬) ≔ skip", "two parameters have the name a"),
        ("def A (a : 𝒬) : (a a : 𝒬) ≔ return a, a", "two results have the same name"),
        ("def A (a : 𝒬) : 𝒬 ≔ skip", "has to say what it returns"),
        ("def A (a : 𝒬) : (x y : 𝒬) ≔ return a, a", "are returned twice"),
        ("def A (a : 𝒬) : (a : 𝒬^2) ≔ return a", "is not of the type 𝒬^2"),
        ("def A (a : 𝒬) : 𝔹 ≔ return a", "is not of the type 𝔹"),
        ("def A (a : Foo) : 𝒬 ≔ return a", "Foo is not a type"),
        (
            "def A (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(a) ≔ b ← |0⟩",
            "a cannot be used here: it goes in, so it can stand only before ↦",
        ),
        (
            "def A (a : 𝒬) : (b : 𝒬) ⊨ X(b) ↦ X(b) ≔ b ← |0⟩",
            "b cannot be used here: it comes out, so it can stand only after ↦",
        ),
        ("def A (a : 𝒬) : 𝒬 ⊨ X(a) ↦ (−1)^m·X(a) ≔ m ← M(X(a)) ; return a", "there is no m here"),
        ("def A (a : 𝒬) : (a : 𝒬) ⊨ X(a)·Z(a) ↦ X(a) ≔ skip", "its square is −1"),
        # a qubit that was given away
        (
            "def B (a : 𝒬) : () ≔ skip def A (a : 𝒬) : (a : 𝒬) ≔ B(a)",
            "a cannot be used here: B has taken it",
        ),
        (
            "def B (a : 𝒬) : (a : 𝒬) ≔ skip def A (a : 𝒬) : (a b : 𝒬) ≔ b ← B(a)",
            "a cannot be used here: B has taken it",
        ),
        (
            "def B (a : 𝒬) : (b : 𝒬) ≔ b ← |0⟩ def A (a : 𝒬) : (a : 𝒬) ≔ B(a)",
            "B returns something new, which needs a name",
        ),
    ],
)
def test_definitions_without_a_meaning(text, message):
    q = program(text)
    with pytest.raises(LanguageError) as error:
        _ = q.flows
    assert message in str(error.value)


def test_names_after_another_program():
    swap = """def Swap (a b : 𝒬) : (b a : 𝒬) ≔ return b, a
        def A (a b : 𝒬) : (a b : 𝒬) ⊨ X(a) ↦ X(b), Z(b) ↦ Z(a) ≔ a, b ← Swap(a, b)"""
    assert not program(swap).proof.wrong
    q = program(RIGHT["one program in another"])
    assert "c ← Teleport(b)" in str(q.proof)
    assert q.cases[0].qubits == ["a", "b", "c"]


def test_a_new_qubit_does_not_touch_what_was_given_away():
    """`a` is new after it was returned under another name, so `b` stays as it is."""
    q = program("""def B (a : 𝒬) : (a : 𝒬) ≔ skip
        def A (a : 𝒬) : (a b : 𝒬) ⊨ X(a) ↦ X(b), 1 ↦ Z(a) ≔ b ← B(a) ; a ← |0⟩""")
    assert not q.proof.wrong
    assert len(q.cases[0].qubits) == 2


# Recursion


def test_recursion_for_every_number():
    q = program(TRY)
    assert q.missing == ["n"]
    assert "for n = 0" in str(q.proof) and "for n + 1, if it is right for n" in str(q.proof)
    assert "theorem flow1 (k : ℕ)" in q.proof.lean
    with pytest.raises(ValueError, match="a circuit needs a value for n"):
        q.compile(unproved=True)
    assert q(n=3).name == "Try(n = 3)"
    with pytest.raises(TypeError):
        q(m=3)
    with pytest.raises(ValueError):
        q(n=-1)


@pytest.mark.parametrize(
    "case, message",
    [
        ("A(a, n) ; H(a)", "needs this form"),
        ("A(a, n) ; A(a, n)", "needs this form"),
        ("m ← M(X(a)) ; if m { A(a, n) ; H(a) }", "needs this form"),
        ("m ← M(X(a)) ; if m { A(a, n) } ; H(a)", "needs this form"),
        ("m ← M(X(a)) ; if m { A(a, n) } else { A(a, n) }", "needs this form"),
        ("for i ∈ {1..n} { X(a) } ; A(a, n)", "n has no value here"),
        ("A(a, n + 1)", "n has no value here"),
    ],
)
def test_recursion_that_needs_a_number(case, message):
    q = program(f"""def A (a : 𝒬, n : ℕ) : (a : 𝒬) ⊨ X(a) ↦ X(a) ≔
        match n {{ 0 ⇒ skip | n + 1 ⇒ {case} }}""")
    with pytest.raises(LanguageError) as error:
        _ = q.flows
    assert message in str(error.value)


# What is said about a program


def test_what_is_printed():
    q = program(TELEPORT)
    assert q.spec == "Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b)"
    assert q.program.splitlines()[1] == "  x ← M(X(a)·X(b)) ;"
    assert str(q.proof).split("\n\n")[2].splitlines() == [
        "  Z(a) ↦ Z(b)",
        "  1  { Z(a) }          b ← |0⟩            { Z(a)·Z(b) }     by H-init",
        "  2  { Z(a)·Z(b) }     x ← M(X(a)·X(b))   { Z(a)·Z(b) }     by H-meas, X(a)·X(b) commutes",
        "  3  { Z(a)·Z(b) }     z ← M(Z(a))        { (−1)^z·Z(b) }   by H-meas, Z(a) = (−1)^z",
        "  4  { (−1)^z·Z(b) }   Z(b)^x             { (−1)^z·Z(b) }   by H-pauli, Z(b) commutes",
        "  5  { (−1)^z·Z(b) }   X(b)^z             { Z(b) }          by H-pauli, X(b) anticommutes",
        "  ∴  { Z(a) } Teleport { Z(b) }   by H-seq, lines 1 to 5",
    ]


def test_the_line_that_is_wrong():
    q = program(WRONG["no correction"][0])
    with pytest.raises(Unproved) as error:
        q.compile()
    assert error.value.line == "x ← M(XX(a, b))"
    assert str(q.proof).split("\n\n")[1].splitlines() == [
        "  Z(a) ↦ Z(b)",
        "  2  { ? }      x ← M(XX(a, b))   { Z(b) }   ✗ measuring X(a)·X(b) destroys Z(b)",
        "  3  { Z(b) }   z ← M(Z(a))       { Z(b) }   by H-meas, Z(a) commutes",
        "  ✗ for x = 0, z = 1: Z(a) becomes −Z(b)",
    ]


def test_two_ways_to_use_a_discarded_shot():
    """`if m { abort }` makes Z(a) = 1, but what Z(a) was before is known, too."""
    body = "m ← M(Z(a)) ; if m { abort }"
    q = program(f"def A (a : 𝒬) : (a : 𝒬) ⊨ 1 ↦ Z(a), Z(a) ↦ Z(a), Z(a) ↦ 1 ≔ {body}")
    assert not q.proof.wrong and not q.proof.empty
    q = program(f"def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ {body}")
    assert q.proof.wrong


def test_a_program_that_discards_every_shot():
    """It meets every specification, so the status must not look as if something were said."""
    texts = [
        "def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a), X(a) ↦ X(a) ≔ abort",
        "def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ a ← |1⟩ ; m ← M(Z(a)) ; if m { abort }",
        "def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a) ≔ m ← M(Z(a)) ; if m { abort } else { abort }",
    ]
    for q in [*map(program, texts), program(TRY)(n=0)]:
        assert q.proof.empty
        assert "EVERY SHOT IS DISCARDED" in q.review
    assert not program(TRY).proof.empty
    assert "SHOTS CAN BE DISCARDED" in program(TRY).review


def test_review_of_what_is_open():
    q = program("def A (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b) ≔ b ← |0⟩ ; x ← M(XX(a, b)) ; Z(b)^x")
    assert "Here is 1." in q.review
    assert "what becomes of: Z(a)" in q.review and "at the end: Z(b)" in q.review
    assert "Nothing is open" in program(TELEPORT).review
    # YY is a product of the two others: nothing new
    q = program(RIGHT["bell"])
    assert "Nothing is open" in q.review


def test_review_of_what_is_impossible():
    q = program(WRONG["impossible"][0])
    assert "IMPOSSIBLE: Z(a) ↦ Z(a) together with X(a) ↦ Z(a)" in q.review
    q = program("def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a), Z(a) ↦ X(a), Y(a) ↦ Y(a) ≔ H(a)")
    assert "Together they say that 1 is −1" in q.review
    q = program("def A (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ Z(a), Z(a) ↦ X(a), Y(a) ↦ −Y(a) ≔ H(a)")
    assert "IMPOSSIBLE" not in q.review and not q.proof.wrong


# Lean, and what is kept


def test_without_lean_nothing_is_proved(without_lean):
    q = program(TELEPORT)
    assert "no Lean here" in str(q.proof.status)
    with pytest.raises(Unproved, match="no Lean here"):
        q.compile()
    marked = q.compile(unproved=True)
    assert str(marked).startswith("# Teleport: SPECIFICATION NOT PROVED\n")
    assert clifford.parse(str(marked)) == marked.program


def record(folder, q, **what):
    """What another computer has left in the folder."""
    RULES.ask(q.proof.lean, 2)
    place = folder / lean.fingerprint(q.proof.lean)
    place.mkdir()
    (place / "Proof.lean").write_text(q.proof.lean, encoding="utf-8")
    answer = {"good": True, "lean": "v4.29.1", "rules": "1234", "day": "2026-12-26", **what}
    (place / "answer.json").write_text(json.dumps(answer), encoding="utf-8")
    return place


def test_a_record_is_no_check(without_lean):
    q = program(TELEPORT)
    assert "no record" in q.proof.status
    record(without_lean, q, here=True)  # it arrives later, and the same object finds it
    assert str(q.proof.status) == (
        "○ proof checked by Lean 4.29.1 (recorded 2026-12-26), and every line checked again here by Python"
    )
    assert q.compile().mark == ""
    assert q.proof.check() == q.proof.status  # without Lean, nothing changes
    assert "no record" in program(TRY)(n=2).proof.check()


def test_a_folder_without_the_compiled_rules_is_an_error(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="not compiled there"):
        _ = program(TELEPORT).proof.answer


@pytest.mark.parametrize("what", ["other text", "bad answer", "no json", "refused"])
def test_records_that_do_not_count(without_lean, what):
    q = program(TELEPORT)
    place = record(without_lean, q, good=what != "refused")
    if what == "other text":
        (place / "Proof.lean").write_text("theorem", encoding="utf-8")
    elif what == "bad answer":
        (place / "answer.json").write_text('{"good": true, "more": 1}', encoding="utf-8")
    elif what == "no json":
        (place / "answer.json").write_text("true", encoding="utf-8")
    assert "NOT PROVED" in str(program(TELEPORT).proof.status)


def test_the_specification_is_a_part_of_the_fingerprint():
    texts = {program(t).proof.lean for t in (TELEPORT, TELEPORT.replace(", Z(a) ↦ Z(b)", ""))}
    assert len({lean.fingerprint(t) for t in texts}) == 2


def test_the_status_says_for_which_numbers(without_lean):
    """The printed specification has (n : ℕ), so the status must not sound as if it was right for every n."""

    def status(q):
        q.proof._answer = lean.Answer(True, "", True, "v4", "", "")
        return str(q.proof.status)

    assert status(program(TELEPORT)) == "✓ proved, checked by Lean 4"
    assert status(program(TRY)) == "✓ proved for every n, checked by Lean 4"
    assert status(program(TRY)(3)) == "✓ proved for n = 3, checked by Lean 4"
    assert status(program(FAULT)(k=2)) == "✓ proved for k = 2, checked by Lean 4"
    family = Code(Surface.definition, theorem=Surface.theorem)
    assert status(family) == "✓ proved for every d ≥ 1, checked by Lean 4"


def test_no_specification_is_no_proof():
    q = program("def A (a : 𝒬) : (a : 𝒬) ≔ H(a)")
    assert "NOT PROVED: there is no specification" in str(q)
    with pytest.raises(Unproved):
        q.compile()


# Operators


def test_words_against_matrices():
    x, z = np.array([[0, 1], [1, 0]]), np.diag([1, -1])

    def matrix(w):
        out = np.eye(1)
        for q in range(2):
            one = np.linalg.matrix_power(x, w.x >> q & 1) @ np.linalg.matrix_power(z, w.z >> q & 1)
            out = np.kron(out, one)
        return 1j**w.a * out

    words = [Word(a, b, c) for a in range(4) for b in range(4) for c in range(4)]
    for v in words:
        assert v.observable == np.allclose(matrix(v) @ matrix(v), np.eye(4))
        for w in words:
            assert np.allclose(matrix(v * w), matrix(v) @ matrix(w))
            assert v.commutes(w) == np.allclose(matrix(v) @ matrix(w), matrix(w) @ matrix(v))


def test_a_notebook_shows_the_same_text():
    q, five = program(RIGHT["a flag"]), Surface(3)
    wrong = program(WRONG["no correction"][0])
    for shown in (
        q,
        q.spec,
        q.program,
        q.proof,
        q.review,
        wrong.proof,
        five,
        five.proof,
        five.program,
    ):
        whole = shown._repr_html_()
        assert ("<iframe" in whole) == (shown in (q, five))  # they have a diagram
        text = whole.partition("<summary>As a text</summary>")[2] or whole
        text = re.sub(r"<style>.*</style>|<[^<>]+>", "", text)
        text, plain = html.unescape(text), shown.brief
        if shown in (q.proof, wrong.proof, five.proof):  # a table
            text, plain = ("".join(x.split()) for x in (text, plain))
        assert text == plain and str(shown) == shown.text
    assert '<span class="result">m</span>' in q.proof._repr_html_()
