"""Loops with a limit, and counters: `scalerqec.logicalq._counted`."""

import re
from pathlib import Path

import pytest

import scalerqec.logicalq
from scalerqec import NoiseModel, logical_error_rate
from scalerqec.language import LanguageError
from scalerqec.logicalq import CX, 𝒬, X, Z, ensures, measure, program, zero

ZZ_TEXT = """
def ZZ (q : 𝒬²) : 𝒬² ⊗ 𝔹 ⊨ Z(q[0])·Z(q[1]) ↦ (−1)^s, X(q[0])·X(q[1]) ↦ X(q[0])·X(q[1]) ≔
  a ← |0⟩ ; CX(q[0], a) ; CX(q[1], a) ; s ← M(Z(a)) ; return q, s
"""
PLUS = "rounds ← rounds + 1 ; "


def agree(bound="1 ≤ rounds ≤ 3", most="3", turn=PLUS, end=""):
    """Measure Z·Z twice, until both results are the same, but at most `most` times."""
    return program(
        ZZ_TEXT
        + f"""
def Agree (q : 𝒬²) : 𝒬² ⊗ 𝔹 ⊗ ℕ ⊨ Z(q[0])·Z(q[1]) ↦ (−1)^s, {bound} ≔
  rounds ← 0 ; again ← 1 ;
  while again = 1 max {most} {{ q, s ← ZZ(q) ; q, t ← ZZ(q) ; {turn}again ← s ⊕ t }} ;
  {end}return q, s, rounds"""
    )


def test_a_loop_and_its_counter_have_a_proof():
    made = agree()
    assert made.proof.gap == ""
    assert "while again = 1 max 3 then go on {" in str(made)
    assert "1 ≤ rounds ≤ 3\n  …\n  rounds ← rounds + 1\n  if … {" in made.proof.text
    lean = str(made.proof.lean)
    assert "theorem bound1 : counted.Between 1 3" in lean and "#print axioms bound1" in lean
    assert agree().proof.theorems == lean.count("#print axioms ") == 2
    assert "theorem counted_right : counted.plain = circuit" in lean
    # the circuit has no counter: two rounds of ZZ in each of three turns
    assert (
        "rounds"
        not in lean.split("def circuit")[1]
        .split("def counted", maxsplit=1)[0]
        .split("#guard", maxsplit=1)[0]
    )


@pytest.mark.parametrize(
    "changed, allowed",
    [
        (dict(bound="1 ≤ rounds ≤ 2"), "1 ≤ rounds ≤ 3"),
        (dict(bound="2 ≤ rounds ≤ 3"), "1 ≤ rounds ≤ 3"),
        (dict(bound="rounds = 1"), "1 ≤ rounds ≤ 3"),
        (dict(turn=""), "0 ≤ rounds ≤ 0"),
        (dict(turn=PLUS * 2), "2 ≤ rounds ≤ 6"),
        (dict(most="4"), "1 ≤ rounds ≤ 4"),
        (dict(end="if s = 1 { rounds ← rounds + 1 } ; "), "1 ≤ rounds ≤ 4"),
    ],
)
def test_a_bound_that_the_steps_do_not_allow(changed, allowed):
    gap = agree(**changed).proof.gap
    assert gap.startswith("the specification says ") and gap.endswith(
        f"the program allow {allowed}"
    )


@pytest.mark.parametrize("bound", ["rounds ≤ 3", "0 ≤ rounds ≤ 9", "1 ≤ rounds ≤ 3"])
def test_a_wider_bound_is_true_as_well(bound):
    assert agree(bound).proof.gap == ""
    assert agree("rounds = 1", most="1").proof.gap == ""


@pytest.mark.parametrize(
    "changed, message",
    [
        (dict(bound="1 ≤ again ≤ 3"), "a line about a counter that the program returns is"),
        (dict(bound="1 ≤ rounds"), "a line about a counter that the program returns is"),
        (dict(bound="1 ≥ rounds"), "expected '↦'"),
        (dict(most="0"), "this loop runs at most 0 times"),
        (dict(most="3 then stop"), "at its limit a loop can 'go on' or 'discard'"),
    ],
)
def test_what_is_refused(changed, message):
    with pytest.raises(LanguageError) as error:
        _ = agree(**changed).proof.gap
    assert message in str(error.value)


def test_a_loop_without_a_limit():
    with pytest.raises(LanguageError, match="how often the loop runs at most"):
        program("def A (a : 𝒬) : 𝒬 ≔ u ← 1 ; while u = 1 { u ← M(Z(a)) } ; return a")


@program
def ZZ(q: 𝒬**2):
    a = zero()
    CX(q[0], a)
    CX(q[1], a)
    s = measure(Z(a))
    ensures(q in 𝒬**2, Z(q[0]) * Z(q[1]) >> (-1) ** s, X(q[0]) * X(q[1]) >> X(q[0]) * X(q[1]))
    return q, s


@program(most=3)
def Agree(q: 𝒬**2):
    rounds, again = 0, 1
    while again:
        q, s = ZZ(q)
        q, t = ZZ(q)
        rounds = rounds + 1
        again = s ^ t
    ensures(q in 𝒬**2, Z(q[0]) * Z(q[1]) >> (-1) ** s, 1 <= rounds <= 3)
    return q, s, rounds


def test_the_same_as_a_python_function():
    assert Agree.definition.body == agree().definition.body
    assert Agree.definition.bounds == agree().definition.bounds
    assert Agree.proof.gap == ""
    # and back
    text = agree().python
    assert text.startswith("@program(most=3)\ndef Agree(") and "    while again:\n" in text
    assert "1 <= rounds <= 3" in text
    with pytest.raises(ValueError, match="at least 1, not 0"):
        program(most=0)
    with pytest.raises(ValueError, match='"go on" or "discard"'):
        program(most=3, then="fail")
    with pytest.raises(ValueError, match="in a text, every loop says it itself"):
        program(ZZ_TEXT, most=3)


def test_the_mean_of_a_counter():
    """The two results of a turn differ with the probability 2·m·(1 − m), if m is that of a wrong result."""
    m = 0.05
    differ = 2 * m * (1 - m)
    found = logical_error_rate(Agree.trial(unproved=True), noise=NoiseModel(0, p_meas=m))
    assert found.method == "exact"
    assert found.details["program"]["counts"]["rounds"] == pytest.approx(1 + differ + differ**2)


def test_the_page(tmp_path):
    """The example in docs/language.md."""
    page = Path(__file__).parents[2] / "docs/language.md"
    if not page.exists():
        pytest.skip("the documentation is not part of this copy")
    part = page.read_text(encoding="utf-8").split("### A loop that ends by its results")[1]
    (text,) = re.findall(r"```python\n(.*?)```", part.split("\n### ")[0], re.DOTALL)
    space = {k: getattr(scalerqec.logicalq, k) for k in scalerqec.logicalq.__all__}
    file = tmp_path / "page.py"  # a function is read from its file
    file.write_text(text, encoding="utf-8")
    exec(compile(text, str(file), "exec", dont_inherit=True), space)
    assert space["Agree"].proof.gap == ""
    assert "while again = 1 max 3 then go on {" in str(space["Agree"])


def test_many_results_in_a_condition_are_checked_twice_in_no_time():
    """Lean's text is read again by a second checker. A sum of 24 results is one sum there, not 2²⁴ cases."""
    parity = " ⊕ ".join(f"s{i}" for i in range(24))
    steps = " ; ".join(f"q, s{i} ← ZZ(q)" for i in range(24))
    made = program(
        ZZ_TEXT
        + f"""
def Flip (q : 𝒬²) : 𝒬² ⊨ Z(q[0])·Z(q[1]) ↦ Z(q[0])·Z(q[1]) ≔
  {steps} ; if {parity} = 1 {{ X(q[0]) ; X(q[1]) }} ; return q"""
    )
    assert made.proof.gap == made.proof.again == ""
