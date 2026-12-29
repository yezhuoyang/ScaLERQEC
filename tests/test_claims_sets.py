"""A noise model with sets of qubits: the theorem says which qubits they have, in the text, in Python, and below the noise as Lean prints it."""

from dataclasses import replace

import pytest

from scalerqec import theorem
from scalerqec.claims.assertion import read
from scalerqec.claims.derived import Derivation, _commas, says
from scalerqec.claims.first import FirstDerivation
from scalerqec.claims.runs import NoRule
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import *
from scalerqec.logicalq._lean import RULES, Proved

from .test_claims_rounds import TEXT, THEOREM
from .theorems import THREE

FLIPS = """noise Flips (p : ℝ) (left right : Set 𝒬) ⊨ p ≤ 1/2, independent, local, Pauli ≔
  at round (a) if a ∈ left ↦ {X : p} ; at round (a) if a ∈ right ↦ {X : 2·p} ;
  at round ↦ nothing ; joint, measure ↦ nothing
"""
ONE = "let left ≔ {q[i] | i ∈ {0..2}}, let right ≔ {}"


@pytest.fixture(autouse=True)
def no_lean(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Proved, "library", replace(RULES, records=RULES.records))


def of(sets, noise="Flips(p, left, right)", model=FLIPS):
    """The theorem Rep3Memory with this noise."""
    first, last = THREE.index("noise Flip"), THREE.index("decoder Majority")
    text = f"{THREE[:first]}{model}\n{THREE[last:]}".replace("Flip(p)", noise)
    return text.replace("0 ≤ p ≤ 1/2, {", f"0 ≤ p ≤ 1/4, {sets}, {{").replace("Rep3Memory", "Sides")


SIDES = theorem(of(ONE))
Rep3, Wait, Flips, Majority = (
    SIDES.circuit.library["Rep3"],
    SIDES.circuit,
    SIDES.noise,
    SIDES.decoder,
)


@theorem
def Sides(p: ℝ, x: 𝔹, q: Rep3):
    requires(0 <= p <= 1 / 4, Z̄(q) == (-1) ** x)
    left = {q[i] for i in range(3)}
    right = set()
    with Flips(p, left, right):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)


def lines(of):
    """What stands below the noise."""
    printed = says(Derivation(of.experiment, of.built))
    first = printed.index("Flips(p, left, right)") + 1
    return printed[first:-1]


def test_the_sets_stand_below_the_noise():
    """One range, and an empty set. Lean compares these lines with its own."""
    want = ["  left ≔ {q[i] | i ∈ {0..2}}", "  right ≔ {}"]
    assert lines(SIDES) == want == lines(Sides)
    text = SIDES.proof.lean.text
    assert '  "  left ≔ {q[i] | i ∈ {0..2}}",\n  "  right ≔ {}",\n' in text
    assert 'def data : Data := ⟨[("left", [[0], [1], [2]]), ("right", [])], []⟩' in text
    assert "  data := Noise.Checked.data" in text
    assert "out of X(q[0]), X(q[1]), X(q[2]), each with probability p" in str(SIDES.proof.derived)


@pytest.mark.parametrize(
    ("sets", "same"),
    [
        (ONE, ONE),
        ("let left ≔ {q[1], q[0], q[2]}, let right ≔ {}", ONE),
        ("let left ≔ {q[0], q[2]}, let right ≔ {q[1]}",) * 2,  # two ranges
        (
            "let left ≔ {q[2·i] | i ∈ {0..1}}, let right ≔ {q[1]}",
            "let left ≔ {q[0], q[2]}, let right ≔ {q[1]}",
        ),
        ("let left ≔ {}, let right ≔ {q[i] | i ∈ {1..2}}",) * 2,
    ],
)
def test_the_printed_text_is_the_same_theorem(sets, same):
    of_text = theorem(of(sets))
    assert f"0 ≤ p ≤ 1/4, {same}, {{" in str(of_text.tree)
    assert read(str(of_text.tree)) == of_text.tree == theorem(of(same)).tree


def test_the_same_sets_in_each_round():
    first = f"{TEXT[: TEXT.index('noise Flip')]}{FLIPS}\n{TEXT[TEXT.index('decoder Fewest') :]}"
    last = THEOREM.replace("Flip(p)", "Flips(p, left, right)")
    last = last.replace(
        "0 ≤ p ≤ 1/2, {", "0 ≤ p ≤ 1/4, let left ≔ {q[2], q[1], q[0]}, let right ≔ {}, {"
    )
    rounds = theorem(first + last)
    assert says(FirstDerivation(rounds.experiment, rounds.built))[4:] == [
        "for t ∈ {0..1} { (q, a[t] ← Wait(q)) ∥ Flips(p, left, right) }",
        "(q, d ← Checks(q, a)) ∥ nothing",
        "  left ≔ {q[i] | i ∈ {0..2}}",
        "  right ≔ {}",
        "c ← Fewest(d)",
    ]
    assert rounds.experiment.sets == {"left": (0, 1, 2), "right": ()}


def test_python_and_text_are_the_same_theorem():
    assert Sides.tree == SIDES.tree and str(Sides) == str(SIDES)
    code = str(SIDES.python)
    assert "    left = {q[i] for i in range(3)}\n    right = set()\n    with Flips(p" in code
    two = theorem(of("let left ≔ {q[0], q[2]}, let right ≔ {q[1]}"))
    assert "    left = {q[0], q[2]}\n    right = {q[1]}\n" in str(two.python)


def test_other_sets_are_another_theorem():
    sides = (
        "let left ≔ {q[0], q[1]}, let right ≔ {q[2]}",
        "let left ≔ {q[2]}, let right ≔ {q[0], q[1]}",
    )
    one, other = (theorem(of(x)) for x in sides)
    assert one.tree != other.tree
    assert one.experiment.sets == {"left": (0, 1), "right": (2,)}
    assert one.experiment.places.shares == (1, 1, 2)
    assert other.experiment.places.shares != one.experiment.places.shares


def test_the_review_says_which_qubits():
    says_it = "• The noise has these sets of qubits: left ≔ {q[i] | i ∈ {0..2}}, right ≔ {}.\n"
    assert says_it in str(SIDES.review)
    assert "sets of qubits" not in str(theorem(THREE).review)


def test_long_sets_have_several_lines():
    """The same as `commas` in Experiment.lean."""
    assert _commas("d ≔ ", ["a", "b"]) == ["d ≔ a, b"]
    assert _commas("", ["a" * 60, "b" * 38, "c"]) == ["a" * 60 + ", " + "b" * 38 + ",", "  c"]


@pytest.mark.parametrize(
    ("sets", "message"),
    [
        ("let left ≔ {q[0]}", "right is no parameter.* let right ≔ {q\\[0\\], q\\[1\\]}"),
        (ONE + ", let near ≔ {q[0]}", "no noise of this theorem has the set near"),
        (ONE + ", let left ≔ {q[0]}", "two things have the name left"),
        ("let left ≔ {q[0], q[0]}, let right ≔ {}", "stands twice"),
        ("let left ≔ {q[7]}, let right ≔ {}", "no qubit of q"),
        ("let left ≔ {r[0]}, let right ≔ {}", "r does not go into the program"),
        ("let left ≔ {q}, let right ≔ {}", "q is no qubit"),
        ("let left ≔ {q[i] | i ∈ {0..2} with i % 2 = 0}, let right ≔ {}", "a set with a condition"),
        ("let left ≔ {q[0] q[2]}, let right ≔ {}", "after the qubits of the set"),
    ],
)
def test_mistakes(sets, message):
    with pytest.raises(LanguageError, match=message):
        theorem(of(sets)).experiment


def test_a_number_is_no_set():
    turned = FLIPS.replace("(p : ℝ) (left right : Set 𝒬)", "(left right : Set 𝒬) (p : ℝ)")
    assert theorem(of(ONE, "Flips(left, right, p)", turned)).tree.sets == SIDES.tree.sets
    model = FLIPS.replace(
        "(p : ℝ) (left right : Set 𝒬)", "(p : ℝ) (left : Set 𝒬) (right : Set (𝒬 × 𝒬))"
    )
    model = model.replace(
        "at round (a) if a ∈ right ↦ {X : 2·p} ;",
        "gate₂(a, b) if (a, b) ∈ right ↦ {X(a) : p} after ;",
    )
    with pytest.raises(NoRule, match="only numbers and sets of qubits"):
        theorem(of(ONE, model=model)).experiment


def test_a_set_stands_above_the_noise():
    def late(p: ℝ, x: 𝔹, q: Rep3):
        requires(0 <= p <= 1 / 4, Z̄(q) == (-1) ** x)
        right = set()
        with Flips(p, left, right):
            q, d = Wait(q)
        left = {q[0]}  # noqa: F841
        c = Majority(d)
        ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)

    with pytest.raises(LanguageError, match="above the first with"):
        theorem(late)

    def full(p: ℝ, x: 𝔹, q: Rep3):
        requires(0 <= p <= 1 / 4, Z̄(q) == (-1) ** x)
        left = set(q)
        with Flips(p, left, left):
            q, d = Wait(q)
        c = Majority(d)
        ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)

    with pytest.raises(LanguageError, match="write set\\(\\)"):
        theorem(full)
