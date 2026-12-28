"""Noise on some of the qubits: ``Flip(p) on {q[0], q[1]}``. The decoder does not know the set, and the theorem says it."""

import re
from dataclasses import replace
from fractions import Fraction

import pytest

from scalerqec import theorem
from scalerqec.claims.assertion import LATER, read
from scalerqec.claims.derived import Derivation
from scalerqec.claims.theorems import NoRule
from scalerqec.language.python import run
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import *
from scalerqec.logicalq._lean import RULES, Proved

from .theorems import FIVE, THREE

RATE = "= 3·p² − 2·p³ }"


@pytest.fixture(autouse=True)
def no_lean(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Proved, "library", replace(RULES, records=RULES.records))


def two(on="{q[0], q[1]}", ends="≤ p²", text=THREE):
    """The theorem Rep3Memory with noise on some of the qubits."""
    text = text.replace("∥ Flip(p) ∥", f"∥ Flip(p) on {on} ∥").replace(RATE, f"{ends} }}")
    return text.replace("Rep3Memory", "TwoOfThree")


TWO = theorem(two())
Rep3, Wait, Flip, Majority = TWO.circuit.library["Rep3"], TWO.circuit, TWO.noise, TWO.decoder


@theorem
def TwoOfThree(p: ℝ, x: 𝔹, q: Rep3):
    requires(0 <= p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p).on(q[0], q[1]):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p**2)


def test_the_set_stands_in_the_theorem():
    assert "∥ Flip(p) on {q[0], q[1]} ∥ c ← Majority(d)" in str(TWO)
    assert read(str(TWO.tree)) == TWO.tree
    assert " on " not in str(theorem(THREE)) and not theorem(THREE).tree.on
    assert "acts once, on q[0] and q[1], before the program" in str(TWO.review)
    assert "acts once, on the qubits of q, before the program" in str(theorem(THREE).review)


def test_a_python_function_is_the_same_theorem():
    assert TwoOfThree.tree == TWO.tree and TwoOfThree.proof.lean == TWO.proof.lean
    assert "    with Flip(p).on(q[0], q[1]):\n        q, d = Wait(q)\n" in TWO.python
    here = {**globals()}
    run(TWO.python, "test", here)
    assert here["TwoOfThree"].tree == TWO.tree
    run(theorem(THREE).python, "test", here)
    assert here["Rep3Memory"].tree == theorem(THREE).tree  # nothing about places, as before
    for nothing in ".on()", ".on(places=q)":
        with pytest.raises(LanguageError, match=re.escape("as in Flip(p).on(q[0], q[1])")):
            run(TWO.python.replace(".on(q[0], q[1])", nothing), "test", dict(here))


def test_the_table_has_the_errors_that_can_happen():
    rows = [" ".join(row.split()) for row in TWO.table.text.splitlines()]
    assert rows[4:8] == [
        "no error 00 0 0 no (1 − p)²",
        "X(q[1]) 11 0 0 no p·(1 − p)",
        "X(q[0]) 10 1 1 no p·(1 − p)",
        "X(q[0])·X(q[1]) 01 1 0 yes p²",
    ]


@pytest.mark.parametrize(
    ("on", "rate"),
    [("{q[1], q[2]}", "p²"), ("{q[2], q[0]}", "p²"), ("{q[2]}", "0"), ("{q[0], q[1], q[2]}", None)],
)
def test_other_sets(on, rate):
    """Two flips are more than the majority can correct, and one flip is not."""
    table = theorem(two(on)).table.text
    assert f"ℙ[E] = {rate or '3·p² − 2·p³'}\n" in table


def test_the_decoder_gets_the_graph_of_all_qubits():
    whole = theorem(THREE)
    p = Fraction(1, 10)
    assert TWO.experiment.model(p) == whole.experiment.model(p)
    assert len(TWO.experiment.errors.flips) == 2 and len(TWO.experiment.drawn.flips) == 3


def test_the_print_says_what_the_graph_is():
    """Nobody may think that the decoder knows the set: the row of g is open, although no open line has a g."""
    says = "the graph of Flip(p) on all qubits of q: "
    for view in (TWO.proof.view(), TWO.proof.view(1).open(4)):
        rows = " ".join(str(view).split())
        assert says in rows and "the errors happen only on q[0], q[1]" in rows
    whole = " ".join(str(theorem(THREE).proof.view()).split())
    assert says not in whole and "happen only" not in whole


def test_the_finder_does_not_claim_a_lower_end():
    """Two flips have no twin among the errors that can happen, so H-twins says nothing here."""
    exact = theorem(two(ends="= p²"))
    with pytest.raises(NoRule, match="H-twins found no lower end"):
        Derivation(exact.experiment, exact.built)
    assert "NOT PROVED" in str(exact) and "REFUTED" not in str(exact)
    lines = [x.text for x in Derivation(TWO.experiment, TWO.built).lines]
    assert lines[-2:] == ["ℙ[ |T| > 1 ] = p²", "ℙ[E] ≤ ℙ[ |T| > 1 ] = p²"]


@pytest.mark.parametrize("ends", ["= 2·p²", RATE[:-2], "≤ p³"])
def test_another_number_is_refuted(ends):
    assert "REFUTED: for p = 1/100" in theorem(two(ends=ends)).proof.status


def test_the_measured_rate_is_with_the_same_noise():
    found = TWO.measured(0.2, x=1, seed=3)
    assert "Flip(p) on {q[0], q[1]}" in found.noise
    assert found.low <= 0.04 <= found.high < 0.104  # with noise on all three qubits it is 0.104


@pytest.mark.parametrize(
    ("on", "at", "says"),
    [
        ("{q[0], q[0]}", "q[0]}", "q[0] stands twice in the set"),
        ("{q[0], q[3]}", "q[3]", "q[3] is no qubit of q, which has q[0], q[1] and q[2]"),
        ("{q}", "q}", "q is no qubit of q, which has q[0], q[1] and q[2]"),
        ("{X(q[0])}", "X(q[0])", "X(q[0]) is no qubit: write each one with its number"),
        ("{r[0]}", "r[0]", "r does not go into the program, so it has no noise"),
        ("{}", "}", "expected the qubits with this noise, such as {q[0], q[1]}"),
        ("{q[0] q[1]}", "q[1]", "expected '}' after the qubits with this noise"),
        ("q[0]", "q[0]", "expected '{' and the qubits with this noise"),
        ("{q[i] | i < 2}", "| i", f"a set with a condition: {LATER}"),
    ],
)
def test_a_mistake_has_its_place(on, at, says):
    text = two(on)
    with pytest.raises(LanguageError, match=re.escape(says)) as error:
        theorem(text).experiment
    row = text.splitlines()[-1]
    column = row.index(at, row.index(" on ")) + 1
    assert error.value.place == (len(text.splitlines()), column)


def test_the_message_for_many_qubits_is_short():
    five = FIVE.replace("∥ Depolarize(p) ∥", "∥ Depolarize(p) on {q[7]} ∥")
    with pytest.raises(LanguageError, match=re.escape("which has q[0] to q[4]")):
        theorem(five).experiment


def test_only_noise_at_round_has_places():
    """A rule for the measurements would stay on all of them, and the theorem would say something else."""
    more = two().replace("joint ↦ nothing", "joint ↦ wrong(p)")
    assert more != two()
    with pytest.raises(NoRule, match="has more than 'at round', and only this can be on some"):
        theorem(more).experiment.errors


def test_an_example_is_one_of_the_errors_that_can_happen():
    promise = TWO.proof.tree.lines[3]
    assert "|T| = 2" in TWO.proof.example(promise, ["X[0]", "X[1]"])[0]
    with pytest.raises(
        ValueError, match=re.escape("X[2] is no error of this noise. There are X(q[0]), X(q[1])")
    ):
        TWO.proof.example(promise, ["X[2]"])
