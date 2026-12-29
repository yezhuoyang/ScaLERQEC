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

from .test_claims_rounds import EVENT, LOOKUP, TEXT, THEOREM
from .test_claims_rounds import RATE as EXACT
from .theorems import FIRST, FIVE, THREE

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


def first(on="{q[0], q[1]}", ends="= 0"):
    """The theorem with the decoder that is only for errors on two qubits."""
    text = two(on, ends).replace("TwoOfThree", "FirstMemory").replace("← Majority", "← FirstOfTwo")
    return text.replace("theorem First", FIRST + "\ntheorem First")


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


def lines_of(text):
    """The numbered lines of a derivation, each with its rule."""
    rows = str(theorem(text).proof.derived).partition("\n\n")[2]
    return [" ".join(x.split()) for x in re.split(r"\n  (?=[\d∴])", "\n" + rows)[1:]]


def test_the_lower_end_is_the_promise_of_the_decoder():
    """Two flips have no twin among the errors that can happen, so H-twins says nothing here. But their syndrome is that of a flip of
    q[2], and Majority promises an answer for this flip.
    """
    assert lines_of(two(ends="= p²"))[1:] == [
        "2 ∀ T ⊆ g, |T| ≤ 1: { s = ∂T } Majority { c = L(T) } by H-decoder, the proof of Majority",
        "3 ∀ T, |T| > 1: ∃ T' ⊆ g, |T'| ≤ 1, ∂T' = ∂T, L(T') ≠ L(T) by the kernel",
        "4 ∀ T: { s = ∂T } Majority { E ⇔ |T| > 1 } by H-weaken, lines 1, 2 and 3",
        "5 ℙ[ |T| > 1 ] = p² by H-sum",
        "6 ℙ[E] = ℙ[ |T| > 1 ] = p² by H-promise, lines 4 and 5",
        "∴ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = p² } by Born's rule, line 6",
    ]
    assert lines_of(two(ends="≥ p²/2"))[3:7] == [
        "4 ∀ T, |T| > 1: { s = ∂T } Majority { E } by H-weaken, lines 1, 2 and 3",
        "5 ℙ[ |T| > 1 ] = p² by H-sum",
        "6 ℙ[E] ≥ ℙ[ |T| > 1 ] = p² by H-promise, lines 4 and 5",
        "7 ℙ[E] ≥ p²/2 by H-weaken, line 6",
    ]


def test_a_decoder_for_this_case():
    """Its specification is about the errors that can happen, and then the event never happens."""
    assert lines_of(first())[1:] == [
        "2 ∀ T ⊆ g, T[2] = 0: { s = ∂T } FirstOfTwo { c = L(T) } by H-decoder, the proof of FirstOfTwo",
        "3 ∀ T: T[2] = 0 by the kernel: no error that can happen is such an edge",
        "4 ℙ[E] = 0 by H-promise, lines 1, 2 and 3",
        "∴ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 0 } by Born's rule, line 4",
    ]
    assert "\n  T[2] ≔ 1 if X(q[2]) is in T, otherwise 0\n" in str(theorem(first()).proof)
    assert lines_of(first(ends="≤ p²"))[-3:-1] == [
        "4 ℙ[E] ≤ 0 by H-promise, lines 1, 2 and 3",
        "5 ℙ[E] ≤ p² by H-weaken, line 4",
    ]


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (
            first("{q[1], q[2]}", "≤ p"),
            "FirstOfTwo promises something only if T[2] = 0, and X(q[2]) can happen",
        ),
        (
            first(ends="≤ p").replace(" on {q[0], q[1]}", ""),
            "FirstOfTwo promises something only if T[2] = 0, and X(q[2]) can happen",
        ),
        (
            first(ends="≤ p²").replace("T[2] = 0", "T[2] = 1"),
            "FirstOfTwo promises something only if T[2] = 1, and X(q[2]) does not always happen",
        ),
        (
            first("{q[0]}", "≥ p²").replace("T[2] = 0", "T[2] = 1"),
            "FirstOfTwo promises something only if T[2] = 1, and X(q[2]) does not always happen",
        ),
    ],
)
def test_a_promise_about_other_errors(text, why):
    found = theorem(text)
    with pytest.raises(NoRule, match=re.escape(why)):
        Derivation(found.experiment, found.built)


def test_one_qubit_with_noise():
    """One error is never too many for Majority, so there is no line about ℙ[ |T| > 1 ]."""
    assert lines_of(two("{q[2]}", "= 0"))[-2] == "3 ℙ[E] = 0 by H-promise, lines 1 and 2"
    five = FIVE.replace("∥ Depolarize(p) ∥", "∥ Depolarize(p) on {q[3]} ∥")
    five = five.replace("10·p²·(1 − p)³ ≤ ℙ", "ℙ").replace("≤ 10·p² }", "= 0 }")
    assert "3 ℙ[E] = 0 by H-promise, lines 1 and 2" in lines_of(five)


def test_two_qubits_of_the_five():
    """The four bits have one syndrome for each error on one qubit, so two errors look like one error, and this holds for each letter."""
    five = FIVE.replace("∥ Depolarize(p) ∥", "∥ Depolarize(p) on {q[0], q[3]} ∥")
    five = five.replace("10·p²·(1 − p)³ ≤ ℙ", "ℙ").replace("≤ 10·p² }", "= p² }")
    assert lines_of(five)[-2] == "6 ℙ[E] = ℙ[ |T| > 1 ] = p² by H-promise, lines 4 and 5"


def test_the_noise_on_all_qubits_has_the_lines_of_before():
    for text in (THREE, FIVE):
        assert "⊆" not in str(theorem(text)) and ".only" not in theorem(text).proof.lean


@pytest.mark.parametrize("ends", ["= 2·p²", RATE[:-2], "≤ p³"])
def test_another_number_is_refuted(ends):
    assert "REFUTED: for p = 1/100" in theorem(two(ends=ends)).proof.status


def rounds(on, ends):
    """Two rounds, each with noise on these qubits, and once more without noise. The decoder knows each single error."""
    text = THEOREM.replace("∥ Flip(p) }", f"∥ Flip(p) on {on} }}").replace(EXACT, f"{EVENT} {ends}")
    return TEXT[: TEXT.index("decoder Fewest")] + LOOKUP + text.replace("Fewest", "Lookup")


@pytest.mark.parametrize(
    ("on", "ends", "last"),
    [("{q[0]}", "≤ p²", "ℙ[ |T| > 1 ] = p²"), ("{q[0], q[2]}", "≤ 6·p²", "6·p²")],
)
def test_several_rounds(on, ends, last):
    found = theorem(rounds(on, ends))
    assert read(str(found.tree)) == found.tree and found.proof.gap == ""
    here = {**globals(), **found.programs, "Lookup": found.decoder}
    run(found.python, "test", here)
    assert here["TwoRounds"].tree == found.tree
    qubits = on.strip("{}")
    assert f"something; the errors happen only on {qubits}\n" in found.proof.derived
    assert last in lines_of(rounds(on, ends))[-2]
    assert " of each one, on the qubits that the text names." in found.review
    asked = ", ".join(f'("q", {x[2]})' for x in qubits.split(", "))
    assert f"noise := .only [{asked}] }}" in found.proof.lean


def test_two_programs_with_other_qubits():
    text = rounds("{q[0]}", "≤ 15·p²").replace("∥ nothing", "∥ Flip(p) on {q[1]}")
    why = "NOT PROVED: the noise is on other qubits in one program than in another one"
    assert why in theorem(text).proof.status
    text = rounds("{q[0]}", "≤ 15·p²").replace("∥ nothing", "∥ nothing on {q[1]}")
    with pytest.raises(LanguageError, match="expected ';' and the next program"):
        theorem(text)


def test_nothing_is_on_no_qubits():
    here = {**globals()}
    text = TWO.python.replace("Flip(p).on(q[0], q[1])", "nothing.on(q[0])")
    with pytest.raises(LanguageError, match="nothing is not a noise model"):
        run(text, "test", here)


def test_the_promise_of_fewest_is_for_all_qubits():
    text = TEXT + THEOREM.replace("∥ Flip(p) }", "∥ Flip(p) on {q[0]} }").replace(
        EXACT, f"{EVENT} ≤ p²"
    )
    why = "NOT PROVED: noise on some of the qubits has no rule for what Fewest promises"
    assert why in theorem(text).proof.status


def test_the_measured_rate_is_with_the_same_noise():
    found = TWO.measured(0.2, x=1, seed=3)
    assert "Flip(p) on {q[0], q[1]}" in found.noise
    assert found.low <= 0.04 <= found.high < 0.104  # with noise on all three qubits it is 0.104


@pytest.mark.parametrize(
    ("on", "at", "says"),
    [
        ("{q[0], q[0]}", "q[0]}", "q[0] stands twice in the set"),
        ("{q[0], q[3]}", "q[3]", "q[3] is no qubit of q, which has q[0], q[1] and q[2]"),
        ("{q}", "q}", "q is no qubit: write each one with its number, as in {q[0], q[1]}"),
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
    more = two().replace("joint ↦ nothing", "joint ↦ flip_result(p)")
    assert more != two()
    with pytest.raises(NoRule, match="has more than 'at round', and only this can be on some"):
        theorem(more).experiment.errors


def test_an_example_is_one_of_the_errors_that_can_happen():
    promise = TWO.proof.tree.lines[3]
    assert "|T| = 2" in TWO.proof.example(promise, ["X[0]", "X[1]"])[0]
    others = theorem(two(ends="= p²")).proof
    (line,) = (x for x in others.tree.lines if "∃ T' ⊆ g" in x.rows[0].text)
    found = others.example(line, ["X[0]", "X[1]"])
    assert "T' = X(q[2]): |T'| = 1, d = (0, 1), L(T') = 0, c = 0, so E does not happen" in found[1]
    with pytest.raises(
        ValueError, match=re.escape("X[2] is no error of this noise. There are X(q[0]), X(q[1])")
    ):
        TWO.proof.example(promise, ["X[2]"])
