"""``∀ i ∈ {0..1}, …`` and ``∃ i ∈ {0..1}, …`` in a theorem: the same as written out, in every form, and what is refused."""

import re
from dataclasses import replace

import pytest

from scalerqec import logicalq, theorem
from scalerqec.claims.assertion import LATER, read
from scalerqec.claims.derived import Derivation, about, says
from scalerqec.claims.listed import ListedDerivation, derivation
from scalerqec.decoders import fewest
from scalerqec.language.python import run
from scalerqec.language.source import LanguageError
from scalerqec.logicalq._lean import RULES, Proved

from .test_claims_theorem import FLIP, last, own_case

CODE = """\
code Twice ⊨ ⟦6, 2, 1⟧, X̄ = ⟨XXXIII, IIIXXX⟩, Z̄ = ⟨ZIIIII, IIIZII⟩ ≔ ⟨ZZIIII, IZZIII, IIIZZI, IIIIZZ⟩

"""
KNOWN, EVENT = "∀ i ∈ {0..1}, Z̄[i](q) = 1", "∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]"
WRITTEN = "Z̄[0](q) = 1, Z̄[1](q) = 1", "Z̄[0](q) ≠ (−1)^c[0] ∨ Z̄[1](q) ≠ (−1)^c[1]"
LEAN = RULES.find()


@pytest.fixture
def no_lean(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Proved, "library", replace(RULES, records=RULES.records))


def two(known=KNOWN, event=EVENT, front=""):
    """Two repetition codes as one block with two logical qubits, and a table that knows each single error."""
    return CODE + own_case(
        "Twice",
        4,
        FLIP,
        f"⊨ 0 ≤ p ≤ 1/2, {front}{{ q : Twice, {known} }} ↦ {{ ℙ[ {event} ] ≤ 15·p² }}",
    )


def found(of):
    """The derivation. Without Lean and without a record, the code has no proof."""
    return Derivation(of.experiment, of.built)


def test_a_decoder_that_finds_the_fewest_errors(no_lean):
    """Its derivation counts sets of errors, and compares the same event."""
    text = two()
    first, last = text.index("decoder Lookup"), text.index("theorem Own")
    of = theorem(f"{text[:first]}{fewest()}\n\n{text[last:].replace('Lookup(', 'Fewest(')}")
    made = derivation(of.experiment, of.built)
    assert (
        isinstance(made, ListedDerivation) and "E holds for no T with |T| ≤ 1" in made.lines[3].text
    )
    assert f"{{ d = ∂T, {KNOWN.replace(' = 1', ' = (−1)^L(T)[i]')} }}" in made.lines[0].text


SAME = {
    "written out": WRITTEN,
    "another letter": (KNOWN.replace("i", "k"), EVENT.replace("i", "bit")),
    "a normal keyboard": (
        "forall i in {0..1}, Zbar[i](q) = 1",
        "exists i in {0..1}, Zbar[i](q) != (-1)^c[i]",
    ),
    "in parentheses": (f"({KNOWN})", f"({EVENT})"),
    "a sum": (KNOWN, "∃ i ∈ {1..2}, Z̄[i − 1](q) ≠ (−1)^c[i − 1]"),
}


@pytest.mark.parametrize("form", SAME.values(), ids=SAME)
def test_both_forms_are_the_same_theorem(form):
    tree = read(last(two()))
    assert read(last(two(*form))) == tree
    assert f"{{ q : Twice, {KNOWN} }} ↦ {{ ℙ[ {EVENT} ] ≤ 15·p² }}" in str(tree)
    assert read(str(tree)) == tree


def test_what_is_printed():
    """The theorem and the first line of its proof. Lean prints the same, see `test_what_lean_gets` in test_claims_fewest.py."""
    of = found(theorem(two()))
    assert says(of)[2:4] == [f"{{ q : Twice, {KNOWN} }}", f"{{ ℙ[ {EVENT} ] ≤ 15·p² }}"]
    assert of.lines[0].text.endswith("{ d = ∂T, ∀ i ∈ {0..1}, Z̄[i](q) = (−1)^L(T)[i] }")


BIT = "L(T)[{0}] ≔ 1 if T changes the sign of Z̄[{0}](q), otherwise 0"


@pytest.mark.parametrize(
    ("event", "rows"),
    [
        (EVENT, [BIT.format("i") + ", for each i ∈ {0..1}"]),
        (
            f"¬({EVENT.replace('∃', '∀').replace('≠', '=')})",
            [BIT.format("i") + ", for each i ∈ {0..1}"],
        ),
        ("Z̄[1](q) ≠ (−1)^c", [BIT.format(1).replace("[1] ≔", " ≔")]),
        ("Z̄[0](q) ≠ (−1)^c[0] ∨ ¬(Z̄[1](q) = (−1)^c[1])", [BIT.format(0), BIT.format(1)]),
    ],
)
def test_the_bits_of_the_answer(event, rows, no_lean):
    of = theorem(two(event=event))
    assert f"ℙ[ {event} ]" in str(of.tree) and read(str(of.tree)) == of.tree
    assert [x for x in about(found(of)) if x.startswith("L(T)")] == rows


@pytest.mark.parametrize(
    ("event", "printed"),
    [
        # the numbers of the qubits and those of the bits are not the same: there is no short form
        (
            f"({EVENT}) ∨ (∃ i ∈ {{0..1}}, X̄[i](q) ≠ (−1)^c[i + 2])",
            f"({EVENT}) ∨ X̄[0](q) ≠ (−1)^c[2] ∨ X̄[1](q) ≠ (−1)^c[3]",
        ),
        (
            "∃ i ∈ {0..1}, (Z̄[i](q) ≠ (−1)^c[2·i] ∧ X̄[i](q) ≠ (−1)^c[2·i + 1])",
            "(Z̄[0](q) ≠ (−1)^c[0] ∧ X̄[0](q) ≠ (−1)^c[1]) ∨ (Z̄[1](q) ≠ (−1)^c[2] ∧ X̄[1](q) ≠ (−1)^c[3])",
        ),
        (
            "∃ i ∈ {0..1}, ∃ j ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[2·i + j]",
            "(∃ i ∈ {0..1}, Z̄[0](q) ≠ (−1)^c[i]) ∨ (∃ i ∈ {2..3}, Z̄[1](q) ≠ (−1)^c[i])",
        ),
        ("∃ i ∈ {1..1}, Z̄[i](q) ≠ (−1)^c", "Z̄[1](q) ≠ (−1)^c"),
        ("∀ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]", "∀ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i]"),
    ],
)
def test_other_events(event, printed, no_lean):
    of = theorem(two(f"{KNOWN}, ∀ i ∈ {{0..1}}, X̄[i](q) = 1" if "X̄" in event else KNOWN, event))
    assert f"ℙ[ {printed} ]" in str(of.tree)
    assert read(str(of.tree)) == of.tree


def test_the_letter_is_a_new_name():
    """Without a name for something else, as i in the loop here."""
    text = (
        last(two())
        .replace("(p : ℝ)", "(p : ℝ) (i : 𝔹)")
        .replace("∀ i", "∀ k")
        .replace("∃ i", "∃ k")
    )
    text = text.replace("Z̄[i]", "Z̄[k]").replace("c[i]", "c[k]")
    assert "∀ j ∈ {0..1}, Z̄[j](q) = 1 }" in str(read(text))
    named = last(two(event="E", front=f"let E ≔ {' ∨ '.join(WRITTEN[1:])}, "))
    assert f"let E ≔ {EVENT}, " in str(read(named))
    assert read(named).whole == read(last(two())).whole


def test_a_function(no_lean):
    of = theorem(two())
    names = {
        "Twice": of.circuit.library["Twice"],
        "Wait": of.circuit,
        "Flip": of.noise,
        "Lookup": of.decoder,
    }
    text = str(of.python)
    assert "requires(0 <= p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(2)))" in text
    assert "ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2)))" in text
    here = {**vars(logicalq), **names, "theorem": theorem}
    run(text, "test", here)
    assert here["Own"].tree == of.tree


REFUSED = [
    (KNOWN, "∃ i ∈ {0..2}, Z̄[i](q) ≠ (−1)^c[i]", "there is no Z̄[2]: the last one is Z̄[1]"),
    ("∀ i ∈ {0..2}, Z̄[i](q) = 1", EVENT, "there is no Z̄[2]: the last one is Z̄[1]"),
    (KNOWN, "∃ i < 2, Z̄[i](q) ≠ (−1)^c[i]", "write a range, as in ∃ i ∈ {0..11}, …"),
    (KNOWN, "∃ i ∈ {0..1} with i = 1, Z̄[i](q) ≠ 1", f"a range with a condition: {LATER}"),
    (KNOWN, "∃ i ∈ {1..0}, Z̄[i](q) ≠ (−1)^c[i]", "write the first and the last number"),
    (KNOWN, "∃ i ∈ {0..n}, Z̄[i](q) ≠ (−1)^c[i]", "n is no number"),
    (KNOWN, "∃ i ∈ {0..1}, Z̄[i − 1](q) ≠ (−1)^c[i]", "0 − 1 is no number of a qubit"),
    (KNOWN, "∃ q ∈ {0..1}, Z̄[q](q) ≠ (−1)^c[q]", "two things have the name q"),
    (KNOWN, f"Z̄[0](q) = 1 ∧ {EVENT}", "write (∃ …), in parentheses"),
    (KNOWN, "∃ i ∈ {0..1} Z̄[i](q) ≠ 1", "expected ',' and what holds for i"),
    (EVENT.replace("≠", "="), EVENT, "says not what is at the beginning"),
    (KNOWN.replace("=", "≠"), EVENT, "says not what is at the beginning"),
]


@pytest.mark.parametrize(("known", "event", "reason"), REFUSED, ids=[x[2] for x in REFUSED])
def test_mistakes_have_a_place(known, event, reason, no_lean):
    with pytest.raises(LanguageError, match=re.escape(reason)) as error:
        _ = theorem(two(known, event)).experiment
    assert error.value.place.line
