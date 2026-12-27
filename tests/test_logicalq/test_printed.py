"""The proof that people see: read from the text for Lean, checked again, and compared with the program."""

import itertools
import random
import re

import numpy as np
import pytest

from scalerqec.language.forms import Unread
from scalerqec.language.hoare import TABLE
from scalerqec.language.shown import PALETTE
from scalerqec.logicalq import Program, _proof_text, _view, code, program
from scalerqec.logicalq._check import Refused, check

from . import test_codes, test_lean
from .changes import changes, harmless
from .examples import RIGHT, TELEPORT, TRY, TWO, WRONG

pytestmark = pytest.mark.usefixtures("without_lean")

EVERY = {**RIGHT, **test_codes.RIGHT, "cases": TWO}


def lines(proof):
    """The derivations in a printed proof."""
    return [p for s in proof.sections for p in s.parts if not isinstance(p, str)]


@pytest.mark.parametrize("name", EVERY)
def test_every_proof_is_read_and_checked_again(name):
    proof = program(EVERY[name]).proof
    assert proof.again == ""
    assert all(len(line) <= 100 for line in proof.text.splitlines()[1:])
    for rows in lines(proof):
        top = [r for r in rows if r.number and not r.depth]
        assert all(a.after == b.before for a, b in itertools.pairwise(top))
        assert all(r.by.startswith("by H-") for r in rows if r.number)


@pytest.mark.parametrize("name", EVERY)
def test_every_small_change_of_a_proof_is_refused(name):
    """Also the ones that Lean would accept: the proof of something else."""
    q = program(EVERY[name])
    right = _proof_text.read(q.proof._written)
    form = (
        _proof_text.every(len(q.cases[0].qubits))
        if q.missing
        else _proof_text.file(len(q.cases[0].qubits))
    )
    some = [(p, bad) for p, bad in changes(right) if not harmless(p)]
    for where, bad in random.Random(name).sample(some, min(len(some), 40)):
        try:
            text = form.write(bad)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue  # there is no such text
        with pytest.raises((Unread, Refused)):
            found = _proof_text.read(text)
            _view.compare(found, check(found), q.cases, q.flows)
            print(where)


@pytest.mark.parametrize(
    "other",
    [
        TELEPORT.replace("X(a) ↦ X(b)", "X(a) ↦ −X(b)"),
        TELEPORT.replace("X(a) ↦ X(b), Z(a) ↦ Z(b)", "Z(a) ↦ Z(b), X(a) ↦ X(b)"),
        TELEPORT.replace(", Z(a) ↦ Z(b)", ""),
        TELEPORT.replace("Z(b)^x ; X(b)^z", "X(b)^z ; Z(b)^x"),
        TELEPORT.replace("x ←", "y ←").replace("^x", "^y"),
        re.sub(r"\bb\b", "c", TELEPORT),
        RIGHT["branches"],
        TRY,
    ],
)
def test_a_proof_of_another_program_is_refused(other):
    assert other != TELEPORT
    q, mine = program(other), program(TELEPORT)
    for a, b in ((q, mine), (mine, q)):
        found = _proof_text.read(a.proof._written)
        with pytest.raises(Refused):
            _view.compare(found, check(found), b.cases, b.flows)


def test_what_the_search_finds_for_random_programs():
    """The second checker accepts all of it, and nothing that was spoilt."""
    texts, spoilt, _ = test_lean.random_proofs(np.random.default_rng(11), 600)
    assert test_lean.refused({**texts, **spoilt}) == set(spoilt)


def test_the_second_checker_counts(monkeypatch):
    """If it refuses, then nothing is proved, whatever Lean or a record says."""
    q = program(TELEPORT)
    wrong = str(q.proof._written).replace("0b10) ⟨0, 0x0#2, 0x1#2⟩", "0b0) ⟨0, 0x0#2, 0x1#2⟩", 1)
    assert wrong != q.proof._written
    monkeypatch.setitem(q.proof.__dict__, "_written", wrong)
    assert q.proof.again == "this line is not right: { X(a) }  x ← M(X(a)·X(b))"


def test_branches_and_cases():
    text = program(RIGHT["branches"]).proof.text.split("\n\n")[1]
    assert text.splitlines()[1:] == [
        "  1    { X(a) }          b ← |0⟩            { X(a) }               by H-init",
        "  2    { X(a) }          x ← M(X(a)·X(b))   { (−1)^x·X(b) }        by H-meas, X(a)·X(b) = (−1)^x",
        "  3    { (−1)^x·X(b) }   if x {             { X(b) }               by H-if, line 3.1",
        "  3.1    { −X(b) }         Z(b)             { X(b) where x = 1 }   by H-gate",
        "                         }",
        "  4    { X(b) }          H(b)               { Z(b) }               by H-gate",
        "  ∴  { X(a) } Branches { Z(b) }   by H-seq, lines 1 to 4",
    ]
    text = program(TWO).proof.text
    assert "  for m = 1:\n" in text and "  for m = 0:\n" in text
    assert text.endswith("∴  { X(b) } Two { Y(a)·X(b)·Z(c) }   by H-cases")


def test_a_program_that_is_used_gets_its_own_lines_if_they_are_needed():
    """`Check` discards shots, and this can be used in two ways. So it cannot be one line with the rule H-seq."""
    q = program(RIGHT["a program that discards shots"])
    assert len(q.cases[0].rows) == 1 and len(q.proof.cases[0].rows) == 6
    assert "a ← Check(a): Check.m ← M(Z(Check.b))   by H-meas" in q.proof.text
    wrong = program(RIGHT["a program that discards shots"].replace("Z(a) ↦ Z(a)", "X(a) ↦ X(a)"))
    assert len(wrong.proof.cases[0].rows) == 1 and "the value of X(a) is lost" in wrong.proof.gap


def test_a_recursion():
    text = program(TRY).proof.text
    assert "for n = 0:\n  1  { 1 }   abort   { Z(a)·Z(b) }   by H-abort\n" in text
    assert "for n + 1, if it is right for n:\n" in text
    assert "Try(a, b, n)     by H-rec, the specification itself, for the number before\n" in text
    assert text.endswith("∴  { 1 } Try { Z(a)·Z(b) }   by H-rec")


@pytest.mark.parametrize("name", WRONG)
def test_a_gap_is_shown_from_the_wrong_line_on(name):
    proof = program(WRONG[name][0]).proof
    assert proof.text.count("✗") >= 2 and proof.wrong[1].wrong in proof.text
    shown = [r for rows in lines(proof) for r in rows if r.by.startswith("✗")]
    assert shown and all(rows[0].by.startswith("✗") for rows in lines(proof))
    assert "∴" not in proof.text


def test_the_rules_are_in_the_table():
    """Every rule that a printed proof names is a rule for programs, and all of these are used here."""
    seen = set()
    for text in EVERY.values():
        proof = program(text).proof
        names = set(re.findall("H-[a-z]+", proof.text))
        shown = proof.rules
        assert (
            names <= set(re.findall("─ (H-[a-z]+)", shown)) == {n for n in TABLE if n in proof.text}
        )
        seen |= names
    assert seen == {n for n, rule in TABLE.items() if "LogicalQ" in rule.kinds}
    assert "\nP·A = A·P\n─" in program(TELEPORT).proof.rules


def test_what_people_see_if_they_type_the_name():
    q = program(TELEPORT)
    assert repr(q).startswith(f"{q.spec}\n✗ NOT PROVED") and "M(" not in repr(q)
    assert "print(…)" in repr(q) and "print(…)" not in str(q)
    assert "has to say what it returns" in repr(Program("Empty"))
    five = code("code Five ⊨ ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXY⟩")
    assert repr(five).startswith("Five ⊨ ⟦5, 1, 3⟧\n✗ NOT PROVED: ZXIXY: it does not commute")
    assert "it needs a value for n" in repr(code("code P (n : ℕ) ⊨ ⟦n, 0⟧ ≔ ⟨X[0]⟩"))
    # a text with a mistake can be printed, too
    wrong = code("code Five ⊨ ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIX⟩")
    assert repr(wrong) == str(wrong) and "ZXIX has 4 letters" in str(wrong)
    wrong = code("⟦n, 0⟧")(lambda n: {"S": ["XXX", "ZZ"]})(3)
    assert repr(wrong) == str(wrong) and "ZZ has 2 letters" in str(wrong)


def test_colors_and_latex():
    proof = program(RIGHT["branches"]).proof
    page = proof._repr_html_()
    used = set(re.findall('<span class="(.*?)">', page))
    assert {"X", "Z", "keyword", "result", "rule", "brace", "bad"} <= used <= set(PALETTE)
    assert page.count("<table>") == 1 and page.count("<tr>") == 6
    assert '<span class="rule">H-init</span>' in page
    latex = proof.latex.splitlines()
    assert latex[0] == r"\[ X(a)\ \mapsto \ Z(b) \]"
    assert (
        r"\{\ (-1)^{x}\cdot X(b)\ \} & \text{if}\ x\ \{ & \{\ X(b)\ \} & \text{by}\ \text{H-if}"
        in latex[4]
    )
    assert all(line.isascii() for line in latex)
