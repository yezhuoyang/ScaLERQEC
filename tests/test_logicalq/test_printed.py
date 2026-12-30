"""The proof that people see: read from the text for Lean, checked again, and compared with the program."""

import itertools
import random
import re
from dataclasses import replace

import numpy as np
import pytest

from scalerqec.language.forms import Unread
from scalerqec.language.hoare import TABLE
from scalerqec.language.lean import Answer
from scalerqec.language.shown import PALETTE
from scalerqec.logicalq import (
    Code,
    Iceberg,
    Program,
    Surface,
    Toric,
    YokedSurface,
    _code_text,
    _code_view,
    _proof_text,
    _view,
    bicycle,
    code,
    product,
    program,
)
from scalerqec.logicalq._check import Refused, check
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

from . import test_codes, test_inputs, test_lean, test_matrices, test_signs
from .changes import changes, harmless
from .examples import RIGHT, TELEPORT, TRY, TWO, WRONG

pytestmark = pytest.mark.usefixtures("without_lean")

EVERY = {**RIGHT, **test_codes.RIGHT, **test_signs.RIGHT, **test_inputs.RIGHT, "cases": TWO}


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
    form = _proof_text.form_of(q.proof._written)
    some = [(p, bad) for p, bad in changes(right) if not harmless(p)]
    for where, bad in random.Random(name).sample(some, min(len(some), 40)):
        try:
            text = form.write(bad)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue  # there is no such text
        if text == q.proof._written:
            continue  # `known`, if no bits go in, and `columns` of 0: it is not written
        if name == "a table goes in" and where.startswith(".flows["):
            continue  # all its lines are 1 ↦ 1, because no measurement is between t and u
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
    wrong = str(q.proof._circuit).replace("0b10) ⟨0, 0x0#2, 0x1#2⟩", "0b0) ⟨0, 0x0#2, 0x1#2⟩", 1)
    assert wrong != q.proof._circuit
    monkeypatch.setitem(q.proof.__dict__, "_circuit", wrong)
    monkeypatch.delitem(
        q.proof.__dict__, "_checked", raising=False
    )  # another test can have read it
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


def test_a_short_specification_is_in_one_line():
    first = "def Teleport (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔"
    steps = "b ← |0⟩ ; x ← M(X(a)·X(b)) ; z ← M(Z(a)) ; Z(b)^x ; X(b)^z ; return b"
    short, long = (program(f"{first.replace('port', end)} {steps}") for end in ("port", "p" * 30))
    assert str(short.definition).splitlines()[0] == first
    assert short.review.splitlines()[0] == first.removeprefix("def ").removesuffix(" ≔")
    assert str(long.definition).splitlines()[1].strip() == "⊨ X(a) ↦ X(b),"
    # the records belong to the text for Lean, which has a line for every flow
    assert "(b : 𝒬)\n         ⊨ X(a) ↦ X(b),\n" in short.proof.lean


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
    seen |= set(re.findall("H-[a-z]+", SurfaceRound(3).repeated.text))
    seen |= set(re.findall("H-[a-z]+", memory_program(SurfaceRound)(3).proof.text))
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


# The same for codes


def matrices():
    return product(test_matrices.RING, test_matrices.PATH)


CODES = {
    "Five": lambda: code(test_codes.FIVE),
    "Steane": lambda: code(test_codes.STEANE.replace("⟧, X̄", "⟧, weight ≤ 4, degree ≤ 6, CSS, X̄")),
    "More": lambda: code("code More ⊨ ⟦4, 2, 2⟧, assume weight ≤ 4 ≔ ⟨XXXX, YYYY, ZZZZ⟩"),
    "Copies": lambda: Code(Surface.definition)(4),
    "Surface(3)": lambda: Surface(3),
    "Toric(2)": lambda: Toric(2),
    "Iceberg(2)": lambda: Iceberg(2),
    "Product": matrices,
    "[[18,4,4]]": lambda: bicycle(3, 3, "1 + x + y", "1 + x² + y²"),
    "Inside": lambda: YokedSurface(1, 2),
}


@pytest.mark.parametrize("name", CODES)
def test_every_proof_of_a_code_is_read_and_checked_again(name):
    c = CODES[name]()
    assert c.proof.again == "" and c.proof.long == ()
    found = _code_text.read(c.proof.lean)
    rows = c.proof.lines
    assert [r.says for r in rows] == [t.says for t in found.theorems]
    assert all(len(line) <= 100 for line in c.proof.text.splitlines()[1:])
    names = {rule for r in rows for rule in re.findall("C-[A-Za-z]+", r.by)}
    assert {r.name for r in _code_view.RULES if f" {r.name}\n" in c.proof.rules} == names


@pytest.mark.parametrize("name", CODES)
def test_a_changed_proof_of_a_code_says_nothing_else(name, monkeypatch):
    """With another number, letter or line the text is refused, or it is another proof of the same."""
    c = CODES[name]()
    right = _code_text.read(c.proof.lean)
    form = _code_text.form_of(c.proof.lean)
    refused = 0

    def promised(p):
        same = sorted((t.name, t.means) for t in p.theorems)
        return replace(p, theorems=(), imports="", member=""), same

    some = [bad for path, bad in changes(right) if not path.endswith(".says")]
    for bad in random.Random(name).sample(some, min(len(some), 150)):
        try:
            text = form.write(bad)
        except (KeyError, TypeError, ValueError, AttributeError):
            continue  # there is no such text
        monkeypatch.setitem(c.proof.__dict__, "lean", text)
        c.proof.__dict__.pop("_checked", None)
        if c.proof.again:
            refused += 1
        else:
            assert promised(_code_text.read(text)) == promised(right)
    assert refused > 60


def test_sentences_below_the_lines_of_a_code_have_no_keywords():
    proof = code("code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩").proof
    assert "on at least 1 qubit, since it is not the identity" in " ".join(proof.text.split())
    colored = [t for kind, t in proof._pieces(proof.text) if kind == "keyword"]
    assert "commutes with every check" in proof.text and set(colored) == {"by"}


def test_a_family_is_shown_as_lean_has_it():
    """Its proof is for every number, so nothing of it can be checked in Python."""
    assert Surface.proof.again is None and Iceberg.proof.again is None
    rows = Surface.proof.lines
    assert {r.by for r in rows} == {f"C-library (Surface.{n})" for n in ("valid", "weight", "css")}
    assert "distance ≥ d" in [r.says for r in rows]


def test_what_takes_too_long_is_not_called_checked(monkeypatch):
    monkeypatch.setattr(_code_text, "LOOK", 10)
    c = code(test_codes.FIVE)
    assert c.proof.again == "" and c.proof.long == ("distance ≥ 3",)
    c.proof._answer = Answer(True, "", False, "v4.29.1", "", "2026-12-26")
    assert c.proof.status == (
        "○ proof checked by Lean 4.29.1 (recorded 2026-12-26), and every line but distance ≥ 3 checked "
        "again here by Python"
    )
    assert Surface.proof.long == ()


def test_the_page_and_the_formulas_of_a_code():
    c = CODES["More"]()
    page = c.proof._repr_html_()
    assert page.count("<table>") == 1 and page.count("ASSUMED") == 1
    assert '<span class="rule">C-count</span>' in page and "only S[0] sees the error" in page
    # the reasons are sentences: they are broken where the window ends, and "for" is no command there
    steane = CODES["Steane"]().proof
    sentences = steane._repr_html_()
    assert sentences.count("white-space:normal") == sum(bool(r.why) for r in steane.lines) > 1
    # some of many reasons that are alike are printed, and the others can be seen
    assert "and so on for 2 more checks. .whole shows them\n" in steane.text
    assert steane.text.count("only S[") == 4 and steane.whole.count("only S[") == 6
    assert "and so on" not in steane.whole
    hidden = sentences.split("<details><summary>and so on for 2 more checks</summary>")[1]
    assert hidden.split("</details>")[0].count("only S[") == 2
    assert c.proof.latex.count(r"\text{by}\ \text{C-") == len(c.proof.lines)
    wrong = code("code Five ⊨ ⟦5, 1, 3⟧ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXY⟩").proof
    assert wrong.lines == () and "<table>" not in wrong._repr_html_()
