"""Theorems about the final state: what they print, what Lean accepts, and what is refused with a reason."""

import re
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

from scalerqec import theorem
from scalerqec.certify._rates import PREMISES, SAME
from scalerqec.claims import derived
from scalerqec.claims.assertion import LATER, finished, read
from scalerqec.claims.derived import Derivation, NoRule, about, read_back, says
from scalerqec.claims.ends import at
from scalerqec.claims.theorems import about as number
from scalerqec.claims.theorems import sum_of
from scalerqec.language import hoare
from scalerqec.language.lean import Library
from scalerqec.language.source import LanguageError
from scalerqec.logicalq._code_view import RULES as CODES
from scalerqec.logicalq._lean import RULES, Proved

from .theorems import FIVE, THREE

PAGE = Path(__file__).parents[1] / "docs/one_example.md"
ENDS = "10·p²·(1 − p)³ ≤ ℙ["
RATE = "] = 3·p² − 2·p³"
EXACT = "10·p²·(1 − p)³ + 70/9·p³·(1 − p)² + 10/3·p⁴·(1 − p) + 22/27·p⁵"
"""For five qubits: E happens after all 90 errors on two qubits, 210 of 270 on three, 270 of 405 on four and 198 of 243 on five."""
LEAN = RULES.find()


def changed(text, *swaps):
    for old, new in swaps:
        assert old in text, old
        text = text.replace(old, new)
    return text


def last(text):
    """The theorem without what stands before it."""
    return text[text.index("theorem ") :]


LOOKUP = FIVE[FIVE.index("-- For a code") : FIVE.index("theorem ")]
FLIP = THREE[THREE.index("noise ") : THREE.index("-- For a ")]
DEPOLARIZE = FIVE[FIVE.index("noise ") : FIVE.index("-- For a ")]


RENAMED = changed(
    THREE,
    ("p ≤ 1/2", "p ≤ 1/10000"),
    (RATE, "] ≤ 3·10⁻⁸"),
    ("q, d ← Wait(q) ∥", "r, d ← Wait(q) ∥"),
    ("ℙ[ Z̄(q)", "ℙ[ Z̄(r)"),
)
"""The block has another name at the end, and the number is small."""
DECIMAL = changed(THREE, ("p ≤ 1/2", "p ≤ 0.01"), (RATE, "] ≤ 3.5·p²"))
"""Decimals in the range and in the end."""


def own_case(block, checks, noise, says):
    """A theorem about another code, with the decoder Lookup, as a reader of the page writes it."""
    return f"""def Wait (q : {block}) : (q : {block}, d : 𝔹^{checks}) ⊨ 1 ↦ (−1)^d[i] | i ∈ {{0..{checks - 1}}} ≔
  for i ∈ {{0..{checks - 1}}} {{ d[i] ← M(S[i](q)) }} ;
  return q, d

{noise}{LOOKUP}theorem Own (p : ℝ) {says}
  ≔ q, d ← Wait(q) ∥ {noise.split()[1]}(p) ∥ c ← Lookup(d)
"""


# the first two checks have no qubit in common, so the circuit measures them in one line
REP4 = "code Rep4 ⊨ ⟦4, 1, 1⟧, X̄ = XXXX, Z̄ = ZIII ≔ ⟨ZZII, IIZZ, IZZI⟩\n\n" + own_case(
    "Rep4",
    3,
    FLIP,
    "(x : 𝔹) ⊨ 0 ≤ p ≤ 1/2, { q : Rep4, Z̄(q) = (−1)^x } ↦ { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] ≤ 6·p² }",
)
# two codes of the library: their records are in the package
SURFACE = own_case(
    "Surface(3)",
    8,
    DEPOLARIZE,
    "⊨ 0 ≤ p ≤ 1/3, { q : Surface(3), r : 𝒬, X̄(q) = X(r), Z̄(q) = Z(r) } "
    "↦ { ℙ[ X̄(q) ≠ (−1)^c[0]·X(r) ∨ Z̄(q) ≠ (−1)^c[1]·Z(r) ] ≤ 36·p² }",
)
DETECTS = own_case(
    "Iceberg(1)",
    2,
    FLIP,
    "(x y : 𝔹) ⊨ 0 ≤ p ≤ 1/2, { q : Iceberg(1), Z̄[0](q) = (−1)^x, Z̄[1](q) = (−1)^y } "
    "↦ { ℙ[ Z̄[0](q) ≠ (−1)^(x ⊕ c[0]) ∨ Z̄[1](q) ≠ (−1)^(y ⊕ c[1]) ] ≤ 4·p }",
)


@pytest.fixture
def no_lean(monkeypatch, tmp_path):
    """No Lean and no record of a theorem, but those of the codes, so that a program can be read."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Proved, "library", replace(RULES, records=RULES.records))
    return tmp_path


# The text


@pytest.mark.parametrize("text", [THREE, FIVE])
def test_what_is_printed_is_read_again(text):
    tree = read(last(text))
    assert read(str(tree)) == tree
    assert str(read(str(tree))) == str(tree)
    assert read(str(tree).replace("∥", "|")) == tree


def test_a_normal_keyboard():
    ascii_text = r"""
        theorem Rep3Memory (p : Real) (x : Bit)
          |= 0 <= p <= 1/2, { q : Rep3, Zbar(q) = (-1)^x } |-> { P[ Zbar(q) != (-1)^(x xor c) ] = 3*p^2 - 2*p^3 }
          := q, d <- Wait(q) || Flip(p) || c <- Majority(d)
    """
    assert read(ascii_text) == read(last(THREE))


@pytest.mark.parametrize(
    "written, printed",
    [
        ("0.00000004125597691", "4.125597691·10⁻⁸"),
        ("4.125597691·10^-8", "4.125597691·10⁻⁸"),
        ("0.0001", "10⁻⁴"),
        ("5·10⁻⁷", "5·10⁻⁷"),
        ("50·10⁻⁸", "5·10⁻⁷"),
        ("2·10⁻³", "0.002"),
        ("0.001", "0.001"),
        ("1/100000", "1/100000"),
    ],
)
def test_a_small_end_has_one_form(written, printed):
    tree = read(changed(last(THREE), (RATE, f"] ≤ {written}")))
    assert f"≤ {printed} }}" in str(tree)
    assert read(str(tree)) == tree
    low = read(changed(last(THREE), ("ℙ[", f"{written} ≤ ℙ["), (RATE, "] ≤ 1/2")))
    assert f"{{ {printed} ≤ ℙ[" in str(low) and low.low == tree.high


def test_a_short_name_for_the_event_is_only_a_name():
    named = changed(
        last(THREE),
        ("1/2, {", "1/2, let E ≔ Z̄(q) ≠ (−1)^(x ⊕ c), {"),
        ("ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ]", "ℙ[ E ]"),
    )
    assert read(named).whole == read(last(THREE)).whole
    assert read(str(read(named))) == read(named)


def test_a_rate_is_not_negative_and_the_text_says_it():
    tree = read(changed(last(THREE), ("0 ≤ p ≤ 1/2", "p ≤ 1/2")))
    assert tree == read(last(THREE)) == finished(tree)
    assert "⊨ 0 ≤ p ≤ 1/2" in str(tree)


EVERY = ("← Majority(d)\n", "← D(d), for every decoder D\n")


@pytest.mark.parametrize(
    ("swaps", "says"),
    [
        ([("Z̄(q) ≠ (−1)^(x ⊕ c)", "Σ i < 2, d[i] = 1")], f"Σ …: {LATER}"),
        ([("(x ⊕ c) ]", "(x ⊕ c) | d[0] = 0 ]")], f"a probability under a condition: {LATER}"),
        ([("ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ]", "𝔼[ c ]")], f"a mean: {LATER}"),
        ([("q, d ← Wait", "Wait")], "write a name for each result of the program"),
        ([("q, d ← Wait", "q ← Wait")], "Wait returns q and d, and here is 1 name"),
        ([("← Majority(d)\n", "← Greedy(d)\n")], "Greedy is not known here"),
        ([("← Majority(d)\n", "← Flip(d)\n")], "Flip is not a decoder"),
        ([("← Majority(d)\n", "← Majority(q)\n")], "the bits of Wait are d"),
        ([("c ← Majority", "d ← Majority")], "two things have the name d"),
        ([("(p : ℝ) (x : 𝔹)", "(p : ℝ)")], "x"),
        ([("≤ 1/2, { q : Rep3, ", "≤ 1/2, { q : Five, ")], "q is Rep3 in the program, not Five"),
        ([EVERY], "So only a lower end, ℙ[ … ] ≥ q, can be said about every decoder"),
        ([EVERY, ("= 3·p²", "≤ 3·p²")], "one of the decoders D never gives an answer"),
        ([EVERY, ("= 3·p²", "≥ 3·p²")], f"a lower end for every decoder: {LATER}"),
        ([("← Majority(d)\n", "← D(d), for every decoder F\n")], "expected 'D'"),
    ],
)
def test_mistakes_have_a_place_and_a_reason(swaps, says, no_lean):
    text = changed(THREE, *swaps)
    with pytest.raises(LanguageError, match=re.escape(says)) as error:
        _ = theorem(text).experiment
    assert error.value.place.line


def test_a_mistake_has_its_place_in_the_whole_text():
    wrong = changed(THREE, ("← Majority(d)\n", "← Greedy(d)\n"))
    line = next(i for i, x in enumerate(wrong.splitlines(), 1) if "Greedy" in x)
    with pytest.raises(LanguageError) as error:
        theorem(wrong)
    assert error.value.place == (line, wrong.splitlines()[line - 1].index("Greedy") + 1)
    inside = "\n".join("    " + x for x in wrong.splitlines())
    with pytest.raises(LanguageError) as error:
        theorem(inside)
    assert error.value.place == (line, wrong.splitlines()[line - 1].index("Greedy") + 5)


@pytest.mark.parametrize(
    "old, new, at",
    [
        ("Z̄(q) ≠", "Z̄(r) ≠", "r) ≠"),
        ("Z̄(q) ≠", "Z(q) ≠", "Z(q) ≠"),
        ("Z̄(q) ≠", "Z(q[3]) ≠", "q[3]) ≠"),
        ("Z̄(q) ≠", "Z̄[1](q) ≠", "Z̄[1](q) ≠"),
        ("(x ⊕ c)", "(y ⊕ c)", "y ⊕ c"),
        ("3·p² − 2·p³", "p/(1 − p)", "p/(1 − p)"),
        ("Flip(p) ∥", "Flip(2·p) ∥", "Flip(2·p) ∥"),
        ("{ q : Rep3, Z̄(q)", "{ q : Five, Z̄(q)", "q : Five, Z̄(q)"),
    ],
)
def test_a_mistake_that_is_found_later_has_its_place_in_the_whole_text(old, new, at):
    """These are noticed when the theorem is worked out, and not when it is read."""
    begin, own = THREE[: -len(last(THREE))], last(THREE)
    assert own.count(old) == 1
    wrong = begin + own.replace(old, new)
    line = wrong.count("\n", 0, wrong.rindex(at)) + 1
    column = wrong.splitlines()[line - 1].rindex(at) + 1
    for indent in 0, 4:
        text = "\n".join(" " * indent + x for x in wrong.splitlines())
        with pytest.raises(LanguageError) as error:
            theorem(text).proof.status
        assert error.value.place == (line, column + indent)
        assert str(error.value).startswith(f"line {line}, column {column + indent}: ")


def test_parts_can_be_given_by_their_names():
    whole = theorem(THREE)
    short = theorem(last(THREE), Wait=whole.circuit, Flip=whole.noise, Majority=whole.decoder)
    assert short.tree == whole.tree
    assert says(short.proof._found) == says(whole.proof._found)


# What it is about


def test_the_decoder_gets_what_the_text_says():
    """The bits d and nothing else, and one observable for each comparison in the event."""
    three, five = theorem(THREE), theorem(FIVE)
    assert (three.built.graph.detectors, three.built.graph.observables) == (2, 1)
    assert (five.built.graph.detectors, five.built.graph.observables) == (4, 2)
    assert len(three.built.graph.edges) == 3
    assert len(five.built.graph.edges) == 15


def by_hand(n, errors, checks, logicals, few):
    """The same from the definitions: every case, with a table of lightest corrections in place of the decoder."""

    def flips(case, operators):
        return tuple(
            sum(a != b and "I" not in (a, b) for a, b in zip(case, w)) % 2 for w in operators
        )

    cases = list(product("I" + errors, repeat=n))
    table = {}
    for case in sorted(cases, key=lambda c: n - c.count("I")):
        if n - case.count("I") <= few:
            table.setdefault(flips(case, checks), flips(case, logicals))
    found = [0] * (n + 1)
    for case in cases:
        found[n - case.count("I")] += table[flips(case, checks)] != flips(case, logicals)
    return found


@pytest.mark.parametrize(
    ("text", "cases", "parts"),
    [
        (THREE, by_hand(3, "X", ["ZZI", "IZZ"], ["ZII"], 1), 1),
        (FIVE, by_hand(5, "XYZ", ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"], ["XXXXX", "ZZZZZ"], 1), 3),
    ],
)
def test_the_table_is_what_one_finds_by_hand(text, cases, parts):
    found = theorem(text).cases
    n = len(cases) - 1
    assert [sum(e for *_, k, _, _, _, e in found.rows if k == i) for i in range(n + 1)] == cases
    p = Fraction(1, 7)
    chance = sum(
        c * (p / parts) ** k * (1 - p * (3 if parts == 3 else 1) / parts) ** (n - k)
        for k, c in enumerate(cases)
    )
    assert at(found.rate, p) == chance


def test_the_numbers_of_the_two_examples():
    three, five = theorem(THREE), theorem(FIVE)
    assert str(sum_of(three.cases.rate, "p")) == "3·p² − 2·p³"
    assert at(three.cases.rate, Fraction(1, 10)) == Fraction(28, 1000)
    assert "for p = 1/10: 7/250 = 0.028" in three.table
    assert "This is no proof" in three.table
    rate = at(five.cases.rate, Fraction(1, 10))
    assert number(rate) == "13417/168750 ≈ 0.0795081"
    p = Fraction(1, 10)
    assert 10 * p**2 * (1 - p) ** 3 < rate < 10 * p**2


# The derivation


@pytest.mark.parametrize("text", [THREE, FIVE])
def test_the_derivation_is_read_from_the_text_for_lean(text):
    found = theorem(text).proof
    back = read_back(found.lean)
    assert isinstance(found._found, Derivation)
    assert [line.text for line in back.lines] == [line.text for line in found._found.lines]
    assert list(back.assertion) == says(found._found)
    assert list(back.about) == about(found._found)
    for i, line in enumerate(back.lines, 1):
        assert all(j < i for j in line.uses)
        assert line.rule in ("H-flow", "H-decoder", "", "H-sum") or line.uses


def test_a_derivation_about_the_shots_that_are_kept_is_read_in_the_same_way():
    """It is written by hand, in the form of the others."""
    text = (PAGE.parent.parent / "verified/prob/LogicalQ/KeptShots.lean").read_text("utf-8")
    back = read_back(text[: text.index("/-! ## The other sign")])
    assert back.assertion[0] == "theorem KeptShots (p : ℝ)" and back.about[0] == "E ≔ Z̄(q) ≠ 1"
    assert [(x.rule, x.computed) for x in back.lines] == [
        ("H-flow", True),
        ("", False),
        *[("H-sum", False)] * 4,
    ]
    assert back.lines[4].text == "ℙ[ L(T) = 1 | ∂T = 0 ] ≥ 0.00136"
    assert back.lines[4].why == "the kernel adds up the errors with ∂T = 0"
    assert back.ends == (3, 4, 5, 6)


def test_a_derivation_about_a_mean_is_read_in_the_same_way():
    text = (PAGE.parent.parent / "verified/prob/LogicalQ/AverageExample.lean").read_text("utf-8")
    back = read_back(text)
    assert back.assertion[:4] == (
        "theorem PairRounds (p : ℝ)",
        "0 ≤ p ≤ 1, let u ≔ 2·p·(1 − p)",
        "{ any state }",
        "{ 𝔼[ rounds ] = 1 + u + u² }",
    )
    assert [(x.text.split(" ")[0], x.rule, x.uses) for x in back.lines] == [
        ("ℙ[", "H-sum", ()),
        ("ℙ[", "H-sum", ()),
        ("𝔼[", "H-turns", ()),
        ("𝔼[", "H-mean", (3, 1, 2)),
    ]
    assert (back.about, back.ends) == ((), (4,))


def test_no_word_judges():
    words = r"wrong|correct|fail|accept|good|bad\b|success"
    for text in (THREE, FIVE):
        found = theorem(text)
        for part in (found.proof.derived, found.table, found.tree, found.program):
            assert not re.search(words, str(part), re.IGNORECASE)


def test_the_review_says_what_is_not_said(no_lean):
    three = theorem(THREE).review
    assert "• At the beginning: all checks of Rep3 on q are 1; Z̄(q) = (−1)^x." in three
    assert "Nothing is said about X̄(q)." in three
    assert "the probability of the event is exactly 3·p² − 2·p³" in three
    five = theorem(FIVE).review
    assert "r is one more qubit, which has no noise" in five
    assert "Nothing is said about" not in five
    assert "at least 10·p²·(1 − p)³ and at most 10·p²" in five


def test_another_decoder_with_the_same_promise():
    """Only the lines about the decoder are new. The proof of the rate does not change."""
    other = changed(
        THREE, ("decoder Majority", "decoder Counting"), ("← Majority(d)", "← Counting(d)")
    )
    a, b = (read_back(theorem(t).proof.lean).lines for t in (THREE, other))
    assert [i for i, (x, y) in enumerate(zip(a, b, strict=True), 1) if x != y] == [2, 4]


def test_the_promise_says_for_all_errors_whether_the_event_happens():
    """It holds for every p. For every decoder there is only a lower end, up to p = 1/2: above it, T·A with more errors is more likely."""
    always = theorem(changed(THREE, ("p ≤ 1/2, { q", "p ≤ 1, { q"), ("⊨ p ≤ 1/2,", "⊨ p ≤ 1,")))
    assert [*map(str.strip, always.proof.derived.split("\n"))][-4:] == [
        "4  ∀ T: { s = ∂T } Majority { E ⇔ |T| > 1 }                   by H-weaken, lines 1, 2 and 3: |T·A| ≤ 1 if |T| > 1",
        "5  ℙ[ |T| > 1 ] = 3·p²·(1 − p) + p³                           by H-sum",
        "6  ℙ[E] = ℙ[ |T| > 1 ] = 3·p² − 2·p³                          by H-promise, lines 4 and 5",
        "∴  { ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] = 3·p² − 2·p³ }                 by Born's rule, line 6",
    ]
    assert "H-twins found no lower end for p ≤ 1:" in always.proof.every_decoder.gap


@pytest.mark.parametrize(
    ("allows", "most", "says"),
    [
        ("p ≤ 1/2, ", "1", "Flip does not allow this range: p = 1 is not in the range p ≤ 1/2"),
        ("1/10 ≤ p, ", "1/2", "Flip does not allow this range: p = 0 is not in the range 1/10 ≤ p"),
        ("p ≤ 3, ", "2", "for p = 2 the probabilities of the errors at one place are more than 1"),
        ("", "2", "for p = 2 the probabilities of the errors at one place are more than 1"),
    ],
)
def test_a_range_that_the_noise_does_not_allow(allows, most, says):
    """The rate is about the noise as its text says it, so for each p of the theorem there has to be such noise."""
    found = theorem(
        changed(THREE, ("p ≤ 1/2, { q", f"p ≤ {most}, {{ q"), ("⊨ p ≤ 1/2, ind", f"⊨ {allows}ind"))
    )
    assert says in found.proof.gap
    assert str(found.proof.status).startswith(f"✗ NOT PROVED: {says}")


def test_the_lines_do_not_give_another_number():
    found = theorem(changed(THREE, (RATE, "] = 3·p² − 3·p³")))
    says = "the rules give ℙ[E] = 3·p²·(1 − p) + p³, and this is not 3·p² − 3·p³"
    with pytest.raises(NoRule, match=re.escape(says)):
        Derivation(found.experiment, found.built)


def test_a_block_that_begins_in_the_program_has_its_own_line(no_lean):
    found = theorem(RENAMED).proof._found
    assert says(found)[3:7] == [
        "{ ℙ[ Z̄(r) ≠ (−1)^(x ⊕ c) ] ≤ 3·10⁻⁸ }",
        "r, d ← Wait(q)",
        "  r : Rep3, one logical qubit",
        "Flip(p)",
    ]
    assert found.lines[-1].text == "ℙ[E] ≤ 3·10⁻⁸"
    assert not [x for x in says(theorem(THREE).proof._found) if x.startswith("  ")]
    letters = changed(RENAMED, ("Z̄(r) ≠", "Z(r[0]) ≠"))
    reason = theorem(letters).proof._found
    assert reason == "Z(r[0]) has to be an operator of the logical qubits of r, as X̄(r)"


def test_every_decoder():
    """A proof of its own, for the lower end alone, without a promise of the decoder."""
    three, five = theorem(THREE), theorem(FIVE)
    for of, line, low in (
        (three, "ℙ[E] ≥ ℙ[ |T| > 1 ] = 3·p² − 2·p³", "ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ] ≥ 3·p² − 2·p³"),
        (five, "ℙ[E] ≥ ℙ[ |T| = 2 ] = 10·p²·(1 − p)³", "≥ 10·p²·(1 − p)³"),
    ):
        proof = of.proof.every_decoder
        assert f"  for every decoder that reads d: {line}" in proof.derived
        assert low in str(proof.of.tree) and proof.of.proof is proof
        assert "H_decoder" not in proof.lean and "H_decoder" in of.proof.lean
        assert "   not used: total, ∀ T, " in proof.of.used[-1]
        assert proof.every_decoder.lean == proof.lean
    above = theorem(THREE.replace("= 3·p² − 2·p³ }", "≤ 3·p² }"))
    with pytest.raises(ValueError, match="Rep3Memory has no lower end"):
        _ = above.proof.every_decoder


@pytest.mark.parametrize(
    ("text", "swaps", "says"),
    [
        (THREE, [("⊨ 0 ≤ p ≤ 1/2, { q", "⊨ { q")], "it has to say for which p it is"),
        (THREE, [("ℙ[ Z̄(q)", "ℙ[ X̄(q)")], "nothing says what the value of this operator is"),
        (
            FIVE,
            [(ENDS, "ℙ["), ("≤ 10·p² }", "≤ 10·p² − 22·p³ + 18·p⁴ }")],
            "this does not prove ≤ 10·p² − 22·p³ + 18·p⁴",
        ),
        (  # this is the rate, but the promise is about at most one error
            FIVE,
            [(ENDS, "ℙ["), ("≤ 10·p² }", f"= {EXACT} }}")],
            "and this is not " + EXACT,
        ),
        (
            FIVE,
            [("X̄(q) ≠ (−1)^c[0]·X(r) ∨ ", "")],
            "c has one bit for each comparison in the event: write c, because there is one comparison",
        ),
    ],
)
def test_what_is_not_proved_has_a_reason(text, swaps, says):
    found = theorem(changed(text, *swaps)).proof
    assert says in found.gap
    assert found.status.startswith("✗ NOT PROVED: ")
    assert not found.lean and not found.derived


@pytest.mark.parametrize(
    ("text", "swaps", "says"),
    [
        (THREE, [(RATE, "] = 3·p²")], "is 149/500000 = 0.000298, and not 3/10000 = 0.0003"),
        (THREE, [(RATE, "] ≤ 2·p²")], "is 149/500000 = 0.000298, and not ≤ 1/5000 = 0.0002"),
        (FIVE, [("≤ 10·p² }", "≤ 9·p² }")], "≈ 0.000977955, and not ≤ 9/10000 = 0.0009"),
        (THREE, [("Z̄(q) ≠", "Z̄(q) =")], "is 499851/500000 = 0.999702, and not 149/500000"),
    ],
)
def test_a_number_that_is_not_true_is_refuted(text, swaps, says):
    found = theorem(changed(text, *swaps)).proof
    assert found.status.startswith("✗ REFUTED: for p = 1/100, ℙ[ ")
    assert says in found.status


def test_disjoint_checks_stand_in_one_line_as_in_the_circuit(no_lean):
    proof = theorem(SURFACE).proof
    lines = [x for part in proof.of.experiment.noisy.lines for x in part.lines if x.name == "MPP"]
    assert [len(x.groups) for x in lines] == [2, 3, 1, 1, 1]
    text = proof.lean.text
    given = text[text.index("  given := [[],\n") : text.index("  asked := ")].splitlines()[1:]
    assert [x.count(".measure ") for x in given] == [2, 3, 1, 1, 1]


def test_what_a_decoder_asks_of_the_graph_is_named_if_it_is_not_true(no_lean):
    """⟦4, 2, 2⟧ detects an error on one qubit, but the errors on its four qubits look the same."""
    says = "Lookup promises nothing for the graph of these errors, because '∀ e < g.edges, "
    assert theorem(DETECTS).proof.gap.startswith(says)


def test_without_lean_and_without_a_record(no_lean, monkeypatch):
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    found = theorem(THREE)
    assert found.proof.status.startswith("✗ NOT PROVED: ")
    assert "by H-" not in found.proof.text


def test_the_weights_that_a_decoder_reads_are_named(no_lean):
    """The theorem is about one graph for all p, so it has to say which weights this graph has."""
    other = changed(
        THREE,
        ("return w > g.detectors − w", "return w + g.weight[0] > (g.detectors − w) + g.weight[0]"),
    )
    says = "g.weight is for p = 1/100"
    said = changed(THREE, ("-- whether qubit d", "-- without g.weight: whether qubit d"))
    assert says not in theorem(said).review
    assert says in theorem(other).proof.text and says in theorem(other).review
    assert not any(
        "g.weight" in x for t in (THREE, FIVE) for x in (theorem(t).proof.text, theorem(t).review)
    )


@pytest.mark.parametrize("text", [THREE, FIVE])
def test_the_page_can_be_read_without_lean(text, no_lean):
    found = theorem(text).proof
    assert found.status.startswith("○ proof for every ")
    assert "✗" not in found.text
    assert found.text + "\n" in PAGE.read_text(encoding="utf-8")


@pytest.mark.parametrize("text", [THREE, FIVE])
def test_sentences_have_no_keywords(text, no_lean):
    proof = theorem(text).proof
    every = proof.every_decoder
    assert "each with probability" in proof.text and "for every decoder" in every.text
    for of, first in ((proof, ["theorem"]), (proof.derived, []), (every, ["theorem"])):
        parts = [*of._pieces(of.text)]
        assert "".join(t for _, t in parts) == of.text
        # the program runs with errors, and then there is one "by" for each line
        found = [t for kind, t in parts if kind == "keyword"]
        assert found == [*first, "with"] + ["by"] * (len(found) - len(first) - 1)
        assert found.count("by") == of.text.count("   by ")


# Lean


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_accepts_disjoint_checks_and_no_smaller_number(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    found = theorem(REP4).proof
    assert found.status.startswith("✓ proved for every x and every p with 0 ≤ p ≤ 1/2")
    (ends,) = (x for x in found.lean.text.splitlines() if x.startswith("  ends := "))
    assert ends.count(".num 6 0") == 1
    smaller = found.lean.text.replace(ends, ends.replace(".num 6 0", ".num 2 0"))
    answer = RULES.ask(smaller, found.theorems)
    assert answer.ran and not answer.good


def test_the_text_for_lean_reads_decimals():
    """`values` in Lean knows whole numbers only: without the second step, Lean refused 3·10⁻⁸ and 0 ≤ p ≤ 0.01."""
    step = "values; simp only [Rate.at, Nat.cast_ofNat, Nat.cast_one]"
    small, decimal, whole = (theorem(t).proof.lean for t in (RENAMED, DECIMAL, THREE))
    assert (small.count(step), decimal.count(step), whole.count(step)) == (1, 1, 0)
    assert "norm_num [Rate.at] at b" in decimal
    assert "exact fun a b => ⟨a, b⟩" in small


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_accepts_the_theorem_and_refuses_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    found = theorem(THREE).proof
    text, number_of = str.__str__(found.lean), found.theorems
    changes = {
        "another rate": ("ends := [(.eq, ", "ends := [(.ge, "),
        "another text": ("L(T·A) ≠ L(T)", "L(T·A) = L(T)"),
        "a graph with one more edge": (
            "graph := Majority.board.graph",
            "graph := ⟨1, [0], [0]⟩ :: Majority.board.graph",
        ),
        "a graph with one edge less": (
            "graph := Majority.board.graph",
            "graph := Majority.board.graph.drop 1",
        ),
        "a name for two things": ('⟨"d", none⟩', '⟨"q", none⟩'),
        "other places": ("errors := 1", "errors := 2"),
    }
    weaker = [theorem(changed(THREE, (RATE, end))).proof.lean for end in ("] ≤ 3·p²", "] ≥ 0")]
    texts = [
        text,
        *map(str.__str__, [*weaker, *(theorem(t).proof.lean for t in (RENAMED, DECIMAL))]),
    ]
    for old, new in changes.values():
        assert text.count(old) >= 1, old
        texts.append(text.replace(old, new))
    answers = RULES.ask_all([(t, number_of) for t in texts], again=True)
    for answer in answers[:5]:
        assert answer.good, answer.text
    for name, answer in zip(changes, answers[5:], strict=True):
        assert answer.ran and not answer.good, name


# The names of the rules


def test_the_page_of_the_rules_has_every_name():
    """What stands on docs/rules.md is what the tables say, and each rule that a proof can name is there."""
    page = (PAGE.parent / "rules.md").read_text(encoding="utf-8")
    rows = [re.split(r"(?<!\\)\|", x)[1:-1] for x in page.splitlines() if x.startswith("| ")]
    says = {name.strip(): what.replace("\\|", "|").strip() for name, what, *_ in rows}
    for rule in (*hoare.RULES, *CODES):
        if rule.name != "H-weaken":  # it has two rows
            assert says[rule.name] == ", ".join(f"`{x}`" for x in rule.conclusion.split(" " * 6))
    likely = {n for n, r in hoare.TABLE.items() if "ℙ" in r.kinds}
    large = (PAGE.parent.parent / "verified" / "prob").glob("Bicycle*.lean")
    proofs = [theorem(text).proof.lean for text in (THREE, FIVE)]
    for proof in (*proofs, *(x.read_text(encoding="utf-8") for x in large)):
        assert {x.rule for x in read_back(proof).lines} - {""} <= likely
    assert {SAME.get(n, n) for n in PREMISES} <= likely | {"Born's rule"} <= {*says}
    assert every_name() <= likely


def every_name():
    """All names of rules that a derivation can print: those of the theorems ``H_…`` in the texts for Lean, and those that stand in the program itself."""
    texts = [x.read_text(encoding="utf-8") for x in Path(derived.__file__).parent.glob("*.py")]
    theorems = {x for text in texts for x in re.findall(r"\bH_[a-z_]*[a-z]\b", text)}
    theorems -= {"H_every"}  # the step from every decoder to this one has no line
    written = {x for text in texts for x in re.findall(r"\bH-[a-z]+\b", text)}
    return {derived.rule_of(x) for x in theorems | {*derived._RULES}} - {""} | written


def test_the_names_that_are_looked_for():
    """Also the name of a rule that stands below the derivation, for exactly k errors."""
    assert {"H-share", "H-flow", "H-twins", "H-turns"} <= every_name()


def test_a_fact_about_the_errors_has_no_rule():
    lines = [" ".join(x.split()) for x in str(theorem(THREE).proof.derived).split("\n")]
    assert "for every T: ∂(T·A) = ∂T, L(T·A) ≠ L(T), |T·A| = 3 − |T| by the kernel" in lines
    assert "{ d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) } by H-flow, computed by the kernel" in lines
