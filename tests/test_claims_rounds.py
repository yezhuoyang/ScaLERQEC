"""Theorems with several programs and with loops: what they say, their exact numbers on small codes, and what is refused."""

import itertools
import re
from fractions import Fraction

import pytest

from scalerqec.claims import ends
from scalerqec.claims.assertion import Loop, Run, finished, read
from scalerqec.claims.derived import _outputs, read_back
from scalerqec.claims.runs import NoRule
from scalerqec.claims.theorems import sum_of
from scalerqec.decoders import blossom, fewest
from scalerqec.language.lean import Library
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import *
from scalerqec.logicalq._lean import RULES

from .theorems import FIVE

LEAN = RULES.find()

TEXT = (
    """\
code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = ZII ≔ ⟨ZZI, IZZ⟩

def Wait (q : Rep3) : (q : Rep3, a : 𝔹^2)
     ⊨ X̄(q) ↦ X̄(q), Z̄(q) ↦ Z̄(q), S[i](q) ↦ (−1)^a[i] | i ∈ {0..1} ≔
  for i ∈ {0..1} { a[i] ← M(S[i](q)) } ;
  return q, a

-- What has changed since the round before, and the checks once more
def Checks (q : Rep3[?]) (a : 𝔹^(2 × 2)) : (q : Rep3[?], d : 𝔹^(3 × 2)) ⊨ Z̄(q) ↦ Z̄(q) ≔
  for i ∈ {0..1} { b[i] ← M(S[i](q)) } ;
  for i ∈ {0..1} { d[0, i] ← a[0, i] } ;
  for t ∈ {1..1}, i ∈ {0..1} { d[t, i] ← a[t − 1, i] ⊕ a[t, i] } ;
  for i ∈ {0..1} { d[2, i] ← a[1, i] ⊕ b[i] } ;
  return q, d

noise Flip (p : ℝ) ⊨ p ≤ 1/2, independent, local, Pauli, at round = p ≔
  at round ↦ {X : p} ; joint ↦ nothing

"""
    f"{fewest()}\n"
)
EVENT = "ℙ[ Z̄(q) ≠ (−1)^(x ⊕ c) ]"
RATE = f"{EVENT} = 6·p² − 4·p³ − 18·p⁴ + 24·p⁵ − 8·p⁶"
THEOREM = f"""
theorem TwoRounds (p : ℝ) (x : 𝔹)
  ⊨ 0 ≤ p ≤ 1/2, {{ q : Rep3, Z̄(q) = (−1)^x }} ↦ {{ {RATE} }}
  ≔ for t ∈ {{0..1}} {{ (q, a[t] ← Wait(q)) ∥ Flip(p) }} ;
    (q, d ← Checks(q, a)) ∥ nothing ;
    c ← Fewest(d)"""
TWO = theorem(TEXT + THEOREM)
Rep3, Wait, Checks = TWO.circuit.library["Rep3"], TWO.programs["Wait"], TWO.programs["Checks"]
Flip, Fewest = TWO.noise, TWO.decoder


@theorem
def TwoRounds(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    a = bits(2, 2)
    for t in range(2):
        with Flip(p):
            q, a[t] = Wait(q)
    with nothing:
        q, d = Checks(q, a)
    c = Fewest(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 6 * p**2 - 4 * p**3 - 18 * p**4 + 24 * p**5 - 8 * p**6)


def changed(*swaps, front=()):
    """The theorem with these changes. Those of `front` are in the parts before it."""
    first, last = TEXT, THEOREM
    for old, new in front:
        assert old in first, old
        first = first.replace(old, new)
    for old, new in swaps:
        assert old in last, old
        last = last.replace(old, new)
    return first + last


def test_the_text_is_read_again():
    tree = TWO.tree
    assert read(str(tree)) == tree and str(read(str(tree))) == str(tree)
    assert read(str(tree).replace("∥", "|")) == tree and str(tree) in str(TWO)
    loop, last = tree.runs
    assert isinstance(loop, Loop) and isinstance(last, Run) and last.noise is None
    assert tree.only is None and tree.results == ("q", "a", "d")
    assert tree.every == [loop.body[0], last]


def test_one_program_has_one_text():
    """What is written with parentheses is printed in the shorter way."""
    text = str(TWO.tree)
    front = text[: text.index("  ≔")]
    short = read(f"{front}  ≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Fewest(d)")
    assert read(f"{front}  ≔ (q, d ← Wait(q)) ∥ Flip(p) ; c ← Fewest(d)") == short
    assert str(short).endswith("≔ q, d ← Wait(q) ∥ Flip(p) ∥ c ← Fewest(d)")


def test_a_loop_with_several_programs_has_lines():
    text = str(TWO.tree).replace(
        "{ (q, a[t] ← Wait(q)) ∥ Flip(p) }",
        "{ (q, a[t] ← Wait(q)) ∥ Flip(p) ; for s ∈ {0..1}, r ∈ {2..3} { (q ← X(q)) ∥ nothing } }",
    )
    tree = read(text)
    assert read(str(tree)) == tree
    assert str(tree.runs[0]).split("\n") == [
        "for t ∈ {0..1} {",
        "  (q, a[t] ← Wait(q)) ∥ Flip(p) ;",
        "  for s ∈ {0..1}, r ∈ {2..3} { (q ← X(q)) ∥ nothing }",
        "}",
    ]


def test_a_function_is_the_same_theorem():
    assert TwoRounds.tree == TWO.tree and str(TwoRounds) == str(TWO)
    assert "    a = bits(2, 2)\n    for t in range(2):\n        with Flip(p):\n" in TWO.python
    assert "    with nothing:\n        q, d = Checks(q, a)\n" in TWO.python


# The numbers. Without a flipped result the decoder sees each round alone: a round changes the sign of Z̄ with the
# probability u = 3p² − 2p³, as in the theorem with one round, and two rounds do it with 2u(1 − u).


def test_two_rounds_by_hand():
    u = (Fraction(0), Fraction(0), Fraction(3), Fraction(-2))
    one, minus = (Fraction(1),), (Fraction(-1),)
    by_hand = ends.times((Fraction(2),), ends.times(u, ends.plus(one, ends.times(minus, u))))
    assert TWO.cases.rate == by_hand
    assert str(sum_of(by_hand, "p")) == "6·p² − 4·p³ − 18·p⁴ + 24·p⁵ − 8·p⁶"
    assert not TWO.proof.refuted
    other = theorem(changed(("8·p⁶", "7·p⁶")))
    assert other.proof.refuted and "REFUTED" in other.proof.status


def between(p):
    """The least and the greatest rate of a decoder that returns a smallest set for each syndrome, counted here without ScaLERQEC.

    There are three qubits and two results in each of two rounds, and a result that is flipped changes d in two rounds. For some
    syndromes there are two smallest sets that differ in Z̄.
    """
    kinds = []
    for t in range(2):
        for flips in ((0,), (0, 1), (1,)):  # the checks that see qubit 0, 1 and 2
            kinds.append((sum(1 << 2 * t + i for i in flips), flips == (0,)))
        kinds += [(1 << 2 * t + i | 1 << 2 * t + 2 + i, False) for i in range(2)]
    of = {}
    for some in itertools.product((0, 1), repeat=len(kinds)):
        s = value = 0
        for lit, flip in itertools.compress(kinds, some):
            s, value = s ^ lit, value ^ flip
        of.setdefault(s, []).append((sum(some), value))
    least = most = 0
    for sets in of.values():
        smallest = {value for size, value in sets if size == min(sets)[0]}
        chance = [0, 0]
        for size, value in sets:
            chance[value] += p**size * (1 - p) ** (len(kinds) - size)
        missed = [chance[1 - answer] for answer in smallest]
        least, most = least + min(missed), most + max(missed)
    return least, most


def test_two_rounds_with_flipped_results():
    noisy = theorem(
        changed(
            (RATE, EVENT + " ≤ 12·p²"),
            front=[("joint ↦ nothing", "joint ↦ flip_result(p)")],
        )
    )
    e = noisy.experiment
    assert str(e.circuit).count("MPP[ideal]") == 1 and str(e.circuit).count("I_ERROR[round]") == 2
    assert e.errors.count == 10  # six qubits and four results: Checks has no noise
    for p in Fraction(1, 100), Fraction(1, 10), Fraction(1, 3):
        least, most = between(p)
        assert 0 < least <= ends.at(noisy.cases.rate, p) <= most
    assert str(sum_of(noisy.cases.rate, "p")) == "12·p² − 39·p³ + 55·p⁴ − 40·p⁵ + 12·p⁶"
    assert not noisy.proof.refuted


@pytest.mark.parametrize("joint", ["nothing", "flip_result(p)"])
def test_the_same_event_measured(joint):
    of = theorem(changed(front=[("joint ↦ nothing", f"joint ↦ {joint}")]))
    exact = float(ends.at(of.cases.rate, Fraction(1, 10)))
    found = of.measured(0.1, x=1, seed=3, rel_err=0.02)
    assert abs(found.ler - exact) < 5 * found.std_err and found.shots > 10_000


def test_a_decoder_can_get_the_results_themselves():
    """a[1] is one row, and a has all of them."""
    for part, bits_ in ("a[1]", 2), ("a", 4), ("d[2]", 2):
        of = theorem(changed(("Fewest(d)", f"Fewest({part})"), (RATE, EVENT + " ≤ 1")))
        assert len(of.experiment.asked) == bits_


def test_the_review_says_where_the_noise_is():
    text = TWO.review
    assert "for t ∈ {0..1} { (q, a[t] ← Wait(q)) ∥ Flip(p) }" in text
    assert "there are 2 rounds. The rule 'at round' acts at the beginning of each one" in text
    assert "1 run has no noise at all. This is an assumption, too." in text
    assert "about the end, after all runs (2 with noise, 1 without), when c is known" in text


# The derivation

NOISY = [("joint ↦ nothing", "joint ↦ flip_result(p)")]
ENDS = f"12·p²·(1 − p)⁸ ≤ {EVENT} ≤ 14·p²·(1 − p)⁸ + 120·p³"


def test_the_exact_rate_is_derived():
    """A decision for each round alone: it fails for 6 sets with two errors, 20 with three and 6 with four."""
    assert TWO.proof.gap == ""
    lines = read_back(TWO.proof.lean).lines
    assert [x.rule for x in lines] == [
        *("H-flow", "H-decoder", "H-decoder", "", "H-weaken", "H-groups", "H-groups"),
        "H-both",
    ]
    assert lines[3].text == (
        "for every c = L(C) of a smallest C with ∂C = ∂T: E holds for no T except "
        "6 with |T| = 2, 20 with |T| = 3, 6 with |T| = 4"
    )
    rate = "6·p²·(1 − p)⁴ + 20·p³·(1 − p)³ + 6·p⁴·(1 − p)²"
    assert [x.text for x in lines[5:7]] == [f"ℙ[E] ≤ {rate}", f"ℙ[E] ≥ {rate}"]
    assert lines[-1].text == f"ℙ[E] = {RATE.removeprefix(EVENT + ' = ')}"
    assert [line.split()[0] for line in TWO.used] == ["Wait", "Checks", "Flip", "Fewest"]
    assert "c = ⊥ ∨ ∃ C, ∂C = s" in TWO.used[-1] and "not used: total" in TWO.used[-1]


def test_the_event_can_need_more_errors_than_the_list_has():
    of = theorem(changed((RATE, f"{EVENT} ≤ 15·p²")))
    assert of.proof.gap == ""
    lines = [x.text for x in read_back(of.proof.lean).lines]
    assert lines[3] == (
        "for every c = L(C) of a smallest C with ∂C = ∂T: E holds for no T with |T| ≤ 1"
    )
    assert lines[5:7] == ["ℙ[ E ∧ |T| ≤ 1 ] ≤ 0", "ℙ[ |T| > 1 ] ≤ C(6, 2)·p² = 15·p²"]


def test_both_ends_with_flipped_results():
    """The counts are those of `between`, which does not use ScaLERQEC."""
    of = theorem(changed((RATE, ENDS), front=NOISY))
    assert of.proof.gap == ""
    lines = read_back(of.proof.lean).lines
    assert [x.text for x in lines[5:]] == [
        "ℙ[ E ∧ |T| ≤ 2 ] ≤ 14·p²·(1 − p)⁸",
        "ℙ[ |T| > 2 ] ≤ C(10, 3)·p³ = 120·p³",
        "ℙ[E] ≤ 14·p²·(1 − p)⁸ + 120·p³",
        "ℙ[E] ≥ 12·p²·(1 − p)⁸",
    ]
    assert "no T with |T| ≤ 2 except 12 to 14 with |T| = 2" in lines[3].text
    for p in Fraction(1, 10**6), Fraction(1, 100), Fraction(1, 10), Fraction(1, 2):
        least, most = between(p)
        two = p**2 * (1 - p) ** 8
        assert 12 * two <= least <= most <= 14 * two + 120 * p**3
        if p < Fraction(1, 1000):
            assert least / two < 12.01 and most / two > 13.99  # the numbers are the best ones


def matched(rate, front=(), bits="d"):
    """Two rounds with minimum-weight matching."""
    text = changed((RATE, rate), ("Fewest(d)", f"Blossom({bits})"), front=front)
    return theorem(text.replace(str(fewest()), str(blossom())))


@pytest.mark.parametrize(("rate", "front"), [(RATE, ()), (ENDS, NOISY)], ids=["exact", "two ends"])
def test_matching_has_the_same_rates(rate, front):
    """If all errors have the same probability, the lightest set of errors is the one with the fewest."""
    of, other = matched(rate, front), theorem(changed((RATE, rate), front=front))
    assert of.proof.gap == ""
    lines, others = ([x.text for x in read_back(y.proof.lean).lines] for y in (of, other))
    n = 10 if front else 6  # so many errors are possible, and there is an answer for all of them
    assert lines[2] == f"∀ T, |T| ≤ {n}: {{ s = ∂T }} Blossom {{ c ≠ ⊥ }}"
    lines[2] = lines[2].replace(f"|T| ≤ {n}", "|T| ≤ 4")
    assert lines == [x.replace("Fewest", "Blossom") for x in others]
    assert of.used[-1].endswith("the same for every edge, so a lightest set has the fewest errors")


def test_matching_with_other_weights_has_no_rule():
    """The last results alone cannot tell a flip of a result from two flips of a qubit, one in each round."""
    of = matched(f"{EVENT} ≤ 1", NOISY, "a[1]")
    assert "there is only a rule for the fewest ones" in of.proof.status


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_accepts_matching(monkeypatch, tmp_path):
    """Both ends, from the derivation on the program of Edmonds' algorithm."""
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    proof = matched(ENDS, NOISY).proof
    text = proof.lean.text
    changes = {
        "another weight": re.sub(r"Graph\.Uniform (\d+)|\.Uniform (\d+)", ".Uniform 7", text),
        "a smaller number": text.replace("[0, 0, 14]", "[0, 0, 13]"),
    }
    assert all(x != text for x in changes.values())
    first, *answers = RULES.ask_all(
        [(t, proof.theorems) for t in (text, *changes.values())], again=True
    )
    assert first.good, first.text
    for name, answer in zip(changes, answers, strict=True):
        assert answer.ran and not answer.good, name


@pytest.mark.parametrize(
    ("rate", "front", "why"),
    [
        (EVENT + " ≤ 13·p²", NOISY, "this does not prove ≤ 13·p²"),
        (EVENT + " ≤ 5·p²", (), "REFUTED"),
        (
            EVENT + " = 12·p² − 39·p³ + 55·p⁴ − 40·p⁵ + 12·p⁶",
            NOISY,
            "NOT PROVED: for some ∂T there are two smallest sets with another L, "
            "so what Fewest promises gives two ends, and no exact rate",
        ),
    ],
)
def test_the_status_says_why_there_is_no_proof(rate, front, why):
    of = theorem(changed((RATE, rate), front=front))
    assert why in of.proof.status and not of.proof.lean
    assert [line.split()[0] for line in of.used] == ["Wait", "Checks", "Flip", "Fewest"]


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_counts_the_sets_again(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    proof = theorem(changed((RATE, ENDS), front=NOISY)).proof
    text = proof.lean.text
    row = re.search(r"⟨(\d+), 2, \[0, 1\], \[(\(2, 0, \d+\)), ", text)
    assert row
    changes = {
        "a row with one answer less": (row[0], row[0].replace("[0, 1]", "[0]")),
        "a set less": (row[0], row[0].replace(f"{row[2]}, ", "")),
        "a smaller number": (".table [0, 0, 12] [0, 0, 14]", ".table [0, 0, 12] [0, 0, 13]"),
    }
    texts = [text]
    for old, new in changes.values():
        assert old in text and old != new, old
        texts.append(text.replace(old, new, 1))
    first, *answers = RULES.ask_all([(t, proof.theorems) for t in texts], again=True)
    assert first.good, first.text
    for name, answer in zip(changes, answers, strict=True):
        assert answer.ran and not answer.good, name


LOOKUP = FIVE[FIVE.index("-- For a code") : FIVE.index("theorem ")]


def with_a_table(many, *front):
    """Two rounds with a decoder that finds one error, and an upper end."""
    text = changed((RATE, f"{EVENT} ≤ {many}·p²"), ("Fewest(d)", "Lookup(d)"), front=front)
    start, end = text.index("decoder Fewest"), text.index("theorem TwoRounds")
    return theorem(text[:start] + LOOKUP + text[end:])


@pytest.mark.parametrize(
    ("front", "places", "many"),
    [
        ((), "6 times X on a qubit", 15),
        (
            (("joint ↦ nothing", "joint ↦ flip_result(p)"),),
            "6 times X on a qubit and 4 times a flipped result",
            45,
        ),
    ],
)
def test_a_derivation_goes_through_the_loop(front, places, many):
    of = with_a_table(many, *front)
    proof = of.proof
    assert proof.gap == "" and f"<= {many} * p**2" in of.python  # as in docs/claims_reference.md
    assert f"T ≔ the errors that happen, out of {places}, each with probability p," in proof.derived
    text = " ".join(str.__str__(proof.derived).split())
    assert (
        "1 { q : Rep3, Z̄(q) = (−1)^x } for t ∈ {0..1} { q, a[t] ← Wait(q) } ; q, d ← Checks(q, a) with errors T { d = ∂T, Z̄(q) = (−1)^(x ⊕ L(T)) } by H-flow"
        in text
    )
    row = "for t ∈ {0..1} { q, a[t] ← Wait(q) } ; q, d ← Checks(q, a) with errors T"
    assert row in [x.strip() for x in str(proof.derived).splitlines()]  # the program has one row
    assert f"5 ℙ[E] ≤ {many}·p²" in text
    lean = proof.lean.text
    assert 'loop := some ("t", 2)' in lean and "noise := .nothing" in lean
    assert lean.count("LogicalQ.Checked.Wait.program") == 1
    for head in ("Wait", "Checks"):
        assert lean.count(f"\nnamespace LogicalQ.Checked.{head}\n") == 1
    assert '#guard assertion.text = [\n  "theorem TwoRounds (p : ℝ) (x : 𝔹)",' in lean
    said = "for t ∈ {0..1} { (q, a[t] ← Wait(q)) ∥ Flip(p) }"
    assert f'  "{said}",\n  "(q, d ← Checks(q, a)) ∥ nothing",\n  "c ← Lookup(d)"]' in lean


def test_the_names_are_in_the_order_of_lean():
    """`a[0]` and `a[1]` are two names there."""
    assert [*_outputs(TWO.experiment)] == ["q", "a[0]", "a[1]", "d"]
    assert "  reads := 3\n" in with_a_table(15).proof.lean.text


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_accepts_the_loop_and_refuses_changes(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    proof = with_a_table(45, ("joint ↦ nothing", "joint ↦ flip_result(p)")).proof
    text = proof.lean.text
    changes = {
        "three rounds": ('some ("t", 2)', 'some ("t", 3)'),
        "the last program has noise, too": (", noise := .nothing", ""),
        "a result is not noisy": (
            '.reads (some (.name "p")) .MPP [[0, 1]] []',
            ".line (.op .MPP [[0, 1]] true)",
        ),
        "another name": ('⟨"a", some "t"⟩', '⟨"a", some "s"⟩'),
    }
    texts = [text]
    for old, new in changes.values():
        assert old in text, old
        texts.append(text.replace(old, new, 1))
    first, *answers = RULES.ask_all([(t, proof.theorems) for t in texts], again=True)
    assert first.good, first.text
    for name, answer in zip(changes, answers, strict=True):
        assert answer.ran and not answer.good, name


# What is refused


@pytest.mark.parametrize(
    ("old", "new", "says"),
    [
        ("∥ Flip(p) } ;", "∥ nothing } ;", "no program of this theorem has noise"),
        ("∥ Flip(p) } ;", "} ;", r"expected '\|' and the noise, such as Flip\(p\), or nothing"),
        ("{0..1} {", "{0..1} with t ≠ 0 {", "a loop with a condition"),
        (" ;\n    c ←", "\n    c ←", "expected ';' and the next program, or the decoder"),
        ("a[t] ← Wait", "x ← Wait", "two things have the name x"),
        ("a[t] ← Wait", "q ← Wait", "two things have the name q"),
        ("for t ∈", "for q ∈", "two things have the name q"),
        (
            "q, a[t] ← Wait(q)",
            "Wait(q)",
            r"a name for each result of the program, as in q, d ← Wait\(",
        ),
        ("(q, a[t] ← Wait(q))", "(q, a[t] ← 3)", "3 is not the program with what goes in"),
    ],
)
def test_a_mistake_in_the_text(old, new, says):
    with pytest.raises(LanguageError, match=says) as error:
        theorem(changed((old, new)))
    assert error.value.place.line > TEXT.count("\n")


@pytest.mark.parametrize(
    ("old", "new", "kind", "says"),
    [
        ("{0..1} {", "{0..2} {", LanguageError, r"a has to be of the type 𝔹\^\(2 × 2\)"),
        ("Checks(q, a)", "Checks(q)", LanguageError, "Checks takes 2 things, not 1"),
        ("Checks(q, a)", "Checks(q, b)", LanguageError, "there is no b here"),
        ("a[t] ← Wait", "a[p] ← Wait", LanguageError, "there is no p here"),
        ("q : Rep3,", "q : 𝒬^3,", LanguageError, "q has to be a block of the code Rep3"),
        ("Fewest(d)", "Fewest(q)", LanguageError, "the bits of the programs are a, d"),
        ("∥ nothing", "∥ Flip(p/2)", NoRule, r"Flip\(p\) and Flip\(p/2\) are two noise models"),
        ("q : Rep3,", "q : Rep3[?],", NoRule, "the checks have other values than 1"),
    ],
)
def test_a_mistake_in_the_names(old, new, kind, says):
    with pytest.raises(kind, match=says):
        theorem(changed((old, new))).experiment


def test_a_block_with_unknown_checks_is_no_beginning():
    """The programs are about blocks whose checks are 1."""
    end = "for t ∈ {0..1} { (q, a[t] ← Wait(q)) ∥ Flip(p) } ;\n    (q, d ← Checks(q, a)) ∥ nothing ;\n    c ← Fewest(d)"
    one = theorem(
        changed((end, "q, d ← Wait(q) ∥ Flip(p) ∥ c ← Fewest(d)"), ("q : Rep3,", "q : Rep3[?],"))
    )
    with pytest.raises(LanguageError, match=r"q is Rep3 in the program, not Rep3\[\?\]"):
        assert one.experiment


# Mistakes in a function. The comment at the line says what the message says.


def no_size(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    for t in range(2):
        with Flip(p):
            q, a[t] = Wait(q)  # say first what a is
    with nothing:
        q, d = Checks(q, a)
    c = Fewest(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def another_size(p: ℝ, x: 𝔹, q: Rep3):  # a is bits(2, 2), not bits(3, 2)
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    a = bits(3, 2)
    for t in range(2):
        with Flip(p):
            q, a[t] = Wait(q)
    with nothing:
        q, d = Checks(q, a)
    c = Fewest(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def no_parts(p: ℝ, x: 𝔹, q: Rep3):  # no program writes a part of a
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    a = bits(2)
    with Flip(p):
        q, a = Wait(q)
    c = Fewest(a)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def no_noise_named(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    a = bits(2, 2)
    for t in range(2):
        q, a[t] = Wait(q)  # in a loop stand programs, each below its noise
    with nothing:
        q, d = Checks(q, a)
    c = Fewest(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def no_range(p: ℝ, x: 𝔹, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    a = bits(2, 2)
    for t in (0, 1):  # write for t in range(3)
        with Flip(p):
            q, a[t] = Wait(q)
    with nothing:
        q, d = Checks(q, a)
    c = Fewest(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


@pytest.mark.parametrize(
    "function",
    [no_size, another_size, no_parts, no_noise_named, no_range],
    ids=lambda f: f.__name__,
)
def test_a_mistake_has_its_line(function):
    with pytest.raises(LanguageError) as error:
        theorem(function)
    with open(__file__, encoding="utf-8") as file:
        line = file.read().splitlines()[error.value.place.line - 1]
    assert line.split("  # ")[1].strip() in str(error.value)


def test_the_tree_is_checked_by_itself():
    """Whatever makes a tree gives it to `finished`."""
    assert finished(TWO.tree) == TWO.tree
    assert re.fullmatch(r"\(q, d ← Checks\(q, a\)\) ∥ nothing", str(TWO.tree.runs[1]))
