"""The promises are formulas. The short words for them can be typed, and every print shows the formula."""

import re

import pytest

from scalerqec import decoders
from scalerqec.decoder_language import decoder
from scalerqec.language.source import LanguageError
from scalerqec.promises import FORMS
from tests.test_decoders.small import LIGHTEST, SOME, about

LOWEST = f"{SOME[:-2]} ∧ ∀ T, ∂T = s → ∀ e ∈ C, ∃ i ∈ T, g.weight[e] ≤ g.weight[i] }}"
LIKELIEST = "{ any s } ↦ { c = ⊥ ∨ ∀ o, ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + 3/2³⁰ }"
ANSWERS = about("|T| ≤ 2 ∧ weight(T) < 9").replace("c = L(T)", "c ≠ ⊥")
TWICE = decoders.two_passes().promises[1]


def text(promises: str, syndrome: str = "s") -> str:
    return (
        f"-- before\ndecoder A (g : Graph, {syndrome} : Syndrome) ⊨ {promises} ≔ {{\n"
        f"  x ← {syndrome}[0] ;   -- inside\n  return x & 0\n}}\n"
    )


@pytest.mark.parametrize(
    ("short", "formula"),
    [
        ("corrects(2)", about("|T| ≤ 2")),
        ("corrects T | 2·|T| < g.edges ∧ g.edges < 9", about("2·|T| < g.edges ∧ g.edges < 9")),
        ("explains", SOME),
        ("lightest", LIGHTEST),
        ("within 3", LIGHTEST.replace("weight(T) }", "weight(T) + 3 }")),
        ("within 2 dB", LIGHTEST.replace("weight(T) }", "weight(T) + 2 dB }")),
        ("assume explains", f"assume {SOME}"),
        ("lowest", LOWEST),
        ("likeliest(3)", LIKELIEST),
        ("likeliest(g.edges + 1)", LIKELIEST.replace("+ 3", "+ g.edges + 1")),
        ("answers T | |T| ≤ 2 ∧ weight(T) < 9", ANSWERS),
        ("corrects T | |∂T| ≤ 2 ∧ 2·|∂T| < 9", about("|∂T| ≤ 2 ∧ 2·|∂T| < 9")),
    ],
)
def test_a_short_word_is_its_formula(short, formula):
    """They are the same promise, and the decoders are equal. Only the promises of the text are written in another way."""
    a, b = decoder(text(short)), decoder(text(formula))
    assert a.promises == b.promises and a == b and a.lean == b.lean
    assert [*map(str, a.promises)] == [formula]
    assert b.program == text(formula)
    assert formula in a.program and short not in a.program
    assert a.program.startswith("-- before\ndecoder A (g : Graph, s : Syndrome)")
    assert a.program.endswith("≔ {\n  x ← s[0] ;   -- inside\n  return x & 0\n}\n")
    assert decoder(str(a)) == decoder(str(a.tree)) == a
    outside = text(short).partition("≔")[0] + "≔ outside"
    if formula != LOWEST and "ℙ" not in formula:
        assert decoders.outside(outside, None).promises == a.promises
    else:
        with pytest.raises(LanguageError, match="nobody can prove or check .* write 'assume "):
            decoders.outside(outside, None)


def test_other_names():
    """The names of the sets of edges can be chosen, and the syndrome has its own name."""
    given = "∀ E, |E| ≤ 1: { t = ∂E } ↦ { c = L(E) }, " + SOME.replace("s ", "t ").replace("C", "D")
    a = decoder(text(given, "t"))
    assert [*map(str, a.promises)] == [
        "∀ E, |E| ≤ 1: { t = ∂E } ↦ { c = L(E) }",
        SOME.replace(" s ", " t "),
    ]
    assert a.program == text(given, "t")  # nothing short was in it
    ascii_ = text("forall T, |T| <= 1: { s = ∂T } |-> { c = L(T) }").replace("⊨", "|=")
    assert decoder(ascii_) == decoder(text("corrects(1)"))


def test_matching_in_two_passes():
    """Only the package has a decoder with this promise."""
    assert str(TWICE) in FORMS and str(TWICE) in " ".join(decoders.two_passes().program.split())
    with pytest.raises(LanguageError, match="there are no proof rules yet"):
        decoder(text(str(TWICE)))


@pytest.mark.parametrize(
    ("formula", "at"),
    [
        ("∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = ⊥ }", "⊥"),
        (LOWEST.replace("∃ i ∈ T", "∀ i ∈ T"), "∀"),
        (LOWEST.replace("g.weight[e] ≤", "g.weight[i] ≤"), "i"),
        (LIKELIEST.replace("2³⁰", "2³¹"), "31"),
        (LIKELIEST.replace("≤", "<"), "<"),
        ("∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(U) }", "U"),
        ("∀ T, |T| ≤ 1: { any s } ↦ { c = L(T) }", "any"),
        ("{ any s } ↦ { c ≠ ⊥ }", "≠"),
        (SOME.replace("∂C = s", "∂C = c"), "c"),
        (LIGHTEST.replace("weight(C) ≤", "weight(C) <"), "<"),
        (LIGHTEST.replace("weight(C) ≤ weight(T)", "weight(T) ≤ weight(C)"), "T"),
    ],
)
def test_an_assertion_without_rules_is_refused(formula, at):
    with pytest.raises(LanguageError) as error:
        decoder(text(formula))
    assert f"from '{at}' on, this is an assertion for which there are no proof rules yet" in str(
        error.value
    )
    assert str(error.value).startswith("line 2") and all(x in str(error.value) for x in FORMS)


@pytest.mark.parametrize(
    ("promises", "syndrome", "message"),
    [
        ("total", "c", "'c' has a meaning in the promises"),
        ("total", "T", "'T' has a meaning in the promises"),
        ("∀ c, |c| ≤ 1: { s = ∂c } ↦ { c = L(c) }", "s", "'c' has a meaning here already"),
        ("corrects s | |s| ≤ 1", "s", "'s' has a meaning here already"),
        (SOME.replace("C", "L"), "s", "'L' has a meaning here already"),
        ("∀ T |T| ≤ 1", "s", "which sets are meant"),
        (f"{about('|T| ≤ 1')}, corrects(1)", "s", "is promised twice"),
    ],
)
def test_mistakes(promises, syndrome, message):
    with pytest.raises(LanguageError, match=message):
        decoder(text(promises, syndrome))


def test_nothing_is_implicit():
    """What the signs mean stands under the promises, each sign once, and what is not there is not explained."""
    a = decoder(text("total, corrects(1)"))
    signs = a.signs.split("\n")
    names = [x.partition(" ")[0] for line in signs for x in line.split("; ")]
    assert names == ["(∂T)[v]", "L(T)", "|T|", "c"] and max(map(len, signs)) <= 105
    for said in a.spec, a.brief, str(a.review), a.text, a.proof.text:
        assert all(said.count(line) == 1 for line in signs)
    assert decoder(text("total")).signs == a.where == ""
    assert "g.distance is the least weight(T) with ∂T = 0" in decoders.union_find().signs


LARGE = """g.edges = g.detectors + 1
               ∧ (∀ d < g.detectors, g.near[d] = {d, d + 1})
               ∧ ∀ e < g.edges, g.flips[e] = (e = 0)"""
"""What a condition can say about the graph."""


def test_what_is_said_about_the_graph_can_have_a_name():
    """The text with ``where G(g) ≔ …`` means the same as the one with all of it in the promise."""
    named = decoder(text(f"total, {about('2·|T| < g.edges ∧ G(g)')} where G(g) ≔ {LARGE}"))
    whole = decoder(text(f"total, {about(f'2·|T| < g.edges ∧ {LARGE}')}"))
    assert named.tree == whole.tree and named.lean == whole.lean
    assert named.where == whole.where == "G(g) ≔ " + LARGE.replace("\n    ", "\n")
    assert named.spec == whole.spec and f"\n    where G(g) ≔ {LARGE}\n" in named.spec
    # each print has the definition once
    for ours in named, whole:
        for said in ours.text, ours.spec, ours.brief, str(ours.review), ours.proof.text:
            assert said.count("where G(g) ≔") == 1, said
        assert decoder(str(ours)) == ours
    # its place in the condition does not matter, and the short word can have it, too
    first = decoder(text(f"total, {about('G(g) ∧ 2·|T| < g.edges')} where G(g) ≔ {LARGE}"))
    assert first.spec == named.spec
    short = decoder(
        text(f"total, corrects T | 2·|T| < g.edges ∧ G(g)\n where G(g) ≔ {LARGE}   -- which code\n")
    )
    assert short.spec == named.spec and short.program.count("where G(g) ≔") == 1
    assert decoder(str(short)).tree == named.tree


def test_two_graphs_with_one_name():
    """If two promises say different things about the graph, none of them has the name."""
    sizes = [f"|{T}| ≤ {k} ∧ g.edges < {n} ∧ g.detectors < {n}" for T, k, n in ("T19", "U28")]
    both = [about(x).replace("∂T", f"∂{x[1]}").replace("L(T)", f"L({x[1]})") for x in sizes]
    both = [x.replace("∀ T", f"∀ {y[1]}") for x, y in zip(both, sizes)]
    ours = decoder(text(", ".join(["total", *both])))
    assert ours.where == "" and "G(g)" not in ours.text and all(x in ours.spec for x in both)


@pytest.mark.parametrize(
    ("promises", "message"),
    [
        (about("|T| ≤ 1 ∧ G(g)"), r"write 'where G\(g\) ≔ …' behind the promises"),
        (f"{about('|T| ≤ 1')} where G(g) ≔ g.edges < 9", r"no promise speaks of G\(g\)"),
        ("total where G(g) ≔ g.edges < 9", r"no promise speaks of G\(g\)"),
        (f"{about('G(g)')} where G(g) ≔ |T| ≤ 1", "is about the graph, and not about a set"),
        (f"{about('G(g)')} where G(g) ≔ weight(T) < 9", "is about the graph, and not about a set"),
        (f"{about('G(g)')} where H(g) ≔ g.edges < 9", "expected 'G' as in 'where G"),
        (f"{about('G(h)')} where G(g) ≔ g.edges < 9", "since this is the name of the graph"),
        (f"{about('G(g)')} total where G(g) ≔ g.edges < 9", "the next promise, or 'where'"),
        (f"{about('G(g)')} where G(g) ≔ s[0] = 1", "has no meaning here"),
    ],
)
def test_mistakes_with_the_name(promises, message):
    with pytest.raises(LanguageError, match=message):
        decoder(text(promises))


def test_words_of_a_sentence_have_no_color():
    """`for`, `if` and `with` are words of the program only in lines of the program."""
    said = [*decoders.union_find().proof._pieces(decoders.union_find().proof.text)]
    assert {x for kind, x in said if kind == "keyword"} == {"for", "while", "if", "by"}
    lines = "".join(f"\0{x}\0" if kind == "keyword" else x for kind, x in said).split("\n")
    assert all(re.search("by \0?[A-Z]-|by\0 [A-Z]-", x) for x in lines if "\0" in x)


def test_no_judging_words():
    """`right`, `wrong` and `correct` say nothing that can be checked."""
    for ours in decoders.ours():
        for said in ours.spec, ours.review, ours.proof.text:
            words = {*re.findall("[a-z]+", said.lower())}
            assert not words & {"right", "wrong", "wrongly", "corrects", "correctly", "accepts"}
