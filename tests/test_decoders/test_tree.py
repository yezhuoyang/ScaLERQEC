"""The tree of a decoder: does its text give the same tree again, and is every mistake named?"""

import random

import pytest

from scalerqec import decoder_tree as t
from scalerqec.decoder_language import decoder, union_find
from scalerqec.language.source import LanguageError
from tests.test_decoders.test_language import GREEDY, PARTS, Writer, program


@pytest.mark.parametrize("seed", range(30))
def test_a_printed_program_is_the_same_program(seed):
    texts, _ = Writer(seed).block(3, "")
    one = decoder(program(" ; ".join(texts) + " ; return a ⊕ b", PARTS))
    again = decoder(str(one.tree))
    assert again.tree == one.tree and str(again.tree) == str(one.tree)
    assert (again.code == one.code).all()


def test_short_assignments_stand_in_one_line():
    text = "a[0][1] ← 0 ;\nb ← a[c[0]] ;\n  c ← 1"
    assert t.together(text) == text.replace("\nb", " b")
    assert t.together("x ← 0 ;\nx ← f(1)") == "x ← 0 ;\nx ← f(1)"


def test_many_brackets_take_no_time():
    line = "a[" + "][" * 500  # with a choice for each pair this would never end
    assert t.together(f"x ← 0 ;\n{line}") == f"x ← 0 ;\n{line}"


def test_the_decoders_of_the_package():
    for one in (union_find(), decoder(GREEDY)):
        again = decoder(str(one.tree))
        assert again.tree == one.tree and (again.code == one.code).all()
        assert again.spec == one.spec


def written(r: random.Random, depth: int) -> t.Value:
    """Any formula."""
    kind = r.random()
    if depth == 0 or kind < 0.15:
        name = t.Name(r.choice("abc"))
        return r.choice([name, t.Number(r.choice([0, 7, 2**32 - 1])), t.Item("s", name)])
    inner = written(r, depth - 1)
    if kind < 0.25:
        return t.Not(inner)
    if kind < 0.32:
        return r.choice([t.Old(inner), t.Power(inner, 2), t.Field("g", "weight", inner)])
    if kind < 0.5:
        ranges = [
            t.Below("i", t.Number(0), written(r, 1)),
            t.Below("i", written(r, 1), t.Field("g", "edges")),
            t.Among("i", t.Field("g", "ends", inner)),
        ]
        return t.Big(r.choice("∀∃Σ⊕"), r.choice(ranges), inner)
    signs = (*t.COMPARISONS, *t.ARITHMETIC, *("∧", "∨", "→") * 4)
    return t.Binary(r.choice(signs), written(r, depth - 1), inner)


# What the grammar does not have: a truth value in a sum, for example `Σ i < n, (∀ j < n, a)`, is
# written with parentheses, so every tree has a text.
@pytest.mark.parametrize("seed", range(20))
def test_a_printed_formula_is_the_same_formula(seed):
    r = random.Random(seed)
    for _ in range(100):
        e = written(r, 4)
        assert t.formula(str(e)) == e, str(e)


@pytest.mark.parametrize(
    "text",
    [
        "∀ v < g.detectors, s[v] ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v])",
        "out = ⊕ e < g.edges, x[e]·g.flips[e]",
        "a = 1 ∧ ∀ 2 ≤ v < d, s[v] = 0 → ∃ w < v, t[w] + 1 = v",
        "(∃ v < n, a[v] = 1) ∧ b = 2",
        "a ∨ b ∧ ¬ c → a",
        "(a → b) → ¬ (c = d)",
        "(Σ i < n, a[i]) = Σ i < n, b[i] + 1",
        "a = (⊕ e < n, x[e]) ∧ c",
    ],
)
def test_formulas_have_no_more_parentheses_than_they_need(text):
    assert str(t.formula(text)) == text


def test_what_binds_first():
    a, b, c = map(t.Name, "abc")
    assert t.formula("a → b → c") == t.Binary("→", a, t.Binary("→", b, c))
    assert t.formula("a ∨ b ∧ c") == t.Binary("∨", a, t.Binary("∧", b, c))
    assert t.formula("¬ a ∧ b") == t.Binary("∧", t.Not(a), b)
    assert t.formula("a + b < c ∧ a") == t.Binary("∧", t.Binary("<", t.Binary("+", a, b), c), a)
    everywhere = t.formula("∀ i < a, b ∧ c → a")
    assert isinstance(everywhere, t.Big) and everywhere.of == t.formula("b ∧ c → a")
    assert t.formula("forall i < a, exists 1 <= j < b, not a -> old(b) != c") == t.formula(
        "∀ i < a, ∃ 1 ≤ j < b, ¬ a → old(b) ≠ c"
    )


@pytest.mark.parametrize(
    "text, message",
    [
        ("a + b·c", "write parentheses to say which operation comes first"),
        ("a < b < c", "two comparisons need ∧ between them"),
        ("¬ a = b", "write parentheses to say what ¬ is about"),
        ("a + ¬ b", "write parentheses around ¬ and what belongs to it"),
        ("s[a] ⊕ ⊕ i < n, x[i]", "write parentheses around ⊕ and what belongs to it"),
        ("a = Σ i < n, x[i] = 3", r"write parentheses around 'Σ i < n, x\[i\]'"),
        ("∀ v ∈ 0..n, a", "write 'v < n': the end of a range is not one of its numbers"),
        ("∀ v ∈ 1..n + 1, a", "write '1 ≤ v < n . 1'"),
        ("∀ v ∈ a, b", "a loop is 'for i < n'"),
        ("∀ a > 3, b", "a loop is 'for i < n'"),
        ("∀ i < n", "expected ',' after the range"),
    ],
)
def test_the_message_for_a_mistake_in_a_formula(text, message):
    with pytest.raises(LanguageError, match=message):
        t.formula(text)


@pytest.mark.parametrize(
    "body, message",
    [
        ("for i ∈ 0..8 { a ← a + i } ; return a", "line 5, column 11: write 'i < 8'"),
        ("for i ∈ a..a + b max 3 { a ← i } ; return a", "write 'a ≤ i < a . b'"),
        ("for i ∈ t { a ← i } ; return a", "a loop is"),
        ("return old(a)", "a call stands alone: x ← old"),
        ("return ∀ i < 3, a", "write parentheses around ∀|expected a value"),
        ("x ← f(a) ; return x", "'f' is no definition that stands before this place"),
        ("t ← a ; return b", r"t is an array: write t\[...\]"),
        ("a[0] ← 1 ; return b", "'a' is no array"),
        ("return g", "g is the graph"),
        ("return b.edges", "only the graph has a property 'edges', not b"),
        ("return g.edges[0]", r"but no 'edges\[0\]'"),
        ("x ← g.ends[0] ; return x", r"write 'for x ∈ g.ends\[0\]' to go through this list"),
        ("for d ∈ g.ends[0] max 3 { a ← d } ; return a", "this loop needs no 'max'"),
    ],
)
def test_the_message_for_a_mistake_in_a_program(body, message):
    with pytest.raises(LanguageError, match=message):
        decoder(program(body))


def test_calls():
    two = "def f(x, y) ≔ { return x + y }"
    with pytest.raises(LanguageError, match="f needs 2 values, not 1"):
        decoder(program("x ← f(a) ; return x + b", two))
    with pytest.raises(LanguageError, match="'x' is a parameter already"):
        decoder(program("x ← f(a, b) ; return x", two.replace("y)", "x)")))
    with pytest.raises(LanguageError, match="'f' has a meaning here already"):
        decoder(program("f ← 1 ; return a + b", two))


def test_a_program_that_is_put_together():
    """As in the example of the module."""
    each = t.Below("d", t.Number(0), t.Field("g", "detectors"))
    step = t.Count(each, (t.Require(t.Not(t.Item("s", t.Name("d")))),))
    assert str(step) == "for d < g.detectors { require ¬ s[d] }"
    whole = t.Program("Silent", "g", "s", (), (), (step,), t.Number(0))
    assert decoder(str(whole)).tree == whole
