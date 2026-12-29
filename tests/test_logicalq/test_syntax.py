import random
from itertools import pairwise

import numpy as np
import pytest

from scalerqec.language import LanguageError
from scalerqec.language.expressions import Binary, Name
from scalerqec.language.reader import _TOKEN, ASCII
from scalerqec.logicalq import library
from scalerqec.logicalq._syntax import parse

from .examples import RIGHT, WRONG
from .noises import NOISES
from .reference import Random

TEXTS = {**RIGHT, **{k: t for k, (t, _) in WRONG.items()}, "library": library.TEXT}
MATRICES = {
    "product": "code A ⊨ ⟦13, 1, 3⟧ ≔ ⟨X: [h ⊗ 1[3] | 1₂ ⊗ hᵀ], Z: [1[3] ⊗ h | h^T ⊗ 1[2]]⟩ where h = [110, 011]",
    "names": "code A (n : ℕ) ⊨ ⟦n, 1⟧ ≔ ⟨Z: a⟩ where a = (b + 1[n − 1] ⊗ [1])ᵀ, b = [1], c = [a | (b + a) | bᵀ]",
    "group": "code A (l m : ℕ) ⊨ ⟦2l·m, 8⟧ ≔ ⟨X: [a | b], Z: [bᵀ | a^T]⟩ where x, y ∈ ℤ[l] × ℤ₅, a = x⁹ + 1·y·y² + 1, "
    "b = (1 + x^2)^(l − 1)·x^l + (x²)³ᵀ",
    "groups": "code A |= [[36, 4]] := <X: x^2*y + 1> where x, y in Int[12] * Int[3], z = [111]²",
    "blocks": "code A ⊨ ⟦n, 1⟧ ≔ ⟨X: [a | b, bᵀ | 1[2] + a]⟩ where x ∈ ℤ₃, a = [1 | x, x² | 1 + x, x·x | 1], b = [a, (a), [a | a]]",
    "nested": "code A ⊨ ⟦4, 2⟧ := <X: ([1] (*) [01, 10]) (*) [1]ᵀᵀ>\ncode B ⊨ ⟦4, 2⟧ ≔ ⟨X: a ⊗ (b ⊗ c)⟩",
}
TEXTS |= MATRICES


@pytest.mark.parametrize("name", TEXTS)
def test_the_printed_text_gives_the_same_tree(name):
    tree = parse(TEXTS[name])
    assert parse("\n".join(map(str, tree))) == tree


def test_random_programs_are_printed_and_read():
    for seed in range(100):
        text, _ = Random(np.random.default_rng(seed)).program(12)
        tree = parse(text)
        assert parse(str(tree[0])) == tree


def test_every_sign_has_a_second_spelling():
    for text in RIGHT.values():
        plain = text.replace("₀", "[0]").replace("₅", "[5]")
        for second, sign in sorted(ASCII.items(), key=lambda pair: -len(pair[1])):
            if second != "|-⟩":
                space = " " if second.isalpha() else ""
                plain = plain.replace(sign, space + second + space)
        assert plain.isascii(), plain
        assert parse(plain) == parse(text)


@pytest.mark.parametrize(
    "text, same",
    [
        ("a + b + c − d", "((a + b + c) − d)"),
        ("a − (b − c)", "a − (b − c)"),
        ("¬x ∧ y", "(¬x) ∧ y"),
        ("X(a)·Z(b)^m", "X(a)·(Z(b)^m)"),
        ("−X(a)·Z(b)", "(−X(a))·Z(b)"),
        ("(−1)^m·X(a)", "((−1)^m)·X(a)"),
        ("a·b % 3 + 1", "((a·b) % 3) + 1"),
        ("(a ∧ b) ∧ c", "(a ∧ b) ∧ c"),
        ("a + 1 = b % 2 ∧ ¬c ≤ d", "((a + 1) = (b % 2)) ∧ ((¬c) ≤ d)"),
        ("x % 2m^2 + −3m", "(x % (2·(m^2))) + (−(3·m))"),
        ("2m·k", "(2·m)·k"),
        ("1 + ∏ i ∈ {0..2}, a·b = c", "(1 + (∏ i ∈ {0..2}, (a·b))) = c"),
        ("∏ i ∈ {0..2}, ∏ j ∈ {0..2}, a + b", "(∏ i ∈ {0..2}, (∏ j ∈ {0..2}, a)) + b"),
        ("¬A(d).S₀(m) ⊕ B.Z̄(m)", "(¬(A(d).S[0](m))) ⊕ (B.Z̄(m))"),
    ],
)
def test_what_belongs_together(text, same):
    def tree(e):
        return parse(f"def A : () ≔ x ← {e}")[0].body[0].value

    assert tree(text) == tree(same)
    assert tree(str(tree(text))) == tree(text)


def test_signs_without_parentheses_stay_together():
    value = parse("def A : () ≔ x ← a ⊕ b ⊕ c")[0].body[0].value
    assert value == Binary("⊕", (Name("a"), Name("b"), Name("c")))
    value = parse("def A : () ≔ x ← a ≤ b <= c")[0].body[0].value
    assert value == Binary("≤", (Name("a"), Name("b"), Name("c")))


@pytest.mark.parametrize(
    "text, message",
    [
        ("", "line 1, column 1: there is nothing"),
        ("def A : () ≔ H(a) H(b)", "line 1, column 19: expected ';' and the next step"),
        ("def A : () ≔ if a ∧ b ⊕ c { }", "a ∧ (b ⊕ c) or (a ∧ b) ⊕ c"),
        ("def A : () ≔ if 0 ≤ a = b { }", "≤ and = need ∧: 0 ≤ a ∧ a = b"),
        ("def A : () ≔ match n { 0 ⇒ skip | n + 2 ⇒ skip }", "the second case is n + 1"),
        ("def A : () ≔ match n { 1 ⇒ skip }", "expected '0'"),
        ("def A : () ≔ return a ; skip", "nothing can stand after return"),
        ("def A : () ≔ x ←", "the end of the text"),
        ("def A : () ≔ tick ← |0⟩", "expected ';' and the next step"),
        ("def A : () ≔ H(a[1, 2, 3])", "expected ']' after the index"),
        ("def A : () ≔ s ← ⟨M(X(a)) | 3⟩", "expected the name of the variable"),
        ("def A : () ≔ s ← B(3).m", "after 'B(3).' stands an operator, such as S[0](m)"),
        ("def A : () ≔ s ← B.(m)", "after 'B.' stands an operator, such as S[0](m)"),
        ("def A : () ≔ s ← m[0].Z̄(m)", "expected ';' and the next step"),
        ("def A (m : 𝔹^(2 × 3 × 4)) : () ≔ skip", "expected ')' that closes the parenthesis"),
        ("def A (m : 𝔹^2 × 3) : () ≔ skip", "expected ')' after the parameters"),
        ("def A : () ⊨ 1 ↦ X(a) | i ≔ skip", "expected '∈' after the name"),
        ("def A : () ≔ #", "'#' is not a sign of this language"),
        ("def A : () ≔ if a { H(a)", "expected '}'"),
        ("def A : () ≔ H(a) ← M(X(a))", "before ← stand names"),
        ("def A : () ≔ H(" + "(" * 200, "inside of each other"),
        ("def A : () ≔ H(a[1234567890123456789])", "too large"),
        ("def A (a) : () ≔ skip", "expected ':' and a type"),
        ("def A : () ⊨ X(a) ≔ skip", "expected '↦'"),
        ("def A :\n  () ≔\n  H(a", "line 3, column 6: expected ')'"),
        ("code A : ⟦2, 1⟧ ≔ ⟨XX⟩", "expected '⊨' and ⟦n, k, d⟧"),
        ("code A ⊨ ⟦2⟧ ≔ ⟨XX⟩", "expected ',' and k: a code has two or three numbers"),
        ("code A ⊨ ⟦2, 1, 1, 1⟧ ≔ ⟨XX⟩", "expected '⟧'"),
        ("code A ⊨ weight ≤ 2, ⟦2, 1⟧ ≔ ⟨XX⟩", "expected ⟦n, k, d⟧, but there is 'weight'"),
        ("code A ⊨ ⟦2, 1⟧, assume ⟦2, 1, 1⟧ ≔ ⟨XX⟩", "n and k are never assumed"),
        ("code A ⊨ ⟦2, 1⟧, d ≥ 2 ≔ ⟨XX⟩", "expected a promise: distance ≥ d, weight ≤ w"),
        ("code A ⊨ ⟦2, 1⟧, weight ≥ 2 ≔ ⟨XX⟩", "expected ≤ and a number after weight"),
        ("code A ⊨ ⟦2, 1⟧, X̄ = XX ≔ ⟨XX⟩", "expected ',' and Z̄, too"),
        ("code A ⊨ ⟦2, 1⟧, X̄ = XX, X̄ = XX ≔ ⟨XX⟩", "X̄ and Z̄ are given, each one once"),
        ("code A ⊨ ⟦2, 1⟧, X̄ ≔ XX, Z̄ ≔ ZI ≔ ⟨XX⟩", "expected '=' and the logical operators"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨XX⟩, X̄ = XX, Z̄ = ZI", "expected the end of the code"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨Z: a, X: b⟩", "matrices are given as ⟨X: A, Z: B⟩, each one once"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨Y: a⟩", "matrices are given as ⟨X: A, Z: B⟩, each one once"),
        (
            "code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a, ZZ⟩",
            "expected ':' and a matrix. Matrices and operators cannot",
        ),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: 2⟩", "a matrix is a name, 1[n] or [101, 011]"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: 1[2⟩", "expected ']' after the number"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: [12]⟩", "12 is not a row of 0 and 1"),
        (
            "code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a^+⟩",
            "expected T or a number: A^T is the matrix turned around, and A²",
        ),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: [a]⟩", "expected '|' and the matrix at the right side: [A | B]"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a ⊗ b·c⟩", "⊗ and · need parentheses"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a⟩ where a, b = [1]", "expected '∈' and a group, such as ℤ₁₂ × ℤ₆"),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a⟩ where a ∈ {0..1}", "expected 'ℤ' and the size of the group"),
        (
            "code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a⟩ where a ∈ ℤ × ℤ₃",
            "expected '[' and the number of its elements",
        ),
        ("code A ⊨ ⟦2, 1⟧ ≔ ⟨X: a⟩ where a ≔ [11]", "expected '=' and the matrix"),
    ],
)
def test_errors_have_a_place_and_say_what_is_missing(text, message):
    with pytest.raises(LanguageError) as error:
        parse(text)
    assert message in str(error.value)
    assert error.value.place.line


def programs():
    from .test_codes import RIGHT as CODES

    return [
        *TEXTS.values(),
        *CODES.values(),
        "code A (m : Nat) |= [[2m + 2, 2m²]] := <X[2m]>",
        "code A |= [[4, 2, >= 2]], assume CSS, Zbar = <ZZII, ZIZI>, weight <= 2·2 + 1, Xbar = <XIXI, XXII> := ZZZZ",
        "code A (d n : ℕ) (m : ℕ) ⊨ ⟦n, 1, ≤ d − 1⟧, assume distance = 2d, degree ≤ d² ≔ ⟨⟩",
        "def A : 𝒬² := x₃, y[2m] <- a₂^m ; return x",
        "def A : () |= X(a[i, j]) |-> 1 | i in {0..1}, j in {0..i} with i = j, Z(a) |-> 1 := tick",
        "def A : () ≔ for r ∈ {0..2} with r ≠ 1, c ∈ {0..r} { q[r, 2c] <- |0> ; tick } ; s ← ⟨⟩",
        "def A : ℕ ⊨ X(a) ↦ 1, 1 ≤ rounds ≤ 2n, k = 3 ≔ rounds <- 0 ; while u ≠ v max 2n then discard { rounds <- rounds + 1 } ; "
        "while a = 1 max 3 { while b max 2 then go on { b <- M(Z(q)) } } ; return rounds",
        "def A : 𝔹^4 ≔ s ← ⟨M(X(q[i, 0])) | i ∈ {0..1}, M(Y(q)), M(Z(q₀)) | i ∈ {0..2} with i % 2 = 0⟩",
        "def A (n : ℕ) (s : 𝔹^(n × 2n + 1)) : 𝔹^(n − 1) ≔ q <- B ; s₀, L ← C(q) ; m ← B.X̄[1](s₀) xor A(n, 2).S₂(L)",
    ]


def noises():
    """Two noise models each, and one behind a program."""
    texts = [
        *NOISES.values(),
        "noise A (T₁ t1 : ℝ) (g2 : 𝒬 → ℝ) ⊨ t₁ ≤ T1, ideal if t₁ = 0 ≔ "
        "let x2 ≔ t1/T₁ ; idle(q₀) if q0 ≠ 3 ↦ depolarize(x₂·g₂(q0)) ; gate1 ↦ nothing",
        "noise B (p R : ℝ) (g : 𝒬 × 𝒬 → ℝ, t : 𝒬 → ℝ) ⊨ R ≤ 1, CX(a, b) = g(a, b), gate2 = p, gate1, R = p/10, M(a) = R, "
        "idle and wait(q) = t(q), idle = 0, wait = R·p, at round(q) = p^2, joint = 1 − (1 − p)^w, max(p, R) ≤ 1 ≔ "
        "gate₂ ↦ nothing ; at round ↦ nothing",
    ]
    return [*texts, *map("\n".join, pairwise(texts)), f"def A : () ≔ skip {texts[0]}"]


@pytest.mark.parametrize("texts, tries", [(programs, 150), (noises, 300)])
def test_the_parser_is_the_one_of_the_grammar(texts, tries):
    """Also for texts with one or two mistakes, and there the grammar has never two ways to read a text."""
    from . import grammar

    whole = texts()
    for text in whole:
        assert grammar.read(text) == parse(text), text
    texts = [[m[0] for m in _TOKEN.finditer(text)] for text in whole if len(text) < 600]
    every = [piece for text in texts for piece in text if not piece.isspace()]
    rng, right = random.Random(4), 0
    for _ in range(tries):
        text = list(rng.choice(texts))
        for _ in range(rng.choice((1, 1, 2))):
            at = rng.randrange(len(text))
            text[at : at + rng.randrange(2)] = rng.choice(([], [rng.choice(every)]))
        try:
            tree = parse("".join(text))
            right += 1
        except LanguageError:
            tree = None
        assert grammar.read("".join(text)) == tree, "".join(text)
        if tree:
            all_ = grammar.parser(ambiguity="explicit").parse("".join(text))
            assert not list(all_.find_data("_ambig")), "".join(text)
    assert tries / 10 < right < 0.9 * tries
