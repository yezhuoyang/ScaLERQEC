"""Counterexamples: courses of a program in which the specification is not true."""

import re
from collections import Counter

import numpy as np
import pytest

from scalerqec.logicalq import Program, X, Z, code, program
from scalerqec.logicalq import _algebra as algebra
from scalerqec.logicalq._algebra import Is, Word
from scalerqec.logicalq._course import Counterexample, Course, Discarded, holds, said, search
from scalerqec.logicalq._meaning import (
    GATES,
    Abort,
    Decide,
    Gate,
    Pauli,
    Prepare,
    at,
    commands,
    size,
)
from scalerqec.logicalq._proof import derive, facts

from .reference import Random

FOUR = code("code Four ⊨ ⟦4, 2, 2⟧, X̄ = ⟨XXII, XIXI⟩, Z̄ = ⟨ZIZI, ZZII⟩ ≔ ⟨XXXX, ZZZZ⟩")
PAULI = {1: np.array([[0, 1], [1, 0]]), 2: np.diag([1, -1])}


def matrix(p, n):
    parts = [np.eye(1)] * 2
    for q in range(n):
        for k, bits in enumerate((p.x, p.z)):
            parts[k] = np.kron(PAULI[k + 1] if bits >> q & 1 else np.eye(2), parts[k])
    return 1j**p.a * parts[0] @ parts[1]


def courses(body, first, n, some):
    """What the program does to the state for every sequence of results."""
    one = np.eye(2**n)
    for c in body:
        after = {}
        for t, k in some.items():
            if isinstance(c, Gate):
                for p in GATES[c.name](*c.qubits):
                    k = (one - 1j * matrix(p, n)) @ k / 2**0.5
                after[t] = k
            elif isinstance(c, Pauli):
                after[t] = matrix(c.word, n) @ k if holds(c.condition, t) else k
            elif isinstance(c, Decide):
                own = c.yes if holds(c.condition, t) else c.no
                after |= courses(own, first, n, {t: k})
            elif not isinstance(c, Abort):
                p = at(Word(z=1), c.qubit) if isinstance(c, Prepare) else c.word
                for value in (0, 1):
                    new = (one + (-1) ** value * matrix(p, n)) @ k / 2
                    if value and isinstance(c, Prepare):
                        new = matrix(at(Word(x=1), c.qubit), n) @ new
                    if abs(new).max() > 1e-9:
                        after[t | value << first] = new
        some, first = after, first + c.size
    return some


def test_every_course_against_matrices():
    """Which courses there are, and what is true in each of them, also if a check has the value 1 at the beginning."""
    rng, count = np.random.default_rng(3), {True: 0, False: 0}
    for turn in range(80):
        text, _ = Random(rng).program(int(rng.integers(2, 6)))
        made = program(text).cases[0]
        n, body = 3, commands(made.rows)
        if size(body) > 5:
            continue
        some = [Word(int(a), int(x), int(z)) for a, x, z in rng.integers(0, (4, 8, 8), (99, 3))]
        some = [p for p in some if p.observable and p.qubits]
        given = some.pop() if turn % 2 else Word()
        if turn % 2:
            made.given.append(("S", given))
        true = courses(body, 0, n, {0: (np.eye(2**n) + matrix(given, n)) / 2})
        found = set()
        for wish in range(2 ** size(body)):
            try:
                found.add(Course(made, Word(), wish).results)
            except Discarded:
                pass
        assert found == set(true), text
        for a in [Word(), *[p for p in some if p.commutes(given)][:4]]:
            first = matrix(a, n)
            for t, k in true.items():
                course = Course(made, a, t)
                assert course.results == t
                for b in [e for e in (course.now, some[4]) if e]:
                    ends = matrix(b, n) @ k, k @ first
                    for sign in (1, -1):
                        truth = np.allclose(sign * ends[0], ends[1])
                        assert course.right(b if sign == 1 else -b) == truth, (text, a, b, t)
                        count[truth] += 1
    assert count[True] > 500 and count[False] > 500


def test_a_counterexample_is_found_exactly_if_there_is_one():
    rng = np.random.default_rng(4)
    count = {True: 0, False: 0}
    for _ in range(300):
        text, _ = Random(rng).program(int(rng.integers(2, 7)))
        made = program(text).cases[0]
        course = None
        for wish in range(20):
            try:
                course = Course(made, before := Word(0, *map(int, rng.integers(0, 8, 2))), wish)
            except Discarded:
                continue
        if course is None or course.now is None or not course.now.observable:
            continue
        after = Is(course.now)
        found = search(made, before, after, ("A", "B"))
        true = courses(commands(made.rows), 0, 3, {0: np.eye(8)})
        good = [
            np.allclose(matrix(said(after, t), 3) @ k, k @ matrix(before, 3))
            for t, k in true.items()
        ]
        assert isinstance(found, Counterexample) != all(good), text
        proved = not derive(made, before, after, lambda: facts(made)).wrong
        assert not (proved and isinstance(found, Counterexample))
        assert proved == all(good), text  # nothing that is true is refused
        count[proved] += 1
    assert min(count.values()) > 25


@pytest.mark.parametrize("block", ["Four", "Four[?]", "Four[s]"])
def test_what_is_true_about_a_block_is_proved(block):
    """Every line with a sum of results as its sign: it is proved exactly if the matrices say that it is true."""
    rng, count = np.random.default_rng(len(block)), Counter()
    checks = ["S[0](q)", "S[1](q)", "X̄₀(q)", "Z̄₁(q)", "S[0](q)·X(c)", "Z̄₀(q)·Z(c)"]
    for _ in range(90):
        text, _ = Random(rng, block, 4, checks).program(int(rng.integers(3, 8)))
        made = program(text, Four=FOUR).cases[0]
        n, body = 5, commands(made.rows)
        if size(body) > 5:
            continue
        start = np.eye(2**n)
        for _, p in made.given:
            start = start @ (np.eye(2**n) + matrix(p, n)) / 2
        true = courses(body, 0, n, {0: start})
        keep = [p for _, p in made.given] + [c.word for c in commands(made.rows[: made.begin])]
        some = [Word(0, int(x), int(z)) for x, z in rng.integers(0, 16, (60, 2))]
        some = [algebra.plain(p) for p in some if all(p.commutes(c) for c in keep)]
        for before in [Word(), *some[:2]]:
            course = None
            for wish in map(int, rng.integers(0, 2 ** size(body), 12)):
                try:
                    course = Course(made, before, wish)
                except Discarded:
                    continue
            if course is None or not course.now:
                continue
            ends = {t: (matrix(course.now, n) @ k, k @ matrix(before, n)) for t, k in true.items()}
            for sign in range(2 ** size(body)):
                minus = (course.results & sign).bit_count() % 2
                after = Is(-course.now if minus else course.now, sign)
                good = all(
                    np.allclose((-1) ** ((t & sign).bit_count() + minus) * a, b)
                    for t, (a, b) in ends.items()
                )
                proved = not derive(made, before, after, lambda made=made: facts(made)).wrong
                assert proved == good, (text, before, after)
                count[proved] += 1
    assert count[True] > 40 and count[False] > 100


TELEPORT = """
    def T (a : 𝒬) : (b : 𝒬) ⊨ X(a) ↦ X(b), Z(a) ↦ Z(b) ≔
      b ← |0⟩ ;
      x ← M(X(a)·X(b)) ;
      z ← M(Z(a)) ;
      %s ;
      return b
"""


@pytest.mark.parametrize(
    "steps, found",
    [
        ("X(b)^z", {0: "for x = 1, z = 0: X(a) becomes −X(b)"}),
        ("Z(b)^x", {1: "for x = 0, z = 1: Z(a) becomes −Z(b)"}),
        ("Z(b)^x ; X(b)^z ; X(b)", {1: "for x = 0, z = 0: Z(a) becomes −Z(b)"}),
        ("Z(b)^x ; X(b)^(z ∧ x)", {1: "for x = 0, z = 1: Z(a) becomes −Z(b)"}),
        (
            "Z(b)^x ; X(b)^z ; H(b)",
            {
                0: "for x = 0, z = 0: X(a) becomes Z(b), not X(b)",
                1: "for x = 0, z = 0: Z(a) becomes X(b), not Z(b)",
            },
        ),
    ],
)
def test_teleport_with_a_mistake(steps, found):
    q = program(TELEPORT % steps)
    assert {i: str(e) for i, e in q.proof.examples.items()} == found
    first = next(iter(found.values()))
    assert q.proof.gap.endswith(f"; {first}")
    for text in (q.review, q.proof):
        assert f"  ✗ {first}" in str(text).splitlines()


FIVE = code("code Five ⊨ ⟦5, 1, 3⟧, X̄ = XXXXX, Z̄ = ZZZZZ ≔ ⟨XZZXI, IXZZX, XIXZZ, ZXIXZ⟩")


@pytest.mark.parametrize(
    "text, found",
    [
        ("(a b : 𝒬) : (a b : 𝒬) ⊨ Z(b) ↦ Z(b) ≔ CX(a, b)", "Z(b) becomes Z(a)·Z(b), not Z(b)"),
        (
            "(a b : 𝒬) : (a b : 𝒬, m : 𝔹) ⊨ Z(a) ↦ Z(a) ≔ m ← M(XX(a, b)) ; return a, b, m",
            "for m = 0: the value of Z(a) is lost in the line 'm ← M(XX(a, b))'",
        ),
        (
            "(a : 𝒬) : (a : 𝒬, m : 𝔹) ⊨ Z(a) ↦ −(−1)^m ≔ m ← M(Z(a)) ; return a, m",
            "for m = 0: Z(a) becomes 1, not −1",
        ),
        (": (a : 𝒬) ⊨ 1 ↦ Z(a) ≔ a ← |1⟩ ; return a", "Z(a) is −1"),
        (": (a : 𝒬) ⊨ 1 ↦ X(a) ≔ a ← |0⟩ ; return a", "X(a) is not certain, it can be 1 or −1"),
        ("(a : Five) : (a : Five) ⊨ X̄(a) ↦ X̄(a) ≔ C_XYZ(a)", "X̄(a) becomes Ȳ(a), not X̄(a)"),
        ("(a : Five) : (a : Five) ⊨ X̄(a) ↦ −X̄(a) ≔ XXXXX(a)", "X̄(a) becomes X̄(a)"),
        ("(a : Five) : (a : Five) ⊨ X̄(a) ↦ X̄(a) ≔ Z(a[0])", "X̄(a) becomes −X̄(a)"),
        ("(a : Five) : (a : Five) ⊨ X̄(a) ↦ X̄(a) ≔ X(a[0])", "S[3](a) is −1"),
        (
            "(a : 𝒬) : (a : 𝒬, x : 𝔹^5) ⊨ Z(a) ↦ (−1)^x[4] ≔ "
            "for i ∈ {0..4} { x[i] ← M(Z(a)) ; X(a)^(i = 3) } ; return a, x",
            None,
        ),
        (
            "(n : ℕ) (a : 𝒬) : (a : 𝒬) ⊨ X(a) ↦ X(a) ≔ "
            "match n { 0 ⇒ skip | n + 1 ⇒ Z(a) ; R(n, a) }",
            "for n = 1: X(a) becomes −X(a)",
        ),
    ],
)
def test_what_is_said(text, found):
    q = program(f"def R {text}", Five=FIVE)
    if found is not None:
        assert q.proof.gap.endswith(f"; {found}")


def test_a_program_that_was_built_says_the_same():
    t = Program("Swap")
    a, b = t.input("a"), t.input("b")
    t.cx(a, b)
    t.returns(a, b)
    t.ensures(X(a) >> X(b), Z(a) >> Z(b))
    assert str(t.proof.examples[0]) == "X(a) becomes X(a)·X(b), not X(b)"


def test_a_long_program_is_not_tried_completely():
    """Only a few courses, but always the same ones."""
    steps = " ; ".join(f"m[{i}] ← M({'XZ'[i % 2]}(a))" for i in range(80))
    text = "def L (a : 𝒬) : (a : 𝒬, m : 𝔹^80) ⊨ Z(a) ↦ {} ≔ {} ; return a, m"
    q = program(text.format("(−1)^m[1]", steps))
    assert re.fullmatch(
        "the value of Z.a. is lost in the line 'm.0. ← M.X.a..'", q.proof.examples[0].what
    )
    assert q.proof.examples[0].course == "all results 0"
