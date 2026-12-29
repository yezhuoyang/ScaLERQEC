"""The mean number of calls of a program with `if`: the assertion from the program, its text as Lean prints it, and back."""

import re
from fractions import Fraction
from pathlib import Path

import pytest

from scalerqec.claims.averages import Average, Differ, between, calls, read, tree
from scalerqec.claims.derived import read_back
from scalerqec.language import LanguageError
from scalerqec.logicalq import *

EXAMPLE = Path(__file__).parent.parent / "verified/prob/LogicalQ/AverageCallsExample.lean"
MEAN = "3 − (1 − 2·p·(1 − p))²"


@code
def Rep3():
    ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0] * Z[1] * Z[2])
    return Z[0] * Z[1], Z[1] * Z[2]


@program
def Checks(q: Rep3):
    s = bits(2)
    s[0] = measure(Z(q[0]) * Z(q[1]))
    s[1] = measure(Z(q[1]) * Z(q[2]))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q), all(S[i](q) >> (-1) ** s[i] for i in range(2)))
    return q, s


@program
def Parity(q: Rep3):
    s = measure(Z(q[0]) * Z(q[2]))
    ensures(Z̄(q) >> Z̄(q))
    return q, s


@program
def TwoOrThree(q: Rep3):
    q, a = Checks(q)
    q, b = Checks(q)
    if a[0] != b[0] or a[1] != b[1]:
        q, c = Checks(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


@program
def Weak(q: Rep3):
    # The second decision changes only which result is returned.
    u = bits(2)
    q, a = Checks(q)
    more = a[0] or a[1]
    if more:
        q, b = Checks(q)
        if a[0] != b[0] or a[1] != b[1]:
            for i in range(2):
                u[i] = 0
        else:
            for i in range(2):
                u[i] = b[i]
    else:
        for i in range(2):
            u[i] = a[i]
    ensures(Z̄(q) >> Z̄(q))
    return q, u


@program
def IfEqual(q: Rep3):
    q, a = Checks(q)
    q, b = Checks(q)
    if a[0] != b[0] or a[1] != b[1]:
        skip()
    else:
        q, c = Checks(q)
        q, d = Checks(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


@program
def UpToFour(q: Rep3):
    q, a = Checks(q)
    q, b = Checks(q)
    if a[0] != b[0] or a[1] != b[1]:
        q, c = Checks(q)
        if b[0] != c[0] or b[1] != c[1]:
            q, e = Checks(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


def average(of, ends=(("=", MEAN),), **more):
    return Average.of(
        "CheckRounds", of, range=["0 ≤ p ≤ 1"], ends=ends, noise="FlipResults(p)", **more
    )


def test_the_text_is_the_one_that_lean_prints():
    back = read_back(EXAMPLE.read_text("utf-8"))
    made = average(TwoOrThree)
    assert made.lines == back.assertion
    assert [x.text for x in back.lines] == [
        "ℙ[ a ≠ b ] = 1 − (1 − 2·p·(1 − p))²",
        made.split,
        f"𝔼[ rounds ] = {MEAN}",
    ]
    assert [(x.rule, x.uses) for x in back.lines] == [
        ("H-sum", ()),
        ("H-calls", ()),
        ("H-mean", (2, 1)),
    ]
    assert (back.about, back.ends) == ((), (3,))


def test_the_calls_for_lean_are_those_of_the_example():
    text = EXAMPLE.read_text("utf-8")
    (own,) = re.findall(r"^def tree : Calls := (.*)$", text, re.MULTILINE)
    assert tree(calls(TwoOrThree)[1]) == own


@pytest.mark.parametrize(
    ("of", "found", "split"),
    [
        (TwoOrThree, ("a", "b", Differ("a", "b", ("c",))), "2 + ℙ[ a ≠ b ]"),
        (Weak, ("a", Differ("a", "0", ("b", Differ("a", "b")))), "1 + ℙ[ a ≠ 0 ]"),
        (IfEqual, ("a", "b", Differ("a", "b", (), ("c", "d"))), "2 + 2·ℙ[ a = b ]"),
    ],
)
def test_the_calls_of_a_program(of, found, split):
    one, own = calls(of)
    made = average(of, ends=[("≥", "2.01"), ("≤", "2.04")], sets=["data ≔ {q[i] | i ∈ {0..2}}"])
    assert (one, own) == (Checks, found)
    assert made.split == f"𝔼[ rounds ] = {split}"
    assert read(str(made)) == made


def test_a_decision_without_a_call_is_shown():
    says = average(Weak).lines
    assert says[5:11] == (
        "  q, a ← Checks(q)",
        "  if a ≠ 0 {",
        "    q, b ← Checks(q)",
        "    if a ≠ b { … }",
        "  }",
        "  rounds counts the calls of Checks, and … has none",
    )
    assert average(IfEqual).lines[7:13] == (
        "  if a ≠ b {",
        "    …",
        "  } else {",
        "    q, c ← Checks(q)",
        "    q, d ← Checks(q)",
        "  }",
    )


@program
def Loop(q: Rep3):
    for i in range(2):
        q, a = Checks(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


@program
def After(q: Rep3):
    q, a = Checks(q)
    if a[0] or a[1]:
        q, b = Checks(q)
    q, c = Checks(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


@program
def OneBit(q: Rep3):
    q, a = Checks(q)
    if a[0]:
        q, b = Checks(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


@program
def TwoPrograms(q: Rep3):
    q, a = Checks(q)
    q, b = Parity(q)
    ensures(Z̄(q) >> Z̄(q))
    return q


@pytest.mark.parametrize(
    ("of", "why"),
    [
        (Loop, "no call can stand in a loop"),
        (After, "no call can stand below a decision"),
        (OneBit, "'a[0]' does not compare all results of two calls"),
        (TwoPrograms, "TwoPrograms calls two programs"),
        (Checks, "Checks calls no program"),
    ],
)
def test_what_has_no_such_text(of, why):
    with pytest.raises(LanguageError, match=re.escape(why)):
        calls(of)


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("rounds counts", "rounds adds"),
        ("  if a ≠ b {", "  if a = b {"),
        ("any state of the code", "one state of the code"),
        ("    q, c ← Checks(q)", "    …"),
    ],
)
def test_another_text_is_not_read(old, new):
    text = str(average(TwoOrThree))
    assert text.count(old) == 1
    with pytest.raises(LanguageError):
        read(text.replace(old, new))


def test_the_text_for_lean():
    made = average(TwoOrThree, ends=[("≥", "2.01"), ("≤", "2.04")])
    text = made.lean((3, 3), program="TwoOrThree", body="checks", noise="flip")
    assert '  range := [[(.num 0 0), (.name "p"), (.num 1 0)]]' in text
    assert "  ends := [(.ge, (.num 201 2)), (.le, (.num 204 2))]" in text
    assert text.endswith('  "FlipResults(p)"]')
    (strings,) = re.findall(r"#guard assertion.text = \[\n(.*)\]$", text, re.DOTALL)
    assert tuple(re.findall(r'"([^"]*)"', strings)) == made.lines


def test_a_reader_can_add_the_ends_by_hand():
    """2 and the two numbers that stand in the lines are the number in the last line, for each end, and no way loses anything."""
    of = average(UpToFour)
    exact = [
        (Fraction(6, 7), Fraction(6, 7) + Fraction(1, 10**7)),
        (Fraction(1, 8), Fraction(1, 8)),
    ]
    ends = of.added(exact, 5)
    assert ends == [
        (("≥", "0.85714"), ("≤", "0.85715")),
        (("≥", "0.12500"), ("≤", "0.12500")),
        (("≥", "2.98214"), ("≤", "2.98215")),
    ]
    assert [*map(between, [w for w, k in of.ways if k], ends)] == [
        "0.85714 ≤ ℙ[ a ≠ b ] ≤ 0.85715",
        "0.125 ≤ ℙ[ a ≠ b ∧ b ≠ c ] ≤ 0.125",
    ]
    for (low, high), both in zip(exact, ends, strict=False):
        assert Fraction(both[0][1]) <= low <= high <= Fraction(both[1][1])


def test_a_way_with_two_calls_counts_twice():
    of = average(IfEqual)
    assert [k for _, k in of.ways] == [0, 2]
    assert of.added([(Fraction(2, 3),) * 2], 2) == [
        (("≥", "0.66"), ("≤", "0.67")),
        (("≥", "3.32"), ("≤", "3.34")),
    ]
