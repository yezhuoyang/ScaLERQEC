"""Theorems as Python functions: the same tree as from the text, and each mistake has its line in the file."""

import linecache
import re

import pytest

from scalerqec.language.python import run
from scalerqec.language.source import LanguageError
from scalerqec.logicalq import *

from . import theorems

THREE, FIVE = (theorem(text) for text in (theorems.THREE, theorems.FIVE))
Rep3, Wait, Flip, Majority = (
    THREE.circuit.library["Rep3"],
    THREE.circuit,
    THREE.noise,
    THREE.decoder,
)
Five, Rounds, Depolarize, Lookup = (
    FIVE.circuit.library["Five"],
    FIVE.circuit,
    FIVE.noise,
    FIVE.decoder,
)


@theorem
def Rep3Memory(p: ℝ, x: 𝔹, q: Rep3):
    """The probability that the sign of Z̄ is another one than the decoder says."""
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) == 3 * p**2 - 2 * p**3)


@theorem
def FiveMemory(p: float, q: Five, r: 𝒬):
    requires(0 <= p, p <= 1 / 3, X̄(q) == X(r), Z̄(q) == Z(r))
    with Depolarize(p):
        q, d = Rounds(q)  # its name in the text is Wait
    c = Lookup(d)
    ensures(
        10 * p**2 * (1 - p) ** 3
        <= ℙ(X̄(q) != (-1) ** c[0] * X(r) or Z̄(q) != (-1) ** c[1] * Z(r))
        <= 10 * p**2
    )


def made(text, **names):
    """What is defined last in a text of Python, as in a notebook."""
    run(text, "test", here := {**globals(), **names})
    return here[re.findall(r"^def (\w+)", text, re.MULTILINE)[-1]]


def test_a_function_is_the_same_theorem_as_the_text():
    assert Rep3Memory.tree == THREE.tree and str(Rep3Memory) == str(THREE)
    assert Rep3Memory.proof.lean == THREE.proof.lean  # so both have the same record
    assert str(Rep3Memory.measured(0.1, x=1, seed=1)) == str(THREE.measured(0.1, x=1, seed=1))
    assert FiveMemory.tree == FIVE.tree


@pytest.mark.parametrize("of", [THREE, FIVE, FiveMemory], ids=["three", "five", "python"])
@pytest.mark.parametrize(
    "of_event",
    [
        "{ ℙ[ E ] = 2/9·p³ − p }",
        "{ ℙ[ E ] ≤ 10·p²·(1 − p)³ }",
        "{ 3·(p − p²)/4 ≤ ℙ[ E ] }",
        "{ p^7 ≤ ℙ[ E ] ≤ 0.25 }",
    ],
)
def test_there_and_back(of, of_event):
    """A theorem that is written as Python, and read again."""
    text = str(of.tree)
    event = re.search(r"ℙ\[ (.*?) \]", text)[1]
    text = re.sub(r"\{ [^{}]*ℙ[^{}]*\}", of_event, text)
    parts = {p.name: p for p in (of.circuit, of.decoder)} | {of.noise.definition.name: of.noise}
    for short in (text.replace("E ]", f"{event} ]"), text.replace("⊨ ", f"⊨ let E ≔ {event}, ", 1)):
        found = theorem(short, **parts)
        assert max(map(len, found.python.splitlines())) <= 110
        assert made(found.python, **parts).tree == found.tree


def no_noise(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    q, d = Wait(q)  # begin with the noise and the program
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def no_decoder(p: float, x: bool, q: Rep3):  # write the decoder
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)  # noqa: RUF059
    ensures(ℙ(Z̄(q) != (-1) ** x) <= p)


def another_thing(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = made(d)  # made is not a decoder with a specification
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def no_probability(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(Z̄(q) == (-1) ** (x ^ c))  # write ensures(ℙ(E) == q)


def two_promises(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(
        ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p,
        ℙ(Z̄(q) != (-1) ** (x ^ c)) >= 0,  # write one assertion
    )


def no_type(p: float, x: str, q: Rep3):  # str is no type here
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def a_number_late(x: bool, q: Rep3, p: float):  # write p: ℝ before the registers
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def python_binds_first(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != -(1 ** (x ^ c))) <= p)  # ± and (−1)^


def a_result(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)
    return c  # a theorem returns nothing


def a_program_late(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    with Flip(p):  # a program after the decoder
        q, d = Wait(q)
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def a_loop(p: float, x: bool, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == (-1) ** x)
    with Flip(p):
        q, d = Wait(q)
    for _ in range(2):
        c = Majority(d)  # in a loop stand programs
    ensures(ℙ(Z̄(q) != (-1) ** (x ^ c)) <= p)


def no_range(p: float, q: Rep3):
    requires(p <= 1 / 2, Z̄(q) == 1)
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(any([Z̄(q) != (-1) ** c])) <= p)  # write any(... for i in range(12))


def a_condition(p: float, q: Rep3):
    requires(p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(3) if i != 1))  # and no if
    with Flip(p):
        q, d = Wait(q)
    c = Majority(d)
    ensures(ℙ(Z̄(q) != (-1) ** c) <= p)


MISTAKES = [
    no_range,
    a_condition,
    no_noise,
    no_decoder,
    another_thing,
    no_probability,
    two_promises,
    no_type,
    a_number_late,
    a_result,
    a_program_late,
    a_loop,
]


@pytest.mark.parametrize("function", MISTAKES, ids=lambda f: f.__name__)
def test_a_mistake_has_its_line(function):
    """The comment at the line says what the message says."""
    with pytest.raises(LanguageError) as error:
        theorem(function)
    line = linecache.getline(__file__, error.value.place.line)
    assert "  # " in line, (error.value.place.line, str(error.value))
    assert line.split("  # ")[1].strip() in str(error.value)


def test_a_program_for_another_code():
    """The code with this name has to be the one that the program is written for."""
    other = code("code Rep3 ⊨ ⟦3, 1, 1⟧, X̄ = XXX, Z̄ = IIZ ≔ ⟨ZZI, IZZ⟩")
    with pytest.raises(LanguageError, match="another code with the name Rep3"):
        made(THREE.python, Rep3=other)
    assert made(THREE.python).tree == THREE.tree


def test_names_are_for_texts():
    with pytest.raises(ValueError, match="from where it stands"):
        theorem(a_program_late, Wait=Wait)
    with pytest.raises(ValueError, match=r"ℙ\(\.\.\.\) can only stand"):
        P(1)
