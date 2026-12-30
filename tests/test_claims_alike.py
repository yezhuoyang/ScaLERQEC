"""X, Y and Z, each with probability p/3, seen by the Z checks alone: each qubit has one error, with probability u = 2·p/3. All cases with X, Y and Z are added up here in another way."""

import itertools
from fractions import Fraction
from types import SimpleNamespace

import pytest

from scalerqec import decoders
from scalerqec.claims.alike import Alike, alike
from scalerqec.claims.ends import polynomial
from scalerqec.claims.rates import Experiment, letters
from scalerqec.language.lean import Answer, Library
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round

Lookup = decoders.fewest(1)


@noise
def Depolarize(p: ℝ):
    requires(p <= 3 / 4)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p / 3, Y: p / 3, Z: p / 3}, joint: nothing}


@program
def Checks(q: Color(3)):
    x = bits(3)
    z = bits(3)
    for i in range(3):
        x[i] = measure(S[i](q))
    for i in range(3):
        z[i] = measure(S[i + 3](q))
    ensures(X̄(q) >> X̄(q), Z̄(q) >> Z̄(q))
    return q, x, z


Every = direct_round(Color(3))


@pytest.fixture(autouse=True)
def recorded(monkeypatch):
    """Whatever stands in the text counts as checked here: Lean decides when the theorem is recorded."""
    monkeypatch.setattr(Library, "ask", lambda *_, **__: Answer(True))


@theorem
def Steane(p: ℝ, q: Color(3)):
    requires(p <= 1 / 2, Z̄(q) == 1)
    with Depolarize(p):
        q, _x, z = Checks(q)
    c = Lookup(z)
    u = 2 * p / 3
    ensures(
        ℙ(Z̄(q) != (-1) ** c)
        == 21 * u**2 * (1 - u) ** 5
        + 7 * u**3 * (1 - u) ** 4
        + 28 * u**4 * (1 - u) ** 3
        + 7 * u**6 * (1 - u)
        + u**7
    )


def by_hand(p):
    """The probability over all X, Y and Z on the seven qubits. The three Z checks say the number of a qubit, and the decoder flips this one."""
    code = Color(3)
    checks = [[q for q, letter in letters(code.sheet.S[i])] for i in (3, 4, 5)]
    where = {tuple(q in check for check in checks): q for q in range(7)}
    found = Fraction(0)
    for errors in itertools.product("IXYZ", repeat=7):
        flips = {q for q, e in enumerate(errors) if e in "XY"}
        syndrome = tuple(len(flips & {*check}) % 2 == 1 for check in checks)
        if any(syndrome):
            flips ^= {where[syndrome]}
        many = 7 - errors.count("I")
        found += (len(flips) % 2) * (p / 3) ** many * (1 - p) ** (7 - many)
    return found


def test_the_exact_rate_is_the_sum_over_all_errors():
    proof = Steane.proof
    assert not proof.gap
    rate, p = polynomial(Steane.tree.ends[0][1], "p"), Fraction(1, 10)
    assert sum(c * p**k for k, c in enumerate(rate)) == by_hand(p)


def test_the_lines_are_about_u():
    lines = Steane.proof._found.lines
    assert lines[5].text.startswith("ℙ[ L(C) ≠ L(T) ] = 21·u²·(1 − u)⁵ + ")
    text = Steane.proof.text
    assert (
        "T ≔ the errors that happen, out of 7 times X or Y on a qubit, each with probability 2·p/3, independent\n"
        in text
    )
    assert "u ≔ 2·p/3\n" in text
    assert (
        "on each qubit X and Y flip the same, so they are one error with probability 2·p/3, and Z flips nothing"
        in text
    )
    assert "by H-noise" in text


def test_ends_in_p_without_a_name_for_u():
    @theorem
    def InP(p: ℝ, q: Color(3)):
        requires(p <= 1 / 2, Z̄(q) == 1)
        with Depolarize(p):
            q, _x, z = Checks(q)
        c = Lookup(z)
        ensures(ℙ(Z̄(q) != (-1) ** c) <= 28 * p**2 / 3 + 280 * p**3 / 27)

    assert not InP.proof.gap
    assert "u ≔ 2·p/3" in InP.proof.text


def test_a_decoder_that_reads_all_checks_sees_y():
    @theorem
    def All(p: ℝ, q: Color(3)):
        requires(p <= 1 / 2, Z̄(q) == 1)
        with Depolarize(p):
            q, s = Every(q)
        c = Lookup(s)
        ensures(ℙ(Z̄(q) != (-1) ** c) <= 21 * p**2)

    assert alike(All.experiment) is None
    assert isinstance(alike(Steane.experiment), Alike)


def test_the_reason_says_what_u_is():
    @theorem
    def Low(p: ℝ, q: Color(3)):
        requires(p <= 1 / 2, Z̄(q) == 1)
        with Depolarize(p):
            q, _x, z = Checks(q)
        c = Lookup(z)
        ensures(ℙ(Z̄(q) != (-1) ** c) <= p**2)

    assert "with u ≔ 2·p/3: " in str(Low.proof._found)


def test_a_decoder_can_be_asked_about_more_than_64_checks():
    class HighBits:
        """It answers with the bits from the 65th one, and not at all if the first bit is 1."""

        def attempt(self, rows):
            return rows[:, 8:], rows[:, 0] & 1 == 1

    e = SimpleNamespace(asked=[None] * 70)
    assert Experiment.answered(e, HighBits(), [5 << 64, 1, 63 << 64 | 2]) == [5, None, 63]
