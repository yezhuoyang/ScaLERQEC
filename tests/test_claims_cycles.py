"""Both ends for a torus with 72 qubits, from the small sets of errors that no check sees: the numbers are counted here in another way."""

import itertools
from fractions import Fraction
from math import comb

import numpy as np
import pytest

from scalerqec import decoders
from scalerqec.claims.cycles import Cycles, CyclesDerivation, halved, larger
from scalerqec.claims.derived import exactly_so_many, for_every_other
from scalerqec.claims.runs import NoRule
from scalerqec.claims.shares import classes
from scalerqec.language.lean import Answer, Library
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round


def columns(d, rotated):
    """What each error flips: a bit for each check, and then one for each way around the torus."""
    n = d * d * (1 if rotated else 2)
    flips = np.zeros(n, object)
    if rotated:
        faces = [(i, j) for i, j in itertools.product(range(d), repeat=2) if (i + j) % 2]
        for c, (i, j) in enumerate(faces):
            for a, b in itertools.product((0, 1), repeat=2):
                flips[(i + a) % d * d + (j + b) % d] ^= 1 << c
        ways = [range(d), [d * i for i in range(d)]]
    else:
        faces = range(d * d)
        for i, j in itertools.product(range(d), repeat=2):
            right, down = i * d + j, d * d + i * d + j
            flips[right] ^= 1 << i * d + j | 1 << i * d + (j + 1) % d
            flips[down] ^= 1 << i * d + j | 1 << (i + 1) % d * d + j
        ways = [[i * d for i in range(d)], [d * d + j for j in range(d)]]
    for a, way in enumerate(ways):
        for q in way:
            flips[q] ^= 1 << len(faces) + a
    return tuple(map(int, flips)), len(faces)


def test_the_numbers_for_one_set_that_no_check_sees():
    """`T` has half of the first 2h places, and of two like that one counts, or more than half."""
    for n, h in ((9, 2), (10, 3)):
        for k in range(n + 1):
            here = [sum(q < 2 * h for q in some) for some in itertools.combinations(range(n), k)]
            assert halved(n, h, k) * 2 == here.count(h)
            assert larger(n, h, k) == sum(j > h for j in here)


@pytest.mark.parametrize(("d", "rotated", "most"), [(4, False, 3), (4, True, 3), (6, True, 5)])
def test_the_ends_are_around_those_of_the_best_and_the_worst_decoder(d, rotated, most):
    flips, checks = columns(d, rotated)
    found = Cycles(flips, checks, most)
    low, high = found.counted
    best, worst = classes([*flips], checks, 2, most)
    assert all(a <= b <= c <= e for a, b, c, e in zip(low, best, worst, high, strict=True))
    assert low[d // 2 :] and all(low[d // 2 :])


def test_the_sets_with_no_error_in_common():
    flips, checks = columns(6, False)
    found = Cycles(flips, checks, 4)
    assert found.by_size == (3, [12, 360])
    assert len(found.apart) == 12
    assert sum(found.apart) == (1 << 72) - 1  # they have all places
    assert found.counted == ([0, 0, 0, 120, 7920], [0, 0, 0, 120, 20700])


def test_no_rule_if_two_of_them_have_room():
    flips, checks = columns(4, True)
    with pytest.raises(NoRule, match="4 errors can have more than one of these sets"):
        _ = Cycles(flips, checks, 4).by_size


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {Z: p}, joint: nothing}


@pytest.fixture
def six(monkeypatch):
    """The torus with d = 6. Whatever stands in the text counts as checked here: Lean decides when the theorem is recorded."""
    monkeypatch.setattr(Library, "ask", lambda *_, **__: Answer(True))
    Checks, Fewest = direct_round(Toric(6)), decoders.fewest(4)

    @theorem
    def Torus(p: ℝ, q: Toric(6)):
        requires(p <= 1 / 2, all(X̄[i](q) == 1 for i in range(2)))
        with Flip(p):
            q, s = Checks(q)
        c = Fewest(s)
        ensures(
            120 * p**3 * (1 - p) ** 69 + 7920 * p**4 * (1 - p) ** 68
            <= ℙ(any(X̄[i](q) != (-1) ** c[i] for i in range(2)))
            <= 120 * p**3 * (1 - p) ** 69 + 20700 * p**4 * (1 - p) ** 68 + 13991544 * p**5
        )

    return Torus.proof


def test_the_lines(six):
    assert not six.gap
    found = six._found
    assert isinstance(found, CyclesDerivation)
    lines = [line.text for line in found.lines]
    assert lines[3].endswith("errors that flip nothing: 12 with |z| = 6, 360 with |z| = 8")
    assert lines[6] == (
        "for each k ≤ 4: ℙ[ E ∧ |T| = k ] ≤ (12·m(3, k) + 360·m(4, k))·pᵏ·(1 − p)⁷²⁻ᵏ, with 120 for k = 3, 20700 for k = 4"
    )
    assert lines[11] == (
        "for every decoder that reads s, for each k ≤ 4: ℙ[ E ∧ |T| = k ] ≥ 12·C(6, 3)/2·C(66, k − 3)·pᵏ·(1 − p)⁷²⁻ᵏ, with 120 for k = 3, 7920 for k = 4"
    )
    assert "import LogicalQ.ForFewest" in six.lean
    assert "by H-twins, lines 1 and 11" in six.text


def test_the_rate_for_every_decoder_with_the_same_promise(six):
    (says,) = for_every_other(six.lean)
    assert says.startswith("theorem TorusEvery (p : ℝ)\n0 ≤ p ≤ 1/2\n{ q : Toric(6)")
    assert (
        "c ← D(s), for Fewest and every other decoder D with\n"
        "  c = L(C) if |C| ≤ 4, where C is a smallest set of errors with ∂C = s\n" in says
    )
    assert says.endswith("by H-union over the number of errors, lines 2, 3, 4 and 11")
    assert says in six.text


def test_no_such_theorem_for_other_ends(monkeypatch):
    """The upper end here is weaker than that of the lines."""
    monkeypatch.setattr(Library, "ask", lambda *_, **__: Answer(True))
    Checks, Fewest = direct_round(Toric(6)), decoders.fewest(4)

    @theorem
    def Weaker(p: ℝ, q: Toric(6)):
        requires(p <= 1 / 2, all(X̄[i](q) == 1 for i in range(2)))
        with Flip(p):
            q, s = Checks(q)
        c = Fewest(s)
        ensures(
            120 * p**3 * (1 - p) ** 69 + 7920 * p**4 * (1 - p) ** 68
            <= ℙ(any(X̄[i](q) != (-1) ** c[i] for i in range(2)))
            <= 120 * p**3 + 20700 * p**4 + 13991544 * p**5
        )

    assert not Weaker.proof.gap
    assert not for_every_other(Weaker.proof.lean)
    assert len(exactly_so_many(Weaker.proof.lean)) == 2
    assert "import LogicalQ.StepsCycles" in Weaker.proof.lean


def test_the_theorems_about_exactly_so_many_errors(six):
    three, four = exactly_so_many(six.lean)
    assert f"{{ ℙ[ ∃ i ∈ {{0..1}}, X̄[i](q) ≠ (−1)^c[i] | |T| = 3 ] = 120/{comb(72, 3)} }}" in three
    n = comb(72, 4)
    assert (
        f"{{ 7920/{n} ≤ ℙ[ ∃ i ∈ {{0..1}}, X̄[i](q) ≠ (−1)^c[i] | |T| = 4 ] ≤ 20700/{n} }}" in four
    )
    assert four.endswith("by H-share, lines 2, 3, 4 and 11")
    assert all(x in six.text for x in (three, four))


def test_the_shares_as_numbers(six):
    assert six.given == {
        3: (Fraction(120, 59640), Fraction(120, 59640)),
        4: (Fraction(7920, 1028790), Fraction(20700, 1028790)),
    }
