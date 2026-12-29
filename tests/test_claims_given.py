"""How often exactly d/2 flips are too many on a torus of distance d: the number is counted here set by set, and Lean proves it from the halves of the smallest sets."""

import itertools
from math import comb

import numpy as np
import pytest

from scalerqec import decoders
from scalerqec.claims.derived import exactly_so_many
from scalerqec.claims.fewest import FewestDerivation
from scalerqec.language.lean import Answer, Library
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round


def torus(d):
    """The checks at the corners of a torus with a qubit on each edge, and the two ways around."""
    checks, ways = np.zeros((d * d, 2 * d * d), int), np.zeros((2, 2 * d * d), int)
    for i, j in itertools.product(range(d), repeat=2):
        right, down = i * d + j, d * d + i * d + j
        checks[i * d + j, [right, down]] ^= 1
        checks[i * d + (j + 1) % d, right] ^= 1
        checks[(i + 1) % d * d + j, down] ^= 1
        ways[0, right] ^= j == 0
        ways[1, down] ^= i == 0
    return checks, ways


@pytest.mark.parametrize(("d", "lost"), [(4, 24), (6, 120)])
def test_the_sets_one_by_one(d, lost):
    """All sets with up to d/2 flips: with fewer the smallest set has one meaning, and with d/2 all sets of a family but one are lost."""
    checks, ways = torus(d)
    weights = np.array([1 << i for i in range(d * d)], object)
    syndrome, own = weights @ checks, np.array([1, 2]) @ ways
    meant = {}
    for k in range(d // 2 + 1):
        families = {}
        for some in itertools.combinations(range(2 * d * d), k):
            s = a = 0
            for q in some:
                s, a = s ^ syndrome[q], a ^ own[q]
            families.setdefault(s, []).append(a)
        ends = [0, 0]
        for s, each in families.items():
            answers = meant.setdefault(s, set(each))  # what the smallest sets flip
            left = [sum(a != answer for a in each) for answer in answers]
            ends[0] += min(left)
            ends[1] += max(left)
        assert ends == [lost * (k == d // 2)] * 2


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


@pytest.fixture
def four(monkeypatch):
    """The torus with d = 4. Whatever stands in the text counts as checked here: Lean decides when the theorem is recorded."""
    monkeypatch.setattr(Library, "ask", lambda *_, **__: Answer(True))
    Checks, Fewest = direct_round(Toric(4)), decoders.fewest(3)

    @theorem
    def Torus(p: ℝ, q: Toric(4)):
        requires(p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(2)))
        with Flip(p):
            q, s = Checks(q)
        c = Fewest(s)
        ensures(
            24 * p**2 * (1 - p) ** 30
            <= ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2)))
            <= 24 * p**2 + 960 * p**3 + 35960 * p**4
        )

    return Torus.proof


def test_the_theorem_about_two_flips(four):
    assert not four.gap
    assert isinstance(four._found, FewestDerivation)
    (given,) = exactly_so_many(four.lean)
    assert given in four.text
    assert given.splitlines() == [
        "theorem TorusGiven2 (p : ℝ)",
        "0 < p ≤ 1/2",
        "{ q : Toric(4), ∀ i ∈ {0..1}, Z̄[i](q) = 1 }",
        f"{{ ℙ[ ∃ i ∈ {{0..1}}, Z̄[i](q) ≠ (−1)^c[i] | |T| = 2 ] = 24/{comb(32, 2)} }}",
        "  the value is the same for every such p",
        "q, s ← ToricChecks(q)",
        "Flip(p)",
        "  T ≔ the places where Flip(p) puts an error",
        "c ← D(s), for Fewest and every other decoder D with",
        "  c = L(C), where C is a smallest set of errors with ∂C = s",
        "",
        "  T ⊆ {0..31}, each qubit with probability p, independent",
        "  by H-share, lines 2, 3, 4 and 12",
    ]
    assert "import LogicalQ.StepsHalves" in four.lean


def test_the_lines_that_it_uses(four):
    """What the decoder promises, all small sets, and the families of their halves."""
    found = four._found
    *_, used = found.shared_by
    assert [found.lines[i - 1].fact for i in used] == [".fewest", ".answers", ".unseen", ".alike"]
