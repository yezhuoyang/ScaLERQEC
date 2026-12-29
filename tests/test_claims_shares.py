"""Both ends if smallest sets flip something else, for each number of errors: what is counted, and the theorems about exactly so many errors."""

import itertools
import random
from math import comb

import numpy as np
import pymatching
import pytest

from scalerqec import decoders
from scalerqec.claims import theorems
from scalerqec.claims.derived import exactly_so_many
from scalerqec.claims.shares import SharesDerivation, classes
from scalerqec.language.lean import Answer, Library
from scalerqec.logicalq import *
from scalerqec.logicalq.rounds import direct_round

from .test_claims_theorem import LEAN


def every_decoder(columns, checks, logical, size):
    """The same as `classes`, set by set: each syndrome has the answer of one of its smallest sets."""
    sets = {}
    for k in range(len(columns) + 1):
        for some in itertools.combinations(columns, k):
            flips = 0
            for c in some:
                flips ^= c
            sets.setdefault(flips % (1 << checks), []).append((k, flips >> checks))
    low, high = [0] * (size + 1), [0] * (size + 1)
    for rows in sets.values():
        answers = {own for k, own in rows if k == min(rows)[0]}
        for k in range(size + 1):
            lost = [sum(n == k and own != answer for n, own in rows) for answer in answers]
            low[k] += min(lost)
            high[k] += max(lost)
    return low, high


def test_the_ends_are_those_of_the_best_and_the_worst_decoder():
    draw = random.Random(3)
    for _ in range(60):
        checks, logical, n = draw.randint(1, 4), draw.randint(1, 2), draw.randint(1, 9)
        columns = [draw.getrandbits(checks + logical) for _ in range(n)]
        size = draw.randint(1, n)
        assert classes(columns, checks, logical, size) == every_decoder(
            columns, checks, logical, size
        )


def torus(d):
    """The rotated torus: the checks at the odd faces, and the two ways around. One row for each of them."""
    checks = []
    for i, j in itertools.product(range(d), repeat=2):
        if (i + j) % 2:
            row = np.zeros(d * d, int)
            for a, b in itertools.product((0, 1), repeat=2):
                row[(i + a) % d * d + (j + b) % d] ^= 1
            checks.append(row)
    ways = np.zeros((2, d * d), int)
    ways[0, [i * d for i in range(d)]] = 1
    ways[1, range(d)] = 1
    return np.array(checks), ways


ENDS = {3: (729, 873), 4: (17010, 24606), 5: (185139, 256239)}
"""Of the sets with so many flips on the rotated torus with d = 6: how many are lost, at least and at most."""


def test_all_sets_on_the_rotated_torus_one_by_one():
    checks, ways = torus(6)
    weights = 1 << np.arange(17)  # the last check is the product of the others
    syndrome, own = weights @ checks[:-1], np.array([1, 2]) @ ways
    answers = np.zeros((1 << 17, 4), bool)  # what the smallest sets flip
    seen = np.zeros(1 << 17, bool)
    for k in range(6):
        some = np.array([*itertools.combinations(range(36), k)], int).reshape(comb(36, k), k)
        s, a = (np.bitwise_xor.reduce(x[some], axis=1).astype(int) for x in (syndrome, own))
        many = np.zeros((1 << 17, 4), int)
        np.add.at(many, (s, a), 1)
        answers |= (many > 0) & ~seen[:, None]
        seen |= many.any(1)
        lost = many.sum(1, keepdims=True) - many
        least = np.where(answers, lost, 1 << 30).min(1)[seen].sum()
        most = np.where(answers, lost, -1).max(1)[seen].sum()
        assert (least, most) == ENDS.get(k, (0, 0))


def test_matching_without_weights_finds_a_smallest_set():
    """A test of a program on all inputs of this code, and no proof."""
    checks, _ = torus(6)
    columns = (1 << np.arange(17)) @ checks[:-1]
    smallest, k = np.full(1 << 17, -1), 0
    new = np.array([0])
    while len(new):
        smallest[new] = k
        k += 1
        new = np.unique(new[:, None] ^ columns)
        new = new[smallest[new] < 0]
    assert smallest.min() == 0
    syndromes = np.arange(1 << 17)[:, None] >> np.arange(17) & 1
    syndromes = np.hstack([syndromes, syndromes.sum(1, keepdims=True) % 2]).astype(np.uint8)
    answers = pymatching.Matching(checks).decode_batch(syndromes)
    assert (answers @ checks.T % 2 == syndromes).all()
    assert (answers.sum(1) == smallest).all()


@code
def Four():
    ensures(parameters(4, 2, 2), X̄ == [X[0] * X[1], X[0] * X[2]], Z̄ == [Z[0] * Z[2], Z[0] * Z[1]])
    return [X[0] * X[1] * X[2] * X[3], Z[0] * Z[1] * Z[2] * Z[3]]


@noise
def Flip(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p}, joint: nothing}


@noise
def Any(p: ℝ):
    requires(p <= 1 / 2)
    ensures(independent, local, Pauli, at.round == p)
    return {at.round: {X: p / 3, Y: p / 3, Z: p / 3}, joint: nothing}


def four(model, more=0):
    """At least one of the two logical qubits of ⟦4, 2, 2⟧, with both ends the same. `more` is added to one number of the lower end."""
    Checks = direct_round(Four)
    Fewest = decoders.fewest(4)

    @theorem
    def FourFlips(p: ℝ, q: Four):
        requires(p <= 1 / 2, all(Z̄[i](q) == 1 for i in range(2)))
        with model(p):
            q, s = Checks(q)
        c = Fewest(s)
        ensures(
            (3 + more) * p * (1 - p) ** 3 + 6 * p**2 * (1 - p) ** 2 + 3 * p**3 * (1 - p)
            <= ℙ(any(Z̄[i](q) != (-1) ** c[i] for i in range(2)))
            <= 3 * p * (1 - p) ** 3 + 6 * p**2 * (1 - p) ** 2 + 3 * p**3 * (1 - p)
        )

    return FourFlips.proof


@pytest.fixture(autouse=True)
def this_way(monkeypatch):
    """⟦4, 2, 2⟧ is so small that other rules prove the ends, too. Here it shall be this way."""
    monkeypatch.setattr(
        theorems, "derivation", lambda of, decoder, _=False: SharesDerivation(of, decoder)
    )


@pytest.fixture
def written(monkeypatch):
    """For the text that Python writes: whatever stands in it counts as checked here. Lean decides in `test_lean_accepts_it`."""
    monkeypatch.setattr(Library, "ask", lambda *_, **__: Answer(True))


def test_a_code_that_is_counted_by_hand(written):
    """One flip: the check says so, and each of the four qubits flips something else. So three of four are lost, whatever the answer is.
    Two flips: the check is silent, and all six pairs flip a logical qubit. Three flips look like the fourth one."""
    proof = four(Flip)
    assert not proof.gap
    assert isinstance(proof._found, SharesDerivation)
    given = exactly_so_many(proof.lean)
    ends = [x.splitlines()[3] for x in given]
    asks = "ℙ[ ∃ i ∈ {0..1}, Z̄[i](q) ≠ (−1)^c[i] | |T| = "
    assert ends == [f"{{ {asks}1 ] = 3/4 }}", f"{{ {asks}2 ] = 6/6 }}", f"{{ {asks}3 ] = 3/4 }}"]


def test_a_theorem_about_exactly_one_error(written):
    proof = four(Flip)
    first = exactly_so_many(proof.lean)[0]
    assert first in proof.text
    assert first.splitlines()[1:3] == ["0 < p ≤ 1/2", "{ q : Four, ∀ i ∈ {0..1}, Z̄[i](q) = 1 }"]
    assert first.splitlines()[4:] == [
        "  the value is the same for every such p",
        "q, s ← FourChecks(q)",
        "Flip(p)",
        "  T ≔ the places where Flip(p) puts an error",
        "c ← D(s), for Fewest and every other decoder D with",
        "  c = L(C), where C is a smallest set of errors with ∂C = s",
        "",
        "  T ⊆ {0..3}, each qubit with probability p, independent",
        "  by H-share, lines 4 and 5",
    ]


def test_an_end_that_is_too_close_has_no_proof(written):
    assert four(Flip, more=1).gap


def test_with_several_kinds_of_errors_there_is_no_such_theorem(written):
    """X, Y or Z at a place: `|T|` alone does not say what has happened."""
    assert not exactly_so_many(four(Any).lean)


@pytest.mark.skipif(LEAN is None, reason="Lean is not here")
def test_lean_accepts_it(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    monkeypatch.setattr(Library, "shipped", lambda *_: None)
    assert not four(Flip).missing


def test_the_numbers_of_sets():
    assert sum(comb(36, k) for k in range(6)) == 443_704
