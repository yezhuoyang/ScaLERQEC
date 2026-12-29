"""A lower end for every decoder with noise at every operation: the search for families of three errors, and what the bound says."""

import sys
from collections import defaultdict
from fractions import Fraction
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from scalerqec.claims.ends import Places, at, merged
from scalerqec.language.expressions import Name

FOLDER = Path(__file__).parents[1] / "verified/prob"
DETECTORS, OBSERVABLES = 5, 1


@pytest.fixture(scope="module")
def ways():
    path = list(sys.path)
    sys.path.insert(0, str(FOLDER))
    import ways

    yield ways
    sys.path[:] = path


def best(places: Places, p: Fraction) -> Fraction:
    """The rate of the best decoder: for each syndrome, all but the likeliest value of the observables is lost."""
    law = {0: Fraction(1)}
    for flips, share in zip(places.flips, places.shares, strict=True):
        each, new = share * p / places.parts, defaultdict(Fraction)
        for x, q in law.items():
            new[x] += q * (1 - len(flips) * each)
            for v in flips:
                new[x ^ v] += q * each
        law = new
    seen = defaultdict(lambda: defaultdict(Fraction))
    for x, q in law.items():
        seen[x % (1 << places.detectors)][x >> places.detectors] += q
    return sum((sum(s.values()) - max(s.values()) for s in seen.values()), Fraction(0))


def repetition(gates: bool = True) -> Places:
    """Six qubits in a row: any three errors have the same syndrome as the other three. With `gates`, two places have three errors."""
    top = 1 << DETECTORS  # the observable is the first qubit
    one = [1 | top, *(3 << i for i in range(4)), 16]
    two = [(one[i], one[i + 1], one[i] ^ one[i + 1]) for i in (0, 3)] * gates
    shares = (15, 10, 8, 15, 10, 8, 4, 4)
    flips = (*((x,) for x in one), *two)
    return Places(flips, 15, DETECTORS, OBSERVABLES, shares[: len(flips)])


def test_all_families_are_found(ways):
    places = repetition()
    of = ways.search(places, say=lambda _: None)
    low = (1 << DETECTORS) - 1
    n, every = len(of.values), defaultdict(lambda: defaultdict(set))
    for a, b, c in product(range(n), repeat=3):
        if a < b < c:
            x = of.flips((a, b, c))
            every[x & low][x >> DETECTORS].add((a, b, c))
    wanted = [[every[s][o] for o in sorted(every[s])] for s in sorted(every) if len(every[s]) > 1]
    assert [[set(part) for part in group] for group in of.groups] == wanted
    assert wanted


@pytest.mark.parametrize("gates", [False, True])
@pytest.mark.parametrize("p", [Fraction(1, 10_000), Fraction(1, 1000), Fraction(1, 100)])
def test_the_best_decoder_is_not_below_the_end(ways, p, gates):
    places = repetition(gates)
    of = ways.search(places, say=lambda _: None)
    end = at(of.twice_least, p / places.parts) / 2
    assert end <= best(places, p)


def test_the_first_term_is_that_of_the_best_decoder(ways):
    """If no two errors are a way to lose, both ends begin with the same term."""
    places, p = repetition(gates=False), Fraction(1, 100_000)
    of = ways.search(places, say=lambda _: None)
    first = of.totals[0] * (p / places.parts) ** 3
    assert first * Fraction(999, 1000) < best(places, p) < first


def test_packed_numbers_have_all_digits(ways):
    digits = [int(x) for x in np.random.default_rng(1).integers(1 << 38, size=100)]
    number = int(ways.packed(38, digits), 16)
    assert [number >> 38 * i & (1 << 38) - 1 for i in range(100)] == digits
    with pytest.raises(ValueError, match="more than 4 bits"):
        ways.packed(4, [16])


def test_outcomes_with_the_same_effect_are_one_error():
    """After a gate on two qubits, outcomes with the same effect are one error, and the others are errors at the same place."""
    p = Name("p")
    gate = [(v, p, 15) for v in (1, 0, 3, 1, 2, 3, 2)]
    made = merged([gate, [(4, p, 1)]], "p", 2, 1, several=True)
    assert isinstance(made, Places)
    assert (made.flips, made.shares, made.parts) == (((2, 3, 1), (4,)), (2, 15), 15)
    assert merged([gate], "p", 2, 1) == "the noise is not the same at every place"
    uneven = merged([[(1, p, 15), (2, p, 3)]], "p", 2, 1, several=True)
    assert uneven == "the errors at one place do not have the same probability"
