"""The two experiments of verified/prob/bicycle_count.py: their circuits and the table of errors. The proofs themselves are checked by Lean."""

import sys
from collections import Counter
from pathlib import Path

import pytest

from scalerqec.claims.ends import Places

FOLDER = Path(__file__).parents[1] / "verified/prob"


@pytest.fixture(scope="module")
def count():
    path = list(sys.path)
    sys.path.insert(0, str(FOLDER))
    import bicycle_count

    yield bicycle_count
    sys.path[:] = path


@pytest.mark.parametrize(
    ("which", "sizes", "known"),
    [("standard", [648, 0], 120), ("once", [108, 576, 504], 1)],
)
def test_the_places_belong_to_the_rounds(count, which, sizes, known):
    of = count.experiment(which)
    assert of.sizes == sizes
    assert of.places.count == sum(n * x.times for n, x in zip(sizes, of.noisy.parts, strict=True))
    assert (of.places.detectors, of.places.observables) == (252, 12)
    assert of.known == known


@pytest.mark.parametrize("which", ["standard", "once"])
def test_no_error_is_seen_by_nobody(count, which):
    """Each error that changes a logical operator changes a bit that the decoder reads."""
    places: Places = count.experiment(which).places
    seen = (1 << places.detectors) - 1
    assert all(x & seen for flips in places.flips for x in flips)
    assert Counter(map(len, places.flips)).keys() == {1, 3}


def test_the_end_is_not_above_the_sums(count):
    """The short numbers of the theorem are below the polynomial of the families, for every p of the theorem."""

    class Found:
        twice_least = (0, 0, 0, 2 * 1000, -(10**6), 0, -(10**9))

    of = count.end(Found, 15)
    assert of.terms[0] == 1000 // 15**3
    for k in range(101):
        u = count.MOST * k / 100 / 15
        exact = sum(c * u**i for i, c in enumerate(Found.twice_least))
        assert sum(2 * c * u**i for i, c in enumerate(of.shares)) <= exact


def test_the_last_round_does_not_prepare_the_next_one(count):
    of = count.experiment("once")
    each, last = of.programs[1], of.programs[2]
    assert [line for line in each.lines if line not in last.lines] == [
        f"R {q}" for q in range(72, 108)
    ]


def test_an_experiment_needs_a_known_name(count):
    with pytest.raises(ValueError, match="'standard' and 'once'"):
        count.experiment("other")
