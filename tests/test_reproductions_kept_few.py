"""One theorem for every p ≤ 1/200 about the injected states of arXiv:2604.21472, d = 5 and 7: the answers for one and two errors, and an upper end for the others."""

import re
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import numpy as np
import pymatching
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "reproductions"))

import p2604_21472 as injected
import p2604_21472_rates as rates

from scalerqec.claims.schemes.whole import whole

CORNER = rates.CURVES["corner", "Z", 5]
small = pytest.mark.parametrize("state", "ZX")


def _at(numbers, p):
    return sum(Fraction(n, 10**d) * p**k for k, (n, d) in enumerate(numbers))


def test_the_numbers_of_the_corner():
    """These are the numbers that Lean finds."""
    assert CORNER.happens == ((0, 61, 38774), (0, 61, 45921))
    values = {v >> CORNER.selected & 0xFFF for v in CORNER.few.values}
    assert (len(CORNER.known), len(values)) == (206, 208)  # two values have two possible answers


@small
@pytest.mark.parametrize("place", ["corner", "middle"])
def test_the_ends_are_close_enough(place, state):
    of = rates.CURVES[place, state, 5]
    small, large = (of.points[p] for p in rates.POINTS)
    assert small.low < small.high < Fraction(104, 100) * small.low
    assert large.low < large.high < Fraction(16, 10) * large.low
    k, K, f, F = of.polynomials
    for p, one in of.points.items():
        first, last = _at(f, p) / _at(K, p), _at(F, p) / _at(k, p)
        assert first * Fraction(9999, 10000) < one.low <= first
        assert last <= one.high < last * Fraction(10001, 10000)


@pytest.mark.parametrize("labels", rates.CURVES, ids=str)
@pytest.mark.parametrize("p", ["1/200", "1/1000", "1/1000000"])
def test_pymatching_has_the_answers_of_the_table(labels, p):
    """This is a test for some p′, and Lean has the proof about every decoder close to a lightest set, but not about PyMatching. PyMatching takes two edges with the same
    detectors for one, also if only one of them flips L. So in one case for the middle its set is 1.21 heavier than a lightest one, and `rates.CLOSE` is 5/4."""
    place, state, d = labels
    of, p = rates.CURVES[labels], Fraction(p)
    trial = injected.injection(place, state, d)
    model = trial.circuit(noise=injected.noise(d, p)).detector_error_model(decompose_errors=True)
    bits = range(of.graph.detectors)
    patterns = np.array([[w << of.selected >> i & 1 for i in bits] for w in of.known], np.uint8)
    decoded = pymatching.Matching.from_detector_error_model(model).decode_batch(patterns)[:, 0]
    assert [*decoded] == [a for a, _ in of.known.values()]


def test_what_two_errors_do_is_the_sum_over_all_pairs():
    """Another way to the numbers: every pair of errors at two places, for the lower end."""
    of = CORNER
    first, last = (1 << of.selected) - 1, (1 << of.left) - 1

    def missed(v):
        word = v >> of.selected & last
        return not v & first and word in of.known and of.known[word][0] != v >> of.graph.detectors

    one = two = 0
    places = [[(v, k) for v, k in row if v] for row in of.shares]
    for i, row in enumerate(places):
        whole_ = sum(k for _, k in row)
        for v, k in row:
            if missed(v):
                one, two = one + k, two + k * whole_
            two += sum(k * m for other in places[i + 1 :] for w, m in other if missed(v ^ w))
    assert (0, one, two) == of.happens[0]


def test_the_text_says_what_is_not_known():
    text = whole(CORNER, rates.code(("corner", "Z", 5)))
    assert "for the rest" in text and "ℙ[ c ≠ L | d[0..33] = 0 ]" in text


def _keys(tree, trees):
    """The keys and the numbers of a tree for Lean in order, where a name stands for one of these trees."""
    for i, one in enumerate(trees):
        tree = tree.replace(f"answers{i}", f"({one})")
    return [(int(k), int(v)) for k, v in re.findall(r"(\d+) (\d+)", tree)]


def test_a_table_in_parts_is_the_same_table():
    """Lean checks each part alone and needs less memory at once. All entries are there, and there is a proof for each part."""
    parts = replace(CORNER, halved=2)
    trees, whole_, proof = parts._table
    assert len(trees) == 4 and _keys(whole_, trees) == _keys(CORNER._table[1], [])
    assert re.findall(r"settled\d", proof) == [f"settled{i}" for i in range(4)]
    text = parts.lean
    assert "settled0" not in CORNER.lean
    assert all(f"theorem settled{i} : FewTimes.entriesK " in text for i in range(4))
