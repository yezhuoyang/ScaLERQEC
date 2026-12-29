"""One theorem for every p ≤ 1/50 about the injected states of arXiv:2604.21472, d = 3: the shots that are kept, and a decoder for the bits that are left."""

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
import theorems

from scalerqec.claims.schemes.whole import whole

PAPER = "2604.21472"
CORNER = injected.INJECTED["corner", "Z", 3]
curves = pytest.mark.parametrize("labels", injected.INJECTED, ids=lambda x: "-".join(map(str, x)))


@pytest.mark.parametrize("labels", injected.ON_CURVES, ids=str)
def test_the_curve_is_close_to_the_theorem_for_one_p(labels):
    """The older theorem adds up all patterns at this p. The ends of the curve are further out, but by less than 10⁻⁵ of the number."""
    of, one = injected.ON_CURVES[labels], injected.ALONE[labels]
    for (low, high), (first, last) in ((of.often, one.often), (of.ends, one.rate)):
        assert low <= first < last <= high
        assert high < low * (1 + Fraction(1, 10**5))


def test_every_published_value_has_a_curve():
    assert injected.ON_CURVES.keys() == injected.ALONE.keys() <= theorems.on_curves(PAPER).keys()
    assert {x.file for x in theorems.curves(PAPER)} >= {
        f"{PAPER} {place}{state}" for place in ("Corner", "Middle") for state in "ZX"
    }


def _lightest(of, p, words):
    """The weight of a lightest set of edges with each value of L, for these values of d, if the weights are for p."""
    size = 1 << of.graph.detectors
    table, index = np.full((2, size), np.inf), np.arange(size)
    table[0, 0] = 0
    for i, (at, flips, _) in enumerate(of.edges):
        odd = 1.0
        for row in of.within:
            odd *= 1 - 2 * float(p) * sum(k for a, k in row if a >> i & 1) / of.one
        weight = np.log((1 + odd) / (1 - odd))
        other = index ^ sum(1 << d for d in at)
        table = np.minimum(table, np.stack([table[flips][other], table[1 - flips][other]]) + weight)
    return table[:, words]


@curves
@pytest.mark.parametrize("p", ["1/50", "1/100", "1/200", "1/1000", "1/1000000"])
def test_what_every_decoder_answers(labels, p):
    """For each p′ the sets with the other answer are more than 1 heavier, and PyMatching has the same answers. This is a test, and Lean has the proof about all p′,
    but not about PyMatching. For some shots that do not count PyMatching is further away: it takes two edges with the same detectors for one, also if only one of
    them flips L."""
    of, p = injected.INJECTED[labels], Fraction(p)
    words = np.arange(1 << of.left) << of.selected
    weights = _lightest(of, p, words)
    answers = np.array(of.answers)
    index = np.arange(len(words))
    assert len(words) == 16
    assert (weights[1 - answers, index] - weights[answers, index]).min() > of.delta
    model = of.trial.circuit(noise=injected.noise(3, p)).detector_error_model(decompose_errors=True)
    patterns = (words[:, None] >> np.arange(of.graph.detectors) & 1).astype(np.uint8)
    decoded = pymatching.Matching.from_detector_error_model(model).decode_batch(patterns)[:, 0]
    assert [*decoded] == of.answers


@curves
@pytest.mark.parametrize("p", ["1/50", "1/120", "1/3000"])
def test_the_sum_over_all_flips_is_between_the_ends(labels, p):
    """The probability of each pattern of d and L, place by place, for one p"""
    of, p = injected.INJECTED[labels], Fraction(p)
    likely = np.zeros(2 << of.graph.detectors)
    likely[0] = 1
    index = np.arange(len(likely))
    for row in of.shares:
        rate = float(p) / of.one
        likely = (1 - rate * sum(k for _, k in row)) * likely + sum(
            rate * k * likely[index ^ v] for v, k in row
        )
    kept = likely.reshape(2, -1, 1 << of.selected)[:, :, 0]
    answers = np.array(of.answers)
    event = kept[1 - answers, np.arange(len(answers))].sum()
    one = of.single(p)
    for value, (low, high) in ((kept.sum(), one.often), (event / kept.sum(), one.ends)):
        assert float(low) - 1e-12 < value < float(high) + 1e-12
        assert float(high) < float(low) * 1.01


def test_two_answers_are_possible():
    """With one bit less to select, one of 32 patterns is left without a sure answer. Then there are two events, and the ends are further apart."""
    of = replace(CORNER, name="Two", selected=10, published={"TwoAt": Fraction(1, 200)})
    assert of.answers.count(None) == 1 and len(of.events) == 2
    no, yes = of.failing
    assert no & yes == no and (no ^ yes).bit_count() == 2
    assert of._checked == ([0, 0], [0, 0])
    first, last = of.happens
    assert all(a <= b <= n for a, b, n in zip(first, last, of.curve.numbers, strict=True))
    one = of.points[Fraction(1, 200)]
    assert Fraction(1001, 1000) * one.low < one.high < Fraction(101, 100) * one.low
    assert "a(s) ≔ ? if s[10..14] is one of 10110" in whole(of, injected.code(("corner", "Z", 3)))


def test_the_text():
    lines = CORNER.spec.splitlines()
    assert lines[:5] == [
        "theorem CornerZ (p : ℝ)",
        "0 ≤ p ≤ 1/50",
        "{ any state }",
        "{ P₀(p)·k(p) ≤ ℙ[ d[0..10] = 0 ] ≤ P₀(p)·K(p),",
        "  f(p)/K(p) ≤ ℙ[ c ≠ L | d[0..10] = 0 ] ≤ F(p)/k(p) }",
    ]
    assert lines[-4:] == [
        "c ← D(d), for Blossom and every other decoder D with",
        "  c = L(C) if d[0..10] = 0, where ∂C = d, and C is at most 1 heavier than a lightest such set of edges",
        "  an edge weighs ln((1 − P)/P), where P is its probability under TurnedBases(p′, data), for one p′ with 0 < p′ ≤ 1/50",
        "only the shots with d[0..10] = 0 count",
    ]
    assert injected.ON_CURVES["corner", "Z", 3, 0.005].spec.splitlines()[:5] == [
        "theorem CornerZ_0_005 (p : ℝ)",
        "p = 1/200",
        "{ any state }",
        "{ 0.60237993 ≤ ℙ[ d[0..10] = 0 ] ≤ 0.60237996,",
        "  0.021476774 ≤ ℙ[ c ≠ L | d[0..10] = 0 ] ≤ 0.021476866 }",
    ]


@curves
def test_the_file(labels):
    """It has the four published theorems of the curve, no other rule than those of the library, and all lines of the derivation."""
    of = injected.INJECTED[labels]
    text = whole(of, injected.code(labels))
    assert "import LogicalQ.KeptRange" in text and "sorry" not in text and "axiom " not in text
    for name in (of.name, *(x.name for x in of.points.values())):
        assert len(re.findall(rf"^theorem {name} :", text, re.MULTILINE)) == 1
    assert [int(x) for x in re.findall(r"^theorem line(\d+) ", text, re.MULTILINE)] == [
        *range(1, 13)
    ]
