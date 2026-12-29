"""One theorem for all small p: the counts, both ends, and the text of the assertion."""

import math
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "reproductions"))

import bounds
import p2502_07150 as surface
import theorems

PAPER = "2502.07150"
CURVE = surface.CURVE


@pytest.fixture
def recorded(monkeypatch):
    """As if Lean had checked all of them with the rules of today."""
    monkeypatch.setattr(
        theorems, "record", lambda of: {"says": of.says, "lean": "v0", "seconds": 1}
    )


@pytest.mark.parametrize("p", surface.ON_CURVES)
def test_the_curve_is_close_to_the_theorem_for_one_p(p):
    """The older theorem adds up all errors at this p with the weights for this p. The curve is for more decoders, so its ends are further out, but at most 0.3 %."""
    of, one = surface.ON_CURVES[p], surface.THEOREMS[p]
    assert 0.997 * one.low < of.low <= one.low <= one.high <= of.high < 1.003 * one.high
    assert 0.997 * one.printed[0] < of.printed[0] <= one.printed[0]
    assert one.printed[1] <= of.printed[1] < 1.003 * one.printed[1]


@pytest.mark.parametrize("p", [Fraction(1, 10**6), Fraction(1, 1000), CURVE.top])
def test_a_sure_answer_is_the_one_of_the_lightest_sets(p):
    """For these p′: a set of edges that gives the other L is more than 1/20 heavier than the lightest one."""
    index, place = np.arange(2 << len(CURVE.side)), {d: 2 << i for i, d in enumerate(CURVE.side)}
    table = np.full(len(index), np.inf)
    table[0] = 0.0
    for i, (at, flips, _) in enumerate(CURVE.edges):
        if not {*at} <= place.keys():
            continue
        some = [k for row in CURVE.within if (k := sum(b for a, b in row if a >> i & 1))]
        odd = math.prod(1 - 2 * k * p / CURVE.one for k in some)
        weight = math.log(float((1 + odd) / (1 - odd)))
        table = np.minimum(table, table[index ^ (sum(place[d] for d in at) | flips)] + weight)
    apart = table[index ^ 1] - table
    assert CURVE.sure.any() and (apart[CURVE.sure] > float(CURVE.delta)).all()


def test_the_counts_are_those_of_all_ways():
    """So many errors at n places: each way is counted once."""
    low, high = CURVE.counts
    n = len(CURVE.rows)
    assert n == 141 and low[:2] == high[:2] == [0, 0]
    for k in range(2, CURVE.terms + 1):
        assert 0 < low[k] < high[k] < math.comb(n, k) * CURVE.one**k


def test_the_text_for_a_published_value():
    of = surface.ON_CURVES[0.001]
    rows, for_all = of.spec.splitlines(), CURVE.spec.splitlines()
    assert rows[:4] == [
        "theorem Surface3_0_001 (p : ℝ)",
        "p = 1/1000",
        "{ any state }",
        "{ 7.6968238·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 7.7214026·10⁻⁴ }",
    ]
    assert for_all[1:4] == ["0 ≤ p ≤ 1/130", "{ any state }", "{ a(p) ≤ ℙ[ c ≠ L ] ≤ b(p) }"]
    assert rows[4:] == for_all[6:]
    assert rows[-1].endswith("under FourRates(p′), for one p′ with 0 < p′ ≤ 1/130")


def test_each_published_value_uses_the_curve(recorded):
    """Ten of the numbers come from one file, and the theorem for this p alone gives the one for p = 0.01."""
    files = {}
    for number in bounds.numbers(PAPER):
        said = theorems.said(PAPER, number.item.name, number.known)
        files.setdefault(said.by.file, []).append(number.known["p"])
        line = bounds.line(number, {})
        assert line["kind"] == "both ends"
        assert {word for word, _ in line["layers"].values()} == {bounds.PROVED}
        assert f"\np = {said.by.of.p}\n" in line["lower"]["theorem"]
    assert files == {
        f"{PAPER} Surface3": [*surface.ON_CURVES],
        f"{PAPER} Surface3At1000": [0.01],
    }


def test_without_a_record_of_the_curve_the_older_theorems_count(monkeypatch):
    some = {"says": "a theorem", "lean": "v0", "seconds": 1}
    monkeypatch.setattr(theorems, "record", lambda of: None if "At" not in of.file else some)
    assert theorems.said(PAPER, *_first()).by.of is surface.THEOREMS[0.001]


def _first():
    (number,) = bounds.numbers(PAPER, ["p = 0.001"])
    return number.item.name, number.known


def test_the_derivation_of_the_curve():
    (of,) = theorems.curves(PAPER)
    rows = theorems.derivation(of)
    assert "  6  ℙ[E] ≥ a(p)" in rows
    assert "       by H-weaken, lines 2 and 4: c = L(C) for one such C" in rows
    assert rows[-1] == "  ∴  the theorem, by Born's rule, lines 6 and 7"
