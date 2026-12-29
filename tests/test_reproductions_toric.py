"""The theorems about the toric codes of 2511.15177, and the published numbers between their ends."""

import json
import runpy
import sys
from fractions import Fraction
from importlib import import_module
from math import comb
from pathlib import Path
from types import SimpleNamespace

import pytest

from scalerqec.claims.derived import for_every_other
from scalerqec.claims.ends import at, polynomial
from scalerqec.language.lean import Answer, Library

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "reproductions"))
paper = SimpleNamespace(**runpy.run_path(str(ROOT / "reproductions/p2511_15177.py")))
whole = import_module("whole").whole
FILE = json.loads((ROOT / "reproductions/published/2511.15177.json").read_text(encoding="utf-8"))


@pytest.fixture(autouse=True)
def recorded(monkeypatch):
    """Whatever stands in the text counts as checked here: Lean decides when the theorem is recorded."""
    monkeypatch.setattr(Library, "ask", lambda *_, **__: Answer(True))


def published(name, *labels):
    keys = ("code", "d", "p" if name.endswith("P(p)") else "w")
    (item,) = (x for x in FILE["items"] if x["name"] == f"Toric codes, bit flips, {name}")
    (point,) = (x for x in item["points"] if tuple(x[k] for k in keys) == labels)
    return point


@pytest.mark.parametrize("labels", paper.SHARES)
def test_a_published_share_is_between_its_ends(labels):
    low, high = paper.MORE[paper.SHARES[labels]].proof.given[labels[2]]
    point = published("f(w)", *labels)
    assert high <= 10 * low
    if labels == ("UT", 6, 3):
        # Exactly d·C(d, d/2)/C(n, d/2), the formula in the text of the paper. The point in its figure is a sample, and this is inside of its error bar.
        assert low == high == Fraction(6 * comb(6, 3), comb(72, 3))
        assert not low <= Fraction(str(point["value"]))
        assert point["low"] <= low <= point["high"]
    else:
        assert low <= Fraction(str(point["value"])) <= high


@pytest.mark.parametrize("labels", paper.RATES)
def test_a_published_rate_is_between_its_ends(labels):
    tree, p = paper.MORE[paper.RATES[labels]].tree, Fraction(str(labels[2]))
    low, high = (at(polynomial(x, "p"), p) for x in (tree.low, tree.high))
    assert low <= Fraction(str(published("P(p)", *labels)["value"])) <= high <= 10 * low


def test_the_rate_is_for_every_decoder_of_a_smallest_set():
    """The decoder of the paper does not say how it breaks ties. So the last theorem of the file has to be about every way to do it."""
    for of, d, most in ((paper.UT6, paper.Toric(6), 5), (paper.RT6, paper.RotatedToric(6), 8)):
        (says,) = for_every_other(of.proof.lean)
        (ends,) = (x for x in says.splitlines() if "≤ ℙ[" in x)
        assert ends in str(of.spec)
        assert f"c = L(C) if |C| ≤ {most}, where C is a smallest set of errors" in says
        text = whole(of, d)
        assert f"Stated.assertion.Holds ∧ Stated.assertion.HoldsForFewest {most} ∧" in text


def test_the_theorems_are_written_as_in_the_paper():
    """Z errors, and only the X checks notice them."""
    for of in (paper.UT6, paper.RT6):
        says = str(of)
        assert "PhaseFlip(p)" in says and "X̄[i](q)" in says and "Z̄" not in says


def test_the_ends_have_only_the_failing_sets_that_the_shares_count():
    """In both ends, `f(w)·C(n, w)` stands before `pʷ·(1 − p)ⁿ⁻ʷ`."""
    for of, n, last in ((paper.UT6, 72, 6), (paper.RT6, 36, 9)):
        for end in (0, 1):
            tree = of.tree.high if end else of.tree.low
            given = [
                of.proof.given.get(w, (Fraction(0),) * 2)[end] * comb(n, w) for w in range(last)
            ]
            p = Fraction(1, 7)
            rest = comb(n, last) * p**last if end else 0
            sums = sum(int(a) * p**w * (1 - p) ** (n - w) for w, a in enumerate(given))
            assert all(a.denominator == 1 for a in given)
            assert at(polynomial(tree, "p"), p) == sums + rest
