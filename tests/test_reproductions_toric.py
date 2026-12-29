"""The theorems about the toric codes of 2511.15177, and the published numbers between their ends."""

import json
import re
import runpy
import sys
from fractions import Fraction
from importlib import import_module
from itertools import pairwise
from math import comb
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scalerqec.claims.derived import for_every_other
from scalerqec.claims.ends import at, polynomial
from scalerqec.language.lean import Answer, Library
from scalerqec.logicalq.rounds import direct_round

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "reproductions"))
paper = SimpleNamespace(**runpy.run_path(str(ROOT / "reproductions/p2511_15177.py")))
whole = import_module("scalerqec.claims.schemes.whole").whole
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


def rates():
    (item,) = (x for x in FILE["items"] if x["name"] == "Toric codes, bit flips, P(p)")
    return item["points"]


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


def rates_of_all_sets(d, p):
    """The rate of the best decoder, and those of a decoder of a smallest set with the best and with the worst choice, from all sets of errors."""
    n, side = 2 * d * d, range(d)
    # a Z on `down` is between the checks (i − 1, j) and (i, j), one on `right` between (i, j) and (i, j + 1)
    flips = [1 << (d * i + j) | 1 << (d * ((i - 1) % d) + j) for i in side for j in side]
    flips += [1 << (d * i + j) | 1 << (d * i + (j + 1) % d) for i in side for j in side]
    logical = [int(i == 0) for i in side for _ in side] + [2 * (j == 0) for _ in side for j in side]
    word = np.zeros(1, dtype=np.int64)
    size = np.zeros(1, dtype=np.int64)
    for flip, op in zip(flips, logical, strict=True):
        word = np.concatenate([word, word ^ (flip << 2 | op)])
        size = np.concatenate([size, size + 1])
    chance = p**size * (1 - p) ** (n - size)
    total = np.bincount(word, weights=chance, minlength=4 << (d * d)).reshape(-1, 4)
    least = np.full(4 << (d * d), n + 1)
    np.minimum.at(least, word, size)
    least = least.reshape(-1, 4)
    smallest = least == least.min(axis=1, keepdims=True)
    good = np.where(smallest, total, 0).max(axis=1).sum()
    bad = np.where(smallest, total, 1).min(axis=1)[total.sum(axis=1) > 0].sum()
    return 1 - total.max(axis=1).sum(), 1 - good, 1 - bad


@pytest.mark.parametrize("d, p", [(2, 0.01), (2, 0.2), (3, 0.003), (3, 0.0285), (3, 0.1), (3, 0.5)])
def test_the_ends_for_every_distance_have_all_decoders_between_them(d, p):
    low, high = paper.ends_for_every_distance(d, p)
    best, smallest, worst = rates_of_all_sets(d, p)
    assert low <= best + 1e-12 <= smallest + 2e-12 <= worst + 3e-12
    assert high is None or worst <= high
    assert (high is None) == (p > 0.0285)


def test_the_ends_for_every_distance_and_the_published_rates():
    points = [(x["d"], x["p"], x["value"]) for x in rates() if x["code"] == "UT"]
    assert len(points) == 13
    for d, p, value in points:
        low, high = paper.ends_for_every_distance(d, p)
        assert low <= value and (high is None or value <= high)


def test_the_upper_end_goes_to_zero():
    ends = [paper.ends_for_every_distance(d, 0.02)[1] for d in (50, 100, 200, 400)]
    assert all(b < a / 10 for a, b in pairwise(ends))
    with pytest.raises(ValueError, match="d ≥ 2"):
        paper.ends_for_every_distance(1, 0.01)


def test_the_program_for_every_distance_is_that_of_the_texts():
    """Lean prints the lines of the program for every d, with d = 3. They are the lines that the text of `direct_round` has for the same code."""
    line = re.compile(r'"(s\[\d+\] = MPP [^"]+)"')
    every = (ROOT / "verified/prob/LogicalQ/ToricText.lean").read_text(encoding="utf-8")
    assert len(set(line.findall(every))) == 18
    assert line.findall(every) == line.findall(direct_round(paper.Toric(3)).proof.lean)
