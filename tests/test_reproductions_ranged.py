"""One theorem for every p up to 1/500, for the memory of arXiv:2604.21472 with d = 3."""

import json
import sys
from dataclasses import replace
from fractions import Fraction
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import theorems  # noqa: E402
from p2604_21472_memory import CURVES, THEOREMS, code  # noqa: E402
from s2604_21472 import noise  # noqa: E402

from scalerqec.claims.schemes import parts  # noqa: E402
from scalerqec.claims.schemes.whole import whole  # noqa: E402

LABELS = ("Z", 3)


@pytest.fixture(scope="module")
def one():
    return CURVES[LABELS]


def test_the_text_is_about_every_p(one):
    lines = one.spec.splitlines()
    assert lines[0] == "theorem Planar3Z (p : ℝ)"
    assert "1/1000000000 ≤ p ≤ 1/500" in lines
    assert "{ (1 − 174.4·p)·783.8·p² ≤ ℙ[ c ≠ L ] ≤ 1030.6·p² + 884074·p³ }" in lines
    assert "c ← D(d), for every decoder D with" in lines


@pytest.mark.parametrize("labels", CURVES)
def test_every_published_number_is_between_the_ends(labels):
    text = (FOLDER / "published" / "2604.21472.json").read_text(encoding="utf-8")
    (item,) = [x for x in json.loads(text)["items"] if x["name"].startswith("Memory")]
    points = [x for x in item["points"] if (x["basis"], x["d"]) == labels]
    of = CURVES[labels]
    assert {Fraction(str(x["p"])) for x in points} == {*of.points}
    for x in points:
        low, high = of.points[Fraction(str(x["p"]))].printed
        assert low <= Fraction(str(x["value"])) <= high < 10 * low


def test_the_ends_for_one_value_are_inside_those_of_the_curve(one):
    of = THEOREMS["Z", 3, 0.002]
    low, high = one.ends(of.p)
    assert low <= of.low <= of.high <= high


def test_with_less_noise_no_pair_changes_its_side(one):
    """Lean looks at the pairs for the weights at the end of the range only. Here they are searched again with the weights at a much smaller p."""
    p = Fraction(1, 100_000)
    less = replace(one, p=p, noise=noise(3, p), unit=15 * p.denominator)
    assert less.pairs.total == one.pairs.total
    assert one.pairs.other <= less.pairs.other <= less.pairs.some <= one.pairs.some


def test_the_derivation_is_the_one_for_every_p(one):
    """The theorems about single values of p stand behind it in the same text, and none of their lines is in it."""
    rows = theorems.derivation(theorems.Whole("2604.21472", one, code(LABELS)))
    assert rows[0] == f"theorem {one.name} (p : ℝ)"
    assert "  5  ℙ[E] ≥ (1 − 174.4·p)·783.8·p²" in rows
    assert "       by H-weaken, lines 2 and 3: c = L(C) for one such C" in rows
    assert rows[-1] == "  ∴  the theorem, by Born's rule, lines 5 and 6"


def test_the_text_has_all_layers_and_nothing_without_a_proof(one):
    text = whole(one, code(LABELS))
    by = {x.name or "layers": x for x in parts.divided(text, one.name, fine=True)}
    assert {"Code", "Program", "Noise", "Assertion", "Text", "Lines"} <= {*by}
    assert "assertion.holds_ranged" in by["Lines"].body
    assert all(
        f"theorem {name} :" in text and f"Stated.{name}" in by["layers"].body
        for name in one.published
    )
    assert not any(x in text for x in ("sorry", "axiom ", "native_decide"))
