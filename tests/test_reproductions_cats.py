"""The theorems about arXiv:2208.05601, d = 3: their labels, their texts as Lean prints them, and the parts of the library that Python writes. Lean checks
the numbers; here nothing is proved."""

import json
import re
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import pytest

HERE = Path(__file__).parents[1]
sys.path.insert(0, str(HERE / "reproductions"))

import bounds  # noqa: E402
import cats  # noqa: E402
import p2208_05601 as paper  # noqa: E402
import theorems  # noqa: E402

from scalerqec.claims.averages import calls, tree  # noqa: E402
from scalerqec.claims.derived import read_back  # noqa: E402
from scalerqec.language import LanguageError  # noqa: E402

LIBRARY = HERE / "verified/prob/CatStates"
PUBLISHED = json.loads((HERE / "reproductions/published/2208.05601.json").read_text("utf-8"))
OUTSIDE = {
    ("rounds", 3, "Shor", 0.01),
    ("rounds", 3, "Shor", 1.0),
    ("rounds", 3, "adaptive weak", 1.0),
}
"""The published averages that are not the proved ones after rounding"""
DRAWN = 0.53
"""The file has intervals of 95 %: the bounds that figure 3 draws, times this."""


def points(start):
    items = (x for x in PUBLISHED["items"] if x["name"].startswith(start) and "d = 3" in x["name"])
    return [x for item in items for x in item["points"]]


def test_each_published_number_has_its_theorem():
    for what, start, many in (("rounds", "Average", 15), ("rate", "Figure 3", 42)):
        labels = [(what, 3, x["rule"], x["p"]) for x in points(start)]
        assert len(labels) == many
        assert labels == [k for k in paper.THEOREMS if k[0] == what]
    rules = [x["rule"] for x in points("Pseudothresholds")]
    assert [k for k in paper.THEOREMS if k[0] == "pseudothreshold"] == [
        ("pseudothreshold", 3, rule) for rule in rules
    ]


def test_which_published_averages_are_not_the_proved_ones():
    found = set()
    for x in points("Average"):
        labels = ("rounds", 3, x["rule"], x["p"])
        low, high = map(float, paper.THEOREMS[labels].ends)
        assert low < high < 1.0001 * low
        if not round(low, 2) == x["value"] == round(high, 2):
            found.add(labels)
    assert found == OUTSIDE


def test_the_proved_rates_lie_inside_the_bounds_of_the_figure():
    squares = []
    for x in points("Figure 3"):
        low, high = map(float, paper.THEOREMS["rate", 3, x["rule"], x["p"]].ends)
        assert low < high < 1.0001 * low
        value, sides = x["value"], (x["low"] - x["value"], x["high"] - x["value"])
        assert value + sides[0] / DRAWN < low < high < value + sides[1] / DRAWN
        squares.append(((low - value) / (sides[low > value] / 1.96)) ** 2)
    # so many samples are as far away as samples are
    assert len(squares) == 42 and sum(squares) < 42 and max(squares) < 9


def test_what_the_page_counts(monkeypatch):
    """As if Lean had a record of each theorem."""
    monkeypatch.setattr(theorems, "record", lambda of: {"says": of.says, "lean": "", "seconds": 1})
    kinds, used = Counter(), set()
    for number in bounds.numbers("2208.05601"):
        if said := theorems.said("2208.05601", number.item.name, number.known):
            line = bounds.line(number, {})
            what = number.item.name.split()[0].strip(",")
            kinds[what, line["kind"]] += 1
            used.add(said.by.name)
            assert line["lower"]["decoders"] == ("" if what == "Average" else "Lookup")
    assert kinds == {
        ("Average", "both ends"): 12,
        ("Average", bounds.OUTSIDE): 3,
        ("Figure", "both ends"): 42,
        ("Pseudothresholds", "both ends"): 3,
    }
    assert used == {of.name for of in theorems.theorems("2208.05601").values()}
    assert len(used) == 60


def test_the_derivation_of_a_pseudothreshold_has_both_points():
    of = theorems.theorems("2208.05601")["pseudothreshold", 3, "adaptive weak"]
    lines = theorems.derivation(of)
    assert [x for x in lines if x.startswith("p = ")] == ["p = 0.0016025", "p = 0.0016026"]
    assert sum("ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 2/3·p" in x for x in lines) == 2
    assert sum("ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≥ 2/3·p" in x for x in lines) == 2
    assert "where" not in lines


def test_the_pseudothresholds_are_near_the_published_ones():
    for x in points("Pseudothresholds"):
        of = paper.THEOREMS["pseudothreshold", 3, x["rule"]]
        low, high = of.ends
        assert x["low"] < low < high < x["high"]
        assert of.below.ends[1] < Fraction(2, 3) * low and of.above.ends[0] > Fraction(2, 3) * high


@pytest.mark.parametrize(
    ("rule", "line"),
    [
        ("Shor", "2.171755431 ≤ 𝔼[ rounds ] ≤ 2.171755433"),
        ("adaptive strong", "2.116030836 ≤ 𝔼[ rounds ] ≤ 2.116030837"),
        ("adaptive weak", "1.059973307 ≤ 𝔼[ rounds ] ≤ 1.059973308"),
    ],
)
def test_the_text_of_an_average(rule, line):
    of = paper.THEOREMS["rounds", 3, rule, 0.001]
    back = read_back(of.lean)
    assert back.assertion == of.assertion.lines
    assert back.lines[-1].text == line and f"{{ {line} }}" in back.assertion
    rules = [x.rule for x in back.lines]
    assert rules == ["H-sum"] * (len(rules) - 2) + ["H-calls", "H-mean"]
    assert "CatGatesTo1(p, data)" in paper.THEOREMS["rounds", 3, rule, 1.0].assertion.lines


@pytest.mark.parametrize(
    ("rule", "ways"), [("Shor", 3), ("adaptive strong", 2), ("adaptive weak", 3)]
)
def test_the_text_of_a_rate(rule, ways):
    of = paper.THEOREMS["rate", 3, rule, 0.001]
    back = read_back(of.lean)
    assert back.assertion == of.assertion.lines
    assert [x.rule for x in back.lines] == ["H-decoder", *["H-sum"] * ways, "H-ways"]
    assert back.lines[-1].uses == tuple(range(2, ways + 2)) and back.ends == (ways + 2,)
    # a reader can add the ends of the ways by hand
    ends = [re.fullmatch(r"(\S+) ≤ .* ≤ (\S+)", x.text) for x in back.lines[1:]]
    assert all(ends)


def test_the_promise_of_the_decoder_gives_its_answers():
    # the errors on one qubit are behind the seven syndromes, see `answers` in Lookup.lean
    made = paper.flips(paper.code(()))
    found = {0: 0}
    for x in made:
        bits = [t.val for t in x.targets_copy() if t.is_relative_detector_id()]
        found[sum(1 << b for b in bits)] = sum(
            t.is_logical_observable_id() for t in x.targets_copy()
        )
    assert tuple(found[k] for k in range(8)) == cats.LOOKUP


def test_the_sums_are_those_of_the_library():
    for name, text in (
        ("Sums", cats.sums(cats.SUMS, (1, 2, 3), cats.SUMS_HEAD)),
        ("RateSums", cats.sums(cats.RATE_SUMS, (4,), cats.RATE_SUMS_HEAD)),
    ):
        assert text == (LIBRARY / f"{name}.lean").read_text("utf-8")


@pytest.mark.parametrize("name", cats.RULES)
def test_the_ways_are_those_of_the_library(name):
    rule = cats.RULES[name]
    text = (LIBRARY / f"Ways{rule.plan.title()}.lean").read_text("utf-8")
    for way in rule.ways:
        for x in way:
            own = x.lean.rpartition(".")[2]
            tests = ", ".join(t.text() for t in x.tests)
            assert f"def {own} : List Factors.Test := [{tests}]\n" in text
    program = getattr(paper, name)
    assert f"def tree : Calls := {tree(calls(program, 'u')[1])}\n" in text


@pytest.mark.parametrize("name", ["ShorRound", "Checks"])
def test_the_programs_are_those_of_the_library(name):
    # the three rules take longer: `python reproductions/cats.py --check`
    made = cats._module(name, "", str(getattr(paper, name).proof.lean))
    text = (LIBRARY / f"{name}.lean").read_text("utf-8")
    start, end = (made.index(x) for x in ("/-! " + name, "#print axioms"))
    assert made[start:end].strip() in text


def test_samples_agree_with_an_average():
    # a test of the circuit, not a proof: 200,000 shots with all rounds that there can be
    shots = cats.circuit(3, "0.01").compile_detector_sampler(seed=1).sample(200_000)
    first, second, third = (shots[:, 6 * r : 6 * r + 6] for r in range(3))
    differ = (first != second).any(axis=1)
    again = differ & (second != third).any(axis=1)
    assert abs(2 + differ.mean() + again.mean() - 3.2168) < 0.01


def test_what_is_refused():
    with pytest.raises(LanguageError, match="for p ≤ 3/4"):
        cats.Mean("WeakRounds", paper.AdaptiveWeak, "0.8").lean
    with pytest.raises(LanguageError, match="for p ≤ 3/4"):
        cats.Rate("WeakRate", paper.AdaptiveWeak, "1").lean
