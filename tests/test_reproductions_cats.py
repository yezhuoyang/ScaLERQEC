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
import cat_curves  # noqa: E402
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
    labels = [("rounds", 3, x["rule"], x["p"]) for x in points("Average")]
    assert len(labels) == 15 and labels == [*paper.THEOREMS]
    rates = [("rate", 3, x["rule"], x["p"]) for x in points("Figure 3")]
    assert len(rates) == 42
    crossings = [("pseudothreshold", 3, x["rule"]) for x in points("Pseudothresholds")]
    assert [*rates, *crossings] == [*paper.ON_CURVES]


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
        low, high = map(float, paper.ON_CURVES["rate", 3, x["rule"], x["p"]].ends)
        assert low < high < 1.001 * low
        value, sides = x["value"], (x["low"] - x["value"], x["high"] - x["value"])
        assert value + sides[0] / DRAWN < low < high < value + sides[1] / DRAWN
        squares.append(((low - value) / (sides[low > value] / 1.96)) ** 2)
    # so many samples are as far away as samples are
    assert len(squares) == 42 and sum(squares) < 42 and max(squares) < 9


def test_what_the_page_counts(monkeypatch):
    """As if Lean had a record of each theorem. The averages at distance 5 to 9 are in test_reproductions_repeated.py."""
    monkeypatch.setattr(theorems, "record", lambda of: {"says": of.says, "lean": "", "seconds": 1})
    kinds, used, about = Counter(), set(), paper.ABOUT
    for number in bounds.numbers("2208.05601"):
        if number.item.name == "Average number of rounds, d = 5 to 9":
            continue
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
    every = [*map(about.theorem, about.theorems), *map(about.on_curve, about.curves)]
    assert used == {of.name for of in every}
    assert len(used) == 60
    # 45 of them are lines in three files
    assert len(about.files) == 18


def test_the_derivation_has_the_published_points_and_the_pseudothreshold():
    of = theorems.curves("2208.05601")[2]
    lines = theorems.derivation(of)
    assert of.name == "2208.05601 WeakRate" and "0 ≤ p ≤ 0.01" in lines
    i = lines.index("and so, by arithmetic,")
    assert len(lines[i:]) == 1 + 13 + 2
    assert lines[i + 5] == "  p = 0.001: 4.17510·10⁻⁴ ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 4.17511·10⁻⁴"
    assert lines[-2] == "  0 ≤ p ≤ 0.0016025: ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 2/3·p"
    assert lines[-1] == "  0.0016026 ≤ p ≤ 0.01: ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≥ 2/3·p"


def test_the_pseudothresholds_are_near_the_published_ones():
    for x in points("Pseudothresholds"):
        of = paper.ON_CURVES["pseudothreshold", 3, x["rule"]]
        low, high = of.ends
        assert x["low"] < low < high < x["high"]
        assert of.of.upper(low) < Fraction(2, 3) * low and of.of.lower(high) > Fraction(2, 3) * high


def test_a_point_and_the_pseudothreshold_have_the_text_of_the_curve():
    curve = paper.CURVES["Shor"]
    point, cross = curve.points["0.001"], curve.crossing
    given, own = curve.spec.splitlines(), point.spec.splitlines()
    assert own[0] == "theorem ShorRate_0_001 (p : ℝ) (x : 𝔹)" and own[1] == "p = 0.001"
    assert own[3] == "{ 0.00158353 ≤ ℙ[ Z̄(q) ≠ (−1)^(x ⊕ f ⊕ g) ] ≤ 0.00158354 }"
    assert own[2] == given[2] and own[4:] == given[5:]
    assert cross.spec.splitlines()[1:3] == cross.lines and "2/3·p" in cross.lines[0]
    assert point.how == "at p = 0.001, from the theorem for all p ≤ 0.01"
    assert curve.formula.startswith("L(p) ≤ ℙ[E] ≤ L(p) + 1.00·10¹⁷·p⁹ for all p ≤ 0.01, where")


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
    of = paper.CURVES[rule]
    back = read_back(of.derived)
    assert back.assertion == of.assertion.lines
    assert [x.rule for x in back.lines] == ["H-decoder", *["H-sum"] * ways, "H-ways"]
    assert back.lines[-1].uses == tuple(range(2, ways + 2)) and back.ends == (ways + 2,)
    # a reader can add the numbers of the ways by hand
    found = [re.findall(r"(\d+)·\(p/15\)", x.text) for x in back.lines[1:]]
    *some, last = [[*map(int, x)] for x in found]
    assert all(len(x) == 7 for x in found) and [sum(x) for x in zip(*some)] == last


def by_hand(event, places):
    """How likely one or two errors give an event, as sums over all errors, and no other way to add them up."""
    rows = [
        *cats.table(event.rounds).rows,
        *[[(0, 15)]] * (places - len(cats.table(event.rounds).rows)),
    ]
    k, flips = event.rounds, lambda s: cats.LOOKUP[s]

    def happens(v):
        rounds = [v >> 6 * r & 63 for r in range(k + 1)]
        if any(rounds[r] != (rounds[r - 1] if r else 0) for r in event.zero):
            return False
        first = 0 if event.last is None else rounds[event.last] >> 3
        # the table has the checks at the end compared with the last round
        then = (rounds[k] ^ rounds[k - 1]) >> 3 ^ first
        return bool(v >> 6 * k + 6 ^ flips(first) ^ flips(then) & 1)

    def total(some):
        found = 0
        for v, s in some.items():
            found += s * happens(v)
        return found

    one, two = Counter(), Counter()
    for place in rows:
        for v, s in one.items():
            for w, t in place:
                two[v ^ w] += s * t
        for w, t in place:
            one[w] += t
    return total(one), total(two)


@pytest.mark.parametrize("name", cats.RULES)
def test_the_numbers_of_one_and_two_errors_by_hand(name):
    of = next(x for x in paper.CURVES.values() if x.rule == name)
    for way, numbers in zip(of.ways, of.events, strict=True):
        for event, found in zip(way, numbers, strict=True):
            assert found[0] == 0 and (found[1], found[2]) == by_hand(event, of.places)


def test_a_curve_goes_through_the_sums_for_one_p():
    # the exact sum over all numbers of errors, for the shortest way: all results of the first round are 0
    from scalerqec.certify import _factors

    (event,), p = cat_curves.WAYS["AdaptiveWeak"][2], Fraction(1, 1000)
    of = paper.CURVES["adaptive weak"]
    bit = _factors.bit
    last = (bit(3, 9) | bit(4, 10) | bit(5, 11)) ^ bit(5, 11)
    exact = cats.Sum("shortest", 1, (*cats.zero, bit(12) ^ last), "").at(1, 1000)[0]
    terms = zip(of.events[2][0], range(9), strict=True)
    low = sum(x * (p / 15) ** k * (1 - p) ** (of.places - k) for x, k in terms)
    assert low <= exact.high and exact.low <= low + of.beyond * p**9
    assert abs(float(low / exact.low) - 1) < 1e-6 and event.rounds == 1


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
        ("Rows4", cats.sums((), (4,), cats.ROWS_HEAD)),
    ):
        assert text == (LIBRARY / f"{name}.lean").read_text("utf-8")


@pytest.mark.parametrize("name", cats.RULES)
def test_the_calls_are_those_of_the_library(name):
    text = (LIBRARY / f"Ways{cats.RULES[name].plan.title()}.lean").read_text("utf-8")
    assert f"def tree : Calls := {tree(calls(getattr(paper, name), 'u')[1])}\n" in text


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
