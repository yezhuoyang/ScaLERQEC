"""The theorems with all layers are about the published numbers, and their records are for the files of today."""

import dataclasses
import json
import sys
from fractions import Fraction
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import bounds  # noqa: E402
import theorems  # noqa: E402

from scalerqec.language.lean import fingerprint  # noqa: E402

ABOUT = {"1108.5738": 24, "2511.15177": 2}
"""So many published numbers follow from the theorems."""


@pytest.fixture
def recorded(monkeypatch):
    """As if Lean had accepted all of them with the rules of today."""
    some = {"says": "a theorem", "lean": "v0", "seconds": 1}
    monkeypatch.setattr(theorems, "record", lambda of: some)


@pytest.mark.parametrize("paper", ABOUT)
def test_what_a_theorem_says_is_the_published_number(paper):
    found = 0
    for number in bounds.numbers(paper):
        if said := theorems.said(paper, number.item.name, number.known):
            found += 1
            value = number.point["value"]
            assert said.low == said.high
            assert float(said.low) == pytest.approx(value, rel=1.01 * number.point["reading"])
    assert found == ABOUT[paper]


@pytest.mark.parametrize("paper", ABOUT)
def test_a_number_with_all_layers_is_reproduced(paper, recorded):
    some = [x for x in bounds.numbers(paper) if theorems.said(paper, x.item.name, x.known)]
    done = [bounds.line(x, {}) for x in some]
    assert len(done) == ABOUT[paper]
    for line in done:
        assert line["kind"] == "exact" and line["lower"]["shot"] == line["upper"]["shot"]
        assert {word for word, _ in line["layers"].values()} == {bounds.PROVED}


def test_a_theorem_with_an_open_layer_does_not_count(recorded, monkeypatch):
    """Both ends at one p stand on the page, but what is open keeps the number from counting as reproduced."""
    (of,) = (x for x in theorems.every() if x.name == "1108.5738 Perfect3")
    one = dataclasses.replace(of, paper="2307.10147", at=Fraction(1, 1000))
    monkeypatch.setattr(theorems, "theorems", lambda paper: {("X", 3, 3): one})
    (number,) = bounds.numbers("2307.10147", ["basis = X, h = 3, w = 3, p = 0.001"])
    said = theorems.said("2307.10147", number.item.name, number.known)
    assert said.low == said.high and said.how == "at p = 1/1000"
    line = bounds.line(number, {})
    assert line["layers"]["decoder"] == [bounds.MISSING, theorems.ROUNDING]
    assert line["layers"]["rate"][0] == line["layers"]["link"][0] == bounds.PROVED
    assert line["kind"] == "proved for the circuit"
    monkeypatch.setattr(theorems, "OPEN", {})
    assert bounds.line(number, {})["kind"] == "exact"
    other = {**number.known, "p": 0.002}
    assert theorems.said("2307.10147", number.item.name, other) is None


def test_the_words_for_a_proved_value(recorded):
    (number,) = bounds.numbers("1108.5738", ["exact", "d = 3", "p = 0.02"])
    line = bounds.line(number, {})
    assert line["lower"]["value"] == "7.6488043e-03"
    assert line["how"] == "the polynomial for d = 3 at p = 1/50"
    assert bounds.where(number, bounds.shots(line)) == "the proved value, rounded"
    (number,) = bounds.numbers("2511.15177", ["code = UT, d = 6, noise = bit flips"])
    line = bounds.line(number, {})
    assert (line["lower"]["value"], line["how"]) == ("120", "the first term of both ends, · p^3")
    assert bounds.where(number, bounds.shots(line)) == "the proved value"


def test_the_formula_on_the_page():
    count = theorems.theorems("2511.15177")[4]
    said = "24·p²·(1 − p)³⁰ ≤ ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴"
    assert theorems._formula(count.of) == said


def test_a_record_is_for_the_rules_of_today():
    """If this fails, a Lean file has changed: run `python reproductions/theorems.py --check`."""
    known = {of.name: of for of in theorems.every()}
    for name, found in theorems.read().items():
        assert theorems.record(known[name]), name
        assert found["says"] == str(known[name].of.spec)


@pytest.mark.parametrize("name", ["1108.5738 Perfect3", "2511.15177 Toric4"])
def test_a_record_is_about_the_text_of_today(name):
    if found := theorems.read().get(name):
        (of,) = (x for x in theorems.every() if x.name == name)
        assert fingerprint(of.text) == found["text"]


def test_an_old_record_does_not_count(monkeypatch, tmp_path):
    (of, *_) = theorems.every()
    file = tmp_path / "theorems.json"
    file.write_text(json.dumps({of.name: {"imports": ["LogicalQ.Text"], "rules": "older"}}))
    monkeypatch.setattr(theorems, "RECORDS", file)
    assert theorems.record(of) is None
    assert theorems.said("1108.5738", "another item", {"d": 3}) is None
    assert Fraction(1, 2) not in of.ends[0]
