"""The theorems with all layers are about the published numbers, and their records are for the files of today."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pymatching
import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import bounds  # noqa: E402
import near  # noqa: E402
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


SAMPLES = {"X": ("Memory33Z", 53, 152_134, 0.0035), "Z": ("Memory33X", 52, 144_292, 0.0043)}
"""The numbers of 2307.10147 with a theorem, by the basis of the paper: its name, the failures and the shots, and how far the published value is below."""


@pytest.mark.parametrize("basis", SAMPLES)
def test_a_sample_a_little_outside_of_narrow_ends(basis, recorded):
    """It is reproduced, and the scoreboard says where the sample is and how large its own error is."""
    name, failures, shots, below = SAMPLES[basis]
    (number,) = bounds.numbers("2307.10147", [f"basis = {basis}, h = 3, w = 3, p = 0.001"])
    said = theorems.said("2307.10147", number.item.name, number.known)
    assert said.by.of.name == name and said.low < said.high < said.low * 1.0001
    assert 1 - number.point["value"] / float(said.low) == pytest.approx(below, abs=1e-4)
    assert (number.point["failures"], number.point["shots"]) == (failures, shots)
    line = bounds.line(number, {})
    assert line["kind"] == "both ends"
    assert {word for word, _ in line["layers"].values()} == {bounds.PROVED}
    shot = bounds.shots(line)
    assert (
        bounds.where(number, shot) == "a sample of the proved rate, within one standard deviation"
    )
    text = bounds.facts(number, shot)
    assert f"{failures} failures of {shots:,}, a number of shots that we assume" in text
    assert 0.4 < float(text.rpartition(" ")[2]) < 0.6  # the probability of so few failures
    assert failures**-0.5 == pytest.approx(0.14, abs=0.003)
    assert "0.3 and 0.4 % below the lower end" in theorems.SAYS["2307.10147"]


def test_other_numbers_of_2307_10147_have_no_theorem_yet():
    some = [
        x for x in bounds.numbers("2307.10147") if theorems.said("2307.10147", x.item.name, x.known)
    ]
    assert {x.known["basis"] for x in some} == {"X", "Z"} and len(some) == 2


@pytest.mark.parametrize("basis", SAMPLES)
def test_pymatching_is_close_to_a_lightest_set(basis):
    """For each of the 65,536 patterns of detectors: the edges of PyMatching are at most 1/100 heavier than the lightest ones with the exact weights,
    and its answer is what they flip. The paper decodes with PyMatching."""
    of = theorems.theorems("2307.10147")[basis, 3, 3].of
    edges = [(sum(1 << d for d in at), flips) for at, flips, _ in of.edges]
    count, weights = 1 << of.graph.detectors, [x / near.SCALE for x in of.fine]
    lightest = np.full(count, np.inf)
    lightest[0] = 0
    for (at, _), weight in zip(edges, weights):
        lightest = np.minimum(lightest, lightest[np.arange(count) ^ at] + weight)
    model = of.trial.circuit(noise=of.noise).detector_error_model(decompose_errors=True)
    matching = pymatching.Matching(model)
    number_of = {tuple(sorted(at)): i for i, (at, _, _) in enumerate(of.edges)}
    assert len(number_of) == len(edges)
    patterns = (np.arange(count)[:, None] >> np.arange(of.graph.detectors) & 1).astype(np.uint8)
    answers = matching.decode_batch(patterns)[:, 0]
    heavier = 0.0
    for s, pattern in enumerate(patterns):
        pairs = matching.decode_to_edges_array(pattern)
        chosen = [number_of[tuple(sorted(int(d) for d in pair if d >= 0))] for pair in pairs]
        assert sum(edges[i][1] for i in chosen) % 2 == answers[s]
        heavier = max(heavier, sum(weights[i] for i in chosen) - lightest[s])
    assert heavier <= of.delta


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
