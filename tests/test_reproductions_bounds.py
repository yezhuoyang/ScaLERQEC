"""The ends of the published numbers are those of the theorems, in the unit of the paper."""

import math
import sys
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import bounds  # noqa: E402
import stim  # noqa: E402
from compare import Item, Study  # noqa: E402
from run import results, studies  # noqa: E402

from scalerqec.certify import _rates as rates  # noqa: E402

PAPERS = [paper for paper in studies() if bounds.file_of(paper).exists()]
SMALL = 80  # detectors: such a circuit is made within a second


@pytest.fixture(autouse=True)
def without_searches(monkeypatch):
    """Nothing here may depend on what this computer has found before."""

    def search(*_, **__):
        raise AssertionError("a search was started")

    monkeypatch.setattr(bounds, "search", search)


def with_ends(paper, whole=False):
    """The published numbers that have a proved end, with what is written about them: those whose theorem is in bounds/, and with `whole` also those
    whose theorem has all layers, which test_reproductions_theorems.py looks at.
    """
    points = {bounds._key(x): x for x in bounds.read(paper)["points"]}
    for number in bounds.numbers(paper):
        found = points.pop(bounds._key({"item": number.item.name, "labels": number.known}), None)
        if found and found["kind"] != "not yet" and (whole or "whole" not in found):
            yield number, found
    assert not points, "these numbers are not published any more"


@pytest.mark.parametrize("paper", PAPERS)
def test_an_end_is_that_of_a_theorem_about_this_decoder(paper):
    data = bounds.read(paper)
    for number, found in with_ends(paper):
        entry = data["circuits"][found["circuit"]]
        assert found["decoder"] == number.decoder
        shot = {}
        for sign, word in bounds.WORDS.items():
            if word not in found:
                continue
            end = found[word]
            assert end["decoders"] in bounds.CLASSES[number.decoder][sign]
            (theorem,) = [
                e for e in entry["ends"] if (e["sign"], e["decoders"]) == (sign, end["decoders"])
            ]
            assert theorem["value"] == end["shot"]
            last = theorem["steps"][-1][1]
            assert Fraction(last.partition(f" {sign} ")[2]) == Fraction(end["shot"])
            assert f"{sign} {end['shot']}}}" in end["theorem"]
            shot[sign] = Fraction(end["shot"])
        assert {bounds.WORDS[k]: v for k, v in number.ends(shot).items()} == {
            word: found[word]["value"] for word in ("lower", "upper") if word in found
        }
        whole = {found["layers"][layer][0] for layer in bounds.LAYERS} == {bounds.PROVED}
        both = "exact" if len({*shot.values()}) == 1 else "both ends"
        kinds = (
            (both, "one end") if whole else ("proved for the circuit", "one end for the circuit")
        )
        assert found["kind"] == kinds[len(shot) == 1]


@pytest.mark.parametrize("paper", PAPERS)
def test_the_layers_are_those_of_today(paper):
    """If this fails, a proof has a record now, or has none any more: run `python reproductions/bounds.py PAPER --search`."""
    seen = set()
    for number, found in with_ends(paper):
        if (build := (number.item.name, found["layers"]["program"][1])) not in seen and len(
            seen
        ) < 4:
            seen.add(build)
            ends = [sign for sign, word in bounds.WORDS.items() if word in found]
            assert bounds.layers(number, ends) == found["layers"]


def test_only_what_is_proved_as_a_whole_counts():
    ends = {"≥": "1.0e-3", "≤": "2.0e-3"}
    shot = {"≥": {"value": "1/1000"}, "≤": {"value": "1/500"}}
    same = {"≥": {"value": "2/1000"}, "≤": {"value": "1/500"}}
    on = {layer: [bounds.PROVED, ""] for layer in bounds.LAYERS}
    assert bounds.kind_of(ends, shot, on) == "both ends"
    assert bounds.kind_of(ends, same, on) == "exact"
    assert bounds.kind_of({"≤": "2.0e-3"}, shot, on) == "one end"
    assert bounds.kind_of({}, shot, on) == "not yet"
    for layer in ("code", "program", "noise", "decoder", "link"):
        for word in (bounds.TESTED, bounds.MISSING):
            less = on | {layer: [word, ""]}
            assert bounds.kind_of(ends, same, less) not in bounds.REPRODUCED
            assert bounds.kind_of(ends, shot, less) == "proved for the circuit"


@pytest.mark.parametrize("paper", PAPERS)
def test_the_rules_of_the_theorems_are_those_of_today(paper):
    """If this fails, a Lean file has changed: run `python reproductions/bounds.py --prove` again."""
    for entry in bounds.read(paper)["circuits"].values():
        for end in entry["ends"]:
            assert end["rules"] == bounds.rules(*end["imports"]), entry["name"]


@pytest.mark.parametrize("paper", PAPERS)
def test_the_small_circuits_are_those_of_today(paper):
    for number, found in with_ends(paper):
        circuit = number.circuit()
        if circuit.num_detectors <= SMALL:
            assert bounds.fingerprint(circuit) == found["circuit"]
            entry = bounds.read(paper)["circuits"][found["circuit"]]
            for sign, word in bounds.WORDS.items():
                if word in found:
                    end = {e["decoders"]: e for e in entry["ends"]}[found[word]["decoders"]]
                    said = bounds.statement(circuit, bounds.read(paper), sign, end)
                    assert said == found[word]["theorem"]


OUTSIDE = {
    "2208.05601": {
        ("Shor", 0.01, 3.24),
        ("Shor", 1.0, 3.96),
        ("adaptive weak", 1.0, 1.99),
        ("adaptive strong", 0.01, 4.96),  # for d = 5, and the others for d = 3
    },
    "2305.00784": {(None, None, 0.0021927)},
}
"""Averages of rounds and a pseudothreshold that were looked at. The papers give no error for them, and their pages say that they are outside."""


@pytest.mark.parametrize("paper", PAPERS)
def test_no_published_number_is_far_beyond_an_end(paper):
    """A few may be beyond an end by chance. More than that has to be looked at: the circuit, the noise, the unit, the decoder."""
    outside = set()
    for number, found in with_ends(paper, whole=True):
        far = bounds.beyond(number, bounds.shots(found)) >= bounds.RARE
        if far or found["kind"] == bounds.OUTSIDE:
            outside.add((number.point.get("rule"), number.point.get("p"), number.point["value"]))
    assert outside == OUTSIDE.get(paper, set())


@pytest.mark.parametrize("paper", PAPERS)
def test_what_we_have_counted_fits(paper):
    """Our own samples of the same circuits, with a program of the same class. They are no premise of a theorem."""
    counted, ends = {}, (("lower", 0), ("upper", 1))
    for number, found in with_ends(paper, whole=True):
        if number.item.name not in counted:
            counted[number.item.name] = results(number.study, number.item)
        for known, ours in counted[number.item.name]:
            if known == number.known and 0 < ours.low <= ours.value:
                wide = (
                    ours.high / ours.low
                ) ** 0.5  # twice the distance to the ends of the 95 % interval, or more
                low, high = (float(found.get(x, {"value": v})["value"]) for x, v in ends)
                assert low * (1 - 1e-6) <= ours.high * wide, number  # both are rounded
                assert high * (1 + 1e-6) >= ours.low / wide, number


def made_up(decoder, convert=None, **point):
    """A number of a paper that does not exist."""
    item = Item("a curve", build=stim.Circuit, decoder=decoder, convert=convert)
    study = Study("0000.00000", "a title", "nobody", "nowhere", [item])
    return bounds.Number(study, item, {"value": 0.1, **point})


def test_an_end_of_matching_says_nothing_about_another_decoder():
    assert made_up("pymatching").decoder == bounds.MATCHING
    assert made_up("correlated_pymatching").decoder == bounds.OTHER
    assert bounds.CLASSES[bounds.OTHER] == {"≤": (), "≥": (rates.EVERY,)}


def test_an_end_is_rounded_away_from_the_rate():
    third = {"≥": Fraction(1, 3), "≤": Fraction(1, 3)}
    assert made_up("pymatching").ends(third) == {"≥": "3.333e-1", "≤": "3.334e-1"}
    half = made_up("pymatching", convert=lambda v: v / 2)
    assert half.ends(third) == {"≥": "1.666e-1", "≤": "1.667e-1"}


def test_a_unit_that_falls_again_needs_an_upper_end():
    number = made_up("pymatching", convert=lambda v: (1 - abs(1 - 2 * v)) / 2)
    assert number.rises_to() == 0.5
    assert number.ends({"≥": Fraction(1, 4)}) == {}
    assert number.ends({"≥": Fraction(1, 4), "≤": Fraction(3, 4)}) == {}
    assert [*number.ends({"≥": Fraction(1, 4), "≤": Fraction(1, 3)})] == ["≥", "≤"]
    with pytest.raises(ValueError, match="does not rise"):
        made_up("pymatching", convert=lambda v: 1 - v).rises_to()


def test_how_likely_a_number_beyond_an_end_is():
    inside = {"≥": Fraction(1, 100), "≤": Fraction(1, 5)}
    assert bounds.chance(made_up("pymatching"), inside) is None
    counted = made_up("pymatching", failures=10, shots=100)
    # ten or more heads of a coin that shows them once in twenty times
    assert bounds.chance(counted, {"≤": Fraction(1, 20)}) == pytest.approx(0.0282, abs=1e-4)
    assert bounds.chance(counted, {"≥": Fraction(1, 5)}) == pytest.approx(0.0057, abs=1e-4)
    # without counts, the interval of 95 % says how far the end is away: here it ends exactly there
    drawn = made_up("pymatching", low=0.05, high=0.2)
    assert bounds.chance(drawn, {"≤": Fraction(1, 20)}) == pytest.approx(0.025, abs=1e-6)
    assert bounds.chance(made_up("pymatching"), {"≤": Fraction(1, 20)}) == 0


def test_where_a_number_is_in_words():
    counted = made_up("pymatching", failures=10, shots=100)
    near, far = Fraction(9, 100), Fraction(1, 5)
    assert bounds.where(counted, {"≥": near, "≤": far}) == "between the ends"
    assert bounds.where(counted, {"≥": near}) == "on the right side of the end"
    assert bounds.facts(counted, {"≥": near}) == ""
    said = "10 failures in 100 shots, end for a shot 5.000e-2, probability 0.028"
    assert bounds.facts(counted, {"≤": Fraction(1, 20)}) == said
    assert bounds.where(counted, {"≤": near}) == "above the end, within one standard deviation"
    assert (
        bounds.where(counted, {"≤": Fraction(1, 20)})
        == "above the end, within two standard deviations"
    )
    assert bounds.where(counted, {"≥": far}) == "below the end, within three standard deviations"
    assert bounds.where(counted, {"≤": Fraction(1, 50)}).endswith(
        "by more than three standard deviations"
    )


AVERAGES = {
    "Shor": (2.01770237, 2.17175543, 3.21680167, 3.95284277, 3.95336914),
    "adaptive strong": (2.01231690, 2.11603084, 2.68896306, 2.98419760, 2.98437500),
    "adaptive weak": (1.00617931, 1.05997331, 1.45325006, 1.97592890, 1.98437500),
}
"""The average numbers of rounds of 2208.05601 for d = 3 and p = 0.0001, 0.001, 0.01, 0.1 and 1, as our programs have them, by a calculation."""
OFF = {("Shor", 0.01), ("Shor", 1.0), ("adaptive weak", 1.0)}
"""Those that are not the published ones after rounding. The user has seen them, and no reason is known."""


def test_a_published_value_outside_of_the_proved_ends():
    """Without an error in the paper, a value stands for all numbers that are rounded to it. With one, three standard deviations belong to it."""
    found = {}
    for number in bounds.numbers("2208.05601", ["Average number of rounds, d = 3"]):
        rule, p = number.known["rule"], number.known["p"]
        value = Fraction(str(AVERAGES[rule][round(math.log10(p)) + 4]))
        by = SimpleNamespace(
            name="a theorem", of=SimpleNamespace(name="Mean", decoder=SimpleNamespace(name=""))
        )
        line = bounds.by_theorem(
            number,
            bounds.theorems.Said(by, value, value, ""),
            [{"says": "", "seconds": 1, "lean": "4.29.1"}],
        )
        found[rule, p] = line["kind"]
        shot = bounds.shots(line)
        if line["kind"] == bounds.OUTSIDE:
            assert bounds.where(number, shot) == "above the proved value, and no error is given"
            assert " stands for " in bounds.facts(number, shot)
    assert len(found) == 15
    assert {k for k, kind in found.items() if kind == bounds.OUTSIDE} == OFF
    assert {kind for k, kind in found.items() if k not in OFF} == {"exact"}
    assert bounds.OUTSIDE not in bounds.REPRODUCED

    shor = next(
        x for x in bounds.numbers("2208.05601", ["rounds, d = 3", "rule = Shor", "p = 0.01"])
    )
    assert bounds.rounded(shor) == (Fraction("3.235"), Fraction("3.245"))
    for end, out in (("3.235", False), ("3.2349", True), ("3.245", False), ("3.2451", True)):
        assert bounds.outside(shor, {"≥": Fraction(end), "≤": Fraction(end)}) == out
    assert not bounds.outside(shor, {"≥": Fraction(3), "≤": Fraction(4)})
    counted = made_up("pymatching", failures=10, shots=100)
    assert not bounds.outside(counted, {"≤": Fraction(1, 20)})
    assert bounds.outside(counted, {"≤": Fraction(1, 50)})


def test_no_other_number_is_outside():
    """If the rule finds another one, somebody looks at it before a page says so."""
    seen = {("Average number of rounds, d = 3", *x) for x in OFF}
    seen.add(("Average number of rounds, d = 5 to 9", "adaptive strong", 0.01))
    seen.add(("Pseudothresholds", None, None))  # of the Steane code: 1.4 % from the proved ends
    for paper in bounds.theorems.PAPERS:
        for x in bounds.read(paper)["points"]:
            if x["kind"] == bounds.OUTSIDE:
                assert (x["item"], *map(x["labels"].get, ("rule", "p"))) in seen, x["labels"]


def test_a_sample_of_a_rate_that_is_proved(monkeypatch):
    """Both ends agree in six digits. Then a published sample lies outside of them, and this alone says nothing."""
    monkeypatch.setattr(bounds.Number, "said", True)
    tenth = {"≥": Fraction(9999999, 10**8), "≤": Fraction(10000001, 10**8)}
    few, many = (made_up("pymatching", failures=k, shots=100, value=k / 100) for k in (7, 16))
    assert bounds.itself(tenth) == pytest.approx(0.1)
    assert bounds.itself({**tenth, "≤": Fraction(11, 100)}) is None
    assert bounds.itself({"≤": Fraction(1, 10)}) is None
    said = "a sample of the proved rate, within "
    assert bounds.where(few, tenth) == f"{said}one standard deviation"
    assert bounds.where(many, tenth) == f"{said}two standard deviations"
    assert bounds.facts(few, tenth) == (
        "exact: 1.00000e-01 for a shot; the paper's sample: 7 failures of 100, expected 10.0, "
        "probability of so few or fewer 0.21"
    )
    assert bounds.facts(many, tenth).endswith("probability of so many or more 0.04")
    monkeypatch.setattr(bounds.Number, "said", False)
    assert "16 failures of 100, a number of shots that we assume" in bounds.facts(many, tenth)
    # (3² + 6²)/9 = 5
    assert (
        bounds.together([(few, tenth), (many, tenth)])
        == "chi² = 5.0 for 2 samples, probability 0.082"
    )
    assert bounds.together([(few, tenth)]) == ""


def test_the_rate_itself_is_asked_for_first(monkeypatch):
    (number,) = bounds.numbers("2307.10147", ["basis = X", "h = 3", "w = 3"])
    circuit = number.circuit()
    ends = bounds.SEARCHES[bounds.SUM](circuit)
    assert bounds.itself(ends) == pytest.approx(3.521262e-4, rel=1e-6)
    monkeypatch.setattr(bounds, "search", lambda *_: {"ends": {k: str(x) for k, x in ends.items()}})
    assert bounds.asked(circuit, bounds.MATCHING) == (bounds.SUM,)
    assert bounds.asked(circuit, bounds.OTHER) == (rates.EVERY,)
    monkeypatch.setattr(bounds, "search", lambda *_: {"why": "too many detectors"})
    assert bounds.asked(circuit, bounds.MATCHING) == (rates.GIVEN, rates.BASIS)


def test_a_unit_that_python_computes_is_not_proved():
    (number, *_) = bounds.numbers("2502.07150", ["d = 3"])
    assert number.item.convert is not None
    assert bounds.layers(number, ["≥", "≤"])["rate"] == [bounds.MISSING, bounds.UNIT]


def test_numbers_that_need_no_decoder():
    """An average number of rounds is about the program alone. In the cultivation a shot counts only if no detector fires."""
    (rounds,) = bounds.numbers("2208.05601", ["Average", "d = 3", "rule = Shor", "p = 0.001"])
    (kept,) = bounds.numbers("2409.17595", ["states S and Z", "state = Z", "p = 0.001"])
    for number, why in ((rounds, bounds.NO_DECODER), (kept, bounds.NO_ALARM)):
        found = bounds.layers(number, [])
        assert found["decoder"] == [bounds.NEEDLESS, why]
        assert found["rate"][0] == bounds.MISSING
        assert found["program"][1].startswith(("Shor", "Cultivation"))
    # a threshold is no rate, but its experiment is a program
    (at, *_) = bounds.numbers("2208.05601", ["Pseudothresholds", "d = 3"])
    assert bounds.layers(at, [])["decoder"] == [bounds.MISSING, bounds.NO_PROGRAM]
    (more, *_) = bounds.numbers("2208.05601", ["Pseudothresholds", "d = 5"])
    assert bounds.layers(more, [])["code"] == [bounds.MISSING, bounds.NO_RATE]


def test_a_model_of_errors_becomes_a_circuit():
    model = stim.DetectorErrorModel("""
        error(0.125) D0 L0
        error(0.25) D0 D1 ^ D1 D2
        error(0.0625) D2 L1
    """)
    found = str(bounds.circuit_of(model).detector_error_model()).splitlines()
    errors = ["error(0.0625) D2 L1", "error(0.125) D0 L0", "error(0.25) D0 D2"]
    assert sorted(found) == ["detector D1", *errors]


def test_a_record_for_other_rules_does_not_count(monkeypatch):
    """Lean has accepted the program, but with rules that have changed since then."""
    (number,) = bounds.numbers("2307.10147", ["basis = X", "h = 3", "w = 3"])
    bounds._written.cache_clear()
    before = bounds.layers(number, [])
    monkeypatch.setattr(bounds, "_rules", lambda project, text: "other rules")
    bounds._written.cache_clear()
    after = bounds.layers(number, [])
    bounds._written.cache_clear()
    if before["code"][0] == bounds.PROVED:
        assert after["code"][0] == bounds.MISSING and "older rules" in after["code"][1]
    assert after["program"][0] == bounds.MISSING


def test_the_summary_for_the_page(monkeypatch, tmp_path):
    found = bounds.summary("2307.10147")
    done = found["reproduced"]  # each patch with a record
    assert len(found["rows"]) == done >= 2
    assert found["layers"] == dict.fromkeys(bounds.LAYERS, done)
    for one in found["rows"]:
        assert float(one["ends"][0]) <= float(one["ends"][1])
        assert len(one["theorems"]) == 2 and one["error"][0] < one["published"] < one["error"][1]
    text = bounds.told(found, 14)
    assert text.startswith(
        f"Reproduced by a proof: {done} of 14 numbers: {done} rates of the patches from 3 × 3 to 7 × 7 at p = 0.001. "
    )
    # both ends, and no proof yet that the circuit is that of the program
    layers = {k: ["missing" if k == "link" else "proved", ""] for k in bounds.LAYERS}
    points = [{"kind": bounds.KINDS[3], "layers": layers}]
    monkeypatch.setattr(bounds, "read", lambda paper: {"points": points})
    waits = bounds.waits(["2307.10147"])
    assert waits == f"each number with both ends waits for a proof {bounds.OPEN['link']}"
    text = bounds.told({**found, "reproduced": 0, "both": 1, "waits": waits}, 14)
    assert text.startswith(
        "Reproduced by a proof: 0 of 14 numbers. For the circuit, both ends of 1 are proved. Each number "
    )
    monkeypatch.undo()
    monkeypatch.setattr(bounds, "file_of", lambda paper: tmp_path / "none.json")
    nothing = bounds.summary("1905.06903")
    assert nothing["rows"] == [] and nothing["waits"] == "nobody has looked for a proof yet"
    assert bounds.told(nothing, 1).startswith(
        "Reproduced by a proof: 0 of 1 number. Nobody has looked for a proof yet. "
    )


def test_numbers_whose_decoder_nobody_can_write():
    """The papers say so themselves, and only of matching with correlations. Plain matching is public."""
    found = bounds.all_closed(map(bounds.load, ("2206.12780", "2312.08813")))
    assert found == {bounds.PRIVATE: 22 + 8}
    found = bounds.all_closed([bounds.load("2302.12292")])
    assert found == {bounds.PRIVATE: 11}  # and not the share of the shots that are kept
    found = bounds.summary("2206.12780")
    assert bounds.told(found, 22).endswith("All 22 numbers: the paper's decoder is not public.")
    # for d = 3, each syndrome is that of at most one error, and the number of rounds needs no decoder
    found = bounds.all_closed([bounds.load("2208.05601")])
    assert found == {bounds.UNSAID: 9 + 34 + 37 + 36}
    assert bounds.shut(found, 221) == [f"116 of the 221 numbers: {bounds.UNSAID}."]


def test_numbers_without_a_program_are_counted():
    """Nobody shall read "0 of N" as "only the last step is missing"."""
    study = bounds.load("2108.10457")
    assert 0 < bounds.bare(study) <= sum(1 for _ in bounds.numbers("2108.10457"))
    assert bounds.bare(bounds.load("2307.10147")) == 0
    # those that have one in their theorem do not count: each number is on one side only
    for paper in ("2408.00758", "2407.13826"):  # the second one has a program for each number
        found = bounds.summary(paper)
        assert 0 < found["reproduced"] and found["layers"]["program"] >= found["reproduced"]
        all_ = sum(1 for _ in bounds.numbers(paper))
        assert (paper == "2408.00758") <= found["bare"] <= all_ - found["layers"]["program"]
    assert all(
        bounds.written(bounds.load("2307.10147"), x) == "program"
        for x in bounds.load("2307.10147").items
    )
    # the script is written in Python, and the three theorems have programs in LogicalQ
    study = bounds.load("2305.00784")
    assert [bounds.written(study, x) == "program" for x in study.items] == [False]
    assert bounds.bare(study) == 0
    assert bounds.programless(1, 1).startswith("The number has no program in LogicalQ yet")
    found = bounds.summary("2108.10457")
    assert bounds.programless(found["bare"], 82) in bounds.told(found, 82)
