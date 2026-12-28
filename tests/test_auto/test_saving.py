"""Results in files: they come back as they were, whatever kind of result it is."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import stim

import scalerqec
from scalerqec import (
    Answer,
    Comparison,
    Curves,
    Diagnosis,
    SD6NoiseModel,
    Threshold,
    codes,
    compare,
    diagnose,
    logical_error_rate,
    more_than,
    sweep,
    threshold,
)
from scalerqec.rare.estimate import AtScale, Estimate, Share, plain, restored

METHODS = [
    "auto",
    "monte_carlo",
    "stratified",
    "importance",
    "splitting",
    "ladder",
    "min_weight",
]


def memory(d, p):
    return SD6NoiseModel(p).apply(codes.surface_code(d).memory(2))


@pytest.fixture(scope="module")
def results():
    """One result of every kind."""
    return {
        Answer: logical_error_rate(memory(3, 0.01), method="monte_carlo", seconds=1),
        Curves: sweep(memory, (2, 3), (0.01, 0.02), seconds=0.3, target=1e-6, rounds=lambda d: 2),
        Threshold: threshold(memory, (2, 3), (0.01, 0.02, 0.03, 0.04), shots=2000),
        Diagnosis: diagnose(memory(3, 0.01), postselect=[0], seconds=1),
        Comparison: compare(
            {"two": memory(2, 0.01), "three": memory(3, 0.01)}, per={"two": 2}, seconds=1
        ),
    }


KINDS = [Answer, Curves, Threshold, Diagnosis, Comparison]


@pytest.mark.parametrize("kind", KINDS)
def test_a_result_comes_back(results, kind, tmp_path):
    first = results[kind]
    file = first.save(tmp_path / "result.json")
    data = json.loads(file.read_text(encoding="utf-8"))
    assert data["version"] == scalerqec.__version__ and data["format"].startswith("scalerqec ")
    second = kind.load(str(file))
    assert type(second) is kind and str(second) == str(first)
    assert json.loads(json.dumps(second.to_dict())) == data
    assert json.loads(json.dumps(first.to_dict())) == data
    # and once more
    assert second.save(tmp_path / "again.json").read_text() == file.read_text()
    text = first.save(tmp_path / "result.txt")
    assert text.read_text(encoding="utf-8") == str(first) + "\n"
    if kind is not Answer:
        assert (
            second.save(tmp_path / "b.html").read_text(encoding="utf-8")
            == first.save(tmp_path / "a.html").read_text(encoding="utf-8")
            != ""
        )


@pytest.mark.parametrize("kind", KINDS)
def test_other_files_are_refused(results, kind, tmp_path):
    for other in set(KINDS) - {kind}:
        if {other, kind} == {Curves, Threshold}:
            continue  # both are points
        file = results[other].save(tmp_path / f"{other.__name__}.json")
        with pytest.raises(ValueError, match=f"{other.__name__}.json is no .*its format is 'scal"):
            kind.load(file)
    wrong = tmp_path / "wrong.json"
    for content in "no JSON", "[1, 2]", "3", '{"format": 3}', '{"format": "scalerqec answer 99"}':
        wrong.write_text(content)
        with pytest.raises(ValueError, match="wrong.json is no "):
            kind.load(wrong)
    wrong.write_bytes(b"\xff\xfe\x00")
    with pytest.raises(ValueError, match="wrong.json is no "):
        kind.load(wrong)
    with pytest.raises(FileNotFoundError):
        kind.load(tmp_path / "nowhere.json")
    with pytest.raises(ValueError, match=r"can be saved as .*\.txt, not as '.csv'"):
        results[kind].save(tmp_path / "a.csv")


def test_points_can_be_read_as_curves_and_as_a_threshold(results, tmp_path):
    curves, crossing = results[Curves], results[Threshold]
    a, b = curves.save(tmp_path / "a.json"), crossing.save(tmp_path / "b.json")
    assert Curves.load(b).points == crossing.points and Threshold.load(a).points == curves.points
    assert Threshold.load(a).unit == "round"


@pytest.mark.parametrize("method", METHODS)
def test_an_answer_is_complete(method, tmp_path):
    first = logical_error_rate(
        codes.surface_code(3).memory(3),
        noise=SD6NoiseModel(0.003),
        method=method,
        scales=(1, 0.5),
        rel_err=0.2,
        seconds=5,
    )
    second = Answer.load(first.save(tmp_path / "a.json"))
    assert first == second and second.kept == first.kept
    for scale in 1, 0.5:
        a, b = first.at(scale), second.at(scale)
        assert a == b and str(a) == str(b)
    with pytest.raises(ValueError, match="circuit"):
        second.diagnose()


def test_an_answer_with_post_selection_keeps_the_names(tmp_path):
    first = logical_error_rate(
        codes.surface_code(3).memory(3),
        noise=SD6NoiseModel(0.005),
        postselect=[3, more_than(4)],
        seconds=1,
    )
    second = Answer.load(first.save(tmp_path / "a.json"))
    assert first == second and isinstance(second.kept, Share) and second.postselect[0] == 3
    assert [str(x) for x in second.postselect] == [str(x) for x in first.postselect]
    with pytest.raises(ValueError, match="only the name of this condition"):
        second.postselect[1].function(np.zeros((1, 3), bool))


def test_a_damaged_answer(results, tmp_path):
    data = results[Answer].to_dict()
    del data["ler"]
    (tmp_path / "a.json").write_text(json.dumps(data))
    with pytest.raises(ValueError, match="a.json is damaged"):
        Answer.load(tmp_path / "a.json")


def test_values_survive_as_json():
    values = {
        "infinity": -math.inf,
        "share": Share(0.5, 0.4, math.inf),
        "warning": AtScale("only here"),
        "numbers": [1, 2.5, True, None, 1e-300],
        "array": [0.0, math.inf],
    }
    back = restored(json.loads(json.dumps(plain({**values, "array": np.array([0.0, math.inf])}))))
    assert back == values and type(back["warning"]) is AtScale
    assert (back["share"].low, back["share"].high) == (0.4, math.inf)
    assert math.isnan(restored(plain(math.nan)))
    assert plain(np.float64(0.5)) == 0.5 and plain(np.array([1, 2])) == [1, 2]
    assert plain((stim.Circuit("M 0"),)) == ["M 0"]


def test_a_loaded_diagnosis_answers_questions(results, tmp_path):
    first = results[Diagnosis]
    second = Diagnosis.load(first.save(tmp_path / "a.json"))
    for noise in 0.5, {"CX": 0.5}, {"CX": 0, "readout": 2}:
        a, b = first.what_if(noise), second.what_if(noise)
        # from a part of the shots
        assert abs(math.log(b.factor / a.factor)) < 4 * b.error and a.error <= b.error < 0.2
        assert b.kept == pytest.approx(a.kept, rel=0.02)
    assert second.places is None and second.footprint == first.footprint
    # they have arrays, so only the object itself is equal
    assert second == second != replace(second)
    assert second.can_fail == first.can_fail == 1


def test_a_loaded_comparison_answers_questions(results, tmp_path):
    first = results[Comparison]
    second = Comparison.load(first.save(tmp_path / "a.json"))
    assert second.ranking == first.ranking and second.findings == first.findings
    assert second.changes == first.changes
    assert second.per == {"two": 2, "three": 1}
    for name, change in first.what_if({"CX": 0.5}).items():
        assert second.what_if({"CX": 0.5})[name].ler == pytest.approx(change.ler, rel=0.1)
    assert second.ratio("two", "three") == pytest.approx(first.ratio("two", "three"), rel=1e-3)


def test_a_loaded_comparison_rounds_in_the_same_way(monkeypatch, tmp_path):
    """With 4 digits, 0.33497 is 0.335 in the file, and with 2 digits 0.33 became 0.34 after it."""
    monkeypatch.setattr("scalerqec.comparison.STRENGTHS", np.array([10 ** (-19 / 40), 10.0]))
    monkeypatch.setattr(Comparison, "_clearly", lambda *_: True)
    # so far above the crossing that "two" is the best on a slow machine, too
    noisy = {"two": memory(2, 0.02), "three": memory(3, 0.02)}
    first = compare(noisy, per={"two": 2}, seconds=2)
    second = Comparison.load(first.save(tmp_path / "a.json"))
    assert [*map(str, second.changes)] == [*map(str, first.changes)]
    assert "0.34 times" in "".join(map(str, first.changes))


def test_results_can_be_compared(results):
    """An `==` of dataclasses would compare the arrays in them, and an array has no truth value."""
    from scalerqec.rare import Experiment, cross_check, ladder

    circuit = memory(3, 0.02)
    e = Experiment(circuit)
    a, b, c = (ladder(e, seed=seed, rel_err=0.2) for seed in (1, 1, 2))
    assert a == b == replace(b, seconds=b.seconds + 1) and a != c and a != "a ladder"
    assert isinstance(a, Estimate)
    assert a in [c, b]
    one, two = (cross_check(e, ["exact", "ladder"], seconds=0.5, seed=seed) for seed in (1, 2))
    assert one == replace(one, estimates=dict(one.estimates)) and one != two
    for x in results.values():
        assert x in [3, x]


def test_codes_can_be_compared():
    a, b = codes.surface_code(3), codes.surface_code(3)
    assert a == b and hash(a) == hash(b) and {a: 1}[b] == 1
    assert a != codes.surface_code(5) and a != codes.toric_code(3) and a != 3
    assert a != a._replace(schedule=None) and a._replace(schedule=None) == b._replace(schedule=None)
    assert a._replace(positions=None) == b
