"""The functions behind the command line and the MCP server: right numbers, honest verdicts, and a
sentence for every wrong input.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import stim
from scipy.stats import beta

from scalerqec import (
    Curves,
    Diagnosis,
    SD6NoiseModel,
    SI1000NoiseModel,
    codes,
    diagnose,
    logical_error_rate,
    tasks,
)
from scalerqec.decoding import NAMES
from scalerqec.equivalence import Match
from scalerqec.tasks import _judged, _load, _scaled, _trust, _Variant
from tests.fair import covers

SMALL = dict(rounds=3, noise="SD6", p=0.002)
LEAKY = (
    "R 0\nLEAKAGE(0.01) 0\nX_ERROR(0.01) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\nDETECTOR rec[-1]"
)


def coins(a, b):
    """Fails if exactly one of two coins with these probabilities shows heads."""
    return f"R 0\nX_ERROR[a]({a}) 0\nX_ERROR[b]({b}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    return tmp_path_factory.mktemp("agents")


GOOD, BAD = 0.0057134, 0.00863  # their logical error rates: exact, and +- 0.00002


@pytest.fixture(scope="module")
def schedules(folder):
    """A surface code with a good and with a bad order of the gates."""
    code, swap = codes.surface_code(3), np.array([0, 1, 3, 2, 4])
    for name, schedule in ("good", code.schedule), ("bad", tuple(swap[s] for s in code.schedule)):
        SD6NoiseModel(0.002).apply(code.memory(3, schedule=schedule)).to_file(
            folder / f"{name}.stim"
        )
    return str(folder / "good.stim"), str(folder / "bad.stim")


@pytest.fixture(scope="module")
def bad(folder, schedules):
    """The summary of the diagnosis of the bad one, whose details are in a file."""
    return tasks.diagnose(
        schedules[1], seconds=6, save=str(folder / "bad.json"), page=str(folder / "bad.html")
    )


@pytest.fixture(scope="module")
def two(folder):
    """A comparison of two designs with their diagnoses."""
    return tasks.compare(
        [
            {"name": "left", "source": coins(0.01, 0.002)},
            {"name": "right", "source": coins(0.003, 0.006)},
        ],
        seconds=6,
        save=str(folder / "two.json"),
        page=str(folder / "two.html"),
    )


# The source of a circuit


def test_every_kind_of_source_is_the_same_experiment(folder):
    code = codes.surface_code(3)
    noisy = SD6NoiseModel(0.002).apply(code.memory(3))
    noisy.to_file(folder / "a.stim")
    noisy.detector_error_model().to_file(folder / "a.dem")
    (folder / "a.py").write_text("from scalerqec import codes\ncodes.surface_code(3).memory(3)")
    values = [
        tasks.ler(source, **more)["ler"]
        for source, more in [
            ("surface_code(3)", SMALL),
            ("surface_code(3).memory(3)", {"noise": "SD6", "p": 0.002}),
            (str(folder / "a.stim"), {}),
            (str(folder / "a.stim"), {"noise": "SD6", "p": 0.002}),
            (str(folder / "a.dem"), {}),
            (str(noisy), {}),
            (str(folder / "a.py"), {"noise": "SD6", "p": 0.002}),
        ]
    ]
    # it is exact, but Stim writes error models with six digits
    assert values == pytest.approx([0.005713] * 7, rel=0.002)


def test_the_facts_about_a_source(folder):
    program = (
        "p = Program()\na = p.block(surface_code(3), '0', "
        "name='memory')\np.idle(2)\np.postselect('detectors')\np.idle(2)\np.measure(a, 'Z')"
    )
    case = _load(program, noise="SD6", p=0.001, postselect=[5])
    assert (
        case.facts["source"] == " ".join(program.split())
        and list(case.blocks) == ["memory"]
        and case.rounds is None
    )
    # those of the program, and one more
    assert (
        set(range(4)) < {*case.options["postselect"]} and case.options["postselect"].count(5) == 1
    )
    assert _load(program + "\nq = 1" * 40, noise="SD6", p=0.001).facts["source"] == "a program"
    assert _load(coins(0.1, 0.1)).facts == {
        "source": "a circuit as text",
        "rounds": None,
        "common_readout": None,
        "qubits": 1,
        "detectors": 0,
        "observables": 1,
    }
    assert _load(LEAKY).facts["detectors"] == 1
    assert (
        _load("surface_code(5)", 5, noise="SD6", p=0.1, decoder="separate_xz")
        .options["decoder"]
        .__name__
        == "SeparateXZ"
    )


def test_magic_states(folder):
    answer = tasks.ler("p = Program()\ncultivate(p, (3,))", noise="SD6", p=0.001, seconds=20)
    # On a busy machine the time may not be enough for the sum over sectors. Then it is plain Monte
    # Carlo, and only the interval is right.
    assert covers(answer, 1.8148e-6, times=3) and answer["kept"] == pytest.approx(0.7217, abs=0.003)
    json.dumps(answer)
    with pytest.raises(ValueError, match="is a T state"):
        tasks.ler("p = Program()\ncultivate(p, (3,), postselect=False)", noise="SD6", p=0.001)
    # Conditions on the decoder are text in all that goes into a file.
    program = (
        "p = Program()\na = p.block(surface_code(3), "
        "'0')\np.idle(3)\np.postselect(gap_below(10))\np.measure(a, 'Z')"
    )
    told = tasks.diagnose(program, noise="SD6", p=0.005, seconds=5, save=str(folder / "gap.json"))
    assert "gap_below(10" in json.dumps(told) + (folder / "gap.json").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("source", "more", "said"),
    [
        ("", {}, "say what to simulate"),
        (3, {}, "say what to simulate"),
        ("surface_code(3)", {"rounds": 3}, "no noise: give a noise model"),
        ("surface_code(3)", {"noise": "SD6", "p": 0.1}, "needs a number of rounds"),
        ("surface_code(3)", {"rounds": 3, "p": 0.001}, "p needs a noise model"),
        ("surface_code(3)", {"rounds": 3, "noise": "SD6"}, "needs a strength"),
        ("surface_code(3)", {"rounds": 3, "noise": "SI1000(p, p_meas=p)"}, "needs a strength"),
        ("surface_code(3)", {**SMALL, "decoder": "magic"}, "unknown decoder 'magic'"),
        ("nowhere.stim", {}, "there is no file"),
        ("nowhere.py", {}, "there is no file"),
        (coins(0.1, 0.1), {"rounds": 3}, "a circuit is complete already"),
        ("H 0\nNOT_A_GATE 1", {}, "NOT_A_GATE"),
        (LEAKY, {"noise": "SD6", "p": 0.1}, "a noise model needs a circuit that Stim can read"),
        ("surface_code(3", SMALL, "cannot read"),
    ],
)
def test_a_wrong_source_gets_a_sentence(source, more, said):
    with pytest.raises((ValueError, OSError), match=said):
        tasks.ler(source, **more)
    result = tasks.attempt("ler", {"source": source, **more})
    assert (
        said in result["error"]
        and "\n" not in result["error"]
        and result["too_little_time"] is False
    )


# Circuits that decide

# Again until the first check passes. Two errors in the last turn are a failure, or one that the
# first check does not see: X_ERROR(0.1) on qubit 0, flips of the results with 0.02 and 0.05.
AGAIN = """
QUBIT_COORDS(9) 9
LET bad = 1
WHILE bad MAX 30 THEN DISCARD {
    COUNT turns
    R 0 1
    X_ERROR(0.1) 0
    CX 0 1
    bad = M(0.02) 1
}
M(0.05) 0
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def again(p=0.1, seen=0.02, last=0.05):
    good, hidden = (1 - p) * (1 - seen), p * seen
    return (good * last + hidden * (1 - last)) / (good + hidden), 1 / (good + hidden)


# with half as many faults, which is not half the probability
HALF = again(*(-np.expm1(np.log1p(-2 * q) / 2) / 2 for q in (0.1, 0.02, 0.05)))[0]


def test_a_circuit_with_decisions(folder):
    ler, turns = again()
    (folder / "again.txt").write_text(AGAIN)
    for source in AGAIN, str(folder / "again.txt"):
        found = tasks.ler(source, seconds=100)  # the sum needs little of it
        assert found["method"] == "exact" and found["ler"] == pytest.approx(ler, rel=1e-3)
        assert found["program"]["counts"]["turns"] == pytest.approx(turns, rel=1e-3)
        assert found["program"]["ends"]["wrong"] == pytest.approx(ler, rel=1e-3)
        about = found["experiment"]
        assert (about["qubits"], about["detectors"], about["observables"]) == (2, None, None)
        assert found["kept"] is None  # no shot needs 30 turns
        json.dumps(found, allow_nan=False)
    found = tasks.ler(AGAIN, seconds=5, scales=[1, 0.5])
    assert covers(found, ler) and covers(found["scales"][1], HALF)
    stronger = tasks.ler(AGAIN, noise="NoiseModel(p)", p=0.01, seconds=5)
    assert stronger["experiment"]["noise"].endswith("INSTEAD of the noise in the program")


def test_the_diagnosis_of_a_circuit_with_decisions(folder):
    file, page = str(folder / "program.json"), folder / "program.html"
    found = tasks.diagnose(AGAIN, seconds=10, save=file, page=str(page))
    assert found["ler"] == pytest.approx(again()[0], rel=0.15) and page.stat().st_size > 10_000
    assert found["lines"][0]["name"] == "11-12" and "observables" not in found
    assert [d["name"] for d in found["decisions"]] == ["4"]
    assert found["ends"] == {"an observable is wrong at the end": 1.0} and "mistakes" not in found
    assert found["experiment"]["qubits"] == 2 and found["trust"] == "good"
    json.dumps(found, allow_nan=False)
    assert tasks.report(file)["findings"] == found["findings"]
    for section, rows in found["sections"].items():
        assert tasks.report(file, section=section)["total"] == rows > 0
    assert {"lines", "decisions", "ways", "ends"} < found["sections"].keys()
    assert tasks.report(file, section="steps")["total"] == 0
    ways = tasks.report(file, section="ways")["rows"]
    assert ways[0]["answers"][0] in (["4", 0], ["4", 1])
    # the rates of the faults are not those of the shots, so what-if needs all that a shot passed
    kinds = [part["name"] for part in found["budget"]]
    for half in dict.fromkeys(kinds, 0.5), {"noise": 0.5}:
        said = tasks.report(file, what_if=half)
        assert said["ler"] == pytest.approx(HALF, rel=4 * said["rel_err"] + 0.01)
    with pytest.raises(ValueError, match="no noise with the name 'XY'"):
        tasks.report(file, what_if={"XY": 1})


def test_circuits_with_decisions_are_compared():
    once = AGAIN.replace("MAX 30", "MAX 1")
    worse = AGAIN.replace("0.05", "0.2")
    found = tasks.compare(
        [
            {"name": "again", "source": AGAIN},
            {"name": "once", "source": once},
            {"name": "worse", "source": worse},
            {"name": "circuit", "source": coins(0.3, 0.1)},
        ],
        rounds=3,
        seconds=8,
    )
    assert {*found["candidates"]} == {"again", "once"} and found["per"] == "shot"
    kept = {v["name"]: v["kept"] for v in found["variants"]}
    assert kept["once"] == pytest.approx(1 / again()[1], rel=1e-3) and kept["circuit"] is None
    assert any("different numbers of qubits: again: 2" in note for note in found["notes"])


@pytest.mark.parametrize(
    ("task", "more", "said"),
    [
        ("check", {}, "decides with IF or WHILE"),
        ("circuit", {}, "decides with IF or WHILE"),
        ("ler", {"rounds": 3}, "a circuit is complete already"),
        ("diagnose", {"postselect": [0]}, "says itself which shots do not count"),
        ("ler", {"source": AGAIN.replace("MAX 30", "")}, "line 4"),
        ("ler", {"source": "x = M 0\nFAIL IF x"}, "contains no noise"),
        (
            "compare",
            {"variants": [{}, {"noise": "SD6", "p": 0.01}], "why": True, "seconds": 2},
            "diagnose each of the programs",
        ),
    ],
)
def test_what_circuits_with_decisions_cannot(task, more, said):
    assert said in tasks.attempt(task, {"source": AGAIN, **more})["error"]


# The logical error rate


def test_ler_tells_how_far_to_trust_it():
    result = tasks.ler(coins(0.1, 0.2), scales=[1, 0.5], below=0.3)
    assert (
        result["ler"] == pytest.approx(0.26)
        and result["trust"] == "good"
        and result["method"] == "exact"
        and result["kept"] is None
        and "per_round" not in result
    )
    assert result["below"] == {"limit": 0.3, "holds": True} and result["scales"][1][
        "ler"
    ] == pytest.approx(0.1536, rel=0.001)
    assert (
        "yes, measured below 0.3 (95 %)" in result["text"]
        and "at 0.5 times the noise" in result["text"]
    )
    assert tasks.ler(coins(0.1, 0.2), below=0.2)["below"]["holds"] is False
    rounds = tasks.ler("surface_code(3)", **SMALL)
    assert (
        rounds["per_round"] == pytest.approx(rounds["ler"] / 3, rel=0.01)
        and rounds["experiment"]["rounds"] == 3
        and "per round" in rounds["text"]
    )
    for every in "detectors", ["detectors"]:
        assert tasks._load(
            "surface_code(3)", rounds=3, noise="SD6", p=0.001, postselect=every
        ).options["postselect"] == ("detectors",)
    chosen = tasks.ler("surface_code(3)", postselect=[*range(17)], **SMALL)
    assert (
        chosen["experiment"]["postselect"][-1] == "and 7 more"
        and 0.5 < chosen["kept"] < 1
        and chosen["ler"] < 0.001
    )
    for wrong in 0, 1, -3:
        with pytest.raises(ValueError, match="below must be a logical error rate"):
            tasks.ler("surface_code(3)", below=wrong, **SMALL)


def test_a_limit_can_be_undecided(clock):
    result = tasks.ler(
        "surface_code(3)", method="monte_carlo", seconds=3, rel_err=0.2, below=0.0057, **SMALL
    )
    assert result["below"]["holds"] is None and "not decided" in result["text"]


def test_trust():
    a = logical_error_rate(stim.Circuit(coins(0.1, 0.2)))
    assert (
        _trust(a) == "good"
        and _trust(replace(a, ler=0.0, high=0.0)) == "good"
        and _trust(replace(a, ler=0.0, high=1e-9)) == "upper limit only"
    )
    assert _trust(replace(a, ler=0.1, std_err=0.05)) == "rough"
    assert _trust(replace(a, checks=(type("Check", (), {"passed": False})(),))) == "check failed"


def test_rates_per_round_and_observable():
    case = _load("bicycle_code('[[72,12,6]]')", 6, noise="SD6", p=0.001)
    one = 0.01  # each of 12 observables is flipped in every round with this probability
    shot = 1 - (1 - (1 - (1 - 2 * one) ** 6) / 2) ** 12
    assert (
        _scaled(shot, case, "shot") == shot
        and _scaled(shot, case, "observable") == pytest.approx(one)
        and _scaled(shot, case, "round") == pytest.approx(1 - (1 - one) ** 12)
    )
    # an observable that discards the shot cannot make it fail
    case.options["postselect"] = ("L0", "L11", 3)
    shot = 1 - (1 - (1 - (1 - 2 * one) ** 6) / 2) ** 10
    assert _scaled(shot, case, "observable") == pytest.approx(one)
    assert _scaled(shot, case, "round") == pytest.approx(1 - (1 - one) ** 10)


def test_all_ways_to_a_rate_per_round_agree(folder):
    """A toric code has two logical qubits, and at this noise most shots fail.

    A wrong number of rounds or of qubits would give 1/8 or 1/2 of the rate. A slow computer has few
    shots in this time, and near 1/2 their errors grow when the rate per round is calculated.
    """
    ask = dict(noise="SD6", rounds=8, seconds=2)
    one = tasks.ler("toric_code(3)", p=0.012, **ask)
    assert 0.3 < one["ler"] < 0.7
    ask["rounds"] = "8"
    many = tasks.sweep("toric_code(d)", sizes=[3], ps=[0.012], rel_err=0.02, **ask)
    assert many["points"][0]["ler"] == pytest.approx(one["per_round"], rel=0.4)
    save = str(folder / "toric.json")
    both = tasks.compare(
        [{"name": "a"}, {"name": "b", "rounds": 7}],
        source="toric_code(3)",
        noise="SD6",
        p=0.012,
        rounds=8,
        per="round",
        seconds=4,
        save=save,
    )
    assert both["variants"][0]["compared"] == pytest.approx(one["per_round"], rel=0.4)
    same = tasks.report(save, what_if={"noise": 1})
    for row, now in zip(tasks.report(save)["designs"], same["designs"]):
        assert now["ler"] == pytest.approx(row["ler"], rel=1e-3)
        assert row["ler"] == pytest.approx(one["per_round"], rel=0.4)


# Diagnoses


def test_the_summary_of_a_diagnosis_is_small_and_true(bad, folder):
    assert bad["format"] == "scalerqec diagnosis summary 1" and len(json.dumps(bad)) < 8000
    assert (
        covers(bad, BAD)
        and bad["budget"][0]["name"] == "CX"
        and bad["budget"][0]["factor_if_halved"] < 1 < bad["budget"][0]["factor_if_doubled"]
    )
    assert (
        any("One fault alone can cause" in x for x in bad["findings"])
        and bad["sizes"]["1"] > 0.2
        and bad["trust"] == "good"
    )
    assert (
        sum(row["share"] for row in bad["budget"]) == pytest.approx(1, abs=0.01)
        and bad["sections"]["checks"] == 8
    )
    assert (
        "<html" in (folder / "bad.html").read_text(encoding="utf-8")[:300]
        and bad["page"].endswith("bad.html")
        and "page: " in bad["text"]
    )
    for number in [row["rate"] for row in bad["steps"]] + [row["power"] for row in bad["qubits"]]:
        assert number == float(f"{number:.4g}")


def test_the_order_of_the_gates_shows_what_is_wrong(bad):
    """The logical X operator is a row.

    In the bad schedule, the last two qubits of every X check of four are in one row, and those of
    every Z check in one column.
    """
    rows = tasks.report(bad["report"], section="checks", limit=20)["rows"]
    assert len(rows) == 8 and [row["power"] for row in rows] == sorted(
        (row["power"] for row in rows), reverse=True
    )
    for row in rows:
        if len(row["order"]) == 4:
            (x1, y1), (x2, y2) = row["at"][2:]
            assert (y1 == y2) if row["role"] == "X check" else (x1 == x2)


def test_a_report_reads_a_file_without_sampling(bad, monkeypatch):
    monkeypatch.setattr(tasks._diagnosis, "diagnose", None)
    file = bad["report"]
    again = tasks.report(file)
    assert {key: again[key] for key in ("ler", "findings", "budget", "patterns", "steps")} == {
        key: bad[key] for key in ("ler", "findings", "budget", "patterns", "steps")
    }
    assert "* " in again["text"] and "sections: " in again["text"]
    for section in tasks.SECTIONS:
        result = tasks.report(file, section=section, limit=2)
        assert (
            len(result["rows"]) == min(2, result["total"])
            and result["total"] == bad["sections"].get(section, 0)
            and result["text"].startswith(section)
        )
    assert (
        tasks.report(file, section="qubits", first=1, limit=1)["rows"]
        == tasks.report(file, section="qubits", limit=2)["rows"][1:]
    )
    json.dumps(tasks.report(file, section="patterns", limit=50))


def test_what_if_from_a_file_is_that_of_python(folder):
    circuit = SD6NoiseModel(0.004).apply(codes.surface_code(3).memory(3))
    for postselect in (), (0, 1, 2, 3):
        found = diagnose(circuit, postselect=postselect, seconds=4)
        assert isinstance(found, Diagnosis)
        file = str(found.save(folder / "own.json"))
        for change in {"CX": 0.5}, {"CX": 0, "idle": 2}, {"readout": 1}:
            mine, wanted = tasks.report(file, what_if=change), found.what_if(change)
            assert mine["factor"] == pytest.approx(
                wanted.factor, rel=5 * mine["factor_rel_err"] + 0.001
            ) and mine["ler"] / mine["factor"] == pytest.approx(found.answer.ler, rel=0.001)
            # the file has only a part of the sample
            assert wanted.error - 1e-6 <= mine["factor_rel_err"] < 0.1
            assert mine["reliable"] is wanted.reliable
            # the error of the logical error rate itself is in its interval, and beside it
            assert mine["rel_err"] >= max(mine["factor_rel_err"], 0.9 * found.answer.rel_err)
            for end in "low", "high":
                assert mine[end] == pytest.approx(
                    getattr(wanted, end), rel=5 * mine["factor_rel_err"]
                )
            assert mine["kept"] == (
                None if wanted.kept is None else pytest.approx(wanted.kept, rel=0.01)
            )
        half = tasks.report(file, what_if={"noise": 0.5})
        assert half["factor"] == pytest.approx(
            found.what_if(0.5).factor, rel=5 * half["factor_rel_err"]
        )
        assert "not reliable" in tasks.report(file, what_if={"noise": 40})["text"]
        assert tasks.report(file, section="checks")["total"] == 0  # only the tasks add this section
        assert ("keeps" in tasks.report(file, what_if={"CX": 0.5})["text"]) is bool(postselect)


@pytest.mark.parametrize(
    ("more", "said"),
    [
        ({"section": "nothing"}, "unknown section"),
        ({"what_if": {"XY": 1}}, "no noise with the name 'XY'"),
        ({"what_if": {"CX": -1}}, "not negative"),
        ({"design": "a"}, "only one design"),
    ],
)
def test_wrong_questions_to_a_report(bad, more, said):
    with pytest.raises(ValueError, match=said):
        tasks.report(bad["report"], **more)


def test_a_file_that_is_no_report(folder):
    for text in "{}", "[1]", "not json", '{"format": 3}', '{"format": "scalerqec curves 1"}':
        (folder / "wrong.json").write_text(text)
        with pytest.raises(ValueError, match="is no saved diagnosis"):
            tasks.report(str(folder / "wrong.json"))
    with pytest.raises(OSError):
        tasks.report(str(folder / "nowhere.json"))


def test_the_names_of_files_are_checked_before_the_work(folder, monkeypatch):
    monkeypatch.setattr(tasks, "_load", None)
    for task, more in (tasks.diagnose, {}), (tasks.compare, {}):
        with pytest.raises(ValueError, match="must end in .json"):
            task("x" if task is tasks.diagnose else [{}, {}], save="a.txt", **more)
        with pytest.raises(FileNotFoundError, match="there is no folder"):
            task(
                "x" if task is tasks.diagnose else [{}, {}],
                page=str(folder / "no" / "a.html"),
                **more,
            )


def test_warnings_reach_the_answer(folder):
    result = tasks.diagnose("surface_code(3)", rounds=3, noise="SI1000", p=0.004, seconds=3)
    assert (
        any("common_readout" in x for x in result["warnings"])
        and result["report"] is None
        and "page" not in result
    )


def test_all_ancillas_can_be_measured_together(folder):
    """What SI1000 needs is an option of every task that builds a circuit from a code."""
    noise = dict(noise="SI1000", p=0.002)
    wanted = SI1000NoiseModel(0.002).apply(codes.surface_code(3).memory(3, common_readout=True))
    text = tasks.circuit("surface_code(3)", rounds=3, common_readout=True, **noise)["circuit"]
    assert stim.Circuit(text) == wanted
    both = [
        tasks.ler("surface_code(3)", rounds=3, common_readout=x, seconds=5, **noise)
        for x in (True, False)
    ]
    assert both[0]["ler"] < 0.6 * both[1]["ler"]
    assert both[0]["experiment"]["common_readout"] is True and not both[0]["warnings"]
    assert "--common-readout" in " ".join(both[1]["warnings"])
    told = tasks.check("surface_code(3)", rounds=3, common_readout=True, **noise)
    assert told["ok"] and not any("common_readout" in x for x in told["notes"])
    told = tasks.diagnose("surface_code(3)", rounds=3, common_readout=True, seconds=4, **noise)
    assert not told["warnings"]
    ask = dict(sizes=[3, 5], common_readout=True, noise="SI1000")
    found = tasks.sweep("surface_code(d)", ps=[0.002], seconds=5, **ask)
    assert found["points"][0]["ler"] < 0.6 * both[1]["per_round"]
    found = tasks.threshold("surface_code(d)", ps=[0.002, 0.003, 0.004], shots=2000, **ask)
    assert found["points"][0]["ler"] < 0.6 * both[1]["ler"]


def test_only_codes_can_be_measured_together(folder):
    for source, inside in (
        ("surface_code(3).memory(3)", r"memory\(5, common_readout=True\)"),
        ("p = Program()\na = p.block(surface_code(3))\np.idle(2)", r"Program\(common_readout=True"),
        (coins(0.1, 0.1), "is complete already"),
    ):
        with pytest.raises(ValueError, match=inside):
            tasks.circuit(source, common_readout=True)
    variants = [
        {"source": "surface_code(3)", "name": "together"},
        {"source": "surface_code(3)", "common_readout": False, "name": "apart"},
        {"source": "surface_code(3).memory(3)", "name": "text"},
    ]
    result = tasks.compare(
        variants, rounds=3, common_readout=True, noise="SI1000", p=0.004, seconds=6
    )
    assert result["best"] == "together"
    assert "common_readout is for codes: text stays as written." in result["notes"]
    with pytest.raises(ValueError, match="^text: .* write common_readout into the expression"):
        tasks.compare([variants[0], {**variants[2], "common_readout": True}], **SMALL)


def test_a_warning_is_told_with_the_variants_that_it_is_about():
    result = tasks.compare(
        [{"noise": "SI1000", "name": "waits"}, {"name": "usual"}],
        source="surface_code(3)",
        seconds=4,
        **SMALL,
    )
    assert "warning for waits: Qubits have gates" in result["text"] and any(
        "common_readout" in x for x in result["variants"][0]["warnings"]
    )


# Comparisons


def test_compare_finds_the_better_circuit(schedules):
    result = tasks.compare([{"source": schedules[0]}, {"source": schedules[1]}], seconds=8)
    assert (result["best"], result["significant"], result["candidates"], result["per"]) == (
        "good.stim",
        True,
        ["good.stim"],
        "shot",
    )
    assert (
        "good.stim is better" in result["verdict"]
        and covers(result["pairs"][0], BAD / GOOD)
        and "reasons" not in result
    )


def test_compare_does_not_invent_a_difference(schedules):
    # One in 20 comparisons may claim a difference by chance, so this can happen here, too: once,
    # but not with three seeds.
    for seed in (3, 13, 23):
        result = tasks.compare(
            [{"source": schedules[1]}, {}, {"name": "third"}], seconds=9, rel_err=0.05, seed=seed
        )
        if len(result["candidates"]) == 3:
            break
    assert (
        result["best"] is None
        and len(result["candidates"]) == 3
        and "The measurements do not tell" in result["verdict"]
    )
    assert [v["name"] for v in result["variants"]] == [
        "bad.stim",
        "the same again",
        "third",
    ] and any("are the same circuit" in x for x in result["notes"])


def answers(rng, rates, shots):
    """What Monte Carlo with so many shots gives for circuits with these rates."""
    base, case = logical_error_rate(stim.Circuit(coins(0.1, 0.2))), _load(coins(0.1, 0.2))
    found = []
    for number, p in enumerate(rates):
        k = int(rng.binomial(shots, p))
        low, high = (
            float(beta.ppf(0.025, k, shots - k + 1)) if k else 0.0,
            float(beta.ppf(0.975, k + 1, shots - k)),
        )
        v = _Variant(
            f"v{number}",
            case,
            replace(
                base,
                ler=k / shots,
                low=low,
                high=high,
                std_err=k**0.5 / shots if k else np.inf,
                seconds=10.0,
            ),
        )
        v.seen = v.answer
        found.append(v)
    return found


@pytest.mark.parametrize("many", [2, 5])
def test_false_claims_are_rare_however_many_variants_there_are(many):
    rng = np.random.default_rng(1)
    claims = sum(
        any(
            p["significant"]
            for p in _judged(answers(rng, [0.01] * many, 10_000), "shot", 0)["pairs"]
        )
        for _ in range(300)
    )
    assert claims <= 26  # 15 are allowed on average, and more than 26 in one of 200 tests


def test_a_true_difference_is_found_and_the_interval_is_right():
    rng, found, inside = np.random.default_rng(2), 0, 0
    for _ in range(100):
        result = _judged(answers(rng, [0.01, 0.014, 0.05], 10_000), "shot", 0)
        found += result["best"] == "v0"
        pair = next(p for p in result["pairs"] if {p["better"], p["worse"]} == {"v0", "v1"})
        inside += pair["better"] == "v0" and pair["low"] < 1.4 < pair["high"]
    # the limit for three variants needs 2.4 standard errors, and there are 2.6
    assert found > 25 and inside >= 95


def test_the_words_of_a_verdict():
    rng = np.random.default_rng(5)
    a, b = answers(rng, [0.01, 0.0105], 10_000)
    said = _judged([replaced(a, 100, 10_000), replaced(b, 103, 10_000)], "shot", 0)["verdict"]
    assert "too small for this kind of test" in said
    said = _judged([replaced(a, 100, 10_000), replaced(b, 120, 10_000)], "shot", 0)["verdict"]
    assert "which can be chance" in said and "would show it" in said
    result = _judged([replaced(a, 0, 1000), replaced(b, 2, 1000)], "shot", 0)
    assert (
        "No failure was seen in some of them" in result["verdict"]
        and result["pairs"][0]["factor"] is None
        and any("Little is known about" in x for x in result["notes"])
    )
    result = _judged([replaced(a, 0, 10_000), replaced(b, 90, 10_000)], "shot", 0)
    assert result["best"] == "v0" and "is clearly lower than" in result["verdict"]
    failed = replaced(a, 100, 10_000)
    failed.answer = replace(failed.answer, checks=(type("Check", (), {"passed": False})(),))
    assert any("do not build on this" in x for x in _judged([failed, b], "shot", 0)["notes"])


def test_a_difference_is_not_denied_because_the_best_one_is_uncertain():
    a, b, c, d = answers(np.random.default_rng(5), [0.01] * 4, 10_000)
    found = [
        replaced(c, 900, 10_000),
        replaced(a, 0, 20),
        replaced(b, 300, 10_000),
        replaced(d, 1200, 10_000),
    ]
    result = _judged(found, "shot", 0)
    assert result["candidates"] == ["v0", "v1"] and result["best"] is None
    assert result["verdict"].startswith("The measurements do not tell v0 and v1 apart.")
    assert "v2, v3 are worse than v1." in result["verdict"]
    result = _judged(found[:3], "shot", 0)
    assert result["candidates"] == ["v0", "v1"] and "v2 is worse than v1." in result["verdict"]


def replaced(v, k, shots):
    low, high = (
        float(beta.ppf(0.025, k, shots - k + 1)) if k else 0.0,
        float(beta.ppf(0.975, k + 1, shots - k)),
    )
    new = _Variant(
        v.name,
        v.case,
        replace(
            v.answer,
            ler=k / shots,
            low=low,
            high=high,
            std_err=k**0.5 / shots if k else np.inf,
            seconds=10.0,
        ),
    )
    new.seen = new.answer
    return new


def test_different_codes_are_compared_per_round_and_observable():
    result = tasks.compare(
        [{"source": "surface_code(3)"}, {"source": "toric_code(3)", "rounds": 4}],
        seconds=10,
        **SMALL,
    )
    assert (
        result["per"] == "observable"
        and "per round and observable" in result["verdict"]
        and any("different numbers of qubits" in x for x in result["notes"])
    )
    assert result["variants"][0]["compared"] == result["variants"][0]["per_round_per_observable"]
    result = tasks.compare(
        [{"source": "surface_code(3)"}, {"source": "toric_code(3)"}], seconds=6, per="shot", **SMALL
    )
    assert any("does not compare them fairly" in x for x in result["notes"])


def test_common_rounds_are_for_the_variants_that_are_codes():
    result = tasks.compare(
        [
            {"source": "surface_code(3)"},
            {"source": "surface_code(3).memory(3, common_readout=True)", "name": "together"},
            {"postselect": [0, 1]},
        ],
        seconds=9,
        **SMALL,
    )
    assert (
        [v["experiment"]["rounds"] for v in result["variants"]] == [3, 3, 3]
        and any("Post-selection discards shots" in x for x in result["notes"])
        and "keeps" in result["text"]
    )


@pytest.mark.parametrize(
    ("variants", "more", "said"),
    [
        ([{}], {}, "needs 2 to 20 variants"),
        ([{}] * 21, {}, "needs 2 to 20 variants"),
        ([{"source": "surface_code(3)"}, {"color": 1}], SMALL, "unknown setting 'color'"),
        (
            [{"source": "surface_code(3)"}, {"decoder": "magic", "name": "M"}],
            SMALL,
            "^M: unknown decoder",
        ),
        (
            [{"source": "surface_code(3)"}, {"p": 0.1}],
            {**SMALL, "per": "day"},
            "per must be one of",
        ),
        (
            [{"source": coins(0.1, 0.1)}, {"source": coins(0.1, 0.2)}],
            {"per": "round"},
            "needs variants that are given as a code",
        ),
        ([{}, {}], {}, "say what to simulate"),
        (
            [{"source": "surface_code(3)"}, {"source": "surface_code(3).memory(3)", "rounds": 3}],
            SMALL,
            "is a complete circuit already",
        ),
    ],
)
def test_wrong_comparisons(variants, more, said):
    with pytest.raises(ValueError, match=said):
        tasks.compare(variants, **more)


def test_compare_can_say_why(two, folder):
    """The rates are a (1 - b) + b (1 - a): 0.012 and 0.009, so more of b helps the left one."""
    assert (
        two["best"] == "right"
        and two["significant"]
        and two["reasons"]
        and {x["noise"] for x in two["changes"]} == {"a", "b"}
        and {x["best"] for x in two["changes"]} == {"left"}
    )
    assert [row["name"] for row in two["budgets"]] == ["right", "left"] and two["budgets"][1][
        "shares"
    ]["a"] == pytest.approx(0.83, abs=0.04)
    assert (
        "<html" in (folder / "two.html").read_text(encoding="utf-8")[:300]
        and "report: " in two["text"]
    )


def test_the_report_of_a_comparison(two):
    file = two["report"]
    summary = tasks.report(file)
    assert (
        summary["format"] == "scalerqec comparison summary 1"
        and summary["findings"][0] == two["verdict"]
        and [row["name"] for row in summary["designs"]] == ["right", "left"]
    )
    both = tasks.report(file, what_if={"a": 0.5, "b": 2})
    ler = {row["name"]: row["ler"] for row in both["designs"]}
    assert (
        ler["left"] == pytest.approx(0.009, rel=0.15)
        and ler["right"] == pytest.approx(0.0135, rel=0.15)
        and "left: " in both["text"]
    )
    assert tasks.report(file, what_if={"noise": 2})["designs"][0]["factor"] == pytest.approx(
        2, rel=0.05
    )
    left = tasks.report(file, design="left", section="budget")
    assert left["rows"][0]["name"] == "a" and tasks.report(file, design="left", what_if={"a": 0})[
        "factor"
    ] == pytest.approx(1 / 6, abs=0.03)
    for more, said in (
        ({"design": "up"}, "there are right, left"),
        ({"section": "budget"}, "say which design: right, left"),
        ({"what_if": {"c": 1}}, "no design has noise with the name 'c'"),
    ):
        with pytest.raises(ValueError, match=said):
            tasks.report(file, **more)


# Families


def test_sweep_and_the_size_for_a_target(folder):
    save, page = str(folder / "sweep.json"), str(folder / "sweep.html")
    ask = dict(sizes=[1, 3], ps=[0.02, 0.3], target=1e-6, save=save, page=page, seconds=20)
    result = tasks.sweep("toric_code(2 * d + 1).code_capacity(f'X_ERROR({p})', basis='Z')", **ask)
    assert (
        result["format"] == "scalerqec curves 1"
        and result["unit"] == "shot"
        and len(result["points"]) == 4
        and result["threshold"] is None
        and result["findings"]
    )
    good, noisy = result["needed"]
    assert (
        good["size"] > 3
        and good["extrapolated"]
        and good["reason"] is None
        and noisy["size"] is None
        and "does not help" in noisy["reason"]
    )
    assert (
        "<html" in (folder / "sweep.html").read_text(encoding="utf-8")[:300]
        and "unknown, because" in result["text"]
    )
    again = tasks.sweep(
        "toric_code(2 * d + 1).code_capacity(f'X_ERROR({p})', basis='Z')",
        **{**ask, "target": None, "page": None},
    )
    # nothing is measured again
    assert again["points"] == result["points"] and again["needed"] == []
    # the target is that of the question
    assert any("of 1e-06 per shot" in x for x in result["findings"])
    assert not any("For a logical error rate of" in x for x in again["findings"])
    assert result["target"] == 1e-6 and "origin" not in result["points"][0]


def test_the_time_is_for_the_points_that_are_not_there_yet(folder, monkeypatch):
    ask = dict(ps=[0.05, 0.1], save=str(folder / "part.json"))
    family = "toric_code(d).code_capacity(f'X_ERROR({p})', basis='Z')"
    tasks.sweep(family, sizes=[2, 3], seconds=4, **ask)
    given = []

    def recorded(*_, seconds, **more):
        given.append(seconds)
        return Curves(())

    monkeypatch.setattr(tasks, "_sweep", recorded)
    for sizes, points in ([4, 6], 4), ([2, 3, 4], 2), ([3], 1):
        tasks.sweep(family, sizes=sizes, seconds=6, **ask)
        assert given.pop() == 6 / points


def test_a_family_of_programs_keeps_what_discards_a_shot():
    program = (
        "p = Program()\na = p.block(surface_code({d}), '0')\np.idle(2)\np.measure(a, 'Z')\n"
        "p.postselect('detectors')"
    )
    right = tasks.ler(program.format(d=3), noise="SD6", p=0.01, seconds=3)
    family = program.format(d="d")
    found = tasks.sweep(family, sizes=[2, 3], ps=[0.01], noise="SD6", seconds=4)
    assert found["points"][1]["kept"] == pytest.approx(right["kept"], abs=0.02)
    assert found["points"][1]["low"] <= right["high"] and right["low"] <= found["points"][1]["high"]
    found = tasks.threshold(family, sizes=[2, 3], ps=[0.01, 0.02, 0.03], noise="SD6", shots=5000)
    assert found["points"][3]["kept"] == pytest.approx(right["kept"], abs=0.02)


def test_a_file_of_another_family_is_refused(folder):
    ask = dict(sizes=[3], ps=[0.02], seconds=1, save=str(folder / "one.json"))
    tasks.sweep("surface_code(d)", noise="SD6", **ask)
    for more, said in (
        (dict(noise="SI1000"), "of another circuit"),
        (dict(noise="SD6", decoder="correlated"), "of another decoder"),
        (dict(noise="SD6", rounds="d + 1"), "of another circuit and another number of rounds"),
    ):
        with pytest.raises(ValueError, match=said):
            tasks.sweep("surface_code(d)", **more, **ask)


def test_sweep_knows_the_rounds():
    result = tasks.sweep(
        "surface_code(d)",
        sizes=[3],
        ps=[0.002],
        noise="SD6",
        rounds="d + 1",
        rel_err=0.02,
        seconds=5,
    )
    assert result["unit"] == "round" and result["points"][0]["ler"] == pytest.approx(
        tasks.ler("surface_code(3)", rounds=4, noise="SD6", p=0.002, rel_err=0.02, seconds=5)[
            "per_round"
        ],
        rel=0.2,
    )


def test_threshold(folder):
    family = "toric_code(d).code_capacity(f'X_ERROR({p})', basis='Z')"
    result = tasks.threshold(
        family,
        sizes=[3, 5, 7],
        ps=[0.08, 0.09, 0.1, 0.11, 0.12],
        shots=4000,
        page=str(folder / "t.html"),
    )
    assert (
        result["threshold"]["p"] == pytest.approx(0.1, abs=0.012)
        and result["finished"]
        and result["file"] is None
        and len(result["points"]) == 15
        and "threshold p =" in result["text"]
    )
    surface = tasks.threshold(
        "surface_code(d)",
        sizes=[3, 5],
        ps=[0.002, 0.003, 0.004],
        noise="SD6",
        per="round",
        shots=1000,
    )
    assert surface["unit"] == "round" and surface["finished"]


def test_a_threshold_goes_on_where_the_time_was_over(folder, monkeypatch):
    save, ask = str(folder / "points.json"), dict(sizes=[3, 5], ps=[0.05, 0.1, 0.15], shots=1000)
    family = "toric_code(d).code_capacity(f'X_ERROR({p})', basis='Z')"
    clock = iter(range(1000))
    monkeypatch.setattr(tasks.time, "perf_counter", lambda: next(clock))
    first = tasks.threshold(family, seconds=6, save=save, **ask)
    assert (
        not first["finished"]
        and 0 < len(first["points"]) < 6
        and "goes on where this one ended" in first["text"]
        and first["file"].endswith("points.json")
    )
    nothing = tasks.threshold(family, seconds=0.5, **ask)
    assert (
        not nothing["finished"]
        and nothing["points"] == []
        and "give more seconds" in nothing["text"]
        and "time was over" in nothing["threshold"]["reason"]
    )
    monkeypatch.undo()
    last = tasks.threshold(family, save=save, **ask)
    assert (
        last["finished"]
        and len(last["points"]) == 6
        and {json.dumps(x) for x in first["points"]} <= {json.dumps(x) for x in last["points"]}
    )


@pytest.mark.parametrize(
    ("family", "more", "said"),
    [
        ("surface_code(3)", {"noise": "SD6"}, "write the size as d"),
        ("surface_code(d)", {}, "the family has no noise"),
        ("surface_code(d)", {"noise": "SD6", "rounds": "d / 2"}, "a whole number for every d"),
        ("surface_code(d)", {"noise": "SD6", "per": "day"}, "per must be one of"),
        ("surface_code(d)", {"noise": "SD6", "decoder": "magic"}, "unknown decoder"),
        (
            "toric_code(d).code_capacity(f'X_ERROR({p})')",
            {"per": "round"},
            "a rate per round needs",
        ),
        ("surface_code(d)", {"noise": "SD6", "save": "a.txt"}, "must end in .json"),
        ("open(d)", {}, "unknown function"),
    ],
)
def test_wrong_families(family, more, said):
    for task in tasks.threshold, tasks.sweep:
        with pytest.raises(ValueError, match=said):
            task(family, sizes=[3, 5], ps=[0.001, 0.01], **more)
    with pytest.raises(ValueError, match="the target must be"):
        tasks.sweep("surface_code(d)", sizes=[3], ps=[0.01], target=2)


# Checks


def test_check_finds_the_smallest_error_of_a_bad_schedule(schedules):
    result = tasks.check(schedules[1], code="surface_code(3)")
    assert (
        result["ok"]
        and result["distance"] == {"circuit": [2, 2], "code": [3, 3]}
        and result["code"]["right"]
        and len(result["smallest_error"]) == 2
    )
    assert (
        any("another order of the gates" in x for x in result["notes"])
        and "the smallest logical error: " in result["text"]
    )
    for hook in result["hooks"]:  # the last two of an ancilla are neighbours along the operator
        assert sorted(hook["order"][-2:]) == hook["spreads_to"]
        assert f"on the ancilla {hook['ancilla']} spreads to the data qubits" in result["text"]
    good = tasks.check(schedules[0], code="surface_code(3)", same_as=schedules[1])
    assert "hooks" not in good
    assert (
        good["distance"]["circuit"] == [3, 3]
        and good["same_as"]["same"] is False
        and not good["ok"]
        and "not the same experiment as bad.stim" in good["problems"][0]
    )
    assert tasks.check(schedules[0], same_as="surface_code(3).memory(3)", noise="SD6", p=0.002)[
        "same_as"
    ]["same"]


def without(circuit, gone):
    """The circuit without some of its detectors."""
    found, number = stim.Circuit(), 0
    for op in circuit.flattened():
        if op.name != "DETECTOR" or number not in gone:
            found.append(op)
        number += op.name == "DETECTOR"
    return found


def test_check_finds_missing_detectors():
    """It does not blame the order of the gates for them, and its lines repair the circuit."""
    whole = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(3))
    for gone, distance in ({10}, 2), ({20, 21, 22, 23}, 1):
        circuit = without(whole, gone)
        result = tasks.check(str(circuit), code="surface_code(3)")
        assert not result["ok"] and len(result["missing_detectors"]) == len(gone)
        assert f"3 faults instead of {distance}" in " ".join(result["problems"])
        said = " ".join(result["notes"])
        assert "order of the gates" not in said
        lost = f"but {distance} fault{'s' * (distance > 1)} in the circuit can make" in said
        assert lost or not result["code"]["right"]  # then the code is no measure for it
        assert "\n    DETECTOR rec[" in result["text"]
        fixed = circuit + stim.Circuit("\n".join(result["missing_detectors"]))
        again = tasks.check(str(fixed), code="surface_code(3)")
        assert again["ok"] and again["distance"]["circuit"] == [3, 3]
        assert "missing_detectors" not in again


def test_check_does_not_invent_missing_detectors():
    """Those that are left out on purpose are only a note, and products of many checks are none."""
    one = tasks.check("surface_code(3).memory(3, detectors='Z')", noise="SD6", p=0.001)
    assert one["ok"] and len(one["missing_detectors"]) == 8
    assert "8 sums of outcomes are certain" in one["notes"][0] and "on purpose" in one["notes"][0]
    for source in (
        "surface_code(3).memory(3, basis='XZ')",
        "toric_code(3).memory(3)",
        "color_code(3).memory(2, scheme='steane')",
    ):
        found = tasks.check(source, noise="SD6", p=0.001)
        assert found["ok"] and "missing_detectors" not in found, source


def test_check_says_that_a_comparison_was_not_decided(monkeypatch):
    """This is no "different"."""
    monkeypatch.setattr(tasks, "same_experiment", lambda a, b: Match(None, "not decided: too many"))
    result = tasks.check("surface_code(3)", rounds=2, same_as="surface_code(3).memory(2)")
    assert result["problems"] == [
        "Is it the same experiment as surface_code(3).memory(2)? not decided: too many."
    ]


def test_qubits_that_nothing_uses_do_not_count(folder):
    facts = tasks.circuit("color_code(3).memory(3, scheme='steane')")
    assert facts["qubits"] == 47
    result = tasks.compare(
        [
            {"source": "color_code(3)", "rounds": 3},
            {"source": "color_code(3).memory(3, scheme='knill')", "name": "knill"},
        ],
        noise="SD6",
        p=0.002,
        seconds=4,
    )
    assert any("knill: 53 (47 at the same time)" in x for x in result["notes"])


def test_check_without_noise_uses_a_usual_one():
    result = tasks.check("surface_code(3)", rounds=2)
    assert (
        result["ok"]
        and any("no noise" in x for x in result["notes"])
        and any("2 rounds are fewer than the distance 3" in x for x in result["notes"])
        and result["noise"]["faults_per_shot"] > 0
    )
    assert (
        result["circuit"]["operations"]["CX"] == 48
        and tasks.check("surface_code(3)", rounds=3, same_as="surface_code(3).memory(3)")[
            "same_as"
        ]["same"]
    )


def test_a_random_detector_is_one_problem():
    """The comparison with the code has nothing to add, and said so in half a sentence of Stim."""
    circuit = codes.surface_code(3).memory(3)
    circuit.append("DETECTOR", [stim.target_rec(-1)])
    result = tasks.check(str(circuit), code="surface_code(3)")
    assert len(result["problems"]) == 1 and "random (D24;" in result["problems"][0]
    assert not result["code"]["right"] and "Stim" not in result["text"]


@pytest.mark.parametrize(
    ("circuit", "said"),
    [
        ("R 0\nM 0\nDETECTOR rec[-1]", "There is no logical observable"),
        (
            "RX 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
            r"some detectors or observables are random \(D0, L0",
        ),
        ("R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "There are no detectors"),
        (
            "R 0 1\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]",
            "The distance is 1",
        ),
    ],
)
def test_check_finds_mistakes(circuit, said):
    import re

    result = tasks.check(circuit)
    assert (
        not result["ok"]
        and re.search(said, " ".join(result["problems"]))
        and result["text"].startswith("NOT ok")
    )


def test_check_tells_what_is_unusual():
    def notes(*args, **more):
        return " ".join(tasks.check(*args, **more)["notes"])

    assert "No noise was found for readout, reset" in notes(
        "surface_code(3)",
        rounds=3,
        noise="CustomNoiseModel(after={'two-qubit gate': 'DEPOLARIZE2(0.001)', 'reset': ''}, before={'measurement': ''})",
    )
    assert "Idle qubits have no noise" in notes(
        "surface_code(3)", rounds=3, noise="NoiseModel(0.001)"
    )
    assert "names of their tags" in notes(coins(0.1, 0.1) + "\nDETECTOR rec[-1]", distance=False)
    assert "1 detectors never fire" in notes(
        coins(0.1, 0.1) + "\nDETECTOR rec[-1]\nDETECTOR rec[-1] rec[-1]", distance=False
    )
    assert "no diagnosis and no distance" in notes(LEAKY)
    assert "common_readout" in notes("surface_code(3)", rounds=3, noise="SI1000", p=0.001)
    result = tasks.check("bicycle_code('[[72,12,6]]')", rounds=1, distance=False)
    assert result["distance"] is None and result["decoder"]["name"] == "BP+OSD"


def test_check_tells_that_a_circuit_cannot_be_simulated():
    result = tasks.check("surface_code(3)", postselect=[99], **SMALL)
    assert (
        not result["ok"]
        and result["problems"][0].startswith("It cannot be simulated: ")
        and result["decoder"] is None
    )


def test_check_of_a_circuit_that_cannot_fail():
    result = tasks.check(
        "R 0 1\nX_ERROR(0.1) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    assert result["distance"] is None and any(
        x.startswith("No distance: ") for x in result["notes"]
    )


def test_check_compares_with_a_code():
    result = tasks.check(
        "surface_code(3)",
        rounds=3,
        code="CheckMatrices([[1, 1, 1, 1, 0, 0, 0, 0, 0]], [[1, 1, 1, 1, 0, 0, 0, 0, 0]])",
    )
    assert (
        not result["ok"]
        and "is no memory of" in result["problems"][0]
        and result["code"]["right"] is False
        and result["distance"] == {"circuit": [3, 3]}
    )
    with pytest.raises(ValueError, match="is no code with X checks"):
        tasks.check("surface_code(3)", rounds=3, code="cyclic(3)")
    with pytest.raises(ValueError, match="only be compared with a circuit that Stim can read"):
        tasks.check(LEAKY, code="surface_code(3)")


# Circuits and codes


def test_a_circuit_as_text_and_as_a_file(folder):
    result = tasks.circuit(
        "surface_code(3)", rounds=2, noise="SD6", p=0.01, save=str(folder / "c.stim")
    )
    wanted = SD6NoiseModel(0.01).apply(codes.surface_code(3).memory(2))
    assert (
        stim.Circuit.from_file(result["file"]) == wanted
        and result["text"].startswith("wrote ")
        and stim.Circuit(result["circuit"]) == wanted
    )
    assert tasks.circuit("surface_code(5)", rounds=5)["circuit"] is None  # too long for an answer
    assert stim.Circuit(
        tasks.circuit("surface_code(3)", rounds=1)["circuit"]
    ) == codes.surface_code(3).memory(1)
    wanted.detector_error_model().to_file(folder / "c.dem")
    with pytest.raises(ValueError, match="has no circuit"):
        tasks.circuit(str(folder / "c.dem"))


def test_the_list_of_codes_has_only_what_works():
    result = tasks.codes()
    assert {"surface_code(d, width=None)"} <= {row["call"] for row in result["codes"]} and all(
        row["about"] for part in ("codes", "circuits", "program", "noise") for row in result[part]
    )
    assert [row["call"].split("(")[0] for row in result["circuits"]] == [
        "code.memory",
        "code.stability",
        "code.phenomenological",
        "code.code_capacity",
    ]
    assert result["circuits"][0]["call"].startswith(
        "code.memory(rounds, basis='Z', schedule=None"
    ) and any(row["call"].startswith("p.surgery(product") for row in result["program"])
    assert tuple(result["decoders"]) == NAMES and len(result["text"]) < 12_000


def test_the_numbers_of_a_code():
    result = tasks.codes("surface_code(3)", matrices=True)
    assert (
        result["n"],
        result["k"],
        result["distance"],
        result["x_checks"],
        result["largest_check"],
        result["steps_with_gates"],
    ) == (9, 1, [3, 3], 4, 4, 4)
    again = tasks.codes(f"CheckMatrices({result['hx']}, {result['hz']}, {result['schedule']})")
    assert again["distance"] == [3, 3] and "hx" not in again and "distance 3" in again["text"]
    assert tasks.codes("bicycle_code('[[72,12,6]]')")["distance"] == [6, 6]
    assert tasks.codes("CheckMatrices([[1, 1]], [[1, 1]])")["distance"] == [None, None]
    assert tasks.codes("planar_honeycomb_code(4, 6)")["k"] == 1
    for code, said in (
        ("surface_code(3).memory(2)", "is no code"),
        ("surface_code(11)", "too large to show"),
    ):
        with pytest.raises(ValueError, match=said):
            tasks.codes(code, matrices=True)


# Attempts


def test_attempt_tells_wrong_input_from_too_little_time(monkeypatch):
    assert tasks.attempt("codes", {"code": "surface_code(3)"})["n"] == 9
    assert tasks.attempt("codes", {"nonsense": 1})["error"]
    for error, more in (
        (tasks.TooLittleTime("it", 100), True),
        (ValueError("give it more time"), True),
        (ValueError("wrong"), False),
        (MemoryError(), False),
    ):

        def fails(*_, error=error, **__):
            raise error

        monkeypatch.setitem(tasks.TASKS, "codes", fails)
        result = tasks.attempt("codes", {})
        assert result["too_little_time"] is more and result["error"]


def test_attempt_collects_the_warnings():
    result = tasks.attempt(
        "circuit", {"source": "surface_code(3)", "rounds": 3, "noise": "SI1000", "p": 0.001}
    )
    assert len(result["warnings"]) == 1 and "\nwarning: " in result["text"]
    checked = tasks.attempt(
        "check", {"source": "surface_code(3)", "rounds": 3, "noise": "SI1000", "p": 0.001}
    )
    # it is there already
    assert "warnings" not in checked and any("common_readout" in x for x in checked["notes"])


@pytest.mark.parametrize(
    "arguments, title, parts",
    [
        (dict(source="surface_code(3)"), "⟦9, 1⟧", 1),
        (dict(source="surface_code(3)", rounds=2, noise="SD6", p=0.01), "a circuit", 2),
        (
            dict(source="surface_code(3)", rounds=2, decoder="bposd", noise="SD6", p=0.01),
            "What BP+OSD decodes",
            2,
        ),
        (dict(source="Surface(3)"), "Surface(3)", 1),
        (dict(source="Toric"), "Toric", 1),
        (
            dict(source="SurfaceRound(3)", rounds=2, noise="SI1000", p=0.001),
            "2 times SurfaceRound",
            4,
        ),
        (dict(source="SurfaceRound(3)", basis="Z", noise="SD6", p=0.001), "SurfaceRound(d = 3)", 4),
        (dict(source="Blossom"), "Blossom", 2),  # an example, then the program
        (dict(source="SI1000"), "SI1000", 1),
        (dict(source="M 0\nIF rec[-1] {\n    X 0\n}\n"), "", 1),
        (dict(source="M 0\nIF rec[-1] {\n    X 0\n}\n", noise="SD6", p=0.01), "", 1),
    ],
)
def test_everything_is_drawn(arguments, title, parts, tmp_path):
    page, drawing = str(tmp_path / "d.html"), str(tmp_path / "d.svg")
    result = tasks.diagram(**arguments, page=page, drawing=drawing)
    assert result["title"].startswith(title) and len(result["parts"]) == parts, result["text"]
    assert Path(result["page"]).read_text(encoding="utf-8").startswith("<!doctype html>")
    assert Path(result["drawing"]).read_text(encoding="utf-8").startswith("<svg")
    assert result["text"].endswith(f"wrote {result['drawing']}")


@pytest.mark.parametrize(
    "arguments, said",
    [
        (dict(source="Blossom", rounds=3), "drawn alone"),
        (dict(source="SurfaceRound(3)", rounds=3), "needs a noise model"),
        (dict(source="Blossom(3)"), "unknown function"),
        (dict(source="surface_code(3)", page="d.txt"), "must end in .html"),
        (dict(source="nothing.stim"), "no file"),
    ],
)
def test_what_is_not_drawn(arguments, said):
    with pytest.raises((ValueError, OSError), match=said):
        tasks.diagram(**arguments)
