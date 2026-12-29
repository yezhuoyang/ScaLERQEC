"""From the search to a proved end, with stored answers of the real Lean: for everybody, also without Lean.

``SCALERQEC_RECORD=1 SCALERQEC_TEST_LEAN=1 pytest tests/test_certify/test_answers.py -k real`` asks Lean again
and writes what it says into ``answers.json``.
"""

import json
import os
import re
from fractions import Fraction
from pathlib import Path

import pytest

from scalerqec.certify import LeanError, error_rate
from scalerqec.certify import _lean as lean
from scalerqec.certify import _upper as upper
from scalerqec.certify._walks import find_walks, proof, prove_walks, write_walks

from .circuits import matching_rate, surface
from .test_lean import SMALL, ask

CIRCUIT = surface(1)
STANDARD = "propext, Classical.choice, Quot.sound"
FEW = 6
"""So many megabytes for one part of the certificate give three parts."""


def prove(folder, circuit=CIRCUIT):
    return upper.prove_upper(folder, circuit, tell=lambda m: None)


def walks_of(every):
    return find_walks(CIRCUIT, every=every, shared=every)


def said_again(answers: dict, value: Fraction) -> None:
    """The bound of the search on this computer may differ in its last digits from the stored one."""
    lines = answers["WalksProof"]["wrote"]["lower.txt"]
    (stored,) = {x for line in lines for x in re.findall(r"\d+/\d{9,}", line)}
    assert value == pytest.approx(Fraction(stored), rel=1e-6)
    x, y = value.as_integer_ratio()
    answers["WalksProof"]["wrote"]["lower.txt"] = [s.replace(stored, f"{x}/{y}") for s in lines]


# ------------------------------------------------------------------------------------ upper ends


def test_an_upper_end(tmp_path, stand_in):
    stand_in.gives("upper")
    told: list[str] = []
    found = upper.prove_upper(tmp_path, CIRCUIT, tell=told.append)
    assert stand_in.asked() == ["Proof", "Claim"]
    assert set(found) == {"matching", "matching on one basis"}
    for name, end in found.items():
        assert end.value == Fraction(31540, 10**8) and end.steps[-1].rule == "H-born"
        assert ("&&&" in end.steps[0].formula) == (name == "matching on one basis")
    assert matching_rate(CIRCUIT) < end.value
    (message,) = told
    assert float(re.findall(r"upper end of (\S+) was", message)[0]) == pytest.approx(3.154e-4)
    modules = [f"LerProof.{m}" for m in ("LoadFewest", "LoadQuantum", "Show", "ShowBorn")]
    assert lean.imports_of(tmp_path) == modules


def test_an_upper_end_in_parts(tmp_path, stand_in, monkeypatch):
    """Each part goes on where the one before has stopped, and the last file has the theorems."""
    stand_in.gives("parts")
    monkeypatch.setattr(upper, "PART_MEGABYTES", FEW)
    (tmp_path / "ProofPart9.lean").write_text("of an earlier run")
    found = prove(tmp_path)
    asked = stand_in.asked()
    parts = [name for name in asked if name.startswith("ProofPart")]
    assert parts == [f"ProofPart{k + 1}" for k in range(len(parts))] and len(parts) > 1
    assert sorted(set(asked) - set(parts)) == ["Claim", "Proof", "ProofStatement"]
    assert asked[-2:] == ["Proof", "Claim"] and not (tmp_path / "ProofPart9.lean").exists()
    for before, after in zip(parts, [*parts[1:], "Proof"], strict=True):
        text = (tmp_path / f"{after}.lean").read_text(encoding="utf8")
        assert text.startswith(f"import {before}\n")
    assert found["matching"].value == Fraction(31540, 10**8)


def change(answer: dict, old: str, new: str) -> None:
    """Another text in all messages of an answer."""
    text = json.dumps(answer["said"])
    assert old in text
    answer["said"] = json.loads(text.replace(old, new))


@pytest.mark.parametrize(
    ("module", "old", "new", "reason"),
    [
        ("Proof", "logical error rate at most", "rate", "does not say what it proves"),
        ("Claim", STANDARD, f"{STANDARD}, cheat", r"the proof uses other axioms: \['cheat'\]"),
        ("Claim", STANDARD, f"{STANDARD}, sorryAx", r"uses other axioms: \['sorryAx'\]"),
        ("Claim", "'upper' depends", "'other' depends", "no report about the axioms of upper"),
        ("ProofPart1", "certificate part", "part", "ProofPart1.lean does not say whether the cert"),
    ],
)
def test_no_end_without_a_clear_answer(tmp_path, stand_in, monkeypatch, module, old, new, reason):
    case = "parts" if module == "ProofPart1" else "upper"
    if case == "parts":
        monkeypatch.setattr(upper, "PART_MEGABYTES", FEW)
    change(stand_in.answers[case][module], old, new)
    stand_in.gives(case)
    with pytest.raises(LeanError, match=reason):
        prove(tmp_path)


def test_a_certificate_that_is_never_complete(tmp_path, stand_in, monkeypatch):
    (line,) = stand_in.answers["parts"]["ProofPart1"]["said"]
    text = json.loads(line)["data"]
    assert text.startswith("certificate part: continue")
    asked: list[str] = []

    def answer(folder, module, **options):
        asked.append(module)
        return lean.Output([text], 0.0)

    monkeypatch.setattr(lean, "compile_file", answer)
    monkeypatch.setattr(upper, "PART_MEGABYTES", FEW)
    with pytest.raises(LeanError, match=f"not complete after 999 parts of {FEW} megabytes"):
        prove(tmp_path)
    assert "Proof" not in asked and asked.count("ProofStatement") == 1 and len(asked) == 1000


def test_a_theorem_about_another_circuit(tmp_path, stand_in):
    """These answers are true, but about other noise."""
    stand_in.gives("upper")
    with pytest.raises(LeanError, match="the theorem is about another circuit: operation"):
        prove(tmp_path, surface(1, 2e-3))
    assert stand_in.asked() == ["Proof"]


def test_the_whole_way(tmp_path, stand_in, only_searches):
    """A user asks for both ends of a circuit that has no record."""
    walks = walks_of(False)
    said_again(stand_in.answers["lower"], walks.bound)
    stand_in.answers["both"] = stand_in.answers["upper"] | stand_in.answers["lower"]
    stand_in.gives("both")
    told: list[str] = []
    options = dict(check=True, directory=tmp_path, tell=told.append)
    r = error_rate(CIRCUIT, "matching on one basis", **options)
    assert (r.claim, r.why) == ("open", "there is no claim")
    assert r.lower.value == walks.bound < matching_rate(CIRCUIT) < r.upper.value
    assert (r.lower.source, r.upper.source) == ("checked now", "checked now")
    assert (r.lower.decoders, r.upper.decoders) == ("one basis", "matching on one basis")
    assert "looking for a lower end" in told[1]
    # every pattern of the few detectors is decoded for the cross-check
    assert r.measured[0] == pytest.approx(matching_rate(CIRCUIT))
    # only what the claim needs is proved, and the files of the lower end are still there
    stand_in.asked()
    r = error_rate(CIRCUIT, "matching on one basis", at_least="1/10000", **options)
    assert (r.claim, r.upper, stand_in.asked()) == ("proved", None, ["WalksProof"])


# ------------------------------------------------------------------------------------ lower ends


@pytest.mark.parametrize("every", [False, True])
def test_a_lower_end(tmp_path, stand_in, every):
    walks, case = walks_of(every), "every" if every else "lower"
    said_again(stand_in.answers[case], walks.bound)
    stand_in.gives(case)
    found = prove_walks(tmp_path, CIRCUIT, walks)
    assert found.value == walks.bound
    assert [s.rule for s in found.steps] == ["program", "H-twins", "H-weaken", "H-noise", "H-born"]
    asked = stand_in.asked()
    assert (
        asked[:2] == ["WalksTables", "WalksRows0"]
        and asked[-1] == "WalksProof"
        and len(asked) == len(set(asked))
    )
    kinds = {re.sub(r"\d+$", "", name) for name in asked}
    assert ({"WalksCrews", "WalksGates"} if every else {"WalksTeams"}) < kinds
    # what Lean has accepted is not asked again, but what has changed is
    prove_walks(tmp_path, CIRCUIT, walks)
    assert stand_in.asked() == ["WalksProof"]
    (tmp_path / "WalksRooms0.done").write_text("another certificate")
    (tmp_path / "WalksGaps0.olean").unlink()
    prove_walks(tmp_path, CIRCUIT, walks)
    assert sorted(stand_in.asked()) == ["WalksGaps0", "WalksProof", "WalksRooms0"]


@pytest.mark.parametrize("workers", [1, 3])
def test_who_stops_a_lower_end_stops_lean(tmp_path, stand_in, press_stop, workers):
    """Other threads wait for Lean here. What Lean has accepted before is kept."""
    walks = walks_of(False)
    said_again(stand_in.answers["lower"], walks.bound)
    (stand_in.folder / "WalksRooms0.json").write_text('{"wait": 20}')
    press_stop("WalksRooms0", lambda: prove_walks(tmp_path, CIRCUIT, walks, workers=workers))
    assert "WalksProof" not in stand_in.asked()
    assert not (tmp_path / "WalksRooms0.done").exists() and (tmp_path / "WalksRows0.done").exists()
    stand_in.gives("lower")
    assert prove_walks(tmp_path, CIRCUIT, walks).value == walks.bound
    asked = stand_in.asked()
    assert "WalksRooms0" in asked and "WalksRows0" not in asked


def test_another_lower_end_than_that_of_the_search(tmp_path, stand_in):
    stand_in.gives("every")
    with pytest.raises(LeanError, match=r"the theorem has the bound \d+/\d+ instead of \d+/\d+"):
        prove_walks(tmp_path, CIRCUIT, walks_of(False))


def test_a_lower_end_of_another_circuit(tmp_path, stand_in):
    walks = walks_of(False)
    said_again(stand_in.answers["lower"], walks.bound)
    stand_in.gives("lower")
    with pytest.raises(LeanError, match="the theorem is about another circuit: operation"):
        prove_walks(tmp_path, surface(1, 2e-3), walks)


@pytest.mark.parametrize("every", [False, True])
def test_the_checks_in_parts_are_all_the_checks(tmp_path, monkeypatch, every):
    """The theorem names each part, each part has a file that it imports, and no number is left out."""
    costs, size = proof._costs, 2 * proof._SPACE + 1
    monkeypatch.setattr(
        proof, "_costs", lambda w: {k: [(t, size) for t, _ in c] for k, c in costs(w).items()}
    )
    walks = walks_of(every)
    *_, parts, (last,) = write_walks(tmp_path, walks)
    end = (tmp_path / f"{last}.lean").read_text(encoding="utf8")
    imported = re.findall(r"^import (Walks\w+)$", end, re.MULTILINE)
    assert sorted(imported) == sorted(parts) and len(parts) > 10
    checks = "".join((tmp_path / f"{module}.lean").read_text(encoding="utf8") for module in parts)
    checked = re.findall(r"^theorem (\w+) : .* = true := by$", checks, re.MULTILINE)
    proofs = dict(re.findall(r"^theorem (\w+) (.*?)(?=^theorem|\Z)", end, re.MULTILINE | re.DOTALL))
    stops = walks.table.route.stops
    for name in ("doors", "rivals"):
        named = [x for x in checked if x.startswith(name)]
        assert re.findall(rf"\b{name}(?:_\d+_\d+|\d+)\b", proofs[name]) == named
        assert any(x.count("_") == 2 for x in named)
        ranges = [int(x) for x in re.findall(r"have h : Part .* 0 (\d+) :=", proofs[name])]
        assert ranges == sorted(set(ranges)) and ranges[-1] == len(stops)
    assert len(checked) == len(set(checked))
    # the slices of the comparisons at one door begin where the ones before have ended
    for i, stop in enumerate(stops):
        for kind, count in (("soloOk", len(stop.ins)), ("tailsOk", len(stop.tails))):
            ends = [0]
            for low, size in re.findall(rf"B\.account\.{kind} {i} (\d+) (\d+)\)", checks):
                assert int(low) == ends[-1]
                ends.append(int(low) + int(size))
            assert ends[-1] == count


# -------------------------------------------------------------------------------- the real Lean


def plain(answer: dict) -> dict:
    """An answer without the time and the memory that it took."""
    said = [json.loads(line) for line in answer["said"]]
    text = [re.sub(r"; milliseconds: .*", "", m["data"]) for m in said]
    where = [(m["severity"], m["pos"]) for m in said]
    return answer | {"said": text, "where": where}


@pytest.mark.parametrize("case", ["small", "upper", "parts", "lower", "every"])
def test_the_real_lean_says_the_same(case, tmp_path, library, stand_in, monkeypatch):
    """Else ``answers.json`` is out of date."""
    monkeypatch.setenv("STAND_IN_LEAN", stand_in.real)
    monkeypatch.setenv("SCALERQEC_LERPROOF", str(library))
    if case == "small":
        for module in SMALL:
            try:
                ask(tmp_path, module)
            except LeanError:
                pass
    elif case in ("upper", "parts"):
        monkeypatch.setattr(upper, "PART_MEGABYTES", FEW if case == "parts" else 500)
        prove(tmp_path)
    else:
        prove_walks(tmp_path, CIRCUIT, walks_of(case == "every"), memory=4000)
    found = {
        file.stem: json.loads(file.read_text(encoding="utf8"))
        for file in stand_in.folder.glob("*.json")
    }
    if case in (
        "lower",
        "every",
    ):  # the other files say nothing, and have the numbers of the search
        found = {name: found[name] for name in ("WalksProof", "WalksResults")}
        del found["WalksProof"]["text"]
    if os.environ.get("SCALERQEC_RECORD"):
        file = Path(__file__).with_name("answers.json")
        stored = json.loads(file.read_text(encoding="utf8")) if file.exists() else {}
        text = json.dumps(stored | {case: found}, indent=0, ensure_ascii=False)
        file.write_text(text + "\n", encoding="utf8", newline="\n")
        return
    stored = stand_in.answers[case]
    if case in ("lower", "every"):
        said_again(stored, walks_of(case == "every").bound)
    assert {k: plain(a) for k, a in found.items()} == {k: plain(a) for k, a in stored.items()}
