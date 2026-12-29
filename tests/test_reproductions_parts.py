"""A text with all layers in several files: nothing is added, nothing is left out, and one theorem at the end is about all of them."""

import re
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import parts  # noqa: E402

TEXT = """\
import LogicalQ.StepsNear
namespace LogicalQ.Paper
open Circuit
/-- a code
namespace of nobody -/
def code : ℕ := 5
end LogicalQ.Paper
namespace LogicalQ.Checked
theorem program : True := trivial
end LogicalQ.Checked
namespace Blossom
def board : ℕ := 7
end Blossom
namespace LogicalQ.Stated
open Noise
local notation "x" => 3
def assertion : ℕ := x
#guard assertion.text = 3
theorem same : assertion = 3 := rfl
def shares : ℕ := 4
theorem «Rate» : assertion < shares := by decide
end LogicalQ.Stated
namespace LogicalQ.Paper
theorem layers : code = 5 ∧ Blossom.board = 7 := ⟨rfl, rfl⟩
end LogicalQ.Paper
#print axioms LogicalQ.Paper.layers
"""


def together(text: str, name: str) -> str:
    """The parts in their order, without the lines that a module needs."""
    imports = "".join(re.findall(r"^import .+\n", text, re.MULTILINE))
    return imports + "".join(part.body for part in parts.divided(text, name))


def test_the_parts_together_are_the_text():
    some = parts.divided(TEXT, "Rate")
    assert together(TEXT, "Rate") == TEXT
    assert [x.name for x in some] == [
        *("Code", "Program", "Decoder", "Assertion", "Text", "Same", "Shares"),
        "",
    ]


def test_a_part_repeats_only_what_it_stands_in():
    by = {x.name: x for x in parts.divided(TEXT, "Rate")}
    assert by["Shares"].text == (
        "import LogicalQ.StepsNear\n"
        + "".join(
            f"import Rate.{x}\n"
            for x in ("Code", "Program", "Decoder", "Assertion", "Text", "Same")
        )
        + 'namespace LogicalQ.Stated\nopen Noise\nlocal notation "x" => 3\n'
        + "def shares : ℕ := 4\ntheorem «Rate» : assertion < shares := by decide\nend LogicalQ.Stated\n"
    )
    assert by["Decoder"].needs == () and "Blossom" not in by["Program"].text
    assert by[""].text.endswith("#print axioms LogicalQ.Paper.layers\n")


def lean(answers):
    """In the place of Lean: what it says about each part, and the parts that it was asked about."""
    asked = []

    def run(folder, file, out, places):
        asked.append(file)
        out.write_bytes(b"")
        return answers.get(file, (0, ""))

    return run, asked


LAST = "Rate_layers.lean"
SAID = "'LogicalQ.Paper.layers' depends on axioms: [propext, Classical.choice, Quot.sound]"


def test_a_part_is_checked_again_only_if_something_changed(tmp_path):
    run, asked = lean({LAST: (0, SAID)})
    assert parts.check(TEXT, "Rate", tmp_path, run, workers=1) == "" and len(asked) == 8
    assert parts.check(TEXT, "Rate", tmp_path, run, workers=1) == "" and len(asked) == 8
    # the decoder is used by all that come after it, but not by the code and the program
    assert parts.check(TEXT.replace("7", "8"), "Rate", tmp_path, run, workers=1) == ""
    assert not {"Rate/Code.lean", "Rate/Program.lean"} & {*asked[8:]} and len(asked) == 14
    assert parts.check(TEXT, "Rate", tmp_path, run, "other rules", workers=1) == ""
    assert len(asked) == 22


@pytest.mark.parametrize(
    "said",
    [
        (1, SAID),
        (0, ""),
        (0, SAID.replace("propext", "sorryAx")),
        (0, SAID + "\nRate_layers.lean:3:0: error: no"),
        (0, SAID.replace("layers", "program")),
    ],
)
def test_what_lean_does_not_say_is_not_a_proof(said, tmp_path):
    run, _ = lean({LAST: said})
    assert parts.check(TEXT, "Rate", tmp_path, run, workers=1)
    # and an answer that was not good is not kept
    assert not (tmp_path / "Rate_layers.key").exists() or said[0] == 0


def test_after_an_error_nothing_that_needs_the_part_is_checked(tmp_path):
    run, asked = lean({"Rate/Assertion.lean": (1, "error: x"), LAST: (0, SAID)})
    assert parts.check(TEXT, "Rate", tmp_path, run, workers=1).startswith("Rate/Assertion: ")
    assert "Rate/Text.lean" not in asked and LAST not in asked


BEHIND = (
    TEXT.replace("theorem «Rate»", "def above_law : ℕ := 5\ntheorem «Rate»")
    + """\
-- file Above.lean
import LerProof.LoadFewest
circuit_certificate above "circuit.stim" "certificate.txt"
-- file WalksData.lean
import LerProof.Walks
def rows : ℕ := 3
-- file WalksProof.lean
import WalksData
theorem three : rows = 3 := rfl
-- file certificate.txt
1 2 3
-- file circuit.stim
M 0
"""
)


def test_the_files_behind_a_text_are_modules_for_the_sum():
    by = {x.name: x for x in parts.divided(BEHIND, "Rate")}
    assert [x for x in by if by[x].beside] == ["Above", "WalksData", "WalksProof"]
    assert by["Above"].reads == (("certificate.txt", "1 2 3\n"), ("circuit.stim", "M 0\n"))
    assert by["WalksProof"].needs == ("WalksData",) and by["WalksData"].reads == ()
    # only the sum imports them, and those that another one imports are left out
    assert by["Sum"].text.startswith(
        "import LogicalQ.StepsNear\nimport Above\nimport WalksProof\nimport Rate.Code\n"
    )
    assert [x for x in by if not by[x].beside and "import Above" in by[x].text] == ["Sum"]
    assert "-- file" not in by[""].text
    assert parts.imports(BEHIND) == ["LogicalQ.StepsNear", "LerProof.LoadFewest", "LerProof.Walks"]


def test_the_files_behind_a_text_are_checked_first(tmp_path):
    run, asked = lean({LAST: (0, SAID)})
    assert parts.check(BEHIND, "Rate", tmp_path, run, workers=1) == ""
    order = {x: i for i, x in enumerate(asked)}
    assert order["WalksData.lean"] < order["WalksProof.lean"] < order["Rate/Sum.lean"]
    assert (tmp_path / "Rate" / "circuit.stim").read_text(encoding="utf-8") == "M 0\n"
    # what Lean reads for a module belongs to it: only this module and those that need it are checked again
    before = len(asked)
    assert parts.check(BEHIND.replace("1 2 3", "1 2 4"), "Rate", tmp_path, run, workers=1) == ""
    assert asked[before:] == ["Above.lean", "Rate/Sum.lean", LAST]


@pytest.mark.parametrize(
    "text, why",
    [
        (BEHIND.replace("import LerProof.Walks", "import WalksProof"), "need each other"),
        (BEHIND.replace("above_law", "below"), "no part uses"),
    ],
)
def test_files_that_nothing_can_use_are_an_error(text, why):
    with pytest.raises(ValueError, match=why):
        parts.divided(text, "Rate")


def test_a_theorem_that_is_there_has_the_same_text_in_parts():
    from p2307_10147 import SUMS, THEOREMS, code
    from whole import whole

    for labels in SUMS[:2]:
        of = THEOREMS[labels]
        text = whole(of, code(labels))
        assert together(text, of.name) == text


def test_the_answer_is_like_that_of_one_run(tmp_path, monkeypatch):
    """So a record of a theorem in several files is the same as one of a theorem in one file."""

    class Lean:
        version = "v0"

        def rules(self, text):
            return "the rules"

        def find(self):
            return self

    run, asked = lean({LAST: (0, SAID)})
    monkeypatch.setattr(parts, "folder", lambda: tmp_path)
    monkeypatch.setattr(parts, "lean_of", lambda project: run)
    answer = parts.ask(Lean(), TEXT, "Rate")
    assert (answer.good, answer.text, answer.here) == (True, "", True)
    assert (answer.lean, answer.rules) == ("v0", "the rules")
    some = [parts.place_of(tmp_path / "parts", "Rate", x) for x in parts.divided(TEXT, "Rate")]
    assert answer.seconds == sum(parts.kept(at)["seconds"] for at in some) and len(asked) == 8

    run, _ = lean({"Rate/Same.lean": (1, "Rate/Same.lean:3:0: error: no")})
    answer = parts.ask(Lean(), TEXT.replace("5", "6"), "Rate")
    assert not answer.good and answer.text.startswith("Rate/Same: ")


def test_without_lean_there_is_no_answer():
    from types import SimpleNamespace

    assert parts.ask(SimpleNamespace(find=lambda: None), TEXT, "Rate") is None
