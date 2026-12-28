"""The pages of the papers say what Lean has checked, and this is true."""

import json
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import programs  # noqa: E402
from compare import PROGRAMS, proofs, written  # noqa: E402
from run import load, studies  # noqa: E402

TABLE = json.loads(PROGRAMS.read_text(encoding="utf-8"))
UNKNOWN = "ScaLERQEC has found a proof of every line. Lean has not checked it for this size"
FAST = 2500  # of this size, a program is read and proved within a second or two
SLOW = 15_000  # and this takes about 20 seconds
MANY = 50_000  # if the largest program of an item is larger, it takes long to make all of them


@pytest.fixture(autouse=True)
def without_lean(monkeypatch, tmp_path):
    """Only the records of the repository count, and not those of this computer."""
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


@pytest.mark.parametrize("paper", studies())
def test_every_item_has_its_proofs(paper):
    study = load(paper)
    programs_of = [item.name for item in study.items if written(study, item) == "program"]
    assert {*programs_of} <= proofs(study).keys()
    for found in proofs(study).values():
        for row in found:
            assert row["checked"] == (not row["status"].startswith((UNKNOWN, "✗")))
        assert len({row["program"] for row in found}) == len(found), "two lines about one program"
        assert "✗" not in found[0]["status"]


def compared(paper, sizes, largest):
    """The programs of these sizes are made again. If Lean has not seen exactly this text, there is no record of it."""
    study = load(paper)
    for name, rows in proofs(study).items():
        some = [row for row in rows if row["checked"] and row["size"] in sizes]
        every = programs.experiments(study, name) if some and rows[-1]["size"] < largest else []
        for row in some if every else ():
            same = [one for _, one in every if programs.size(one) == row["size"]]
            assert row in [programs.entry(row["program"], x) for x in same]


@pytest.mark.parametrize("paper", TABLE["papers"])
def test_the_small_programs_are_those_of_today(paper):
    compared(paper, range(FAST), MANY)


@pytest.mark.examples
@pytest.mark.parametrize("paper", TABLE["papers"])
def test_more_programs_are_those_of_today(paper):
    compared(paper, range(SLOW), 10**9)
