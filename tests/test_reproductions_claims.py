"""A paper as claims: its page, its file with results, and the claims that it makes from published numbers."""

import json
import re
import sys
from pathlib import Path

import pytest
import stim

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import claims  # noqa: E402
from claims import Choice, Paper, claimed  # noqa: E402
from compare import Study  # noqa: E402
from run import load  # noqa: E402

from scalerqec import Test, test  # noqa: E402
from scalerqec.claims.syntax import read_claims  # noqa: E402
from scalerqec.claims.words import CONFIRMED, REFUTED  # noqa: E402
from scalerqec.rare.estimate import Share  # noqa: E402


def coin(p):
    """It fails with the probability p."""
    return stim.Circuit(f"R 0\nX_ERROR({p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")


def three(p):
    """A repetition code: it fails with the probability 3 p² - 2 p³, which is p/2 at p = (3 - √5)/4 = 0.19098."""
    c = f"R 0 1 2\nX_ERROR({p}) 0 1 2\nM 0 1 2\nDETECTOR rec[-1] rec[-2]\nDETECTOR rec[-2] rec[-3]"
    return stim.Circuit(f"{c}\nOBSERVABLE_INCLUDE(0) rec[-1]")


@pytest.fixture
def paper(tmp_path, monkeypatch):
    monkeypatch.setattr(claims, "HERE", tmp_path)
    (tmp_path / "results").mkdir()
    source = "by paper [1234.56789, Table I]"
    return Paper(
        Study("1234.56789", "Coins", "A. Nobody", "Journal of Examples 1, 1 (2026)", items=[]),
        tests=[
            Test(
                "Coin (p : Real)",
                coin,
                claims=[
                    f"P[fail] = 0.1 +- 0.001 for p = 1/10 {source}",
                    f"P[fail] = 0.3 +- 0.001 for p = 1/5 {source}",
                ],
            ),
            Test(
                "Three (p : Real)",
                three,
                claims=f"P[fail] = p/2 at p = 0.191 +- 0.01 {source} within 1 %",
            ),
        ],
        about="Two coins.",
        errors="The errors are made up.",
        choices=[Choice("Coins are fair.", "Others are not."), Choice("Heads.", "Tails.", True)],
        differs="The second number is wrong.",
    )


def test_the_page_of_a_paper(paper):
    before = str(paper.page)
    assert "3 published numbers: 0 CONFIRMED, 0 REFUTED, 3 OPEN" in before
    assert "Measured by nobody yet." in before and "on average" not in before
    paper.measure(60, seed=0, workers=1, only="Coin")
    lines = str(paper.page).splitlines()
    assert lines[0] == "1234.56789  Coins"
    assert "3 published numbers: 1 CONFIRMED, 1 REFUTED, 1 OPEN" in lines
    assert "test Coin (p : ℝ) ≔ coin(p)  |  own noise" in lines
    rows = [re.split(r"\s{3,}", x.strip()) for x in lines]
    assert ["ℙ[fail]", "1234.56789, Table I", "ScaLERQEC"] in rows
    assert ["p = 1/10", "0.1 ± 0.001", "= 0.100", "CONFIRMED"] in rows
    assert ["p = 1/5", "0.3 ± 0.001", "= 0.200", "REFUTED"] in rows
    assert any(x.startswith("All 2 numbers for ℙ[fail]: ours / published is 0.") for x in lines)
    assert "The second number is wrong." in lines
    assert lines.index("- Coins are fair. Others are not.") < lines.index("- Heads. Tails.")


def test_an_interrupted_measurement_goes_on(paper):
    paper.measure(60, seed=0, workers=1, only="Coin p = 1/10")
    assert len(paper.file.read_text(encoding="utf-8").splitlines()) == 1
    paper.measure(60, seed=0, workers=1)
    lines = [json.loads(x) for x in paper.file.read_text(encoding="utf-8").splitlines()]
    assert [x["test"] for x in lines] == ["Coin", "Coin", "Three"]
    page = str(paper.page)
    assert "\n  p where ℙ[fail] = p/2   1234.56789, Table I, within 1 %   ScaLERQEC\n" in page
    assert re.search(r"0\.191 ± 0\.01 +.* = 0\.191 +CONFIRMED\n", page)

    # another process reads them
    for one in paper.tests:
        for case in one.cases:
            case.found, case.when, case.runs = {}, "", 0
    paper.load()
    assert str(paper.page) == page
    paper.measure(60, seed=0, workers=1)
    assert len(paper.file.read_text(encoding="utf-8").splitlines()) == 3


def test_what_is_open_is_measured_again(paper, monkeypatch):
    """Only that, with other shots, and the second run must be surer."""
    first = paper.tests[0]
    paper.measure(60, seed=5, workers=1, only="Coin")
    one, seeds = first.cases[0], []
    one.found = {name: Share(0.1, 0.09, 0.11) for name in one.found}
    measure = Test.measure
    monkeypatch.setattr(
        Test,
        "measure",
        lambda self, *args, **more: seeds.append(more["seed"]) or measure(self, *args, **more),
    )
    one.runs = 1
    paper.measure(60, seed=5, workers=1, only="Coin")
    assert not seeds
    paper.measure(60, seed=5, workers=1, only="Coin", again=True)
    assert seeds == [6] and [x.word for x in first.outcomes] == [CONFIRMED, REFUTED]


def test_a_result_counts_only_for_the_same_text(paper):
    line = {
        "test": "Coin",
        "case": "p = 1/10",
        "text": "another(p)",
        "found": {"ℙ[fail]": [1, 1, 1]},
    }
    paper.file.write_text(json.dumps(line, ensure_ascii=False) + "\n", encoding="utf-8")
    paper.load()
    assert "3 OPEN" in str(paper.page)


@pytest.mark.parametrize(
    "value, error, text",
    [(4.12e-4, 0.9e-4, "4.12·10⁻⁴ ± 0.9·10⁻⁴"), (1.64e-3, 5e-4, "1.64·10⁻³ ± 0.5·10⁻³")],
)
def test_a_published_number_keeps_its_digits(value, error, text):
    point = {"value": value, "low": value - error, "high": value + error}
    (claim,) = read_claims(f"P[fail] = p at p = {claimed(point)} by paper [1]")
    assert text in str(claim)


def test_the_first_paper():
    """Every number of its table is a claim, and the text gives the same tree again."""
    load("2208.05601")
    paper = sys.modules["s2208_05601"].paper
    assert sum(len(x.claims) for x in paper.tests) == 72
    for one in paper.tests:
        assert test(str(one), **one.names).tree == one.tree
    paper.load()
    assert "72 published numbers" in str(paper.page)


def test_the_command(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["claims.py", "2208.05601"])
    claims.main()
    assert "72 published numbers" in capsys.readouterr().out


def test_the_command_measures(paper, monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "s2208_05601", type("Script", (), {"paper": paper}))
    monkeypatch.setattr("run.load", lambda name: None)
    monkeypatch.setattr(
        sys, "argv", ["claims.py", "2208.05601", "--seconds", "60", "--only", "Coin"]
    )
    claims.main()
    assert "Coin p = 1/10: {" in capsys.readouterr().out and paper.file.exists()
