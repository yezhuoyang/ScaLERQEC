"""The curves on the page of a paper: published numbers, all methods and the proved ends in one picture."""

import json
import sys
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import methods  # noqa: E402
import papers  # noqa: E402
import pictures  # noqa: E402
import run  # noqa: E402

KNOWN = {
    "monte_carlo",
    "exact",
    "min_weight",
    "ladder",
    "stratified",
    "splitting",
    "importance",
    "sectors",
}


def paper(name):
    return papers.opened([name]).papers[0]


@pytest.mark.parametrize("name", ["2502.07150", "1108.5738", "2511.15177", "2404.07482"])
def test_every_proved_number_of_a_curve_has_its_ends(name):
    """The ends stand at the place of their number, as in the table of what is proved, and all samples fit to them."""
    one = paper(name)
    drawn = [chart for charts in one.pictures.values() for chart in charts]
    ends = [(e.low, e.high) for chart in drawn for e in chart.ends]
    items = {row["item"] for row in one.proved["rows"]} & set(one.pictures)
    said = [
        tuple(None if x is None else float(x) for x in row["ends"])
        for row in one.proved["rows"]
        if row["item"] in items
    ]
    assert ends and sorted(ends, key=str) == sorted(said, key=str)
    for chart in drawn:
        assert not [v for v in chart.outside if v.by != "published"]
        assert {v.by for v in chart.values} <= KNOWN | {"published", "ScaLERQEC"}
        assert len(chart.names) <= pictures.MANY


def test_the_methods_stand_at_their_number():
    chart = paper("2502.07150").pictures["Nine surface codes of distance 3"][0]
    at = {v.by: v for v in chart.values if v.x == 0.0005}
    assert {"published", "exact", "ladder", "splitting", "importance", "monte_carlo"} <= set(at)
    assert at["published"].value == 0.000561735194284485
    assert all(abs(v.value / 5.8538e-4 - 1) < 0.02 for by, v in at.items() if by != "published")


def test_a_curve_with_many_lines_is_divided():
    charts = paper("2511.15177").pictures["Toric codes, bit flips, P(p)"]
    assert [chart.title for chart in charts] == ["code = RT", "code = UT"]
    assert charts[0].names == ["d = 6", "d = 12", "d = 18"] and charts[0].x == "p"


def test_every_paper_has_a_page_with_its_curves():
    """Nothing is lost on the way to the page, and the text of the page is JSON."""
    for name in list(run.studies())[::7]:
        one = paper(name)
        data = one.to_dict()
        assert set(data["charts"]) == set(one.pictures)
        json.dumps(data["charts"], allow_nan=False)


def test_all_methods_measure_a_number(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(methods, "file_of", lambda paper: tmp_path / "found.jsonl")
    # a slow computer needs that long for the exact value: it gets a sixth of the time
    monkeypatch.setattr(sys, "argv", ["methods.py", "2502.07150", "--seconds", "20", "--most", "2"])
    methods.main()
    found = methods.results("2502.07150")
    assert [x["labels"]["p"] for x in found] == [0.0001, 0.01]
    value, low, high = found[1]["methods"]["exact"]
    assert low == value == high == pytest.approx(0.17054, rel=1e-3)
    assert {"ladder", "splitting", "stratified", "monte_carlo"} <= set(found[1]["methods"])
    methods.main()  # nothing is measured twice
    assert len((tmp_path / "found.jsonl").read_text("utf-8").splitlines()) == 2
    assert "left out" not in capsys.readouterr().out


def test_what_all_methods_cannot_measure_is_said():
    study = run.load("1905.06903")
    assert all(
        methods.suits(item) == "its numbers are no rates of one circuit" for item in study.items
    )
    points = methods.some(run.load("2502.07150"), run.load("2502.07150").items[0], 4)
    assert [x["p"] for x in points] == [0.0001, 0.0005, 0.003, 0.01]
