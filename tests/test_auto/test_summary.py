"""One picture for all that is known about some rates: what is drawn as proved, and what does not fit."""

import json
from fractions import Fraction

import pytest

from scalerqec import SD6NoiseModel, Summary, codes, rare
from scalerqec.curves import Curves, Point
from scalerqec.summary import GREEN, Value

ENDS = {0.001: (Fraction(1, 2000), Fraction(1, 500)), 0.0001: (None, 1e-5)}


def two():
    known = Summary("A code").published("d = 3", {0.001: (1e-3, 9e-4, 1.1e-3), 0.0001: 9e-6})
    return known.measured("d = 3", {0.001: (1.2e-3, 1.1e-3, 1.3e-3), 0.01: (0.1, 0.09, 0.11)})


def test_a_value_fits_to_the_proved_ends_or_it_does_not():
    both = two().proved("d = 3", ENDS, says="{ a }")
    assert [both.between(v) for v in both.values] == [True, True, True, None]
    assert both.outside == [] and both.findings == (
        "All 3 values fit to the proved ends.",
        "The proved ends are a factor of 4 apart.",
        "For 1 values nothing is proved.",
    )
    more = both.measured("d = 3", {0.001: (3e-3, 2.9e-3, 3.1e-3), 0.0001: (1.2e-5, 9e-6, 1.5e-5)})
    assert [v.value for v in more.outside] == [3e-3]  # the other one is less than 3 errors away
    assert more.findings[0] == "1 of 5 values do not fit to the proved ends."
    assert "✗ outside the proved ends" in str(more) and str(more).count("✓ proved") == 2
    assert "? to 1e-05  ✓ proved" in str(more)


def test_a_summary_does_not_change():
    first = two()
    assert first.proved("d = 3", ENDS).ends and not first.ends
    assert first.names == ["d = 3"] and first.findings == ("For 4 values nothing is proved.",)


def test_a_theorem_about_every_p_is_drawn_everywhere():
    curve = two().proved("d = 3", lambda p: (500 * p**2, 2000 * p**2), upto=0.002)
    assert {0.001, 0.0001, 0.002} <= {round(e.x, 12) for e in curve.ends}
    assert all(e.every and e.x <= 0.002 * (1 + 1e-9) for e in curve.ends)
    assert [curve.between(v) for v in curve.values] == [True, True, True, None]
    with pytest.raises(TypeError, match="up to which x the theorem holds"):
        two().proved("d = 3", lambda p: (0, 1))


def test_what_makes_no_sense_is_refused():
    with pytest.raises(ValueError, match="is not between"):
        Summary("A").published("d = 3", {0.1: (0.1, 0.2, 0.3)})
    with pytest.raises(ValueError, match="the lower end is above the upper one"):
        Summary("A").proved("d = 3", {0.1: (0.2, 0.1)})


def test_the_results_of_the_methods():
    circuit = SD6NoiseModel(0.002).apply(codes.surface_code(3).memory(1))
    report = rare.cross_check(rare.Experiment(circuit), seconds=2, scales=(1.0, 0.1))
    with pytest.raises(TypeError, match="say where the scale 1"):
        Summary("A").measured("d = 3", report)
    some = Summary("A").measured("d = 3", report, x=0.002)
    assert {v.by for v in some.values} == {n for n, e in report.estimates.items() if e.ler > 0}
    assert {round(v.x, 9) for v in some.values} == {0.002, 0.0002}
    one = next(iter(report.estimates.values()))
    alone = Summary("A").measured("d = 3", one, x=0.002)
    assert alone.values[0] == Value("d = 3", 0.002, one.ler, one.low, one.high, one.method)


def test_a_sweep():
    curves = Curves(tuple(Point(d, 0.001, 100, 9, 0.09, 0.05, 0.15) for d in (3, 5)))
    some = Summary("A").measured("d = 5", curves)
    assert [(v.name, v.value) for v in some.values] == [("d = 5", 0.09)]
    with pytest.raises(ValueError, match="no size with failures that is called 'five'"):
        Summary("A").measured("five", curves)


def test_the_file_and_the_plot(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    both = (
        two().proved("d = 3", ENDS, says="{ a }").proved("d = 5", lambda p: (p, 2 * p), upto=0.01)
    )
    data = json.loads(both.save(tmp_path / "all.json").read_text(encoding="utf-8"))
    assert data["ends"][:2] == [
        {"name": "d = 3", "x": 0.001, "low": 0.0005, "high": 0.002, "every": False},
        {"name": "d = 3", "x": 0.0001, "low": None, "high": 1e-5, "every": False},
    ]
    assert data["says"] == {"d = 3": "{ a }"} and data["values"][0]["by"] == "published"
    axes = both.plot(plt.figure().add_subplot())
    green = [x for x in axes.lines if x.get_markeredgecolor() == GREEN]
    # three ends of d = 3, and both ends of the band at two places; a ring and a tick for each
    places = [y for line in green for y in line.get_ydata()]
    assert len(places) == 2 * (3 + 4) and max(places) <= 0.02
    assert [x.get_text() for x in axes.get_legend().get_texts()] == [
        "proved by Lean",
        "published",
        "Monte Carlo",
    ]
    assert axes.get_ylabel() == "logical error rate"
    plt.close("all")
