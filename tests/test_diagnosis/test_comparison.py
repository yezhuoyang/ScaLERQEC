"""The comparison of designs, against circuits for which all of it is known."""

import json
import math

import pytest
import stim

from scalerqec import Comparison, SD6NoiseModel, codes, compare, diagnose


def coins(a, b):
    """Fails if exactly one of two coins with these probabilities shows heads."""
    return stim.Circuit(
        f"R 0\nX_ERROR[a]({a}) 0\nX_ERROR[b]({b}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )


@pytest.fixture(scope="module")
def pair():
    return compare({"left": coins(0.01, 0.002), "right": coins(0.003, 0.006)}, seconds=3)


def test_the_ranking_and_the_reasons(pair):
    assert (
        pair.ranking == ["right", "left"] and pair.kinds[0] == "a" and set(pair.kinds) == {"a", "b"}
    )
    assert pair.ratio("left", "right")[0] == pytest.approx(0.012 / 0.009, rel=0.1)
    text = str(pair)
    assert (
        "right is the best: its logical error rate is 1.3" in text
        and "The error budgets differ most in" in text
    )
    assert (
        pair.findings
        and text.splitlines()[-2].startswith("right")
        and text.splitlines()[-1].startswith("left")
    )


def test_what_would_change_the_order(pair):
    """The rates are 0.01 a + 0.002 b on the left and 0.003 a + 0.006 b on the right: equal for b =
    1 at a = 4/7, and for a = 1 at b = 7/4.
    """
    turns = {x.noise: x for x in pair.changes}
    assert set(turns) == {"a", "b"} and {x.best for x in turns.values()} == {"left"}
    # where it is clear, which is a little further
    assert 0.35 < turns["a"].factor < 0.57 and 1.75 < turns["b"].factor < 2.6
    assert any("times as much" in x and "left becomes the best" in x for x in pair.findings)
    now = pair.what_if({"a": 0.5, "b": 2})
    assert now["left"].ler == pytest.approx(0.009, rel=0.1) and now["right"].ler == pytest.approx(
        0.0135, rel=0.1
    )
    both = pair.what_if(2)
    assert both["left"].factor == pytest.approx(2, rel=0.03) and both[
        "right"
    ].factor == pytest.approx(2, rel=0.03)


def test_designs_that_are_equal():
    same = compare({"one": coins(0.01, 0.01), "two": coins(0.01, 0.01)}, seconds=1)
    assert "cannot be told apart yet" in same.findings[0] and not same.changes


def test_the_unit(tmp_path):
    found = compare(
        {
            "three": codes.surface_code(3).memory(3),
            "six": {"source": codes.surface_code(3).memory(6), "seconds": 2},
        },
        noise=SD6NoiseModel(0.002),
        per={"three": 3, "six": 6},
        seconds=2,
    )
    for name, n in (("three", 3), ("six", 6)):
        p = found.designs[name].answer.ler
        assert found.ler(name)[0] == pytest.approx((1 - (1 - 2 * p) ** (1 / n)) / 2)
        assert found.what_if(1.0)[name].factor == pytest.approx(1)
        assert found.what_if({"CX": 0.5})[name].ler < found.ler(name)[0]
    data = json.loads(found.save(tmp_path / "designs.json").read_text())
    assert (
        data["format"] == "scalerqec comparison 1"
        and [d["name"] for d in data["designs"]] == found.ranking
        and {d["per"] for d in data["designs"]} == {3, 6}
    )
    assert all(d["diagnosis"]["format"] == "scalerqec diagnosis 1" for d in data["designs"])


def test_noise_that_only_one_design_has():
    known = diagnose(
        stim.Circuit("X_ERROR[c](0.02) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"), seconds=1
    )
    found = compare({"coins": coins(0.01, 0.002), "known": known}, seconds=1)
    assert isinstance(found, Comparison) and found.designs["known"] is known
    now = found.what_if({"c": 0.25})
    assert now["coins"].factor == 1 and now["known"].ler == pytest.approx(0.005, rel=0.1)
    turn = next(x for x in found.changes if x.noise == "c")
    assert (
        turn.best == "known"
        and 0.3 < turn.factor < 0.6
        and str(turn).endswith("times as much c, known becomes the best")
    )


def test_the_inputs_are_checked():
    for designs, options, message in [
        ({"one": coins(0.1, 0.1)}, {}, "two or more designs"),
        (
            {"one": coins(0.1, 0.1), "two": {"decoder": "bposd"}},
            {"seconds": 0.2},
            "'two' has no 'source'",
        ),
        ({"one": 1, "two": 2}, {"per": {"three": 1}}, "not there: 'three'"),
        ({"one": 1, "two": 2}, {"per": {"one": 0}}, "positive"),
    ]:
        with pytest.raises(ValueError, match=message):
            compare(designs, **options)


def test_unknown_noise(pair):
    with pytest.raises(ValueError, match="no design has noise with the name 'readout'"):
        pair.what_if({"readout": 2})
    assert math.isinf(Comparison(pair.designs).ratio("left", "right")[1]) is False


def test_the_best_one_can_cost_more():
    found = compare(
        {f"d = {d}": codes.surface_code(d).memory(3) for d in (3, 5)},
        noise=SD6NoiseModel(0.001),
        seconds=2,
    )
    assert found.ranking[0] == "d = 5" and "d = 5 needs 49 qubits, d = 3 only 17." in found.findings
    assert found.what_if(0)["d = 3"].ler == 0
