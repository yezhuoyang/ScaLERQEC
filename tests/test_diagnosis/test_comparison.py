"""The comparison of designs, against circuits for which all of it is known."""

import json
import math
import re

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
    assert "right is the best: its logical error rate is 1.3" in text
    # 0.0099 and 0.0020 of it on the left, 0.0030 and 0.0060 on the right
    said = next(x for x in pair.findings if "additional failures" in x)
    assert said.startswith("Most of the additional failures of left come with a: by the error")
    there, here = (float(x) for x in re.findall(r"of (0\.\d+)", said))
    assert there == pytest.approx(0.01, rel=0.1) and here == pytest.approx(0.003, rel=0.1)
    assert (
        pair.findings
        and text.splitlines()[-2].startswith("right")
        and text.splitlines()[-1].startswith("left")
    )


def test_the_cause_is_where_the_failures_are_and_not_the_largest_power():
    """The better design has d copies of a coin with a majority vote: it follows the noise a with
    the power 2, the other one with the power 1. But most failures of the other one come from a, too.
    """

    def vote(a, b, copies):
        qubits, last = " ".join(map(str, range(copies))), copies
        return stim.Circuit(
            f"R {qubits} {last}\nX_ERROR[a]({a}) {qubits}\nX_ERROR[b]({b}) {last}\nM {qubits} "
            f"{last}\n"
            + "\n".join(
                f"DETECTOR rec[{i - copies - 1}] rec[{i - copies}]" for i in range(copies - 1)
            )
            + "\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-1]"
        )

    found = compare({"one": vote(0.03, 0.002, 1), "three": vote(0.03, 0.002, 3)}, seconds=2)
    assert found.ranking == ["three", "one"]
    power = {name: {x.name: x.power for x in d.budget} for name, d in found.designs.items()}
    assert power["three"]["a"] > power["one"]["a"]  # the better design is more sensitive to it
    said = "\n".join(found.findings)
    assert "Most of the additional failures of one come with a:" in said
    # the failures of the worse design need fewer faults: 3 a^2 + b = 0.0047, of which b needs one
    assert re.search(
        r"\n(99|100).* % of the failures of one need only one fault, and 4\d.* % of those of three",
        said,
    )


def test_causes_that_cannot_be_told_apart_are_named_together():
    found = compare({"bad": coins(0.02, 0.02), "good": coins(0.01, 0.01)}, seconds=2)
    said = next(x for x in found.findings if "additional failures" in x)
    assert "come with a and b:" in said or "come with b and a:" in said
    assert "they stand for a logical error rate of 0.0" in said


def test_a_part_of_a_shot_with_several_observables():
    """A shot with 12 coins that is divided into 6 rounds."""
    many = stim.Circuit(
        "R 0 1 2 3 4 5 6 7 8 9 10 11\nX_ERROR(0.05) 0 1 2 3 4 5 6 7 8 9 10 11\nM 0 1 2 3 4 5 6 7 8 "
        "9 10 11\n" + "\n".join(f"OBSERVABLE_INCLUDE({k}) rec[{k - 12}]" for k in range(12))
    )
    found = compare({"many": many, "one": coins(0.01, 0.01)}, per={"many": 6}, seconds=1)
    one = (1 - 0.9 ** (1 / 6)) / 2
    assert found.ler("many")[0] == pytest.approx(1 - (1 - one) ** 12, rel=0.02)
    assert found.what_if(1.0)["many"].factor == pytest.approx(1)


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


def test_designs_that_are_equal(pair, tmp_path):
    known = compare({"one": coins(0.01, 0.01), "two": coins(0.01, 0.01)}, seconds=1)
    assert known.findings[0] == "one and two have the same logical error rate."
    # sampled, but only once: two samples differ by more than their errors in one of twenty cases
    memory = diagnose(codes.surface_code(3).memory(3), noise=SD6NoiseModel(0.003), seconds=1)
    same = compare({"one": memory, "two": memory})
    assert "cannot be told apart yet" in same.findings[0] and not same.changes
    assert pair.clear and not known.clear and not same.clear
    for found in pair, known, same:
        file = found.save(tmp_path / "saved.json")
        assert json.loads(file.read_text())["clear"] is found.clear is Comparison.load(file).clear


def test_decoders_that_nobody_asked_for():
    """A fault with four detectors is too much for matching, so this circuit gets another decoder."""
    checks = "\n".join(f"DETECTOR rec[{k - 5}]" for k in range(4))
    many = stim.Circuit(
        f"R 0 1 2 3 4\nE(0.05) X0 X1 X2 X3 X4\nX_ERROR(0.02) 0 1 2 3 4\nM 0 1 2 3 4\n{checks}\n"
        "OBSERVABLE_INCLUDE(0) rec[-1]"
    )
    designs = {"plain": coins(0.01, 0.01), "many": many}
    found = compare(designs, seconds=1)
    used = {name: d.answer.decoder for name, d in found.designs.items()}
    said = [x for x in found.findings if x.startswith("The decoders differ")]
    assert len({*used.values()}) == 2 and len(said) == 1
    assert "ScaLERQEC chose that of many itself" in said[0]
    assert all(f"{used[name]} for {name}" in said[0] for name in designs)
    same = compare(designs, decoder="bposd", seconds=1)
    assert not any("decoders differ" in x for x in same.findings)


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
        ({"one": 1, "two": 2}, {"per": {"one": math.inf}}, "positive"),
    ]:
        with pytest.raises(ValueError, match=message):
            compare(designs, **options)


def test_designs_need_names():
    with pytest.raises(TypeError, match="must be a dictionary of names and circuits"):
        compare([coins(0.1, 0.1), coins(0.1, 0.2)])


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
    assert (
        found.ranking[0] == "d = 5"
        and "d = 5 needs 49 qubits at the same time, d = 3 only 17." in found.findings
    )
    assert found.what_if(0)["d = 3"].ler == 0
