"""Sweeps over sizes and strengths of the noise, against circuits whose logical error rates are
known exactly.
"""

import json
import math

import numpy as np
import pytest
import stim

from scalerqec import Curves, sweep
from scalerqec.curves import Point


def rate(d, p, factor=0.3, threshold=0.01):
    """The usual law: below the threshold, a size larger by 2 is better by the factor threshold / p."""
    return factor * (p / threshold) ** ((d + 1) / 2)


def coin(d, p):
    return stim.Circuit(f"X_ERROR({rate(d, p)}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")


def point(d, p, ler, error=0.05, **more):
    return Point(
        d, p, 1000, 10, ler, ler * math.exp(-1.96 * error), ler * math.exp(1.96 * error), **more
    )


def test_a_sweep_finds_the_rates_the_factor_and_the_size():
    found = sweep(coin, (3, 5, 7), (0.001, 0.002), seconds=5)
    assert found.sizes == [3, 5, 7] and found.ps == [0.001, 0.002] and len(found.points) == 6
    for x in found.points:
        assert x.low <= x.ler <= x.high and x.ler == pytest.approx(rate(x.size, x.p), rel=0.35)
    for p in 0.001, 0.002:
        factor, error = found.suppression(p)
        assert factor == pytest.approx(0.01 / p, rel=0.15) and error < 0.2 * factor
    need = found.needed(1e-9, 0.001)  # 0.3 * 0.1^((d + 1) / 2) = 1e-9 at d = 15.95
    assert need.size == 17 and need.extrapolated and need.exact == pytest.approx(15.95, abs=0.8)
    assert (
        need.ler < 1e-9
        and str(need).startswith("size 17 (")
        and "extrapolated from sizes up to 7" in str(need)
    )
    text = str(found)
    assert (
        "falls by a factor of" in text
        and "Larger codes are better at all these strengths" in text
        and "1e-12 per shot" in text
    )
    assert len(text.splitlines()) == 1 + 6 + len(found.findings)


def test_the_error_of_the_factor_and_of_the_size_is_right():
    """300 times points with known errors: the true values are within 1.96 standard errors in 95 %
    of the cases.
    """
    rng, z, y = np.random.default_rng(2), [], []
    for _ in range(300):
        found = Curves(
            tuple(
                point(d, 0.002, rate(d, 0.002) * math.exp(0.05 * rng.normal()))
                for d in (3, 5, 7, 9, 11, 13)
            )
        )
        factor, error = found.suppression(0.002)
        need = found.needed(1e-12, 0.002)
        z.append((factor - 5) / error)
        y.append((need.exact - (2 * math.log(0.3 / 1e-12) / math.log(5) - 1)) / need.error)
    for values in z, y:
        assert (
            0.9 < np.mean(np.abs(values) < 1.96) < 0.99
            and abs(np.mean(values)) < 0.2
            and 0.7 < np.std(values) < 1.2
        )


def test_points_that_are_no_line_have_a_larger_error():
    line, bent = (
        Curves(tuple(point(d, 0.001, math.exp(-d + bend * (d - 5) ** 2)) for d in (3, 5, 7, 9)))
        for bend in (0.0, 0.1)
    )
    assert (
        line.suppression(0.001)[0] == pytest.approx(math.exp(2))
        and bent.suppression(0.001)[1] > 2 * line.suppression(0.001)[1]
    )


def test_what_cannot_be_said_is_refused():
    found = Curves(
        (
            point(3, 0.02, 0.1),
            point(5, 0.02, 0.2),
            point(3, 0.001, 0.01),
            Point(5, 0.001, 1000, 0, 0.0, 0.0, 0.003),
            point(4, 0.03, 0.2),
            point(6, 0.03, 0.4),
        )
    )
    with pytest.raises(ValueError, match="does not help clearly"):
        found.needed(1e-6, 0.02)
    with pytest.raises(ValueError, match="not two sizes with failures"):
        found.trend(0.001)
    with pytest.raises(ValueError, match="strengths of the noise are 0.001, 0.02, 0.03"):
        found.trend(0.5)
    with pytest.raises(ValueError, match="must be a probability"):
        found.trend(0.02).needed(2.0)
    assert [t.p for t in found.trends] == [0.02, 0.03]
    assert found.findings == (
        "Larger codes are worse at all these strengths of the noise.",
        "1 of the 6 points saw no failure: they are only upper limits.",
    )
    assert Curves(()).findings == ()


def test_the_threshold_lies_between():
    found = Curves(tuple(point(d, p, rate(d, p), 0.01) for d in (4, 6, 8) for p in (0.005, 0.02)))
    assert any("better up to p = 0.005 and worse from p = 0.02 on" in x for x in found.findings)
    # even sizes are known to exist, so any whole number is allowed
    assert found.needed(0.02, 0.005).size == 7 and not found.needed(0.02, 0.005).extrapolated
    assert found.needed(0.5, 0.005).size == 4  # not less than what was measured


def test_a_file_keeps_the_points(tmp_path):
    file, asked = tmp_path / "points.json", []

    def counted(d, p):
        asked.append((d, p))
        if len(asked) == 3:
            raise KeyboardInterrupt
        return coin(d, p)

    options = dict(sizes=(3, 5), ps=(0.001, 0.005), seconds=1, file=file, rounds=lambda d: d)
    with pytest.raises(KeyboardInterrupt):
        sweep(counted, **options)
    assert len(json.loads(file.read_text())["points"]) == 2 and asked[0] == (3, 0.005)
    found = sweep(counted, **options)
    assert len(asked) == 5 and found == Curves.load(file) and Curves.load(file).unit == "round"
    for x in found.points:
        assert (1 - (1 - 2 * x.ler) ** x.size) / 2 == pytest.approx(rate(x.size, x.p), rel=0.5)
    with pytest.raises(ValueError, match="are per round, not per shot"):
        sweep(coin, sizes=(3, 5), ps=(0.001,), file=file)
    copy = found.save(tmp_path / "copy.json")
    assert (
        Curves.load(copy) == found
        and json.loads(copy.read_text())["format"] == "scalerqec curves 1"
    )
    copy.write_text("[]")
    with pytest.raises(ValueError, match="no file with the points"):
        Curves.load(copy)


def test_the_inputs_are_checked():
    for sizes, ps, message in [
        ((), (0.1,), "sizes must be one or more"),
        ((-1,), (0.1,), "sizes"),
        ((3,), (), "ps must be probabilities"),
        ((3,), (1.5,), "ps must be"),
    ]:
        with pytest.raises(ValueError, match=message):
            sweep(coin, sizes, ps)


def test_post_selection_and_other_options_reach_every_point():
    circuit = (
        "X_ERROR({0}) 0\nX_ERROR(0.25) 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    )
    found = sweep(
        lambda d, p: stim.Circuit(circuit.format(p)), (1,), (0.1, 0.2), postselect=[0], seconds=2
    )
    assert [x.kept for x in found.points] == pytest.approx([0.75, 0.75], abs=0.05) and [
        x.ler for x in found.points
    ] == pytest.approx([0.1, 0.2], rel=0.3)


def test_the_plot():
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    axes = Curves(
        tuple(point(d, p, rate(d, p)) for d in (3, 5) for p in (0.001, 0.005)), unit="round"
    ).plot()
    assert (
        [x.get_text() for x in axes.get_legend().get_texts()] == ["size 3", "size 5"]
        and "per round" in axes.get_ylabel()
        and axes.get_yscale() == "log"
    )
