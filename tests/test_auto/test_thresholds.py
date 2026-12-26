"""Thresholds: against curves that are known exactly, and against published ones."""

import json
import math

import numpy as np
import pytest
import stim

from scalerqec import SD6NoiseModel, Threshold, codes, threshold, thresholds
from scalerqec.rare.estimate import binomial_interval
from scalerqec.thresholds import Point


def curve(d, p, pc=0.01, nu=1.5, abc=(0.1, 6.0, 80.0)):
    x = (p - pc) * d ** (1 / nu)
    return abc[0] + abc[1] * x + abc[2] * x * x


def coin(d, p):
    """A circuit that fails with the probability curve(d, p)."""
    return stim.Circuit(
        f"X_ERROR({min(max(curve(d, p), 1e-9), 0.5)}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )


def sampled(rng, sizes=(5, 7, 9), shots=20_000, pc=0.01):
    points = []
    for d in sizes:
        for p in pc * np.linspace(0.87, 1.12, 7):
            n = int(rng.binomial(shots, curve(d, p, pc)))
            points.append(Point(d, p, shots, n, n / shots, *binomial_interval(n, shots)))
    return points


def test_the_error_of_the_threshold_is_right():
    """In 95 % of the cases, the true threshold is within 1.96 standard errors: 60 fits, of which 49
    or more must do that (probability 3e-5 of fewer).
    """
    rng = np.random.default_rng(1)
    fits = [Threshold.fit(sampled(rng)) for _ in range(60)]
    z = np.array([(fit.p - 0.01) / fit.error for fit in fits])
    assert (abs(z) < 1.96).sum() >= 49 and abs(z.mean()) < 0.5 and 0.7 < z.std() < 1.3
    assert np.mean([fit.chi2 for fit in fits]) == pytest.approx(16, abs=3) and fits[0].freedom == 16
    assert np.median([fit.nu for fit in fits]) == pytest.approx(1.5, abs=0.15)
    # none if two sizes alone do not show a crossing
    others = np.array([fit.without_smallest / fit.p for fit in fits])
    assert np.isfinite(others).sum() > 30 and abs(np.nanmedian(others) - 1) < 0.03


def test_search_and_fit():
    found = threshold(coin, (5, 9, 13), (0.001, 0.3), shots=40_000)
    assert abs(found.p - 0.01) < 4 * found.error < 0.002
    assert len(found.points) == 21 and {x.shots for x in found.points} == {40_000}
    assert all(abs(x.p / 0.01 - 1) < 0.35 for x in found.points)
    assert found.at(9, 0.0105) == pytest.approx(curve(9, 0.0105), rel=0.1)
    text = str(found)
    assert (
        text.startswith("threshold p = 0.0")
        and "degrees of freedom" in text
        and "without the smallest size" in text
    )
    assert len(text.splitlines()) == 3 + 21


def test_the_search_ends_near_the_threshold():
    """Also from limits where both codes never fail, or always: both are no information on the
    threshold.
    """

    def family(d, p):
        x = (p - 0.01) * d ** (1 / 1.5)
        return (
            stim.Circuit(
                f"X_ERROR({0.5 / (1 + math.exp(1.5 - 60 * x))}) 0\nM 0\nOBSERVABLE_INCLUDE(0) "
                "rec[-1]"
            )
            if p > 0.003
            else stim.Circuit("X_ERROR(1e-9) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
        )

    for seed in range(8):
        found = threshold(family, (5, 13), (1e-6, 0.4), shots=20_000, seed=seed)
        assert abs(found.p - 0.01) < 4 * found.error < 0.001, found


@pytest.mark.parametrize(
    "limits, message",
    [
        ((0.02, 0.05), "already worse"),
        ((0.001, 0.004), "still better"),
        ((1e-9, 1e-8), "still better"),
    ],
)
def test_the_limits_do_not_contain_a_threshold(limits, message):
    found = threshold(
        coin
        if limits[0] > 1e-6
        else lambda d, p: stim.Circuit(f"X_ERROR({p}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"),
        (5, 13),
        limits,
        shots=40_000,
    )
    assert message in found.reason and math.isnan(found.p)
    assert str(found).startswith("no threshold: at p = ")


def test_curves_that_do_not_cross():
    found = threshold(coin, (5, 9), (0.012, 0.014, 0.016), shots=20_000)
    assert "do not cross" in found.reason and len(found.points) == 6
    assert "at least two sizes, three values of p" in Threshold.fit(found.points[:4]).reason


def test_a_file_keeps_the_points(tmp_path):
    file, asked = tmp_path / "points.json", []

    def counted(d, p):
        asked.append((d, p))
        if len(asked) == 5:
            raise KeyboardInterrupt
        return coin(d, p)

    ps = (0.008, 0.009, 0.01, 0.011)
    with pytest.raises(KeyboardInterrupt):
        threshold(counted, (5, 9), ps, shots=20_000, file=file)
    assert len(json.loads(file.read_text())["points"]) == 4
    found = threshold(counted, (5, 9), ps, shots=20_000, file=file)
    assert len(asked) == 9 and len(found.points) == 8 and found == Threshold.load(file)
    assert threshold(counted, (5, 9), ps, shots=20_000, file=file) == found and len(asked) == 9
    copy = tmp_path / "copy.json"
    found.save(copy)
    assert Threshold.load(copy) == found
    copy.write_text("{}")
    with pytest.raises(ValueError, match="no file with the points of a threshold"):
        Threshold.load(copy)


def test_an_interrupted_search_has_the_same_result(tmp_path):
    file, calls = tmp_path / "points.json", []

    def fragile(d, p):
        calls.append(p)
        if (
            file.exists()
            and len(json.loads(file.read_text())["points"]) == 5
            and "stop" not in calls
        ):
            calls.append("stop")
            raise KeyboardInterrupt
        return coin(d, p)

    options = dict(shots=20_000, seed=3)
    with pytest.raises(KeyboardInterrupt):
        threshold(fragile, (5, 9), (0.001, 0.3), file=file, **options)
    assert threshold(fragile, (5, 9), (0.001, 0.3), file=file, **options) == threshold(
        coin, (5, 9), (0.001, 0.3), **options
    )


def test_the_window_moves(monkeypatch):
    """If the search ends at a wrong place, more points are added on the side of the threshold."""
    for wrong in 0.0075, 0.0135:
        monkeypatch.setattr(thresholds, "_crossing", lambda *_, wrong=wrong: wrong)
        found = threshold(coin, (5, 9, 13), (0.001, 0.3), shots=20_000)
        assert len(found.points) in (30, 39) and abs(found.p - 0.01) < 5 * found.error < 0.003, (
            found
        )
    monkeypatch.setattr(thresholds, "_crossing", lambda *_: 0.05)
    found = threshold(coin, (5, 9, 13), (0.001, 0.3), shots=5_000)
    assert "do not cross" in found.reason and len(found.points) == 3 * (7 + 5 * 3)


def test_per_round_and_stopping():
    points = {}
    for name, options in {
        "shot": {},
        "round": dict(rounds=lambda d: d),
        "stopped": dict(failures=500),
    }.items():
        points[name] = threshold(coin, (5, 9), (0.009, 0.01, 0.011), shots=50_000, **options).points
    for a, b in zip(points["shot"], points["round"]):
        assert 1 - (1 - 2 * b.ler) ** b.size == pytest.approx(2 * a.ler) and b.low < b.ler < b.high
    assert all(
        x.failures == 500 and x.shots < 10_000 and x.ler == pytest.approx(499 / (x.shots - 1))
        for x in points["stopped"]
    )
    assert thresholds.per_round(0.75, 1) == 0.75 and thresholds.per_round(0.5, 7) == 0.5


def test_a_picture():
    pytest.importorskip("matplotlib").use("Agg")
    found = threshold(coin, (5, 9, 13), (0.008, 0.009, 0.01, 0.011, 0.012), shots=50_000)
    axes = found.plot()
    assert [t.get_text() for t in axes.get_legend().get_texts()] == ["size 5", "size 9", "size 13"]
    none = Threshold.fit(found.points[:3])
    assert none.reason and none.plot(axes) is axes


@pytest.mark.parametrize(
    "arguments, message",
    [
        (dict(sizes=(3,)), "two or more different"),
        (dict(sizes=(3, 3)), "two or more different"),
        (dict(sizes=("a", "b")), "two or more different"),
        (dict(ps=(0.1,)), "ps must be two limits"),
        (dict(ps=(0, 0.1)), "ps must be two limits"),
        (dict(shots=2), "shots must be an integer"),
        (dict(failures=0.5), "failures must be an integer"),
    ],
)
def test_wrong_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        threshold(coin, **{"sizes": (3, 5), "ps": (0.01, 0.1), **arguments})


def test_numbers_as_physicists_write_them():
    assert [
        thresholds._short(*x)
        for x in ((0.01234, 0.00012), (0.01234, 0.0006), (0.1031, 0.0021), (12.0, 7.0), (0.5, 0))
    ] == [
        "0.01234(12)",
        "0.0123(6)",
        "0.1031(21)",
        "12 +- 7",
        "0.5",
    ]


def test_toric_code_with_perfect_checks():
    """Matching corrects bit flips up to 10.31(1) % (quant-ph/0207088).

    These sizes and shots give 2 %.
    """
    found = threshold(
        lambda d, p: codes.toric_code(d).code_capacity(f"X_ERROR({p})", "Z"),
        (6, 10, 14),
        (0.09, 0.095, 0.1, 0.105, 0.11, 0.115),
        shots=10_000,
    )
    assert found.p == pytest.approx(0.1031, abs=0.004)


def test_surface_code_with_circuit_noise():
    """About 0.7 % for SD6 (arXiv:2108.10457 and others); small codes cross a little lower."""
    found = threshold(
        lambda d, p: SD6NoiseModel(p).apply(codes.surface_code(d).memory(d)),
        (3, 5, 7),
        (0.002, 0.02),
        shots=20_000,
    )
    assert 0.005 < found.p < 0.009
