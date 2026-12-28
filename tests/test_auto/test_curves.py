"""Sweeps over sizes and strengths of the noise, against circuits whose logical error rates are
known exactly.
"""

import json
import math
import re
from collections import Counter
from dataclasses import replace
from fractions import Fraction
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from scalerqec import (
    Curves,
    Program,
    SD6NoiseModel,
    codes,
    compare,
    gap_below,
    logical_error_rate,
    more_than,
    sweep,
    threshold,
)
from scalerqec.bp_osd import BpOsd
from scalerqec.curves import Point, counted, per_round, plus_minus, told
from scalerqec.decoder_language import decoder
from scalerqec.inputs import experiment
from scalerqec.rare.estimate import Estimate, about_shots, doubts, in_short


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
    found = sweep(coin, (3, 5, 7), (0.001, 0.002), seconds=5, target=1e-12)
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
    assert len(text.splitlines()) == 2 + 6 + len(found.findings)


AT_MOST_ONE = decoder("""
decoder AtMostOne (g : Graph₂, s : Syndrome) ≔ {
  n ← 0 ;
  for d < g.detectors { n ← n + s[d] } ;
  require n < 2 ;
  return 0
}
""").compile(unproved=True)


def test_every_table_says_where_the_decoder_had_no_answer(tmp_path):
    """The shot has one with the first error, and none with the second one, which is counted as a logical error."""

    def family(d, p):
        return stim.Circuit(
            f"X_ERROR({p}) 0\nX_ERROR({p if d > 3 else 0}) 1\nM 0 1 1\nDETECTOR rec[-3]\nDETECTOR rec[-2]\n"
            "DETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-3]"
        )

    file, options = tmp_path / "points.json", {"decoder": AT_MOST_ONE, "seed": 1}
    swept = [
        sweep(family, (3, 5), (0.1, 0.2), seconds=0.5, file=file, method="monte_carlo", **options)
        for _ in range(2)
    ]
    for found in *swept, Curves.load(file), threshold(family, (3, 5), (0.1, 0.2), **options):
        fine, silent = ([x for x in found.points if x.size == d] for d in (3, 5))
        assert len(fine) == len(silent) == 2 and not any(x.doubts for x in fine)
        assert all(len(x.doubts) == 1 for x in silent)
        *rows, last = str(found).splitlines()[-4:]
        assert ["no answer for" in row for row in (*rows, last)] == [False, False, True, True]
        assert re.search(r"  no answer for ([\d,]+) of the ([\d,]+) shots$", last)
        said = [
            f"Decoder: {x.doubts[0]} at size 5, p = {x.p}, the worst of 2 points." for x in silent
        ]
        assert found.warnings[0] in said and found.warnings[0] in found.findings
        assert found.to_dict()["warnings"] == [*found.warnings]
    designs = compare({"A": family(3, 0.1), "B": family(5, 0.1)}, seconds=1, decoder=AT_MOST_ONE)
    assert re.fullmatch(
        r"Decoder of B: no answer for 2 of the 4 syndromes, probability 0.1\.", designs.warnings[0]
    )
    assert "NOT PROVED" in designs.warnings[1] and designs.findings[-2:] == designs.warnings
    assert f"* {designs.warnings[0]}" in str(designs)
    assert "* AtMostOne had no answer for" in str(designs.designs["B"])
    assert "no answer" not in str(designs.designs["A"])


def test_the_warnings_about_shots_in_short():
    decoder = SimpleNamespace(
        name="Mine",
        doubt="Mine is NOT PROVED",
        why_silent="too slow",
        promised="steps ≤ 9, explains",
    )
    counts = Counter(silent=2000, nothing=5, asked=70, broken=3, unchecked=4)
    said = doubts(decoder, counts, "of the 10,000 shots that it had to decode", "probability 0.1")
    said = about_shots(Estimate(0.1, 0.1, 0.1, "exact", 0.0, warnings=(*said, "another one")))
    short = [*map(in_short, said)]
    assert short == [
        "no answer for 2,000 of the 10,000 shots, probability 0.1",
        "no answer for 5 of the 70 questions",
        "BROKE A PROMISE for 3 of the 10,000 shots",
        "promises not checked for 4 of the 10,000 shots",
    ]
    points = [
        Point(
            3,
            0.1,
            10,
            1,
            0.1,
            0.05,
            0.2,
            doubts=["no answer for 1,030 of the 9,000 shots", *short[2:]],
        ),
        Point(5, 0.1, 10, 1, 0.1, 0.05, 0.2, doubts=short[:1]),
        Point(7, 0.1, 10, 1, 0.1, 0.05, 0.2),
    ]
    assert Curves(tuple(points)).warnings == (
        "Decoder: no answer for 1,030 of the 9,000 shots at size 3, p = 0.1, the worst of 2 points.",
        f"Decoder: {short[2]} at size 3, p = 0.1.",
        f"Decoder: {short[3]} at size 3, p = 0.1.",
    )


@pytest.mark.parametrize("sizes", [(3, 5), (3, 5, 7), (5, 7, 9), (3, 5, 7, 9, 11, 13)])
def test_the_error_of_the_factor_and_of_the_size_is_right(sizes):
    """400 times points with known errors: the true values are within 1.96 standard errors in 95 %
    of the cases.

    The difference without the smallest size, which is in the error of the size, must not make it
    larger if chance explains it.
    """
    rng, z, y, larger = np.random.default_rng(2), [], [], []
    for _ in range(400):
        found = Curves(
            tuple(point(d, 0.002, rate(d, 0.002) * math.exp(0.05 * rng.normal())) for d in sizes)
        )
        factor, error = found.suppression(0.002)
        need, line = found.needed(1e-12, 0.002), found.trend(0.002)
        z.append((math.log(factor) - math.log(5)) / (error / factor))
        y.append((need.exact - (2 * math.log(0.3 / 1e-12) / math.log(5) - 1)) / need.error)
        larger.append(need.error / math.sqrt(line._meets(1e-12)[1]))
        assert (need.without_smallest is None) == (len(sizes) == 2)
    for values in z, y:
        assert 0.92 < np.mean(np.abs(values) < 1.96) < 0.99
        assert abs(np.mean(values)) < 0.2 and 0.7 < np.std(values) < 1.2
    assert np.median(larger) == pytest.approx(1) and np.mean(larger) < 1.2


def test_the_error_of_a_size_contains_a_bent_line():
    """The factor of the surface code grows a little with the size. Here as ln(LER) = a - b d + ln(d)
    / 2: the size for 1e-12 is 33.0, and the errors of the points say nothing of the deviation.
    """
    found = Curves(
        tuple(point(d, 0.001, 0.05 * math.exp(-0.8 * d) * math.sqrt(d), 0.003) for d in (3, 5, 7))
    )
    need, line = found.needed(1e-12, 0.001), found.trend(0.001)
    assert need.without_smallest == pytest.approx(line.without_smallest._meets(1e-12)[0])
    difference = need.exact - need.without_smallest
    assert difference < need.error < 1.3 * difference
    # how far the truth is away, as the docstring of the module says
    assert 2 < (need.exact - 33.0) / difference < 5
    assert (
        str(need) == "size 37 (36 +- 1, 34.9 without the smallest size, extrapolated from "
        "sizes up to 7)"
    )
    two = Curves(found.points[:2]).needed(1e-12, 0.001)
    assert "+- 0.1 if the line is straight, which these sizes cannot test, extrapolated" in str(two)


def test_exact_points_beside_sampled_ones():
    """A small size often has an exact rate, with an interval of no width."""
    for error in 0.0, 1e-12, 1e-7:
        for spread in 0.03, 0.1:
            found = Curves(
                (
                    point(3, 0.001, rate(3, 0.001), error),
                    point(5, 0.001, rate(5, 0.001) * math.exp(spread), spread),
                )
            )
            factor, wide = found.suppression(0.001)
            # the line goes through both points, and only the second one is uncertain
            assert factor == pytest.approx(10 * math.exp(-spread), rel=1e-4)
            assert wide == pytest.approx(spread * factor, rel=1e-3)
            need, slope = found.needed(1e-9, 0.001), -math.log(factor) / 2
            assert need.exact == pytest.approx(3 + math.log(1e-9 / rate(3, 0.001)) / slope)
            # exact = 3 + c / slope, and slope has the error spread / 2
            assert need.error == pytest.approx(-(need.exact - 3) / slope * spread / 2, rel=1e-3)
    exact = Curves(tuple(point(d, 0.001, rate(d, 0.001), 0.0) for d in (3, 5, 7)))
    assert exact.suppression(0.001)[0] == pytest.approx(10)
    assert exact.needed(1e-9, 0.001).exact == pytest.approx(15.954, abs=1e-3)
    assert "falls by a factor of 10 if" in exact.findings[0]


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
        "1 of the 6 points saw no failure: there, the rate is only known to be probably below `high`.",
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
    # two points for the check of the file, and two new ones
    assert len(asked) == 3 + 2 + 2 and found == Curves.load(file)
    assert Curves.load(file).unit == "round"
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


@pytest.fixture
def kept(tmp_path):
    """A sweep that is in a file, as a function of what is different the next time."""
    options = dict(
        family=memory,
        sizes=(3,),
        ps=(0.03,),
        noise=SD6NoiseModel,
        method="monte_carlo",
        seconds=0.2,
        file=tmp_path / "points.json",
    )
    first = sweep(**options)
    assert first.points[0].method == "monte_carlo"
    return lambda **new: sweep(**{**options, **new}) == first


def memory(d, p):
    return codes.surface_code(d).memory(2)


def stronger(p):
    return SD6NoiseModel(2 * p)


def test_a_file_is_for_one_family_noise_and_decoder(kept):
    assert kept() and kept(seed=2, seconds=1, workers=2, rel_err=0.5)
    # another way to the same circuit
    assert kept(family=lambda d, p: SD6NoiseModel(p).apply(memory(d, p)), noise=None)
    for new, what in [
        (dict(family=lambda d, p: codes.surface_code(d).memory(3)), "circuit"),
        (dict(noise=stronger), "circuit"),
        (dict(decoder="correlated"), "decoder"),
        (dict(decoder=partial(BpOsd, iterations=7)), "decoder"),
        (dict(postselect=[0]), "post-selection"),
        (dict(postselect=[more_than(3)]), "post-selection"),
        (dict(rounds=lambda d: 1), None),  # per round and per shot are different units
    ]:
        said = "are per shot, not per round" if what is None else f"of another {what}: use one file"
        for more in {}, dict(sizes=(5,), ps=(0.02,)):  # also if none of the old points is asked for
            with pytest.raises(ValueError, match=said):
                kept(**new, **more)


def test_a_file_for_a_threshold_is_checked_too(tmp_path):
    options = dict(sizes=(3, 5), ps=(0.01, 0.02, 0.03), shots=1000, file=tmp_path / "points.json")
    first = threshold(memory, noise=SD6NoiseModel, **options)
    assert threshold(memory, noise=SD6NoiseModel, **options) == first
    with pytest.raises(ValueError, match="points.json holds the point size 3, p = 0.01 of another"):
        threshold(memory, noise=stronger, **options)
    with pytest.raises(ValueError, match="of another decoder"):
        threshold(memory, noise=SD6NoiseModel, decoder="correlated", **options)


def test_another_number_of_rounds_does_not_reuse_a_file(tmp_path):
    options = dict(sizes=(3,), ps=(0.03,), noise=SD6NoiseModel, file=tmp_path / "points.json")
    sweep(memory, rounds=lambda d: 2, seconds=0.2, **options)
    with pytest.raises(ValueError, match="of another number of rounds"):
        sweep(memory, rounds=lambda d: 4, seconds=0.2, **options)


def test_a_file_of_an_older_version_is_used_with_a_warning(kept, tmp_path):
    file = tmp_path / "points.json"
    data = json.loads(file.read_text())
    for x in data["points"]:
        del x["origin"]
    file.write_text(json.dumps({"unit": "shot", "points": data["points"]}))
    with pytest.warns(UserWarning, match="points of an older version, which did not note what"):
        assert kept()
    assert len(Curves.load(file).points) == 1


def test_the_saved_result_is_a_file_with_points(kept, tmp_path):
    copy = Curves.load(tmp_path / "points.json").save(tmp_path / "copy.json")
    assert kept(file=copy)
    with pytest.raises(ValueError, match="of another decoder"):
        kept(file=copy, decoder="correlated")


def test_what_is_told_about_decoders_and_conditions():
    """The same text in every run, and another one if an argument differs."""

    def rule(limit):
        return lambda events: events.sum(axis=1) > limit

    kinds = [
        None,
        "correlated",
        BpOsd,
        partial(BpOsd, iterations=7),
        partial(BpOsd, iterations=8),
        lambda dem: BpOsd(dem, iterations=7),
        lambda dem: BpOsd(dem, iterations=8),
        more_than(3),
        more_than(4),
        more_than(3, [0, 1]),
        gap_below(2),
        rule(1),
        rule(2),
        lambda events: events.any(axis=1),
        lambda events: events.all(axis=1),
    ]
    texts = [*map(told, kinds)]
    assert len(set(texts)) == len(texts), texts
    assert not any(re.search("0x[0-9a-f]{4}", x) for x in texts)
    assert told(rule(1)) == told(rule(1)) and told(more_than(3)) == told(more_than(3))


def test_the_inputs_are_checked():
    for sizes, ps, message in [
        ((), (0.1,), "sizes must be one or more"),
        ((-1,), (0.1,), "sizes"),
        ((3, 3), (0.1,), "sizes must be one or more different positive numbers"),
        ((3, math.inf), (0.1,), "sizes"),
        ((3,), (), "ps must be different probabilities"),
        ((3,), (1.5,), "ps must be"),
        ((3,), (0.1, 0.1), "ps must be different probabilities"),
    ]:
        with pytest.raises(ValueError, match=message):
            sweep(coin, sizes, ps)
    for wrong in dict(sizes=3), dict(ps=0.1):
        with pytest.raises(TypeError, match="sizes and ps must be lists of numbers"):
            sweep(coin, **{"sizes": (3,), "ps": (0.1,), **wrong})
    with pytest.raises(TypeError, match="the family must be a function"):
        sweep(coin(3, 0.001), (3,), (0.1,))
    with pytest.raises(ValueError, match="the target must be"):
        sweep(coin, (3,), (0.1,), target=1.5)


@pytest.mark.parametrize("run", [sweep, partial(threshold, shots=1000)])
def test_rounds_are_checked_before_the_work(run):
    def never(d, p):
        raise AssertionError("no circuit is needed for this")

    for wrong in -1, 0, math.nan, math.inf, "3":
        with pytest.raises(ValueError, match="rounds must give a positive number for every size"):
            run(never, (3, 5), (0.1, 0.2, 0.3), rounds=lambda d: d if d == 3 else wrong)
    with pytest.raises(TypeError, match="rounds must be a function of the size"):
        run(never, (3, 5), (0.1, 0.2, 0.3), rounds=3)


@pytest.mark.parametrize("run", [sweep, partial(threshold, shots=20_000)])
def test_noise_as_a_function_of_its_strength(run):
    """A `Program` keeps what discards a shot, and this is not in its circuit."""

    def program(d, p):
        a = Program()
        block = a.block(codes.surface_code(d), "0")
        a.idle(rounds=2)
        a.measure(block, "Z")
        a.postselect("detectors")
        return a

    found = run(program, (2, 3), (0.005, 0.01, 0.02), noise=SD6NoiseModel)
    for x in found.points:
        right = logical_error_rate(program(int(x.size), x.p), noise=SD6NoiseModel(x.p), rel_err=0.1)
        assert x.kept == pytest.approx(right.kept, abs=0.02)
        assert x.low <= right.high and right.low <= x.high
    with pytest.raises(ValueError, match="without noise: say which noise model"):
        run(program, (2, 3), (0.005, 0.01, 0.02))
    with pytest.raises(TypeError, match="not one of a fixed strength: SD6NoiseModel"):
        run(program, (2, 3), (0.005, 0.01, 0.02), noise=SD6NoiseModel(0.01))
    with pytest.raises(ValueError, match="must bring its noise"):
        run(
            lambda d, p: coin(d, 0.001).detector_error_model(),
            (3, 5),
            (0.005, 0.01, 0.02),
            noise=SD6NoiseModel,
        )


@pytest.mark.parametrize("kind", ["text", "S[T]", "experiment", "model"])
def test_everything_that_has_a_logical_error_rate_can_be_a_family(kind, tmp_path):
    leaky = "R 0 1\nLEAKAGE({0}) 0\nX_ERROR({0}) 0\nM 0 1\nOBSERVABLE_INCLUDE(0) rec[-2]"
    magic = "R 0\nH 0\nX_ERROR({0}) 0\nS[T] 0\nZ_ERROR({0}) 0\nS_DAG[T] 0\nH 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"

    def family(d, p):
        return {
            "text": leaky.format(p),
            "S[T]": magic.format(p),
            "experiment": experiment(magic.format(p)),
            "model": coin(1, p).detector_error_model(),
        }[kind]

    # No limit in seconds: a busy computer would stop after a few shots, and [0, 0.3] fits all.
    options = dict(rounds=lambda d: 2, seconds=None, rel_err=0.05, file=tmp_path / "points.json")
    found = sweep(family, (1,), (0.004, 0.008), **options)
    assert len(found.points) == 2
    for x in found.points:
        right = logical_error_rate(family(1, x.p), seconds=None, rel_err=0.05)
        assert x.low <= per_round(right.high, 2) and per_round(right.low, 2) <= x.high
        for low, high in (x.low, x.high), (right.low, right.high):
            assert 0 < low <= high < 1.3 * low
    assert sweep(family, (1,), (0.004, 0.008), **options) == found


def exactly(ler, rounds, observables):
    """`per_round` with fractions, by bisection."""
    low, high = Fraction(0), Fraction(1) if ler > Fraction(1, 2) else Fraction(1, 2)
    ler = Fraction(ler)
    if rounds % 2 == 0 and observables == 1:
        high = Fraction(1, 2)
    for _ in range(60):
        e = (low + high) / 2
        q = (1 - (1 - 2 * e) ** rounds) / 2
        low, high = (e, high) if 1 - (1 - q) ** observables < ler else (low, e)
    return float(1 - (1 - low) ** observables)


def test_the_rate_per_round():
    for ler in 1e-15, 1e-6, 0.01, 0.4:
        for rounds in 1, 2, 5, 12:
            for observables in 1, 2, 12:
                assert per_round(ler, rounds, observables) == pytest.approx(
                    exactly(ler, rounds, observables), rel=1e-9
                ), (ler, rounds, observables)
    # many observables: a shot can fail nearly always, although every one of them is often right
    assert per_round(0.7, 6, 12) == pytest.approx(exactly(0.7, 6, 12), rel=1e-9) and 0.18 < (
        per_round(0.7, 6, 12) < 0.2
    )
    assert per_round(0.75, 1) == 0.75 and per_round(0.5, 7) == 0.5 and per_round(1.0, 5) == 1.0
    assert per_round(0.0, 7) == 0.0 and per_round(1 - 1e-9, 3) == pytest.approx(
        1 - per_round(1e-9, 3)
    )


def test_a_sweep_knows_how_many_observables_can_fail():
    """Twelve observables that fail independently, two of which discard the shot."""
    q = 0.05

    def many(d, p):
        return stim.Circuit(
            f"X_ERROR({q}) {' '.join(map(str, range(12)))}\nM {' '.join(map(str, range(12)))}\n"
            + "\n".join(f"OBSERVABLE_INCLUDE({k}) rec[{k - 12}]" for k in range(12))
        )

    one = (1 - (1 - 2 * q) ** (1 / 6)) / 2
    for chosen, count in ((), 12), (("L0", "L7"), 10):
        x = sweep(many, (3,), (0.1,), rounds=lambda d: 6, postselect=chosen).points[0]
        assert x.ler == pytest.approx(1 - (1 - one) ** count, rel=1e-6)


def test_the_findings_speak_about_the_target_that_was_asked_for(tmp_path):
    points = tuple(point(d, 0.001, rate(d, 0.001)) for d in (3, 5, 7))
    assert not [x for x in Curves(points).findings if "For a logical error rate" in x]
    found = Curves(points, target=1e-9, unit="round")
    said = [
        x for x in found.findings if x.startswith("For a logical error rate of 1e-09 per round")
    ]
    assert len(said) == 1 and "size 17 (" in said[0]
    for file in found.save(tmp_path / "a.json"), found.save(tmp_path / "b.json"):
        assert Curves.load(file).findings == found.findings and Curves.load(file).target == 1e-9
    assert '"target":1e-09' in found.to_html().replace("1e-9", "1e-09")


def test_shots_and_failures_belong_to_the_rate():
    """A run that a certain failure has ended has an estimate (K - 1) / (N - 1), and the shots after
    the last failure do not count.
    """
    a = logical_error_rate(coin(1, 0.01), method="monte_carlo", rel_err=0.2, seconds=5)
    assert a.details.get("stopped_at")
    shots, failures = counted(a)
    assert a.ler == pytest.approx((failures - 1) / (shots - 1), rel=1e-12)
    old = replace(a, details={key: x for key, x in a.details.items() if key != "stopped_after"})
    assert counted(old) == (shots, failures)
    x = sweep(coin, (1,), (0.01,), method="monte_carlo", rel_err=0.2, seconds=5).points[0]
    assert x.low < x.failures / x.shots < x.high
    assert x.ler == pytest.approx((x.failures - 1) / (x.shots - 1), rel=1e-12)


def test_numbers_have_the_digits_that_their_error_allows():
    for value, error, said in [
        (9.7321, 0.0214, "9.73 +- 0.02"),
        (21.83, 0.62, "21.8 +- 0.6"),
        (9.96, 0.0951, "9.96 +- 0.10"),
        (312.4, 21.0, "312 +- 21"),
        (10.0, 1e-5, "10"),
        (5.0, math.inf, "5 +- inf"),
    ]:
        assert plus_minus(value, error) == said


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
