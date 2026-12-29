"""The rules that compare ScaLERQEC with published papers, and one quick point of every curve in
reproductions/.
"""

import math
import sys
from pathlib import Path
from urllib.error import URLError

import numpy as np
import pytest
from scipy import stats

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

from compare import (  # noqa: E402
    AGREES,
    DIFFERS,
    WEAK,
    Item,
    Ours,
    compare,
    decoder_of,
    deviation,
    labels,
)
from report import DOCUMENT, page  # noqa: E402
from run import load, measure, studies, verdict  # noqa: E402

from scalerqec.rare.estimate import binomial_interval  # noqa: E402
from scalerqec.rare.strata import TooLittleTime  # noqa: E402


def ours(rng, rate, shots):
    k = int(rng.binomial(shots, rate))
    return Ours(k / shots, *binomial_interval(k, shots))


def published(rng, rate, shots, counts=True):
    k = int(rng.binomial(shots, rate))
    low, high = binomial_interval(k, shots)
    point = {"p": rate, "value": k / shots, "low": low, "high": high}
    return {**point, "shots": shots, "failures": k} if counts else point


@pytest.mark.parametrize("failures, counts", [(4, True), (30, True), (1000, True), (300, False)])
def test_equal_rates_deviate_by_chance(failures, counts):
    """The deviations of equal rates are normal: mean 0, standard deviation 1, also for a handful of
    failures.
    """
    rng = np.random.default_rng(1)
    rates = 10 ** rng.uniform(-5, -0.5, 1500)
    z = np.array(
        [
            deviation(
                published(rng, r, math.ceil(failures / r), counts), ours(rng, r, math.ceil(400 / r))
            )
            for r in rates
        ]
    )
    assert abs(z.mean()) < 0.12 and 0.88 < z.std() < 1.1
    assert (abs(z) > 3.3).sum() <= 6  # 1.5 are expected


def test_verdicts():
    rng = np.random.default_rng(2)
    rates = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]

    def verdicts(factor, tolerance=0.0, shots=500):
        return [
            compare(
                [
                    (published(rng, r, int(shots / r)), ours(rng, r * factor, int(500 / r)))
                    for r in rates
                ],
                tolerance,
            ).text
            for _ in range(100)
        ]

    assert verdicts(1).count(AGREES) >= 97  # 99.8 are expected
    assert verdicts(1.3).count(DIFFERS) >= 97
    assert verdicts(1.3, 0.1).count(DIFFERS) >= 90
    assert set(verdicts(1.05, 0.15)) <= {AGREES, f"{AGREES} within 15 %"}
    assert set(verdicts(1, shots=5)) == {WEAK}
    assert compare([]).text == "not measured" and not compare([]).good
    zero = {"p": 1, "value": 0.0, "low": 0.0, "high": 3e-6, "shots": 10**6, "failures": 0}
    assert compare([(zero, Ours(1e-7, 0.9e-7, 1.1e-7))]).text == WEAK
    many = Ours(1e-4, 0.9e-4, 1.1e-4)  # 100 failures were to be expected
    assert deviation(zero, many) > 10 and compare([(zero, many)]).text == DIFFERS
    some = {"p": 1, "value": 1e-4, "low": 0.8e-4, "high": 1.2e-4}
    # no failure was found
    assert (
        deviation(some, Ours(0.0, 0.0, 1e-3)) == 0 and deviation(some, Ours(0.0, 0.0, 1e-5)) < -10
    )
    # every one is right, but not all together
    near = [({"value": 1.0, "low": 0.85, "high": 1.17}, Ours(1.12, 1.11, 1.13))] * 12
    assert compare(near).text == DIFFERS and compare(near[:3]).text == AGREES
    # no precise ratio, but clearly another number
    few = [({"value": 1.0, "low": 0.5, "high": 2.0}, Ours(30.0, 15.0, 60.0))]
    assert compare(few).text == DIFFERS


def ratios(*values, error=0.05):
    """Points with these ratios ours / published, and this standard error of every ratio."""
    wide = math.exp(1.96 * error)
    return [({"value": 1.0}, Ours(x, x / wide, x * wide)) for x in values]


@pytest.mark.parametrize(
    "points, verdict",
    [
        (ratios(*[0.87] * 8), f"{AGREES} within 25 %"),
        # every point alone could be within 25 %, but the average is not
        (ratios(*[0.76] * 8), DIFFERS),
        (ratios(*[1 / 0.76] * 8), DIFFERS),
        # the average is right, and each point is 2 standard deviations beyond the tolerance
        (ratios(*[1.25 * 1.11, 0.8 / 1.11] * 4), DIFFERS),
        # one point is far off, and many others are right
        (ratios(*[0.98, 1.02] * 6, 1.5), DIFFERS),
        (ratios(*[0.98, 1.02] * 6, 1.3), f"{AGREES} within 25 %"),
    ],
)
def test_a_tolerance_is_for_all_points_together(points, verdict):
    assert compare(points, 0.25).text == verdict


def test_the_ratio_must_be_known_to_ten_percent():
    """Four points with a standard error of 8 % give the average to 8 % (95 %)."""
    assert compare(ratios(1, 1, 1, 1, error=0.08)).text == AGREES
    assert compare(ratios(1, 1, 1, 1, error=0.12)).text == WEAK
    assert compare(ratios(1.3, 1.3, 0.9, 0.9, error=0.12), 0.25).text == WEAK
    assert compare(ratios(2, 2, 2, 2, error=0.12)).text == DIFFERS


def test_large_deviations_are_not_exaggerated():
    """Both sides of the same difference: too few and too many failures by 8 standard deviations and
    more.
    """
    for shift in (8, 12, 30):
        low, high = (
            deviation({"value": k / 1e8, "shots": 10**8, "failures": k}, Ours(1e-4, 1e-4, 1e-4))
            for k in (10_000 + 100 * shift, 10_000 - 100 * shift)
        )
        assert low == pytest.approx(-shift, rel=0.06) and high == pytest.approx(shift, rel=0.06)


def test_a_converted_rate():
    """The paper gives the rate per round, and counts of shots."""
    point = {"value": 0.01, "low": 0.009, "high": 0.011, "shots": 4000, "failures": 400}
    assert abs(deviation(point, Ours(0.01, 0.0099, 0.0101))) < 0.1
    assert deviation(point, Ours(0.0125, 0.0124, 0.0126)) == pytest.approx(5, abs=0.5)


def test_wrong_items():
    with pytest.raises(ValueError, match="either build or measure"):
        Item("a")
    with pytest.raises(ValueError, match="needs a reason"):
        Item("a", build=str, tolerance=0.1)
    with pytest.raises(ValueError, match="`of` and `counted` are only for `measure`"):
        Item("a", build=str, counted=str)
    with pytest.raises(ValueError, match="only with `build` or `of` there is a noise model"):
        Item("a", measure=str, noise=str)


def test_a_decoder_can_depend_on_the_point():
    """Its function gets the labels that it asks for, or all of them. A class or a decoder is taken as it is."""
    known = {"d": 3, "p": 0.1}
    assert decoder_of(Item("a", build=str, decoder=lambda d: f"for {d}"), known) == "for 3"
    assert decoder_of(Item("a", build=str, decoder=lambda **all_: all_), known) == known
    assert decoder_of(Item("a", build=str, decoder=Item), known) is Item


def test_a_deviation_without_numbers():
    """No failure in our shots, a value below 0 from an extrapolation, or a published interval from 0 on."""
    point = {"value": 0.1, "low": 0.09, "high": 0.11}
    assert deviation(point, Ours(0, 0, 0.01)) < -40 and deviation(point, Ours(0, 0, 0.2)) == 0
    assert math.isnan(deviation(point, Ours(0, 0, 0)))
    assert math.isnan(deviation(point, Ours(-0.1, -0.2, 0.1)))
    assert deviation({"value": 1, "low": 0, "high": 2}, Ours(0.5, 0.5, 0.5)) == pytest.approx(
        -1.96, abs=0.01
    )


def test_the_page_is_that_of_the_results():
    """docs/reproductions.md is what `run.py --report` writes, and has only what agrees."""
    pytest.importorskip("ldpc")
    text = DOCUMENT.read_text(encoding="utf-8")
    assert text == page({paper: load(paper) for paper in studies()})
    rows = [line for line in text.splitlines() if line.startswith("| | ")]
    assert rows and all(f"| {AGREES}" in line for line in rows)
    # the proofs come first, and "reproduced" is said of them only
    first, second = text.split("## Cross-check by measurement")
    assert "## Reproduced by a proof: " in first and "reproduced" not in second.casefold()


@pytest.mark.parametrize("experiment, d, ancilla", [("memory", 5, 0), ("stability", 4, 1)])
def test_the_ancilla_of_the_last_detectors(experiment, d, ancilla):
    """2407.13826: as in the files of the authors, the data are compared with the first ancilla at
    the end of a memory, and with the second one at the end of a stability experiment.
    """
    circuit = load("2407.13826").items[0].build(experiment, ancillas=2, d=d).circuit()
    checks = (circuit.num_measurements - d * d) // (2 * d)  # d rounds
    records = [[t.value for t in x.targets_copy()] for x in circuit if x.name == "DETECTOR"]
    last = [min(x) + d * d + 2 * checks for x in records if max(x) >= -d * d]  # of the ancillas
    assert last and {x // checks for x in last} == {ancilla}


def cases():
    for paper in studies():
        try:
            items = load(paper).items
        except ModuleNotFoundError as error:
            if error.name != "ldpc":
                raise
            yield pytest.param(
                paper,
                0,
                None,
                id=f"{paper}-all",
                marks=pytest.mark.skip(reason="needs the package ldpc"),
            )
        else:
            for number, item in enumerate(items):
                yield pytest.param(paper, number, item, id=f"{paper}-{number}")


@pytest.mark.examples
@pytest.mark.parametrize("paper, number, item", list(cases()))
def test_published(paper, number, item):
    """The results in the repository belong to the published points, and one of them comes out
    again.
    """
    study = load(paper)
    points = study.published()[item.name]["points"]
    result, pairs = verdict(study, item)
    assert len(pairs) == len(points) and result.good == item.agrees, result
    assert item.agrees or study.differs
    quick = [x for x in points if item.quick is None or labels(x) == {**labels(x), **item.quick}]
    point = max(quick, key=lambda x: x["value"])
    try:
        found = measure(
            item,
            point,
            rel_err=0.08,
            seconds=40 if item.options.get("method") == "sectors" else 8,
            workers=1,
            seed=1,
        )
    except TooLittleTime as error:
        pytest.skip(str(error))
    except (URLError, TimeoutError) as error:  # it may use circuits that the authors have published
        pytest.skip(f"needs the network: {error}")
    # how far this is from the published value is the matter of `verdict`
    known = next(ours for x, ours in pairs if x == point)
    difference = (
        abs(math.log(found.value / known.value)) if found.value and known.value else math.inf
    )
    assert (
        abs(deviation({"value": known.value, "low": known.low, "high": known.high}, found))
        < stats.norm.isf(1e-5)
        or difference < 4 * 0.08
    ), (point, known, found)
