"""Theorems about how often a shot is kept, without a decoder: the numbers of the papers, the circuits, and the text."""

import json
import math
import sys
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

import p2604_21472 as injected  # noqa: E402

THEOREMS = [*injected.SHARES.items()]
IDS = [of.name for _, of in THEOREMS]
SMALL = [(k, of) for k, of in THEOREMS if k[2] == 5]


@cache
def published():
    """The numbers of 2604.21472: each is a share of so many shots."""
    path = ROOT / "reproductions/published/2604.21472.json"
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    (points,) = (x["points"] for x in items if x["name"].endswith("shots that are kept"))
    return {(x["place"], x["state"], x["d"], x["p"]): x for x in points}


def test_every_published_share_has_a_theorem():
    assert {*published()} == {*injected.THEOREMS, *injected.SHARES}


@pytest.mark.parametrize("labels, of", SMALL, ids=[of.name for _, of in SMALL])
def test_the_ends_and_the_published_number(labels, of):
    point = published()[labels]
    assert 0 < of.low < of.high <= of.low + Fraction(3, 10**10)
    sigma = math.sqrt(of.low * (1 - of.low) / point["shots"])
    assert abs(point["value"] - of.low) < 4 * sigma


@pytest.mark.parametrize("labels, of", THEOREMS, ids=IDS)
def test_the_errors_are_those_of_the_script(labels, of):
    """The script has the whole circuit. Its first detectors are those that discard a shot."""
    import s2604_21472 as script

    place, state, d, p = labels
    circuit, discard = script.noisy_injection(place, state, d, p)
    model = circuit.detector_error_model(flatten_loops=True)
    count = len(of.detectors)
    assert [*discard] == [*range(count)]
    theirs: dict[int, float] = {}
    for error in model:
        if error.type == "error":
            v = sum(
                1 << x.val
                for x in error.targets_copy()
                if x.is_relative_detector_id() and x.val < count
            )
            if v:
                x, y = theirs.get(v, 0), error.args_copy()[0]
                theirs[v] = x * (1 - y) + y * (1 - x)
    ours: dict[int, float] = {}
    for row in of.shares:
        # the products of the errors at a place are equally likely: so each of them happens or not, independently of the others
        flips = [(v, k) for v, k in row if v]
        if not flips:
            continue
        for v, x in independent(flips, of.unit).items():
            y = ours.get(v, 0)
            ours[v] = x * (1 - y) + y * (1 - x)
    assert ours == pytest.approx(theirs, rel=1e-9)


def independent(row, unit):
    """Independent errors with the same law as one error of this row, by the characters."""
    basis = []
    for v, _ in row:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    products = [0]
    for b in basis:
        products += [x ^ b for x in products]
    chance = dict.fromkeys(products, 0.0)
    for v, k in row:
        chance[v] += k / unit
    chance[0] += 1 - sum(k for _, k in row) / unit
    # which generators are in each product
    index = {v: i for i, v in enumerate(products)}
    law = [0.0] * len(products)
    for v, x in chance.items():
        law[index[v]] = x
    sign = [[1 - 2 * ((i & j).bit_count() % 2) for j in range(len(law))] for i in range(len(law))]
    logs = [math.log(sum(s * x for s, x in zip(line, law, strict=True))) for line in sign]
    out = {}
    for i in range(1, len(law)):
        total = sum(s * x for s, x in zip(sign[i], logs, strict=True))
        out[products[i]] = (1 - math.exp(-2 * total / len(law))) / 2
    return out


def test_the_assertion_as_people_read_it():
    assert SMALL[0][1].spec.splitlines()[:5] == [
        "theorem CornerZ5_0_001 (p : ℝ)",
        "p = 1/1000",
        "{ any state }",
        "{ 0.7222009453 ≤ ℙ[ d = 0 ] ≤ 0.7222009454 }",
        "L, s, e ← InjectZ(5, 2)(0)",
    ]
    assert SMALL[0][1].spec.endswith("no decoder")


def test_more_noise_gives_another_number():
    of = SMALL[0][1]
    more = replace(of, p=2 * of.p, noise=injected.noise(5, 2 * of.p))
    assert more.high < of.low
