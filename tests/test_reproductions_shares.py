"""Theorems about how often a shot is kept, without a decoder: the numbers of the papers, the circuits, and the text."""

import json
import math
import re
import sys
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest
import stim

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

import p2302_12292 as hooked  # noqa: E402
import p2604_21472 as near  # noqa: E402
import p2604_21472_shares as injected  # noqa: E402

from scalerqec.certify import _kept, _spectrum, _spectrum_curve  # noqa: E402

PAPERS = {"2302.12292": hooked, "2604.21472": injected}
POINTS = [(paper, k, of) for paper, module in PAPERS.items() for k, of in module.SHARES.items()]
FAST = [
    (paper, k, of)
    for paper, k, of in POINTS
    if len(of.of.detectors) < (40 if k[-1] is True else 60)
]
"""Those for which the sum is found in a few seconds."""


def named(some):
    return pytest.mark.parametrize("paper, labels, of", some, ids=[of.name for *_, of in some])


LARGEST = [(paper, k, of) for paper, k, of in POINTS if of.p == of.of.p]
"""One published number of each theorem: that at its largest p, where the shares are known."""


@cache
def published(paper):
    """The published numbers by their labels: each is a share of so many shots."""
    path = ROOT / f"reproductions/published/{paper}.json"
    items = json.loads(path.read_text(encoding="utf-8"))["items"]
    (points,) = (
        x["points"] for x in items if x["name"].lower().endswith("share of the shots that are kept")
    )
    keys = {
        "2302.12292": ("state", "small", "checked", "p", "grown"),
        "2604.21472": ("place", "state", "d", "p"),
    }[paper]
    return {tuple(x[k] for k in keys): x for x in points}


def test_every_published_share_has_a_theorem():
    assert {*published("2604.21472")} == {*near.ON_CURVES, *injected.SHARES}
    assert {*published("2302.12292")} == {*hooked.SHARES}


@named(FAST)
def test_the_ends_and_the_published_number(paper, labels, of):
    point = published(paper)[labels]
    assert 0 < of.low < of.high <= of.low + Fraction(5, 10**7)
    sigma = math.sqrt(of.low * (1 - of.low) / point["shots"])
    assert abs(point["value"] - of.low) < 4 * sigma


@cache
def of_script(paper, labels):
    """The whole noisy circuit of the script, and the detectors that discard a shot."""
    if paper == "2604.21472":
        import s2604_21472

        return s2604_21472.noisy_injection(*labels)
    from s2302_12292 import hook

    state, small, rounds, p, grown = labels
    return hook(state, published(paper)[labels]["end"], small, rounds, 15, p, grown)


def both(x: float, y: float) -> float:
    """That one of two independent errors happens, and not the other one."""
    return x * (1 - y) + y * (1 - x)


@named(LARGEST)
def test_the_errors_are_those_of_the_script(paper, labels, of):
    """The script has the whole experiment, and stim says what its errors flip. In both, the detectors of the first rounds have the same order."""
    of = of.of
    circuit, discard = of_script(paper, labels)
    number = {k: 1 << i for i, k in enumerate(discard)}
    assert len(number) == len(of.detectors)
    theirs: dict[int, float] = {}
    for error in circuit.detector_error_model(flatten_loops=True):
        if error.type == "error":
            v = sum(
                number.get(x.val, 0) for x in error.targets_copy() if x.is_relative_detector_id()
            )
            if v:
                theirs[v] = both(theirs.get(v, 0), error.args_copy()[0])
    ours: dict[int, float] = {}
    for row, times in Counter(map(tuple, of.shares)).items():
        for v, x in independent(row, of.unit).items():
            # an odd number of these places have this error
            ours[v] = both(ours.get(v, 0), (1 - (1 - 2 * x) ** times) / 2)
    assert ours == pytest.approx(theirs, rel=1e-9)


def independent(row: Sequence[tuple[int, int]], unit: int) -> dict[int, float]:
    """Independent errors with the same law as one error of this row, by the characters."""
    basis: list[int] = []
    for v, _ in row:
        for b in basis:
            v = min(v, v ^ b)
        if v:
            basis.append(v)
    products = [0]
    for b in basis:
        products += [x ^ b for x in products]
    law = dict.fromkeys(products, 0.0)
    for v, k in row:
        law[v] += k / unit
    law[0] += 1 - sum(k for _, k in row) / unit
    size = range(len(products))
    sign = [[1 - 2 * ((i & j).bit_count() % 2) for j in size] for i in size]
    logs = [math.log(sum(s * law[v] for s, v in zip(line, products, strict=True))) for line in sign]
    return {
        products[i]: (
            1 - math.exp(-2 * sum(map(float.__mul__, map(float, sign[i]), logs)) / len(law))
        )
        / 2
        for i in size[1:]
    }


def layers(circuit: stim.Circuit, places: Sequence, count: int) -> list[set]:
    """The gates of the first time steps, with the places of their qubits. Qubits without a place are left out."""
    steps = [set()]
    for op in circuit.flattened():
        if op.name == "TICK":
            steps.append(set())
            if len(steps) > count:
                return steps[:count]
        elif op.name in ("H", "S", "SQRT_X", "CZ", "R", "M"):
            for group in (
                op.target_groups() if op.name == "CZ" else [[x] for x in op.targets_copy()]
            ):
                on = frozenset(places[x.value] for x in group if x.value < len(places))
                if len(on) == len(group):
                    steps[-1].add((op.name, on))
    raise AssertionError("the circuit is shorter")


@pytest.mark.parametrize(
    "labels", [k for k in hooked.SHARES if k[3] == 0.001], ids=lambda k: hooked.SHARES[k].name
)
def test_the_program_is_the_first_rounds_of_the_script(labels):
    """The same gates in the same time steps on the same qubits."""
    import s2302_12292 as script

    state, small, rounds, _, grown = labels
    d = 15 if grown else small
    checks, inside = script.patch(d), script.data(d)
    # the script numbers the qubits in the order of their first use
    theirs = [q for q in checks if checks[q] == "X"] + [
        q for q in inside if script.start(*q) == "X"
    ]
    theirs += [q for q in checks if checks[q] == "Z"] + [
        q for q in inside if script.start(*q) == "Z"
    ]
    program = hooked.SHARES[labels].of.program
    ours = []
    for name in program.cases[0].qubits:
        letter, *at = re.fullmatch(r"(?:\w+\.)*([qxz])\[(\d+)(?:, (\d+))?\]", name).groups()
        i, j = divmod(int(at[0]), d) if letter == "q" else map(int, at)
        ours.append((2 * i, 2 * j) if letter == "q" else (2 * i - 1, 2 * j - 1))
    plain = hooked.SHARES[labels].of.plain
    count = plain.num_ticks
    assert count == 10 * rounds + (state == "i")
    circuit = of_script("2302.12292", labels)[0].without_noise()
    assert layers(plain, ours, count) == layers(circuit, theirs, count)


def test_the_assertions_as_people_read_them():
    head = "(1 − p)³⁷⁵·(1 + 49.066"
    of = injected.CURVES["corner", "Z", 5]
    lines = of.spec.splitlines()
    assert lines[:3] == ["theorem CornerZ5 (p : ℝ)", "0 ≤ p ≤ 1/200", "{ any state }"]
    assert lines[3].startswith(f"{{ {head}6·p + 1868.82·p² + 56335.1·p³ + ")
    assert lines[4] == "  ≤ ℙ[ d = 0 ] ≤"
    assert lines[5].startswith(f"  {head}7·p + 1868.83·p² + 56335.2·p³ + ")
    assert lines[6] == "L, s, e ← InjectZ(5, 2)(0)"
    assert of.points[Fraction(1, 1000)].spec.splitlines() == [
        "theorem CornerZ5_0_001 (p : ℝ)",
        "p = 1/1000",
        "{ any state }",
        "{ 0.7222008 ≤ ℙ[ d = 0 ] ≤ 0.7222010 }",
        *lines[6:],
    ]
    assert hooked.SHARES["i", 3, 2, 0.001, False].spec.splitlines() == [
        "theorem HookY3_2_0_001 (p : ℝ)",
        "p = 1/1000",
        "{ any state }",
        "{ 0.8039122 ≤ ℙ[ d = 0 ] ≤ 0.8039123 }",
        "q, s ← Hook(3, 2, 1)()",
        "  q : Surface(3), one logical qubit",
        "SI1000M(p)",
        "d ≔ s[0, i] | i ∈ {0..1}, s[0, 3], s[0, 7], s[0, i] ⊕ s[1, i] | i ∈ {0..7}",
        "no decoder",
    ]


def table(of):
    return _kept.Table(of.unit, len(of.detectors), tuple(map(tuple, of.shares)))


@pytest.mark.parametrize("p", [Fraction(1, 5000), Fraction(1, 2000), Fraction(1, 1000)])
def test_the_curve_is_the_sum_at_every_p(p):
    """The sum for one value of p, without the numbers of the curve, is between both ends."""
    of = hooked.CURVES["+", 5, 2, False]
    there = replace(of, p=p, noise=hooked.noise_of(hooked.PAPER)(p=p))
    value = _spectrum.kept_share(table(there)).kept
    low, high = (of.curve.at(p, x) for x in (of.curve.low, of.curve.high))
    assert low <= value[0] < value[1] <= high < low * (1 + Fraction(1, 10**6))


def test_the_numbers_of_a_small_circuit():
    """Three qubits with two checks: ℙ[ d = 0 ] = (1 − p)³ + p³, because no check sees three errors."""
    small = _kept.Table(10, 2, (((1, 1),), ((3, 1),), ((2, 1),)))
    of = _spectrum_curve.kept_curve(small, 1, count=4)
    assert (of.units, of.numbers) == (((1, 3),), (1, 0, 0, 1))
    assert of.low == ((1, 0), (0, 0), (0, 0), (1, 0))
    assert of.last == 4  # 3 + 6/10 + 10/100 + …
    p = Fraction(1, 20)
    assert of.at(p, of.low) <= (1 - p) ** 3 + p**3 <= of.at(p, of.high)


def test_only_the_checks_in_the_corner_count():
    all_, some = hooked.CURVES["i", 3, 2, False], hooked.CURVES["i", 3, 2, True]
    assert (len(all_.detectors), len(some.detectors)) == (12, 16)
    assert all(b <= 2 * 224 for bits in some.detectors for b in bits)


def test_a_very_long_table_is_cut_with_a_shift():
    """The kernel has a quick way for 2^e up to e = 2²⁴. Above it the text has another command, and the other lines stay."""
    usual = injected.CURVES["corner", "Z", 5]
    assert not usual.curve.wide
    long = replace(usual)
    long.__dict__["curve"] = replace(usual.curve, width=_spectrum_curve.POWER)
    assert long.curve.wide
    lines = [x for x in usual.lean.splitlines() if "digit_tables" not in x]
    others = [x for x in long.lean.splitlines() if "digit_tables" not in x]
    others.remove("import LogicalQ.SpectrumWide")
    assert others == lines
    assert "\ndigit_tables digits" in usual.lean and "\nwide_digit_tables digits" in long.lean
