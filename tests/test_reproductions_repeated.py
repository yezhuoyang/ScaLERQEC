"""Theorems about the mean number of rounds for distance 5, 7 and 9 of 2208.05601: the rules, the sums for the counter, the circuit, both ends and the text."""

import json
import re
import sys
from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from itertools import product
from pathlib import Path

import numpy as np
import pytest
import stim

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

import p2208_05601_rounds as rounds  # noqa: E402
from noises import noise_of  # noqa: E402
from repeated import Repeated, Rule  # noqa: E402

from scalerqec import codes  # noqa: E402
from scalerqec.claims.schemes import parts  # noqa: E402
from scalerqec.logicalq.library import Color  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:.*NOT PROVED", "ignore:.*is not proved")


@pytest.mark.parametrize("t", (2, 3))
@pytest.mark.parametrize("name", rounds.RULES)
def test_the_rules_are_those_of_the_paper(name, t):
    """For each word of comparisons, the calls end where the function of the study ends them. The first comparison is that of the first result with 0."""
    study, rule = import_module("s2208_05601"), rounds.rule_of(name, t)
    if t == 2:
        written = rounds.RULES[name]
        assert (rule.calls, rule.most, rule.equal) == (written.calls, written.most, written.equal)
        assert {*rule.words} == {*written.words} and rule.zero == written.zero
    for equal in product((False, True), repeat=min(rule.comparisons, 10)):
        changes = [not x for x in equal]
        ends = next(
            (
                r
                for r in range(1, len(changes) + 1)
                if study.RULES[name](changes[:r], t) is not None
            ),
            len(changes) + 1,
        )
        assert rule.rounds(equal) == ends


@pytest.mark.parametrize("t", (2, 3, 4))
@pytest.mark.parametrize("name", rounds.RULES)
def test_the_sum_for_large_p_is_at_most_the_counter(name, t):
    """The limit minus the multiples of the comparisons that say equal, for each word"""
    rule = rounds.rule_of(name, t)
    many = rule.comparisons
    (most, _), (later, _), *first = rule.singles
    assert most == many + 1 and bool(first) == (name == "adaptive weak")
    places = [k for k in range(1, many) if (k + 1) % rule.period == 0]
    assert -later == sum(many - k for k in places)
    if many <= 10:
        for equal in product((False, True), repeat=many):
            lost = sum(many - k for k in places if equal[k]) + many * (bool(first) and equal[0])
            assert most - lost <= rule.rounds(equal) <= most


def test_a_sum_on_the_other_side_is_an_error():
    rounds.WEAK.check()
    with pytest.raises(ValueError, match="and the counter"):
        replace(rounds.WEAK, low=({"000": 4, "001": -1},)).check()
    with pytest.raises(ValueError, match="and the counter"):
        replace(rounds.WEAK, high=({"000": 4, "011": -1, "100": -2},)).check()


def test_products_have_a_comparison_between_them():
    rule = Rule("Some", most=6)
    assert rule.sum({"00000": 5, "01011": -2, "10010": 1, "01100": -1}) == (
        (5, ()),
        (-1, ((False, 2),)),
        (1, ((False, 1), (True, 1))),
        (-2, ((False, 1), (False, 2))),
    )


def _faults(circuit):
    out = {}
    for x in circuit.detector_error_model(approximate_disjoint_errors=True).flattened():
        if x.type == "error":
            flips = frozenset(map(str, x.targets_copy()))
            p, q = out.get(flips, 0), x.args_copy()[0]
            out[flips] = p + q - 2 * p * q
    return out


@pytest.mark.parametrize("d", (5, 7, 9))
def test_the_round_is_that_of_the_study(d):
    """The same errors flip the same results and leave the same errors behind, up to the numbers of the qubits and the checks."""
    p, study, code = 0.01, import_module("s2208_05601"), Color(d)
    ours = [frozenset(np.flatnonzero(x)) for x in code.check_matrices(unproved=True).hx]
    theirs = [frozenset(np.flatnonzero(x)) for x in codes.color_code(d).hx]
    order, to = _numbers(theirs, ours)
    assert tuple(order) == rounds.ORDER[d]
    groups = [(b, [to[q] for q in sorted(face)]) for b in "ZX" for face in theirs]
    products = ["*".join(f"{b}{q}" for q in face) for b, face in groups]
    data, faces, logical = len(to), len(ours), "*".join(f"Z{q}" for q in range(d))
    look = f"MPP {' '.join(products)} {logical}"
    text = [look, *study.one_round(groups, data, p), look]
    many = [len(face) for _, face in groups]
    checks = len(groups)
    size, first, before, after = checks + 1 + sum(many) + checks + 1, checks + 1, {}, {}
    for k, n in enumerate(many):
        result = " ".join(f"rec[{i - size}]" for i in range(first, first + n))
        number = order[k % faces] + faces * (k < faces)
        before[number] = f"DETECTOR rec[{k - size}] {result}"
        after[number] = f"DETECTOR {result} rec[{k - checks - 1}]"
        first += n
    text += [some[i] for some in (before, after) for i in range(checks)]
    text += [f"OBSERVABLE_INCLUDE(0) rec[{checks - size}] rec[-1]"]
    old = _faults(stim.Circuit("\n".join(text)))
    noise = noise_of("2208.05601", "d = 3")(p=p, data=range(data))
    trial = rounds.shor_round(d).trial(observables="Z", unproved=True)
    new = _faults(trial.circuit(noise))
    assert old.keys() == new.keys() and len(old) > 300
    assert new == pytest.approx(old, rel=1e-9)


def _numbers(theirs, ours):
    """Which check of ours each of theirs is, and which qubit: the two pictures of the same patch differ only in these numbers."""

    def go(used):
        k = len(used)
        if k == len(theirs):
            qubits = range(len(frozenset().union(*ours)))
            at = {tuple(q in ours[j] for j in used): q for q in qubits}
            to = [at.get(tuple(q in x for x in theirs)) for q in qubits]
            return (used, to) if None not in to else None
        for j in {*range(len(ours))} - {*used}:
            same = len(ours[j]) == len(theirs[k]) and all(
                len(ours[j] & ours[i]) == len(theirs[k] & x)
                for i, x in zip(used, theirs, strict=False)
            )
            if same and (found := go([*used, j])):
                return found
        return None

    return go([])


@pytest.fixture(scope="module")
def published():
    items = json.loads((ROOT / "reproductions/published/2208.05601.json").read_text("utf-8"))
    name = "Average number of rounds, d = 5 to 9"
    points = next(x["points"] for x in items["items"] if x["name"] == name)
    return {("rounds", x["d"], x["rule"], x["p"]): x["value"] for x in points}


def test_both_ends_and_the_published_averages(published):
    """An average of the paper has some digits after the point and stands for all numbers that are rounded to it. One of them is not between the ends, and its page says so."""
    assert rounds.ON_CURVES.keys() == {k for k in published if k[1] == 5 or k[3] >= 0.01}
    not_in = []
    for labels, of in rounds.ON_CURVES.items():
        text = str(published[labels])
        value, half = Fraction(text), Fraction(1, 2 * 10 ** len(text.partition(".")[2]))
        assert of.low < of.high < Fraction(12, 10) * of.low
        if not (value - half <= of.high and of.low <= value + half):
            not_in.append((*labels[1:], value, of.low, of.high))
    assert [x[:4] for x in not_in] == [(5, "adaptive strong", 0.01, Fraction("4.96"))]
    assert not_in[0][4:] == (Fraction("4.9656"), Fraction("4.9802"))


def test_the_ends_of_the_curves_are_those_of_the_points():
    of = rounds.CURVES["adaptive weak"]
    assert isinstance(of, Repeated)
    p, one = Fraction(1, 1000), of.points[Fraction(1, 1000)]
    low, high = (of.value(x[0], p, up) for x, up in ((of.rule.low, False), (of.rule.high, True)))
    assert one.low <= low <= high <= one.high and high - low < Fraction(1, 50)


def test_large_p():
    """For p up to 1 − `least` the noise is that of `least`, and from 1/2 to 1 that of 1/2 without results that are flipped."""
    of = rounds.LIMITS[5]
    assert of.ranges == [(Fraction(1, 10), Fraction(9, 10)), (Fraction(1, 2), 1)]
    first, last = (x.top for x in of.quieter[False, 1])
    assert (
        Fraction(last[0], 10 ** last[1])
        < of.upper((False, 1))
        == Fraction(first[0], 10 ** first[1])
    )
    assert of.says("ShorLimit5", Fraction(1)).ends == (Fraction("8.9999"), 9)
    with pytest.raises(ValueError, match="and not about 1/100"):
        of.says("ShorLimit5", Fraction(1, 100))


def test_the_text():
    of = rounds.CURVES["adaptive weak"]
    assert "  until δ ∈ {00, 011, 100, 110}, at most 4 times" in of.spec
    assert "{ 4 − b₁ − b′₁ + 2·a₁·a′₁ − b₂ ≤ " not in of.spec  # the sum in the order of its terms
    text = of.points[Fraction(1, 1000)].spec.splitlines()
    assert text[:4] == [
        "theorem WeakRounds5_0_001 (p : ℝ)",
        "p = 1/1000",
        "{ q : Color(5), any state of the code }",
        "{ 2.4558 ≤ 𝔼[ rounds ] ≤ 2.4743 }",
    ]


def test_each_run_is_a_part_of_its_own():
    """The file is large, so Lean checks it in parts: one for each sum of the kernel."""
    of = rounds.LIMITS[5]
    assert of.large
    found = parts.divided(
        of.lean + "\nnamespace LogicalQ.Paper\nend LogicalQ.Paper\n", of.name, True
    )
    spaces = [re.findall(r"^namespace (E\S*)$", x.body, re.MULTILINE) for x in found]
    assert [x for x in spaces if x] == [[f"E1{a}.part{b}"] for a in ("", "first") for b in (1, 2)]
    # one theorem for each rule
    assert of.proofs == ["Stated.ShorLimit5", "Stated.StrongLimit5", "Stated.WeakLimit5"]
    assert all(f"theorem {x.partition('.')[2]} : " in of.lean for x in of.proofs)


def test_a_long_round_has_a_part_for_each_large_check():
    """For distance 7 and 9 the kernel compares the noise for one call, and each large check is a run of Lean of its own. For distance 5 nothing is cut."""
    of = rounds.LIMITS[7]
    text = of.lean + "\nnamespace LogicalQ.Paper\nend LogicalQ.Paper\n"
    found = {x.name: x.body for x in parts.divided(text, of.name, True)}
    first = {
        "Same": "in_line",
        "Reads": "gives",
        "Fits": "fits",
        "Flips": "calls1.still",
        "First": "calls1first.quiet",
    }
    for name, theorem in first.items():
        assert found[name].startswith(f"-- part {name}\ntheorem {theorem} : ")
    assert of.lean.count(".noise.fits ") == 2 and "calls1.noise" in found["Fits"]
    assert "tick.circuit = true := fits_times fits 1" in found["Fits"]
    assert ":= RepeatCalls.flows_of call fits quiet errors" in found["First"]
    assert "-- part " not in rounds.LIMITS[5].lean


def test_the_derivation_is_what_lean_prints():
    """Each line stands in the file, where Lean compares it with its own text, and each one but the last is used."""
    limit, curve = rounds.LIMITS[5], rounds.CURVES["adaptive weak"]
    for of, rules in (
        (limit, ["flow"] * 2 + ["large"] * 4 + ["words"] * 3),
        (curve, ["flow"] * 4 + ["words"] * 2 + ["digits", "top", "curve", "curve"] * 4 + ["mean"]),
    ):
        found = of.read
        assert [x.rule for x in found.lines] == [f"H-{x}" for x in rules]
        assert all(f'"{x.text}"' in of.lean for x in found.lines)
        used = {i for x in found.lines for i in x.uses} | {*found.ends}
        assert used == {*range(1, len(found.lines) + 1)}
    assert limit.read.about == ("E₁ ≔ ℙ[ s[r] = s[r + 1] ]", "E′₁ ≔ ℙ[ s[0] = 0 ]")
