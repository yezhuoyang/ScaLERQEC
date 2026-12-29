"""One theorem for all small p about a state that is kept only if all results are 0: the numbers of its formulas, both ends, and the text."""

import math
import re
import sys
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "reproductions"))

import bounds
import p2409_17595 as states
import theorems

from scalerqec.certify import _kept, _spectrum_curve
from scalerqec.claims.schemes.whole import whole

PAPER = "2409.17595"
SMALL = states.CURVES[0, "bell", 3]


@pytest.fixture
def recorded(monkeypatch):
    """As if Lean had checked all of them with the rules of today."""
    monkeypatch.setattr(
        theorems, "record", lambda of: {"says": of.says, "lean": "v0", "seconds": 1}
    )


@pytest.mark.parametrize("labels", states.ON_CURVES, ids=str)
def test_the_curve_is_close_to_the_theorem_for_one_p(labels):
    """The older theorem adds up all errors at this p, up to an error of 10⁻⁹. The ends of the curve are further out, but at most 0.3 %."""
    of, one = states.ON_CURVES[labels], states.THEOREMS[labels]
    for (low, high), (first, last) in ((of.often, one.often), (of.ends, one.ends)):
        assert low <= last and first <= high  # the ends of both are rounded
        assert 0.997 * first < low and high < 1.003 * last
        assert low <= high


def test_every_published_value_has_a_curve():
    assert states.ON_CURVES.keys() == states.THEOREMS.keys()
    assert [len(x.points) for x in states.CURVES.values()] == [6, 5, 3, 3]


def _all_ways(rows, bits, count, unit):
    """The numbers N and A from their definition: the ways to have k errors that flip no bit of d, with or without the event. After division by P₀ a place can
    also have no error in more than one way: its factor is 1 + s·y/(1 − r·y), where s are the shares of its errors and r is their sum."""
    states_ = {0: [1] + [0] * (count - 1)}
    for row in rows:
        rate = sum(k for v, k in row if v)
        if not rate:
            continue
        after = {v: list(x) for v, x in states_.items()}
        for v, x in states_.items():
            later = [0] * count
            for k in range(1, count):
                later[k] = rate * later[k - 1] + x[k - 1]
            for flips, share in row:
                if flips:
                    some = after.setdefault(v ^ flips, [0] * count)
                    for k in range(count):
                        some[k] += share * later[k]
        states_ = after
    none = states_.get(0, [0] * count)
    event = states_.get(1 << bits, [0] * count)
    return [a + b for a, b in zip(none, event, strict=True)], event


def test_the_numbers_are_those_of_all_ways():
    """A small circuit, where all patterns of flips fit into a table."""
    rows = [
        [(1, 1), (2, 1), (3, 1)],
        [(5, 2)],
        [(5, 1), (6, 1), (3, 1)],
        [(2, 3)],
        [(1, 1), (7, 1), (6, 1)],
        [(3, 1)],
    ]
    bits, unit, top, count = 2, 4, 50, 5
    first, second = (
        _spectrum_curve.kept_curve(
            _kept.Table(unit * top, n, tuple(map(tuple, rows))), unit, count, exact=True
        )
        for n in (bits, bits + 1)
    )
    kept, event = _all_ways(rows, bits, count, unit)
    assert [*first.numbers] == kept
    assert [a - b for a, b in zip(first.numbers, second.numbers, strict=True)] == event


def _exactly(rows, bits, p, unit):
    """ℙ[ d = 0 ] and ℙ[ d = 0 and the event ]"""
    table = {0: Fraction(1)}
    for row in rows:
        after = {v: x * (1 - sum(k for _, k in row) * p / unit) for v, x in table.items()}
        for (v, x), (flips, share) in product(table.items(), row):
            after[v ^ flips] = after.get(v ^ flips, 0) + x * share * p / unit
        table = after
    event = table.get(1 << bits, Fraction())
    return table[0] + event, event


@pytest.mark.parametrize("p", [Fraction(1, 10**5), Fraction(1, 700), SMALL.p])
def test_both_ends_hold_for_a_part_of_the_circuit(p):
    """A sum over all patterns is possible for the first places of the program."""
    unit, shares = SMALL.shares
    bits, one = len(SMALL.bits), unit // SMALL.p.denominator
    rows = tuple(map(tuple, shares[:60]))
    of = _spectrum_curve.kept_curve(_kept.Table(unit, bits, rows), one, 6, exact=True)
    kept, _ = _exactly(rows, bits, p, one)
    assert of.at(p, of.low) <= kept <= of.at(p, of.high) < Fraction(1001, 1000) * kept


def test_the_formulas_have_no_negative_numbers_and_one_last_term():
    for of in states.CURVES.values():
        k, K, f, F = of.polynomials
        assert len(k) == len(f) == of.count == len(K) - 1 == len(F) - 1
        assert all(n >= 0 for x in (k, K, f, F) for n, _ in x)
        assert k[0] == K[0] == (1, 0) and f[:3] == F[:3] == ((0, 0),) * 3
        assert K[-1] == F[-1]  # both have the same term for all others together


def test_the_text_of_the_assertion_and_of_a_point():
    text = SMALL.spec.splitlines()
    assert text[:3] == ["theorem BellPairs (p : ℝ)", "0 ≤ p ≤ 1/500", "{ any state }"]
    assert text[3] == "{ P₀(p)·k(p) ≤ ℙ[ d = 0 ] ≤ P₀(p)·K(p),"
    assert text[4] == "  f(p)/K(p) ≤ ℙ[ YYYYYYY(q) ≠ 1 | d = 0 ] ≤ F(p)/k(p) }"
    assert text[-1] == "no decoder: only the shots with d = 0 count"
    point = states.ON_CURVES[0, "bell", 3, 0.001]
    some = point.spec.splitlines()
    assert some[:3] == ["theorem BellPairs_0_001 (p : ℝ)", "p = 1/1000", "{ any state }"]
    assert re.fullmatch(r"\{ 0\.\d+ ≤ ℙ\[ d = 0 \] ≤ 0\.\d+,", some[3])
    assert some[5:] == text[10:]
    with pytest.raises(ValueError, match="formulas in p"):
        _ = SMALL.ends


def test_the_file_has_every_point_and_no_way_out():
    text = whole(SMALL, states.code(None))
    for name in SMALL.published:
        assert f"theorem {name} : at_{name}.Holds" in text
        assert f"Stated.at_{name}.Holds" in text[text.index("theorem layers") :]
    assert not any(x in text for x in ("sorry", "axiom ", "native_decide"))
    assert whole(states.ON_CURVES[0, "bell", 3, 0.001], states.code(None)) == text


def test_the_derivation_has_a_rule_for_each_line():
    (of,) = [x for x in theorems.curves(PAPER) if x.of is SMALL]
    rows = theorems.derivation(of)
    rules = [
        re.match(r"by (?:H-)?([\w ]+)", x.strip())[1] for x in rows if x.startswith("       by")
    ]
    assert rules == ["flow", "the kernel", "sum", "sum", *["weaken"] * 4]
    assert rows[-1] == "  ∴  the theorem, by Born's rule, lines 5, 6, 7 and 8"


def test_each_published_value_uses_the_curve(recorded):
    files = {}
    for number in bounds.numbers(PAPER):
        said = theorems.said(PAPER, number.item.name, number.known)
        if said is None:
            continue
        files.setdefault(said.by.file, []).append(number.known["p"])
        line = bounds.line(number, {})
        assert line["layers"]["decoder"][0] == bounds.NEEDLESS
        assert line["kept"] == [*map(str, said.often)]
        assert said.how.endswith(f"from the theorem for all p ≤ {said.by.of.of.p}")
    assert {name: len(x) for name, x in files.items()} == {
        f"{PAPER} {of.name}": len(of.points) for of in states.CURVES.values()
    }


def test_without_a_record_of_the_curve_the_older_theorems_count(monkeypatch):
    curves = {f"{PAPER} {of.name}" for of in states.CURVES.values()}
    some = {"says": "a theorem", "lean": "v0", "seconds": 1}
    monkeypatch.setattr(theorems, "record", lambda of: None if of.file in curves else some)
    for number in bounds.numbers(PAPER):
        if said := theorems.said(PAPER, number.item.name, number.known):
            assert said.by.of in states.THEOREMS.values()


def test_the_largest_p_is_one_over_a_number():
    from dataclasses import replace

    with pytest.raises(ValueError, match="1/n"):
        _ = replace(SMALL, p=Fraction(2, 101), noise=states._noise(Fraction(2, 101))).curves
    assert math.isclose(float(SMALL.p), 0.002)
