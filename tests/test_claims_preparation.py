"""`kept_rate`: both ends of the error rate of a program that prepares a state hold for what is sampled, and the theorem for every p agrees with the one for one p."""

import itertools
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.certify import _kept, _spectrum_curve
from scalerqec.claims import kept_rate
from scalerqec.claims.schemes.preparation import events, final_checks
from scalerqec.logicalq import *
from scalerqec.logicalq.library import Color


@code
def Rep3():
    ensures(parameters(3, 1, 1), X̄ == X[0] * X[1] * X[2], Z̄ == Z[0])
    return Z[0] * Z[1], Z[1] * Z[2]


@noise
def SD6(p: ℝ):
    requires(p <= 3 / 4)
    ensures(independent, local, each <= p, Pauli, implies(p == 0, ideal))
    return {
        gate2: after(depolarize2(p)),
        gate1: after(depolarize(p)),
        reset: after(flip(p)),
        measure: before(flip(p)),
        idle: depolarize(p),
    }


@program
def Cat():
    q = qubits()
    a = zero()
    q[0] = plus()
    q[1] = zero()
    q[2] = zero()
    tick()
    CX(q[0], q[1])
    tick()
    CX(q[1], q[2])
    tick()
    CX(q[0], a)
    tick()
    CX(q[2], a)
    tick()
    s = measure(Z(a))
    ensures(q in Rep3, 1 >> X̄(q), 1 >> (-1) ** s)
    return q, s


@program
def Zero():
    q = qubits()
    a = zero()
    q[0] = plus()
    q[2] = plus()
    q[6] = plus()
    q[1] = zero()
    q[3] = zero()
    q[4] = zero()
    q[5] = zero()
    tick()
    CX(q[2], q[1])
    CX(q[0], q[3])
    CX(q[6], q[5])
    tick()
    CX(q[2], q[3])
    CX(q[0], q[5])
    CX(q[6], q[4])
    tick()
    CX(q[2], q[4])
    CX(q[0], q[1])
    CX(q[6], q[3])
    tick()
    CX(q[0], a)
    tick()
    CX(q[1], a)
    tick()
    CX(q[2], a)
    tick()
    s = measure(Z(a))
    ensures(q in Color(3), 1 >> Z̄(q), 1 >> (-1) ** s)
    return q, s


@program
def Ones():
    q = qubits()
    q[0] = one()
    q[1] = one()
    q[2] = one()
    tick()
    ensures(q in Rep3, 1 >> -Z̄(q))
    return q


@pytest.mark.parametrize(("prepare", "p"), [(Cat, "1/50"), (Zero, "1/20"), (Ones, "1/5")])
def test_the_samples_are_between_both_ends(prepare, p):
    """Stim runs the circuit with its errors, and measures the operator of the event at the end."""
    rate = kept_rate(prepare, SD6, p=p)
    of = rate.by
    circuit = stim.Circuit(str(of.noisy.circuit))
    circuit.append_from_stim_program_text(
        "MPP " + "*".join(f"{a}{of._block[i]}" for i, a in of._on)
    )
    shots = 400_000
    results = circuit.compile_sampler(seed=7).sample(shots)
    flipped = [results[:, [of._numbers[x] for x in bit]].sum(axis=1) % 2 for bit in of.bits]
    kept = ~np.any(flipped, axis=0)
    few, many = map(float, rate.often())
    assert abs(kept.mean() - few) < 5 * (few * (1 - few) / shots) ** 0.5 and many - few < 1e-9
    low, high = map(float, rate.at())
    found = (results[kept, -1] != of.minus).mean()
    assert abs(found - low) < 5 * (high / kept.sum()) ** 0.5 and high - low < 1e-8


@pytest.mark.parametrize(("prepare", "rules"), [(Cat, "CurveUnits"), (Zero, "CurveRate")])
def test_one_theorem_for_every_p(prepare, rules):
    curve = kept_rate(prepare, SD6, up_to="1/100", at=["1/1000", 0.01])
    assert "0 ≤ p ≤ 1/100" in curve.spec and curve.ways[0].form == "Rated"
    for p in ("1/100", "1/1000", "1/3000"):
        one = kept_rate(prepare, SD6, p=p)
        for wide, narrow in ((curve.at(p), one.at()), (curve.often(p), one.often())):
            assert wide[0] <= narrow[0] <= narrow[1] <= wide[1]
            assert wide[1] < (1 + Fraction(1, 100)) * wide[0]
    lean = curve.proof.lean
    assert f"import LogicalQ.{rules}\n" in lean
    assert (
        f"theorem {curve.name}_at_1_1000 :" in lean and f"theorem {curve.name}_at_1_100 :" in lean
    )


def test_errors_that_flip_only_the_event():
    """The numbers for d alone are changed to the P₀ of both sums: the same probability, with other factors in front."""
    rows = [[(1, 2), (2, 2), (3, 2)], [(2, 5)], [(3, 1)], [(1, 4)], [(2, 1)]]
    table = _kept.Table(100, 1, tuple(map(tuple, rows)))
    alone, both = (
        _spectrum_curve.kept_curve(_kept.Table(100, n, table.rows), 1, 6, exact=True)
        for n in (1, 2)
    )
    assert alone.units != both.units
    changed = _spectrum_curve.with_units(alone, both.units)
    for x in (Fraction(1, 100), Fraction(1, 1000)):
        ways = itertools.product(
            *([(0, 1 - sum(k for _, k in row) * x), *((f, k * x) for f, k in row)] for row in rows)
        )
        value = Fraction(0)
        for way in ways:
            flips, share = 0, Fraction(1)
            for f, k in way:
                flips, share = flips ^ f, share * k
            value += share * (flips % 2 == 0)
        for of in (alone, changed):
            p = x * of.unit
            assert of.at(p, of.low) <= value <= of.at(p, of.high) < (1 + 10 * x**2) * value
    assert all(a <= b for a, b in zip(alone.numbers, changed.numbers, strict=True))


def test_the_event_and_the_checks_come_from_the_program():
    assert [list(events(x)) for x in (Cat, Zero, Ones)] == [["X̄"], ["Z̄"], ["−Z̄"]]
    assert "e[i] ← M(S[i](q))" in str(final_checks(Zero).text)
    rate = kept_rate(Zero, SD6, p="1/1000")
    assert "ℙ[ Z̄(q) ≠ 1 | d = 0 ]" in rate.spec and "\nd ≔ s, e[i] | i ∈ {0..5}\n" in rate.spec
    # the same operator, letter by letter
    word = kept_rate(Zero, SD6, event="ZZZIIII", p="1/1000", name="Word")
    assert "ℙ[ ZZZ(q[0], q[1], q[2]) ≠ 1 | d = 0 ]" in word.spec and word.name == "Word"
    assert "one logical qubit, ZZZ(q[0], q[1], q[2]) = Z̄(q)" in word.spec
    assert word.at() == rate.at()
    minus = kept_rate(Ones, SD6, event="-Z̄", p="1/100")
    assert "ℙ[ Z̄(q) ≠ −1 | d = 0 ]" in minus.spec


def test_the_file_has_all_layers():
    rate = kept_rate(Cat, SD6, p="1/100")
    assert rate.code.name == Rep3.name and rate.proof.theorems > 5
    assert (
        "theorem layers :" in rate.proof.lean and "theorem Cat : assertion.Holds" in rate.proof.lean
    )
    assert "✗ NOT PROVED: the proof is written down" in str(rate)
    assert "Kept: 4.238617e-02 to 4.238617e-02, for this p" in str(rate)


@program
def Early():
    q = qubits()
    q[0] = zero()
    q[1] = zero()
    q[2] = zero()
    ensures(q in Rep3, 1 >> Z̄(q))
    return q


@program
def Silent():
    q = qubits()
    q[0] = zero()
    q[1] = zero()
    q[2] = zero()
    tick()
    ensures(q in Rep3)
    return q


@program
def Other():
    a = qubits()
    a[0] = zero()
    a[1] = zero()
    a[2] = zero()
    tick()
    ensures(a in Rep3, 1 >> Z̄(a))
    return a


@program
def Wait(q: Rep3):
    tick()
    s = measure(S[0](q))
    ensures(1 >> (-1) ** s)
    return q, s


@program
def Always():
    q = qubits()
    a = one()
    q[0] = zero()
    q[1] = zero()
    q[2] = zero()
    tick()
    s = measure(Z(a))
    ensures(q in Rep3, 1 >> Z̄(q), 1 >> -((-1) ** s))
    return q, s


@pytest.mark.parametrize(
    ("prepare", "wanted", "why"),
    [
        (Early, {"p": 0.01}, "no time steps"),
        (Silent, {"p": 0.01}, "says nothing about a logical operator"),
        (Other, {"p": 0.01}, "a block with the name q"),
        (Wait, {"p": 0.01}, "q goes in"),
        (Always, {"p": 0.01}, "neither about a result that is 0"),
        (Ones, {}, "either p, or up_to"),
        (Ones, {"p": 0.01, "up_to": 0.01}, "either p, or up_to"),
        (Ones, {"p": 2}, "between 0 and 1"),
        (Ones, {"up_to": "1/300", "at": [0.1]}, "not between 0 and 1/300"),
        (Ones, {"up_to": "2/301"}, "the largest p has to be 1/n"),
        (Ones, {"p": 0.01, "event": "ZZ"}, "one of the letters"),
        (Ones, {"p": 0.01, "event": "ZZI"}, "no logical operator of Rep3"),
        (Ones, {"p": 0.01, "event": "Z̄"}, "is not always 1"),
        (Ones, {"p": 0.01, "event": "X̄"}, "is not always 1"),
    ],
)
def test_what_it_is_not_for(prepare, wanted, why):
    with pytest.raises(ValueError, match=why):
        kept_rate(prepare, SD6, **wanted)


def test_a_theorem_is_about_its_own_p():
    with pytest.raises(ValueError, match=r"about p = 1/100\. `up_to`"):
        kept_rate(Ones, SD6, p=0.01).at(0.02)
    curve = kept_rate(Ones, SD6, up_to="1/100")
    with pytest.raises(ValueError, match="every p, so this needs one"):
        curve.often()
    with pytest.raises(ValueError, match="not about 1/50"):
        curve.at("1/50")


def test_the_page_shows_it():
    page = (Path(__file__).parents[1] / "docs/claims.md").read_text(encoding="utf-8")
    source = Path(__file__).read_text(encoding="utf-8")
    steps = source[source.index("def Zero():") :].partition("    s = measure")[0]
    assert steps in page
    rate = kept_rate(Zero, SD6, up_to="1/100", at=["1/1000"])
    assert f"```text\n{rate.spec}\n```" in page
    low, high = map(float, rate.at("1/1000"))
    assert f"{low:.7e} … {high:.7e}".replace("e-07", "e-7") in page
    assert all(f"{float(x):.5f}" == "0.95137" for x in rate.often("1/1000"))
