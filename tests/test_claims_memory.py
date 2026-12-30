"""`memory_rate`: the form of theorem for a memory is chosen, and its ends hold for what is sampled."""

from dataclasses import fields, replace
from fractions import Fraction

import numpy as np
import pymatching
import pytest

from scalerqec.claims import memory_rate
from scalerqec.claims.schemes import memory as module
from scalerqec.claims.schemes.curved import Curved
from scalerqec.claims.schemes.curved_kinds import CurvedKinds
from scalerqec.claims.schemes.few import Few
from scalerqec.logicalq import *
from scalerqec.logicalq import noises
from scalerqec.logicalq.library import Surface
from scalerqec.logicalq.rounds import SurfaceRound, direct_round, memory_program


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


Memory = memory_program(SurfaceRound)


@pytest.fixture(scope="module")
def exact():
    return memory_rate(Memory(3, 3), SD6, p="1/100")


def test_matching_fails_as_often_as_the_theorem_says(exact):
    low, high = exact.at()
    assert high / low < 1.01 and exact.ways[0].form == "Near" and len(exact.ways) == 1
    circuit = Memory(3, 3).trial(unproved=True).circuit(noise=SD6(p=Fraction(1, 100)))
    shots = 200_000
    syndromes, flips = circuit.compile_detector_sampler(seed=5).sample(
        shots, separate_observables=True
    )
    graph = pymatching.Matching(circuit.detector_error_model(decompose_errors=True))
    rate = np.mean(graph.decode_batch(syndromes) != flips)
    error = 5 * (float(high) / shots) ** 0.5
    assert low - error < rate < high + error


def test_one_theorem_for_every_p(exact):
    curve = memory_rate(Memory(3, 3), SD6, up_to="1/100", at=["1/100", "1/1000"])
    assert "0 ≤ p ≤ 1/100" in curve.spec and curve.ways[0].form == "Curved"
    low, high = curve.at("1/100")
    assert low <= exact.at()[0] and exact.at()[1] <= high < 1.25 * low
    assert curve.at(0.0003)[0] > 0
    assert "theorem Memory_3_3_at_1_1000 :" in curve.proof.lean
    with pytest.raises(ValueError, match="every p, so this needs one"):
        curve.at()
    with pytest.raises(ValueError, match="not about 1/50"):
        curve.at("1/50")
    with pytest.raises(ValueError, match="not between 0 and 1/100"):
        memory_rate(Memory(3, 3), SD6, up_to="1/100", at=["1/50"])


@noise
def Uneven(p: ℝ):
    """Three rates: the results are bad, the gates are good."""
    requires(p <= 1 / 7)
    ensures(independent, local, each <= 7 * p, Pauli, implies(p == 0, ideal))
    return {
        gate2: after(depolarize2(p)),
        gate1: after(depolarize(p / 4)),
        measure: before(flip(7 * p)),
        reset: nothing,
    }


@pytest.mark.parametrize("model", [noises.SI1000, Uneven])
def test_one_theorem_for_every_p_if_the_rates_are_not_the_same(model):
    """The probability of no error is in front, with each rate in its place. Both ends are close to those of the sum for one p."""
    curve = memory_rate(Memory(3, 2), model, up_to="1/200", at=["1/1000"], copies=2)
    assert [way.form for way in curve.ways] == ["CurvedKinds"]
    for p in ("1/200", "1/1000", "1/50000"):
        one = memory_rate(Memory(3, 2), model, p=p, copies=2).at()
        low, high = curve.at(p)
        assert low <= one[0] <= one[1] <= high < 1.25 * low
    lean = curve.proof.lean
    assert "import LogicalQ.RangeKinds\n" in lean and "S.counted_kinds" in lean
    assert "theorem unit_Memory_3_2_at_1_1000 : InUnitMemory_3_2_at_1_1000" in lean
    # for smaller p fewer numbers are enough
    small = memory_rate(Memory(3, 2), model, up_to="1/2000").ways[0].of
    assert small.terms < curve.ways[0].of.terms < 7


def test_the_two_forms_agree_about_the_same_noise():
    """With SD6 every form is possible. One writes the ends with (1 − p)ⁿ, the other with the probability of no error."""
    plain = memory_rate(Memory(3, 2), SD6, up_to="1/200").ways[0].of
    kinds = CurvedKinds(**{f.name: getattr(plain, f.name) for f in fields(plain)})
    assert type(plain) is Curved and kinds.counts == plain.counts
    for p in (Fraction(1, 200), Fraction(1, 5000)):
        (a, b), (c, d) = ([of.at(end, p) for end in of.series] for of in (plain, kinds))
        assert abs(a - c) < 0.001 * a and abs(b - d) < 0.001 * b
    with pytest.raises(ValueError, match="the form for this is CurvedKinds"):
        some = memory_rate(Memory(3, 2), noises.SI1000, up_to="1/200").ways[0].of
        Curved(**{f.name: getattr(some, f.name) for f in fields(some)}).series


def test_only_the_quiet_shots_count():
    """The theorem for every p, the one for p = 1/100, and samples say the same."""
    curve = memory_rate(Memory(3, 2), SD6, up_to="1/100", at=["1/1000"], keep="rounds")
    one = memory_rate(Memory(3, 2), SD6, p="1/100", keep=12)
    assert [x.ways[0].form for x in (curve, one)] == ["KeptRange", "NearKept"]
    assert "only the shots with d[0..11] = 0 count" in curve.spec and "0 ≤ p ≤ 1/100" in curve.spec
    for wide, narrow in ((curve.often(0.01), one.often()), (curve.at(0.01), one.at())):
        assert wide[0] <= narrow[0] <= narrow[1] <= wide[1] < 1.001 * wide[0]
    circuit = Memory(3, 2).trial(unproved=True).circuit(noise=SD6(p=Fraction(1, 100)))
    d, flips = circuit.compile_detector_sampler(seed=3).sample(1_000_000, separate_observables=True)
    kept = ~d[:, :12].any(axis=1)
    graph = pymatching.Matching(circuit.detector_error_model(decompose_errors=True))
    rate = np.mean(graph.decode_batch(d[kept]) != flips[kept])
    assert abs(kept.mean() - float(one.often()[0])) < 5 * 0.0005
    assert abs(rate - float(one.at()[0])) < 5 * (rate / kept.sum()) ** 0.5


def test_only_the_quiet_shots_with_other_rates():
    curve = memory_rate(Memory(3, 2), noises.SI1000, up_to="1/200", keep="rounds")
    one = memory_rate(Memory(3, 2), noises.SI1000, p="1/200", keep="rounds")
    assert [x.ways[0].form for x in (curve, one)] == ["KeptRange", "NearKept"]
    for wide, narrow in ((curve.often(0.005), one.often()), (curve.at(0.005), one.at())):
        assert wide[0] <= narrow[0] <= narrow[1] <= wide[1] < 1.001 * wide[0]
    # the unit is p/30, and a measurement has 150 of them
    assert "found.shared assertion names 30 150 1 200 shares" in curve.proof.lean


def test_fewer_bits_to_keep():
    """More bits are left for the decoder. If two answers are possible for some of them, the ends are further apart."""
    some = [memory_rate(Memory(3, 2), SD6, up_to="1/100", keep=k) for k in (12, 10, 8)]
    apart = [float(high / low) for low, high in (x.at("1/1000") for x in some)]
    assert 1 < apart[0] < 1.0001 < 1.01 < min(apart[1:]) < max(apart[1:]) < 1.5
    with pytest.raises(ValueError, match="there are 16 detectors"):
        memory_rate(Memory(3, 2), SD6, p="1/100", keep=17)
    with pytest.raises(ValueError, match="copies and keep"):
        memory_rate(Memory(3, 2), SD6, p="1/100", keep=12, copies=2)
    assert memory_rate(Memory(3, 2), SD6, p="1/100").often() == (1, 1)


def test_quiet_shots_with_many_detectors(monkeypatch):
    """One and two errors are counted exactly, and the others only as shots that count. So the ends have those of the sum over all patterns between them."""
    quiet = {"up_to": "1/200", "at": ["1/1000"], "keep": "rounds"}
    all_ = memory_rate(Memory(3, 2), SD6, **quiet)
    monkeypatch.setattr(module, "ALL", 3)
    few = memory_rate(Memory(3, 2), SD6, **quiet)
    assert [x.ways[0].form for x in (all_, few)] == ["KeptRange", "KeptFew"]
    for wide, narrow in (
        (few.often("1/1000"), all_.often("1/1000")),
        (few.at("1/1000"), all_.at("1/1000")),
    ):
        assert wide[0] <= narrow[0] <= narrow[1] <= wide[1] < 1.2 * wide[0]
    monkeypatch.undo()
    rounds = memory_rate(Memory(3, 5), SD6, **quiet)
    assert rounds.ways[0].form == "KeptFew"
    low, high = rounds.at("1/1000")
    assert 5.4e-5 < low < high < 6.6e-5
    with pytest.raises(ValueError, match="18 are the most for one p"):
        memory_rate(Memory(3, 5), SD6, p="1/1000", keep="rounds")
    with pytest.raises(ValueError, match="the lower end would be 0"):
        memory_rate(Memory(5, 2), SD6, **quiet)


def test_few_errors_say_less_and_nothing_else():
    """The two forms count in other ways, so one is a check of the other one."""
    near = memory_rate(Memory(3, 3), SD6, p="1/2000").by
    few = Few(**{f: getattr(near, f) for f in near.__dataclass_fields__})
    assert 0 < few.low <= near.low <= near.high <= few.high < 1.3 * few.low


def test_more_rounds_need_another_form():
    rate = memory_rate(Memory(3, 5), SD6, p="1/10000")
    assert [way.form for way in rate.ways] == ["Few", "Near"]
    assert "24 detectors count for L, and 18 are the most" in str(rate)
    low, high = rate.at()
    assert 1 < high / low < 1.5
    # more rounds fail more often
    assert low > memory_rate(Memory(3, 3), SD6, p="1/10000").at()[1]


def test_the_weights_are_fine_enough_for_the_decoders():
    """If their rounding were larger than `within`, the theorem could not be about these decoders, and Lean would say no after some minutes."""
    few = memory_rate(Memory(3, 5), SD6, p="1/10000").by
    assert few.graph.detectors == 40 and few.tolerance[1] >= 0
    with pytest.raises(ValueError, match="with 40 detectors .* they need the scale 800"):
        assert replace(few, scale=100).tolerance


def test_one_theorem_for_every_p_with_more_detectors():
    curve = memory_rate(Memory(3, 4), SD6, up_to="1/500", at=["1/1000", "1/10000"], copies=2)
    assert [way.form for way in curve.ways] == ["Ranged", "Curved"]
    assert "1/1000000000 ≤ p ≤ 1/500" in curve.spec and "for every decoder D with" in curve.spec
    # the ends for one p come from another count of the same errors
    one = memory_rate(Memory(3, 4), SD6, p="1/10000", copies=2).at()
    low, high = curve.at("1/10000")
    assert 0.9 * high < low <= one[1] and one[0] <= high
    assert curve.at("1/500")[1] < 5 * curve.at("1/500")[0]
    lean = curve.proof.lean
    assert "theorem unit_Memory_3_4_at_1_1000 : InUnitMemory_3_4_at_1_1000" in lean
    assert "Stated.unit_Memory_3_4_at_1_10000⟩" in lean
    with pytest.raises(ValueError, match="about 1/1000000000 ≤ p ≤ 1/500, and not about 1/400"):
        curve.at("1/400")
    with pytest.raises(ValueError, match="Ranged: with p = 1/100 there are too many errors"):
        memory_rate(Memory(3, 4), SD6, up_to="1/100")
    with pytest.raises(ValueError, match="Ranged: 4 edges are not enough to flip L"):
        memory_rate(Memory(5, 2), SD6, up_to="1/2000")


def test_the_file_has_all_layers(exact):
    lean = exact.proof.lean
    assert exact.proof.theorems == lean.count("#print axioms ") > 10
    assert "theorem layers :" in lean and "theorem Memory_3_3 : assertion.Holds" in lean
    assert exact.code.name == Surface(3).name
    assert exact.name == "Memory_3_3" and str(exact.spec) in str(exact)
    assert "✗ NOT PROVED: the proof is written down" in str(exact)
    named = memory_rate(Memory(3, 2), SD6, p=0.001, name="Two_rounds", copies=4)
    assert named.name == "Two_rounds" and "theorem unit : InUnit" in named.proof.lean
    assert named.at("1/1000") == named.at(0.001) == named.at()
    with pytest.raises(ValueError, match=r"about p = 1/1000\. `up_to`"):
        named.at(0.002)


def test_what_it_is_not_for(monkeypatch):
    with pytest.raises(ValueError, match="either p, or up_to"):
        memory_rate(Memory(3, 3), SD6)
    with pytest.raises(ValueError, match="either p, or up_to"):
        memory_rate(Memory(3, 3), SD6, p=0.001, up_to=0.01)
    with pytest.raises(ValueError, match="CurvedKinds: up to p = 1/50 an edge of the graph has no"):
        memory_rate(Memory(3, 2), noises.SI1000, up_to="1/50")
    with pytest.raises(ValueError, match="up to p = 1/20 .* take a smaller `up_to`"):
        memory_rate(Memory(3, 2), SD6, up_to="1/20")
    with pytest.raises(ValueError, match="no memory of one code with two rounds or more"):
        memory_rate(Memory(3, 1), SD6, p=0.001)
    with pytest.raises(ValueError, match="no memory of one code with two rounds or more"):
        memory_rate(direct_round(Surface(3)), SD6, p=0.001)
    # the search for larger patches needs the extra "proofs"
    monkeypatch.setattr(
        module.Certified, "of", lambda base: (_ for _ in ()).throw(ImportError("no numba"))
    )
    with pytest.raises(
        ValueError,
        match="Few: two errors never make every close set give another value; Certified: no numba",
    ):
        memory_rate(Memory(5, 2), SD6, p=0.001)


def test_the_example_with_several_rates_is_recorded():
    curve = memory_rate(Memory(3, 3), noises.SI1000, up_to="1/200", at=["1/1000", "1/10000"])
    assert "(1 − 2·p)²¹·(1 − 5·p)²¹·(3535.05·p² + 679712·p³" in curve.spec
    assert curve.proof.answer.good, "run verified/prob/large_records.py"


def test_the_example_with_more_detectors_is_recorded():
    curve = memory_rate(Memory(3, 5), noises.SD6, up_to="1/500", at=["1/1000", "1/10000"])
    assert "(1 − 244.7·p)·2840.4·p² ≤ ℙ[ c ≠ L ] ≤ 2897.1·p² + 2441031·p³" in curve.spec
    assert curve.proof.answer.good, "run verified/prob/large_records.py"
