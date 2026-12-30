"""`Certified`: both ends for a program with many detectors, against the sum over all patterns where this is possible, and against samples."""

from dataclasses import replace
from fractions import Fraction

import numpy as np
import pytest

pymatching = pytest.importorskip("pymatching")
pytest.importorskip("numba")

from scalerqec.claims.schemes import certified, parts  # noqa: E402
from scalerqec.claims.schemes.certified import Certified, CertifiedProgram  # noqa: E402
from scalerqec.claims.schemes.near import Near  # noqa: E402
from scalerqec.logicalq import *  # noqa: E402
from scalerqec.logicalq.noises import SD6  # noqa: E402
from scalerqec.logicalq.rounds import SurfaceRound, memory_program  # noqa: E402

P = Fraction(1, 1000)


@program
def Loop(n: ℕ):
    # Four qubits in a square. Each side is a Z check, and the product of all four is 1. L is the sum of their results in the first round.
    q = qubits()
    z = qubits()
    x = qubits()
    v = bits()
    d = bits(n - 1, 4)
    for j in range(4):
        q[j] = plus()
    for t in range(n):
        for i in range(4):
            z[i] = zero()
        x[0] = plus()
        tick()
        for i in range(4):
            CX(q[i], z[i])
        tick()
        for i in range(4):
            CX(q[(i + 1) % 4], z[i])
        tick()
        for i in range(4):
            CX(x[0], q[i])
            tick()
        H(x[0])
        tick()
        for i in range(4):
            v[t, i] = measure(Z(z[i]))
        measure(Z(x[0]))
    L = v[0, 0] ^ v[0, 1] ^ v[0, 2] ^ v[0, 3]
    for t in range(n - 1):
        for i in range(4):
            d[t, i] = v[t, i] ^ v[t + 1, i]
    ensures(1 >> (-1) ** L, all(1 >> (-1) ** d[t, i] for t in range(n - 1) for i in range(4)))
    return L, d


@pytest.fixture(scope="module")
def loop():
    return CertifiedProgram.at("Loop4", Loop(4), SD6(p=P), P)


@pytest.fixture(scope="module")
def near():
    trial = memory_program(SurfaceRound)(3, 3).trial(unproved=True)
    return Near("Memory33", trial, SD6(p=P), P, 3, 1)


@pytest.fixture(scope="module")
def memory(near):
    return Certified.of(near)


def _sum(of):
    """Both ends from the sum over all patterns of the same detectors."""
    found, _ = Near.found.func(of)
    return Fraction(found.low, found.unit), Fraction(found.high, found.unit)


def _sampled(of, shots=400_000):
    circuit = of.noised
    fired, flips = circuit.compile_detector_sampler(seed=3).sample(shots, separate_observables=True)
    graph = pymatching.Matching(circuit.detector_error_model(decompose_errors=True))
    return np.mean(graph.decode_batch(fired) != flips)


def test_a_memory_has_the_sum_between_its_ends(memory):
    low, high = _sum(memory)
    assert memory.low <= low <= high <= memory.high < 1.2 * memory.low


def test_smaller_steps_give_a_larger_lower_end(memory):
    usual, closer = (replace(memory, most=0, closer=x) for x in (False, True))
    low, _ = _sum(memory)
    assert usual._found_low < closer._found_low <= low
    assert usual.high == closer.high


def test_the_decoder_gets_the_checks_of_the_kind_of_L(memory, near):
    assert len(memory.bits[0]) == 16 and len(near.bits[0]) == 24
    assert (
        "d ≔ s[0, i] | i ∈ {4..7}, s[r, i] ⊕ s[r + 1, i] | r ∈ {0..1}, i ∈ {4..7}, e[i]"
        in memory.spec
    )
    assert '.each "r" 0 1 "i" 4 3 fun r i =>' in memory.reads
    # the edges that flip L are the same as with all detectors
    flips = [sorted(w for _, o, w in x.edges if o) for x in (memory, replace(near, scale=10_000))]
    assert flips[0] == flips[1]


def test_the_lower_end_is_for_every_decoder(loop):
    """The best decoder of a small program is found by a sum over all patterns. A matching decoder can lose more."""
    size = 1 << loop.graph.detectors
    chance = np.zeros(2 * size)
    chance[0], values = 1, np.arange(2 * size)
    for row in loop.shares:
        kept = 1 - sum(k for _, k in row) / loop.unit
        chance = kept * chance + sum(k / loop.unit * chance[values ^ v] for v, k in row)
    best = np.minimum(chance[:size], chance[size:]).sum()
    assert 0.99 * best < loop.low < best < _sum(loop)[1] <= loop.high


@pytest.mark.parametrize("name", ["loop", "memory"])
def test_matching_fails_as_often_as_the_theorem_says(name, request):
    of, shots = request.getfixturevalue(name), 400_000
    rate, error = _sampled(of, shots), 4 * (float(of.high) / shots) ** 0.5
    assert of.low - error < rate < of.high + error


def test_the_statement(loop):
    assert (
        loop.spec
        == """\
theorem Loop4 (p : ℝ)
p = 1/1000
{ any state }
{ 5.392·10⁻⁴ ≤ ℙ[ c ≠ L ] ≤ 9.468·10⁻⁴ }
L, d ← Loop(4)()
SD6(p)
c ← D(d), for Blossom and every other decoder D with
  c = L(C), where ∂C = d, and C is at most 1/100 heavier than a lightest such set of edges
  an edge with the probability P under SD6(p) weighs ln((1 − P)/P)"""
    )


def test_the_regions_have_a_file_of_their_own(loop):
    assert {*loop.files} == {"Above.lean", "Below.lean", "certificate.txt", "circuit.stim"}
    text = loop.lean + "".join(f"-- file {name}\n{x}" for name, x in loop.files.items())
    by = {x.name: x for x in parts.divided(text, loop.name)}
    assert {"Above", "Below"} <= {*by}
    assert "LerProof.Syndromes.lost" in by["Below"].body
    assert "LerProof.Circuit.regions_table" in loop.lean and "Below.region1" in loop.lean
    assert not any(x in text for x in ("sorry", "axiom ", "native_decide"))


def test_the_lower_end_can_be_from_pairs_of_sets_of_errors(near):
    of = Certified.of(near)
    walks = replace(of, most=0, scale=10_000)._closed()
    assert "WalksProof.lean" in walks.files and "run_law" in walks.lean
    assert 0 < walks.low < of.high == walks.high


def test_ends_that_the_search_does_not_find_are_refused(loop):
    with pytest.raises(ValueError, match="the search has the lower end"):
        _ = replace(loop, ends=("0.0006", loop.ends[1])).files


@pytest.fixture(scope="module")
def long():
    return CertifiedProgram.at("Loop19", Loop(19), SD6(p=P), P, ends=("0", "1"))


def test_more_than_64_detectors_have_the_finest_weights_that_blossom_allows(long):
    """A lightest set for 72 detectors can have 72 edges. They have to weigh less than 2²³ together."""
    of = long
    heaviest = max(w for *_, w in of.edges)
    assert len(of.bits[0]) == of.graph.detectors == 72
    assert of.scale % 1000 == 0 and 0.9 * 2**23 < 72 * heaviest < 2**23
    # and they are fine enough for sets that are up to 1/100 heavier than a lightest one
    assert of.tolerance == (of.scale // 100 + 72, of.scale // 100 - 72)
    assert of.lean  # with larger weights, the text of Blossom is refused


def test_a_text_with_many_detectors_has_the_places_of_the_bits(long, monkeypatch):
    assert "LogicalQ.WeighsFast" in long._also and "masksOf" not in long.lean
    monkeypatch.setattr(certified, "MANY", 71)
    of = replace(long)
    assert "LogicalQ.WeighsOnce" in of._also and "LerProof.SameQuick" not in of._also
    assert all(x in of.lean for x in ("LerProof.masksOf", "LerProof.sharesOf", "fits_once 73"))
    assert "Weighs.sharp_short 60" in of.lean and len(of.lean) < len(long.lean)
    names = [[x.name for x in parts.divided(y.lean, "Loop19", fine=True)] for y in (long, of)]
    assert [x for x in names[1] if x not in names[0]] == ["Known"]
