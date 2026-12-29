"""`memory_curve`: one theorem for every number of rounds, and its ends hold for what is sampled."""

from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from scalerqec import SD6NoiseModel, codes
from scalerqec.certify._rates import digits
from scalerqec.claims import memory_curve
from scalerqec.claims.schemes.parts import divided
from scalerqec.logicalq.noises import SD6
from scalerqec.logicalq.rounds import SurfaceRound, SurfaceRoundCZ, memory_program


@pytest.fixture(scope="module")
def curve():
    return memory_curve(3)


def test_the_theorem_has_formulas_for_every_n(curve):
    assert "{ ℙ[ c ≠ L ] ≤ p²·((n + 1)·U − V), if n ≥ 3 }\n" in curve.spec
    assert "  U ≔ 615.8 + 1.008·10⁵·p\n" in curve.spec
    assert curve.by.formula.endswith("ℙ[ c ≠ L ] ≤ (n + 1)·p²·(615.8 + 1.008·10⁵·p)")
    assert "L, s, e ← Memory(3, n)(0)" in curve.spec
    assert "  an edge is what one error of SD6(p) flips" in curve.spec
    low, high = curve.at("1/10000", rounds=100)
    more, less = Fraction("615.8") + Fraction("10.08"), Fraction("657.2") + Fraction("16.36")
    assert high == Fraction(1, 10**8) * (101 * more - less - Fraction("0.2855"))
    assert low < high < 3 * low


@pytest.mark.parametrize("said", [(3, "uneven"), (3, "balanced"), (5, "uneven")])
def test_lean_has_checked_all_layers(said):
    curve = memory_curve(said[0], weights=said[1])
    assert curve.proof.answer.good, "run verified/prob/large_records.py"
    assert curve.proof.lean.count("\ntheorem layers : ") == 1


@pytest.mark.parametrize("rounds", [2, 9])
def test_a_lightest_set_fails_as_often_as_the_theorem_says(curve, rounds):
    noisy = curve.by.memory(3, rounds).trial(unproved=True).circuit(noise=SD6(p=Fraction(1, 1000)))
    shots = 400_000
    seen, flips = noisy.compile_detector_sampler(seed=3).sample(shots, separate_observables=True)
    decoder = curve.decoder(noisy.detector_error_model(decompose_errors=True))
    rate = np.mean(decoder.decode_batch(seen) != flips)
    low, high = map(float, curve.at("1/1000", rounds))
    error = 5 * (high / shots) ** 0.5
    assert low - error < rate < high + error


def test_the_program_is_only_a_value(curve):
    other = memory_curve(
        3, SD6, memory_program(SurfaceRound, tick=False, name="Mine"), name="Mine_3"
    )
    assert other.name == "Mine_3" and "L, s, e ← Mine(3, n)(0)" in other.spec
    assert other.at("1/1000") == curve.at("1/1000")
    with pytest.raises(ValueError, match="has to have 5 time steps"):
        memory_curve(3, memory=memory_program(SurfaceRound)).proof.lean
    with pytest.raises(ValueError):
        memory_curve(3, memory=memory_program(SurfaceRoundCZ, tick=False)).proof.lean


def test_what_it_is_not_about(curve):
    with pytest.raises(ValueError, match="needs one"):
        curve.at()
    with pytest.raises(ValueError, match="from 0 to 1/1000"):
        curve.at("1/100")
    with pytest.raises(KeyError, match="no theorem for distance 17"):
        memory_curve(17)


def test_a_large_file_is_cut_into_parts(curve):
    text = str(curve.proof.lean)
    names = [x.name for x in divided(text, curve.name, fine=True)]
    assert names[-1] == "" and {"Counts", "Fits", "Calm", "Round", "LastRound", "Links"} <= {*names}
    more = [x.name for x in divided(str(memory_curve(9).proof.lean), "SurfaceMemory_9", fine=True)]
    assert more[-1] == "" and {"Fits4", "Calm4", "Round5", "LastRound5"} <= {*more}


def test_the_decoder_has_the_graph_of_the_theorem(curve):
    """The circuit of `scalerqec.codes` numbers its detectors in another way. The weights are the same."""
    own = curve.by.memory(3, 4).trial(unproved=True).circuit(noise=SD6(p=Fraction(1, 1000)))
    other = SD6NoiseModel(1e-3).apply(
        codes.surface_code(3).memory(4, basis="Z", common_readout=True)
    )
    graphs = [
        decoder(x.detector_error_model(decompose_errors=True)).edges
        for decoder, x in ((curve.decoder, own), (curve.curve.decoder, other))
    ]
    mine, theirs = (Counter((e.weight, len(e.detectors), e.observables) for e in g) for g in graphs)
    assert mine == theirs and len({w for w, *_ in mine}) > 1


def test_the_page_shows_it(curve):
    page = (Path(__file__).parents[1] / "docs/claims.md").read_text(encoding="utf-8")
    assert f"```text\n{curve.spec}\n```" in page
    for d, rounds in ((3, 3), (3, 100), (5, 5), (5, 100)):
        ends = [memory_curve(d).at(p, rounds) for p in ("1/1000", "1/10000", "1/1000000")]
        row = [f"{digits(low, '≥', 3)} … {digits(high, '≤', 3)}" for low, high in ends]
        assert f"\n| {d} | {rounds} | {' | '.join(row)} |\n" in page
