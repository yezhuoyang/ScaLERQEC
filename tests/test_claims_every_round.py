"""`memory_curve`: one theorem for every number of rounds, and its ends hold for what is sampled."""

import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim

from scalerqec import SD6NoiseModel, codes
from scalerqec.certified import CertifiedOneBasis
from scalerqec.certify._curves import kinds
from scalerqec.certify._rates import digits
from scalerqec.claims import memory_curve
from scalerqec.claims.schemes.parts import divided
from scalerqec.logicalq.noises import SD6
from scalerqec.logicalq.rounds import SurfaceRound, SurfaceRoundCZ, memory_program
from scalerqec.matching import Edge, Unsupported

ROOT = Path(__file__).parents[1]
RULES = ("src/scalerqec/certify/lean", "src/scalerqec/written/lean", "verified/prob")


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


@pytest.mark.parametrize(
    "said",
    [
        *((3, "uneven"), (5, "uneven"), (7, "uneven"), (9, "uneven")),
        *((3, "balanced"), (3, "near"), (5, "near")),
    ],
)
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
    assert names[-1] == "" and {"Fits", "Calm", "Round", "LastRound", "Links"} <= {*names}
    more = [x.name for x in divided(str(memory_curve(9).proof.lean), "SurfaceMemory_9", fine=True)]
    assert more[-1] == "" and {"Fits4", "Calm4", "Round2", "LastRound2"} <= {*more}
    more = [
        x.name for x in divided(str(memory_curve(11).proof.lean), "SurfaceMemory_11", fine=True)
    ]
    assert {"Calm15", "Noisy4"} <= {*more}


@pytest.mark.parametrize("d, weights", [(3, "uneven"), (3, "near")])
def test_the_counts_need_no_mathlib(d, weights):
    of = memory_curve(d, weights=weights)
    parts = {x.name: x for x in divided(str(of.proof.lean), of.name, of.by.small_parts)}
    counts = [f"{of.name}_{x}" for x in ("upper", "left", "sure", "lower")]
    assert [x for x in parts if parts[x].beside] == counts
    assert [x for x in parts if {*counts} & {*parts[x].needs}] == [""]
    seen, new = set[str](), list(counts)
    while new:  # all rules that they import, directly or not
        name = new.pop()
        files = (ROOT / x / f"{name.replace('.', '/')}.lean" for x in RULES)
        own = parts[name].text if name in parts else ""
        text = own or next((x.read_text(encoding="utf-8") for x in files if x.exists()), "")
        assert text, f"{name} is not one of our files"
        new += {*re.findall(r"^import (\S+)", text, re.MULTILINE)} - seen
        seen |= {*new}
    assert "LerProof.EveryCertain" in seen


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
    for d, rounds in ((x, n) for x in (3, 5, 7, 9) for n in (x, 100)):
        ends = [memory_curve(d).at(p, rounds) for p in ("1/1000", "1/10000", "1/1000000")]
        row = [f"{digits(low, '≥', 3)} … {digits(high, '≤', 3)}" for low, high in ends]
        assert f"\n| {d} | {rounds} | {' | '.join(row)} |\n" in page


def noisy_memory(curve, rounds, p):
    trial = curve.by.memory(curve.by.distance, rounds).trial(unproved=True)
    return trial.circuit(noise=SD6(p=Fraction(p)))


def only(circuit, keep):
    """The circuit with these detectors only. No error flips more than two of them, so Stim does not have to split any."""
    out, seen = stim.Circuit(), 0
    for op in circuit.flattened():
        if op.name != "DETECTOR" or seen in keep:
            out.append(op)
        seen += op.name == "DETECTOR"
    return out


@pytest.mark.parametrize("distance", [3, 5])
def test_the_weights_of_pymatching_are_in_the_ranges(distance):
    """This is calculated for some p and some numbers of rounds. It is no proof."""
    curve = memory_curve(distance, weights="near")
    for part in (1, "9/10", "1/2", "1/10", "1/10000", "1/1000000000"):
        for rounds in (1, 2, 6):
            circuit = noisy_memory(curve, rounds, curve.by.p * Fraction(part))
            model = circuit.detector_error_model(decompose_errors=True)
            assert curve.covers(model)
            check = curve._check(model)
            keep = [v for v in range(model.num_detectors) if check(v) >= curve.by._first]
            whole = only(circuit, keep).detector_error_model()
            found = kinds(distance, whole, lambda v: check(keep[v]))
            assert curve.by.covers((kind, e.weight) for kind, e in found)


def test_the_ranges_have_an_end():
    curve = memory_curve(3, weights="near")
    model = noisy_memory(curve, 3, "1/100").detector_error_model(decompose_errors=True)
    assert not curve.covers(model)
    with pytest.raises(Unsupported, match="not in the ranges"):
        curve.decoder(model)
    small = noisy_memory(curve, 3, "1/1000").detector_error_model(decompose_errors=True)
    assert not memory_curve(3).covers(small)
    with pytest.raises(ValueError, match="no theorem about the circuit alone"):
        curve.curve
    with pytest.raises(KeyError, match="only for 3 and 5"):
        memory_curve(7, weights="near")


@pytest.mark.parametrize("weights", ["uneven", "balanced"])
def test_which_weights_a_theorem_is_about(weights):
    """One factor for all edges is allowed, and `decoder` has the weights of the text."""
    curve = memory_curve(3, weights=weights)
    model = noisy_memory(curve, 3, "1/1000").detector_error_model(decompose_errors=True)
    names = [kind for kind, _ in kinds(3, model, curve._check(model))]
    own = [e.weight for e in curve.decoder(model).edges]
    assert curve.by.covers(zip(names, own)) and curve.by.covers(zip(names, [7 * w for w in own]))
    assert not curve.by.covers(zip(names, [w + 1 for w in own]))


def test_a_decoder_with_weights_in_the_ranges_fails_as_often_as_the_theorem_says():
    """PyMatching, the program `matching` with the same weights, and with weights drawn from the ranges."""
    curve = memory_curve(3, weights="near")
    circuit, shots = noisy_memory(curve, 3, "1/1000"), 400_000
    model = circuit.detector_error_model(decompose_errors=True)
    seen, flips = circuit.compile_detector_sampler(seed=5).sample(shots, separate_observables=True)
    low, high = map(float, curve.at("1/1000", 3))
    named, draw = kinds(3, model, curve._check(model)), np.random.default_rng(7)
    ends = [getattr(curve.by.ranges, kind) for kind, _ in named]
    some = [int(draw.integers(1000 * a, 1000 * b, endpoint=True)) for a, b in ends]
    assert curve.by.covers(zip([kind for kind, _ in named], some))
    drawn = [Edge(w, e.detectors, e.observables) for w, (_, e) in zip(some, named)]
    for decoder in (
        pymatching.Matching.from_detector_error_model(model),
        curve.decoder(model),
        CertifiedOneBasis(model, edges=drawn),
    ):
        rate, error = np.mean(decoder.decode_batch(seen) != flips), 5 * (high / shots) ** 0.5
        assert low - error < rate < high + error


def test_the_page_shows_the_ranges():
    page = (Path(__file__).parents[1] / "docs/claims.md").read_text(encoding="utf-8")
    lines = memory_curve(3, weights="near").spec.split("\n")
    assert "```text\n" + "\n".join(lines[-6:]) + "\n```" in page
    for d, rounds in ((3, 3), (3, 100), (5, 5), (5, 100)):
        curve, row = memory_curve(d, weights="near"), ""
        for p in ("1/1000", "1/10000", "1/1000000"):
            if Fraction(p) <= curve.by.p:
                low, high = curve.at(p, rounds)
                row += f"{digits(low, '≥', 3)} … {digits(high, '≤', 3)} "
            row += "| "
        assert f"\n| {d} | {rounds} | {row.strip()}\n" in page
