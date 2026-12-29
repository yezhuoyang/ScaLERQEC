"""The theorems with all layers are about the published numbers, and their records are for the files of today."""

import json
import re
import sys
from dataclasses import replace
from fractions import Fraction
from importlib import import_module
from pathlib import Path

import numpy as np
import pymatching
import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

import bounds  # noqa: E402
import p2307_10147 as patches  # noqa: E402
import p2409_17595 as kept  # noqa: E402
import p2502_07150 as nine  # noqa: E402
import p2511_15177 as tori  # noqa: E402
import s2409_17595 as study  # noqa: E402
import theorems  # noqa: E402

from scalerqec import logical_error_rate  # noqa: E402
from scalerqec.certify import _decoders  # noqa: E402
from scalerqec.claims.derived import read_back  # noqa: E402
from scalerqec.claims.schemes import (  # noqa: E402
    near,
    walked,
    whole,
)
from scalerqec.claims.schemes.form import ONE_PROGRAM  # noqa: E402
from scalerqec.language.lean import fingerprint  # noqa: E402
from scalerqec.logicalq import _files  # noqa: E402

ABOUT = {"1108.5738": 24, "2511.15177": 3}
"""For so many published numbers, the theorems give the exact value."""


@pytest.fixture
def recorded(monkeypatch):
    """As if Lean had accepted all of them with the rules of today."""
    some = {"says": "a theorem", "lean": "v0", "seconds": 1}
    monkeypatch.setattr(theorems, "record", lambda of: some)


@pytest.mark.parametrize("paper", ABOUT)
def test_what_a_theorem_says_is_the_published_number(paper):
    found = 0
    for number in bounds.numbers(paper):
        said = theorems.said(paper, number.item.name, number.known)
        if said and said.low == said.high:
            found += 1
            point = number.point
            if "high" in point:  # f(3) of UT(6) is a sample
                assert point["low"] < float(said.low) < point["high"]
            else:
                assert float(said.low) == pytest.approx(point["value"], rel=1.01 * point["reading"])
    assert found == ABOUT[paper]


@pytest.mark.parametrize("paper", ABOUT)
def test_a_number_with_all_layers_is_reproduced(paper, recorded):
    some = [(x, theorems.said(paper, x.item.name, x.known)) for x in bounds.numbers(paper)]
    done = [bounds.line(x, {}) for x, s in some if s and s.low == s.high]
    assert len(done) == ABOUT[paper]
    for line in done:
        assert line["kind"] == "exact" and line["lower"]["shot"] == line["upper"]["shot"]
        assert {word for word, _ in line["layers"].values()} == {bounds.PROVED}


def test_the_rates_of_a_torus(recorded):
    """Several sets of the fewest flips can flip different logical operators, so the ends are not the same."""
    some = list(bounds.numbers("2511.15177", ["code = RT, d = 6, p"]))
    assert [x.known["p"] for x in some] == [0.002, 0.004, 0.01, 0.03, 0.08]
    for number in some:
        line, value = bounds.line(number, {}), number.point["value"]
        low, high = bounds.shots(line).values()
        assert line["kind"] == "both ends" and 1.2 < high / low < 1.31
        assert low < value < high or bounds.beyond(number, bounds.shots(line)) < 1
        assert f"The upper end is {float(high / low):.3g} times the lower one" in bounds.shown(
            number, line
        )
        assert (
            "every decoder that answers with a set of the fewest errors"
            in line["lower"]["decoders"]
        )
    ends = [[*map(float, bounds.shots(bounds.line(x, {})).values())] for x in some]
    apart = [high / low - 1 for low, high in ends]
    assert (round(min(apart), 2), round(max(apart), 2)) == (0.21, 0.31)
    point = some[0].point
    assert point["value"] / ends[0][1] - 1 == pytest.approx(0.03, abs=0.005)
    assert np.log(point["high"] / point["low"]) / 3.92 == pytest.approx(0.13, abs=0.005)
    says = theorems.says("2511.15177")
    assert all(x in says for x in ("by 21 to 31 %", "3 % above the upper end", "own error is 13 %"))


def test_the_torus_of_the_theorem_is_the_torus_of_the_study():
    """The theorem has X errors and Z checks, the study has Z errors and X checks. Both ends are the same for the circuit of the study."""
    import s2511_15177 as rare

    from scalerqec.certify import _groups
    from scalerqec.certify._model import read_circuit

    of = theorems.theorems("2511.15177")["RT", 6, 0.01].of
    trial = rare.bit_flips("RT", 6)
    circuit = trial.circuit(noise=rare.flips(0.01))
    model = circuit.detector_error_model()
    graph = [e._replace(weight=of.fine[0]) for e in _decoders.blossom_graph(model)]
    found = _groups.search(graph, read_circuit(circuit), 100, near=of.tolerance[0])
    assert (found.lower, found.upper) == (of.low, of.high)


SAMPLES = {"X": ("Memory33Z", 53, 152_134, 0.0035), "Z": ("Memory33X", 52, 144_292, 0.0043)}
"""The numbers of 2307.10147 with a theorem, by the basis of the paper: its name, the failures and the shots, and how far the published value is below."""


@pytest.mark.parametrize("basis", SAMPLES)
def test_a_sample_a_little_outside_of_narrow_ends(basis, recorded):
    """It is reproduced, and the scoreboard says where the sample is and how large its own error is."""
    name, failures, shots, below = SAMPLES[basis]
    (number,) = bounds.numbers("2307.10147", [f"basis = {basis}, h = 3, w = 3, p = 0.001"])
    said = theorems.said("2307.10147", number.item.name, number.known)
    assert said.by.of.name == name and said.low < said.high < said.low * 1.0001
    assert 1 - number.point["value"] / float(said.low) == pytest.approx(below, abs=1e-4)
    assert (number.point["failures"], number.point["shots"]) == (failures, shots)
    line = bounds.line(number, {})
    assert line["kind"] == "both ends"
    assert {word for word, _ in line["layers"].values()} == {bounds.PROVED}
    shot = bounds.shots(line)
    assert (
        bounds.where(number, shot) == "a sample of the proved rate, within one standard deviation"
    )
    text = bounds.facts(number, shot)
    assert f"{failures} failures of {shots:,}, a number of shots that we assume" in text
    assert 0.4 < float(text.rpartition(" ")[2]) < 0.6  # the probability of so few failures
    assert failures**-0.5 == pytest.approx(0.14, abs=0.003)


def test_the_ends_of_all_patches_of_2307_10147():
    """The samples lie between the ends, if these come from tables, and a little outside of the narrow ones. The page says so."""
    apart, factors = {}, {}
    for number in bounds.numbers("2307.10147"):
        labels = tuple(number.known[x] for x in ("basis", "h", "w"))
        said = theorems.said("2307.10147", number.item.name, number.known)
        low, high, value = float(said.low), float(said.high), number.point["value"]
        near_to = min(max(value, low), high)
        if labels in patches.SUMS:
            apart[labels] = round(100 * (value / near_to - 1), 2)
            assert high < 1.005 * low
        else:
            assert value == near_to
            factors[labels] = high / low
    assert {*apart, *factors} == {*patches.THEOREMS}
    assert [apart[x] for x in patches.SUMS] == [-0.35, -0.43, 0.09, 0.05]
    assert 1.95 < min(factors.values()) < max(factors.values()) < 5.5
    text = theorems.says("2307.10147")
    assert "0.3 and 0.4 % below, and 0.09 and 0.05 % above" in text
    assert "a factor of 2 to 5.5 apart" in text


@pytest.mark.parametrize(
    "paper, number",
    [*((patches, (b, 3, 3)) for b in "XZ"), *((nine, p) for p in nine.VALUES)],
    ids=str,
)
def test_pymatching_is_close_to_a_lightest_set(paper, number):
    """For each pattern of the detectors that count for L, and each one of the others: the edges of PyMatching weigh at most `delta` more than the
    lightest ones with the exact weights, and its answer is what they flip. The papers decode with PyMatching."""
    of = (paper.ALONE if paper is nine else paper.THEOREMS)[number]
    weights = [x / near.SCALE for x in of.fine]
    number_of = {tuple(sorted(at)): i for i, (at, _, _) in enumerate(of.edges)}
    assert len(number_of) == len(of.edges)
    matching = pymatching.Matching(
        of.trial.circuit(noise=of.noise).detector_error_model(decompose_errors=True)
    )
    heavier, parts = 0.0, [part for part, _ in of.halves]
    assert sorted(d for part in parts for d in part) == [*range(of.graph.detectors)]
    for part in parts:
        bit = {d: 1 << i for i, d in enumerate(part)}
        count = 1 << len(part)
        lightest = np.full(count, np.inf)
        lightest[0] = 0
        for (at, _, _), weight in zip(of.edges, weights):
            assert {*at} <= bit.keys() or not {*at} & bit.keys()
            if {*at} <= bit.keys():
                other = np.arange(count) ^ sum(bit[d] for d in at)
                lightest = np.minimum(lightest, lightest[other] + weight)
        patterns = np.zeros((count, of.graph.detectors), np.uint8)
        patterns[:, part] = np.arange(count)[:, None] >> np.arange(len(part)) & 1
        answers, most = matching.decode_batch(patterns)[:, 0], 0.0
        for s, pattern in enumerate(patterns):
            pairs = matching.decode_to_edges_array(pattern)
            chosen = [number_of[tuple(sorted(int(d) for d in pair if d >= 0))] for pair in pairs]
            assert sum(of.edges[i][1] for i in chosen) % 2 == answers[s]
            most = max(most, sum(weights[i] for i in chosen) - lightest[s])
        heavier += most
    assert heavier <= of.delta


def test_blossom_has_to_be_close_enough():
    """The weights of `Blossom` are whole numbers, 100·ln((1 − P)/P) rounded. For p = 0.005 this is not within 1/100."""
    of = nine.ALONE[0.005]
    assert [len(part) for part, _ in of.halves] == [16, 8] and of.delta == Fraction(1, 20)
    assert "LerProof.Syndromes.near_halves" in of._close
    with pytest.raises(ValueError, match="Blossom is only within 0.041"):
        _ = replace(of, delta=Fraction(1, 100)).halves


def _cultivated():
    """The published numbers of 2409.17595 with a theorem, and what it says."""
    for number in bounds.numbers("2409.17595"):
        if said := theorems.said("2409.17595", number.item.name, number.known):
            yield number, said


def test_the_rates_of_the_shots_that_are_kept(recorded):
    """Each theorem has both numbers, and the counts of the paper are close to them."""
    some = [*_cultivated()]
    assert len(some) == 17
    assert {x.known.get("state") for x, _ in some} == {"S", "Z", None}
    for number, said in some:
        assert said.by.of.p == Fraction(str(number.known["p"]))
        line = bounds.line(number, {})
        assert line["kind"] == "both ends"
        words = {layer: word for layer, (word, _) in line["layers"].items()}
        assert words.pop("decoder") == bounds.NEEDLESS and {*words.values()} == {bounds.PROVED}
        for low, high in (map(Fraction, line["kept"]), bounds.shots(line).values()):
            assert low < high < low * (1 + Fraction(1, 300))
        p, count, taken = float(said.often[0]), number.point["shots"], number.point["taken"]
        assert abs(count - p * taken) < 3 * (p * (1 - p) * taken) ** 0.5
        assert (
            abs(number.point["failures"] - float(said.low) * count)
            < 3 * number.point["failures"] ** 0.5
        )
        text = bounds.keeps(number, line)
        assert text.startswith(
            f"A shot is kept with the probability {p:.6g}; the paper kept {count:,}"
        )
        assert text in bounds.shown(number, line)


@pytest.mark.parametrize(
    "which",
    [("S", 0, 0, 0.001), ("Z", 0, 0, 0.001), (0, "bell", 3, 0.001), (0, "teleport", 3, 0.001)],
)
def test_a_theorem_is_about_the_circuit_of_the_study(which):
    """The study has the perfect measurements of its own trial. Its rate and the share of its shots are those of the theorem."""
    state, injection, _, p = which
    trial = study.cultivated(state) if state else study.injected(injection)
    found = logical_error_rate(
        trial, noise=study.strength(p), postselect="detectors", method="exact"
    )
    of = kept.ALONE[which]
    assert float(of.ends[0]) == pytest.approx(found.ler, rel=1e-6)
    assert float(of.often[0]) == pytest.approx(found.kept, rel=1e-6)


def _injected(memory=False):
    """The published numbers of 2604.21472 about injected states at distance 3, or about the memory, and what a theorem says about them."""
    for number in bounds.numbers("2604.21472"):
        if number.known.get("d") != 3:
            continue
        said = theorems.said("2604.21472", number.item.name, number.known)
        if said and ("basis" in number.known) == memory:
            yield number, said


def test_a_second_file_about_a_paper():
    """The memory of 2604.21472 has its own file with an `ABOUT`. Its four samples lie between the ends, and nobody has to add it to a list."""
    some = [*_injected(memory=True)]
    assert [x.known for x, _ in some] == [
        {"basis": basis, "d": 3, "p": p} for basis in "ZX" for p in (0.001, 0.002)
    ]
    assert all(said.low <= number.point["value"] <= said.high for number, said in some)
    assert {said.by.file for _, said in some} == {"2604.21472 Planar3Z", "2604.21472 Planar3X"}
    assert "every p ≤ 1/500" in theorems.says("2604.21472")
    assert theorems.decoders("2604.21472").count("lightest set") == 2


@pytest.mark.parametrize("paper", theorems.PAPERS)
def test_what_a_file_says_about_its_theorems(paper):
    for one in theorems.groups(paper):
        assert one.paper == paper
        assert one.theorems or one.curves
        # both have the same labels, and a function for them can be about more
        assert callable(one.labels) or {
            len(x) if isinstance(x, tuple) else 1 for x in (*one.theorems, *one.curves)
        } == {len(one.labels)}
    assert "{n}" in theorems.names(paper) or theorems.facts(paper) or paper == "2511.15177"
    files = [x.file for one in theorems.groups(paper) for x in one.files]
    assert len({*files}) == len(files)


def test_the_numbers_of_injected_states(recorded):
    """For each of the eight theorems the paper has two numbers: how many shots count, and their error rate."""
    some = [*_injected()]
    assert len(some) == 16 and len({said.by.name for _, said in some}) == 8
    for number, _ in some:
        line, share = bounds.line(number, {}), number.item.name == near.SHARE
        assert line["kind"] == "both ends" and ("kept" in line) == (not share)
        words = {layer: word for layer, (word, _) in line["layers"].items()}
        assert words.pop("decoder") == (bounds.NEEDLESS if share else bounds.PROVED)
        assert {*words.values()} == {bounds.PROVED}
        low, high = bounds.shots(line).values()
        assert low < high < low * (1 + Fraction(1, 10**7))
        count, tries = number.point["failures"], number.point["shots"]
        assert abs(count - low * tries) < 3 * (float(low * (1 - low)) * tries) ** 0.5
        assert ("kept shots of" in bounds.shown(number, line)) == share


def test_how_far_the_samples_of_injected_states_are_from_the_ends():
    """None of them is between its ends, which are narrow. The page says so."""
    apart = []
    for number, said in _injected():
        count, tries, value = (number.point[x] for x in ("failures", "shots", "value"))
        assert value == pytest.approx(count / tries, rel=1e-5)
        assert not said.low <= value <= said.high
        own = (value * (1 - value) / tries) ** 0.5
        apart.append(min(abs(value - float(end)) for end in (said.low, said.high)) / own)
    assert round(max(apart), 1) == 2.1 and sum(x < 1 for x in apart) == 9
    text = theorems.says("2604.21472")
    assert "outside of the ends" in text
    assert "2.1 standard deviations of the paper's own counts, and 9 of the 16 by less" in text


def test_the_three_rates_of_color_codes(recorded):
    """The theorems are about bit flips. The circuit noise of the same paper has other numbers, and no theorem."""
    done = {}
    for number in bounds.numbers("2404.07482"):
        if said := theorems.said("2404.07482", number.item.name, number.known):
            assert number.item.name == "Bit flips"
            done[number.known["d"], number.known["p"]] = bounds.line(number, {})
            assert said.low <= said.high < Fraction(11, 10) * said.low
    assert {*done} == {*theorems.theorems("2404.07482")} == {(3, 0.08), (5, 0.02), (5, 0.05)}
    for line in done.values():
        assert line["kind"] == "both ends"
        assert {word for word, _ in line["layers"].values()} == {bounds.PROVED}


@pytest.mark.parametrize(
    "labels", theorems.theorems("2604.21472"), ids=lambda x: "-".join(map(str, x))
)
def test_pymatching_is_lightest_for_the_shots_that_count(labels):
    """The theorem is about decoders that are close to a lightest set if no check of the two rounds fires. This leaves 16 patterns. For some of the
    others PyMatching is further away: it takes two edges with the same detectors for one, also if only one of them flips L."""
    of = theorems.theorems("2604.21472")[labels].of
    count = 1 << of.graph.detectors
    lightest, index = np.full((2, count), np.inf), np.arange(count)
    lightest[0, 0] = 0
    for (at, flips, _), weight in zip(of.edges, of.fine, strict=True):
        other = index ^ sum(1 << d for d in at)
        step = weight / near.SCALE
        lightest = np.minimum(
            lightest, np.stack([lightest[flips][other], lightest[1 - flips][other]]) + step
        )
    kept = index[index % (1 << of.first) == 0]
    model = of.trial.circuit(noise=of.noise).detector_error_model(decompose_errors=True)
    patterns = (kept[:, None] >> np.arange(of.graph.detectors) & 1).astype(np.uint8)
    answers = pymatching.Matching.from_detector_error_model(model).decode_batch(patterns)[:, 0]
    assert len(kept) == 16
    assert (lightest[answers, kept] - lightest[:, kept].min(axis=0)).max() <= of.delta


def test_the_text_of_an_injected_state():
    of = theorems.theorems("2604.21472")["middle", "X", 3, 0.001].of
    assert of.spec.splitlines() == [
        "theorem MiddleX_0_001 (p : ℝ)",
        "p = 1/1000",
        "{ any state }",
        "{ 0.90163768 ≤ ℙ[ d[0..11] = 0 ] ≤ 0.90163769,",
        "  0.0021843021 ≤ ℙ[ c ≠ L | d[0..11] = 0 ] ≤ 0.0021843022 }",
        "L, s, e ← InjectX(3, 2)(0)",
        "  q : Centered(3), one logical qubit, prepared with X̄(q) = 1 and S[i](q) = 1 | i ∈ {0, 3, 4, 7}",
        "  (−1)^s[r, i] ≔ S[i](q), measured in round r | r ∈ {0..1}, i ∈ {0..7}",
        "  (−1)^L ≔ X̄(q), measured at the end",
        "  (−1)^e[i] ≔ (−1)^s[1, i] · S[i](q), measured at the end | i ∈ {0..3}",
        "TurnedBases(p, data)",
        "  data ≔ {q[4], q[1], q[2], q[6], q[7], q[0], q[3], q[5], q[8]}",
        "d ≔ s[0, 0], s[0, i] | i ∈ {3..4}, s[0, 7], s[0, i] ⊕ s[1, i] | i ∈ {0..7}, e[i] | i ∈ {0..3}",
        "c ← D(d), for Blossom and every other decoder D with",
        "  c = L(C) if d[0..11] = 0, where ∂C = d, and C is at most 1/50 heavier than a lightest such set of edges",
        "  an edge with the probability P under TurnedBases(p, data) weighs ln((1 − P)/P)",
        "only the shots with d[0..11] = 0 count",
    ]


def test_the_text_of_a_rate_of_the_shots_that_are_kept():
    of = kept.ALONE[0, "bell", 3, 0.0005]
    assert of.spec.splitlines() == [
        "theorem BellPairs_0_0005 (p : ℝ)",
        "p = 1/2000",
        "{ any state }",
        "{ 0.8462679561 ≤ ℙ[ d = 0 ] ≤ 0.8462679562,",
        "  4.892961018·10⁻⁸ ≤ ℙ[ YYYYYYY(q) ≠ 1 | d = 0 ] ≤ 4.892961019·10⁻⁸ }",
        "(q, m, s, c ← CultivationBell()) ∥ Uniform(p)",
        "(q, e ← FinalChecks(q)) ∥ nothing",
        "  q : Color(3), one logical qubit, YYYYYYY(q) = −Ȳ(q)·S[2](q)·S[5](q)",
        "d ≔ m[i] | i ∈ {0..2}, s[0], m[4] ⊕ s[1], s[2], m[3] ⊕ s[3], m[3] ⊕ s[4], s[5], c[i] | i ∈ {0..6},",
        "  m[4] ⊕ e[0], m[4] ⊕ e[1], e[2], m[3] ⊕ e[3], m[3] ⊕ e[4], e[5]",
        "no decoder: only the shots with d = 0 count",
    ]
    assert f"#guard assertion.text = {near._strings(of.spec.splitlines())}" in of.lean


@pytest.mark.parametrize(
    "of, p",
    [
        (kept.ALONE["S", 0, 0, 0.003], Fraction(3, 1000)),
        (nine.ALONE[0.0003], Fraction(3, 10000)),
        (tori.THEOREMS["RT", 6, 0.08], Fraction(2, 25)),
    ],
    ids=lambda x: getattr(x, "name", ""),
)
def test_the_text_for_lean_has_the_published_p_at_every_place(of, p):
    """Lean gets p as a·t with t = 1/b. The two are different places in the text, and a = 1 for most numbers."""
    text = of.lean
    assert f'def names : Terms := [("p", {p.numerator}, 1, 1)]' in text
    at = f".div (.num {p.numerator} 0) (.num {p.denominator} 0)"
    assert f'range := [[{at}, .name "p", {at}]]' in text
    assert f'V.number "p" = {p.numerator} / {p.denominator} := by' in text
    turns = re.findall(r"\(t := (.*?)\)", text)
    turns += re.findall(r"S\.Rounded assertion found V \(.*?\) fine \((.*?)\)", text)
    assert turns and {*turns} == {f"1 / {p.denominator}"}


@pytest.mark.parametrize("p", [Fraction(1, 1000), Fraction(3, 1000)], ids=str)
def test_the_limits_for_a_p_that_is_not_one_over_a_number(p):
    """What Lean asks of the shares: those of one place are together at most the second number, and this is at most 1 for the largest p."""
    from scalerqec.claims.schemes.near import _limits

    near = replace(patches.THEOREMS["X", 3, 3], noise=patches.noise(p), p=p)
    state = next(x for x in kept.ALONE.values() if x.p == p)
    for shares, unit in ((near.shares, near.unit), reversed(state.shares)):
        one, most, a, b = map(int, _limits(shares, unit, p).split())
        assert (a, b, one * b) == (1, 1000, unit)
        assert most * a <= b * one
        assert max(sum(k for _, k in row) for row in shares) == most == one * p.numerator
    assert f" names {_limits(shares, unit, p)} shares = true" in state.lean


def test_the_words_for_a_proved_value(recorded):
    (number,) = bounds.numbers("1108.5738", ["exact", "d = 3", "p = 0.02"])
    line = bounds.line(number, {})
    assert line["lower"]["value"] == "7.6488043e-03"
    assert line["how"] == "the polynomial at p = 1/50"
    assert bounds.where(number, bounds.shots(line)) == "the proved value, rounded"
    (number,) = bounds.numbers("2511.15177", ["code = UT, d = 6, noise = bit flips"])
    line = bounds.line(number, {})
    assert (line["lower"]["value"], line["how"]) == ("120", "the first term of both ends, · p^3")
    assert bounds.where(number, bounds.shots(line)) == "the proved value"


def test_the_formula_on_the_page():
    count = theorems.theorems("2511.15177")["UT", 4, 0]
    said = "24·p²·(1 − p)³⁰ ≤ ℙ[E] ≤ 24·p² + 960·p³ + 35960·p⁴"
    assert theorems._formula(count.of) == said


def test_a_record_is_for_the_rules_of_today():
    """If this fails, a Lean file has changed: run `python reproductions/theorems.py --check`."""
    known = {of.name: of for of in theorems.every()}
    for name, found in theorems.read().items():
        assert theorems.record(known[name]), name
        assert found["says"] == known[name].says


@pytest.mark.parametrize("name", theorems.read())
def test_a_record_is_about_the_text_of_today(name):
    """If this fails, a program or a form writes another text: run `python reproductions/theorems.py NAME --again`."""
    (of,) = (x for x in theorems.every() if x.name == name)
    if isinstance(of.of, walked.Walked):
        pytest.importorskip("numba", reason='it makes its tables, which needs the extra "proofs"')
    assert fingerprint(of.record_text) == theorems.read()[name]["text"]


def test_an_installation_has_every_file_that_a_theorem_imports():
    """``scalerqec lean --build logicalq`` puts these files on the disk, and Lean checks a theorem with them."""
    verified = FOLDER.parent / "verified"
    if not verified.exists():
        pytest.skip("this copy has no folder verified")
    found = {name.removesuffix(".lean").replace("/", ".") for name in _files.gather(verified)}
    used = {name: {*one["imports"]} for name, one in theorems.read().items()}
    assert "LerProof.ToldCircuit" in set().union(*used.values())
    for name, some in used.items():  # for this paper `lake build CatStates` in a checkout is needed
        own = (
            ("CatStates.", "LogicalQ.CurveCrossing", "LogicalQ.RepeatLines")
            if name.startswith("2208.05601 ")
            else ()
        )
        assert not [x for x in some - found if not x.startswith(("Mathlib.", "Lean", *own))], name


def test_an_old_record_does_not_count(monkeypatch, tmp_path):
    (of, *_) = theorems.every()
    file = tmp_path / "theorems.json"
    file.write_text(json.dumps({of.name: {"imports": ["LogicalQ.Text"], "rules": "older"}}))
    monkeypatch.setattr(theorems, "RECORDS", file)
    assert theorems.record(of) is None
    assert theorems.said("1108.5738", "another item", {"d": 3}) is None
    assert Fraction(1, 2) not in of.ends[0]


DERIVATIONS = {
    ("p2409_17595", ("S", 0, 0, 0.0005)): (
        "∀ T: E ⇔ L(T) = 1",
        ["ℙ[ L(T) = 1 | ∂T = 0 ] ≥ 4.125597691·10⁻⁸", "ℙ[ L(T) = 1 | ∂T = 0 ] ≤ 4.125597692·10⁻⁸"],
    ),
    ("p2307_10147", ("X", 3, 3)): (
        "ℙ[ L(C) ≠ L(T) for every C ∈ near(∂T) ] ≥",
        ["ℙ[E] ≥", "ℙ[E] ≤"],
    ),
    ("p2511_15177", ("RT", 6, 0.01)): (
        "∑ s, min { ℙ[ ∂T = s ∧ L(C) ≠ L(T) ] | C ∈ near(s) } ≥ 6.609137·10⁻⁴",
        ["ℙ[E] ≥ 6.609137·10⁻⁴", "ℙ[E] ≤ 8.250006·10⁻⁴"],
    ),
    ("p2404_07482", (3, 0.08)): (
        "ℙ[ c ≠ L(T) for every c ∈ answers(∂T) ] ≥ 0.1671419",
        ["ℙ[E] ≥ 0.1671419", "ℙ[E] ≤ 0.167142"],
    ),
}
"""For one theorem of each kind: a line of it, and the two lines that Born's rule needs."""


@pytest.mark.parametrize("paper, number", DERIVATIONS)
def test_each_theorem_is_a_derivation(paper, number):
    """People can read it line by line: every line has a rule, and uses only lines above it."""
    line, last = DERIVATIONS[paper, number]
    module = import_module(paper)
    of = (getattr(module, "ALONE", None) or module.THEOREMS)[number]
    found = read_back(of.lean)
    assert found.assertion == tuple(of.spec.splitlines())
    says = [x.text for x in found.lines]
    assert any(x.startswith(line) for x in says)
    assert says[0].startswith("{ ") and " with errors T { d = ∂T, " in says[0]
    # if only some shots count, both ends of how often this is come first
    assert len(found.ends) == (4 if of.name.startswith("State") else 2)
    for i, end in zip(found.ends[-2:], last, strict=True):
        assert says[i - 1].startswith(end)
    for i, x in enumerate(found.lines, 1):
        # a fact that is only looked up has no rule, but a reason
        assert x.rule in {"H-flow", "H-decoder", "H-sum", "H-weaken"} or (not x.rule and x.why)
        assert all(j < i for j in x.uses)


@pytest.mark.parametrize("name", ["1108.5738 Perfect3", "2511.15177 Toric4"])
def test_the_derivation_in_a_record(name):
    """These theorems are Python functions and no general form. A page shows the derivation of both."""
    (of,) = (x for x in theorems.every() if x.name == name)
    assert theorems.derivation(of) == theorems.read()[name]["derivation"]


def test_a_file_with_several_theorems_about_one_assertion():
    """The last theorem has all of them, each for its number of errors, and the file has one record."""
    file = "\n".join(
        f"theorem Ring{k} : assertion.HoldsGiven given{k} :=\n  proof{k}\n" for k in (3, 4)
    )
    link = whole.linked(ONE_PROGRAM, file, "Ring")
    assert (
        "Meets Checked.spec ∧ Stated.assertion.HoldsGiven Stated.given3 ∧ Stated.assertion.HoldsGiven Stated.given4 :="
        in link
    )
    assert "Checked.meets, Stated.Ring3, Stated.Ring4⟩" in link
    one = whole.linked(ONE_PROGRAM, "theorem Ring : assertion.Holds :=\n  proof\n", "Ring")
    assert "Stated.assertion.Holds :=" in one and "Checked.meets, Stated.Ring⟩" in one
    # with the rate, too, it stands first
    both = whole.linked(
        ONE_PROGRAM, f"theorem Ring : assertion.Holds :=\n  proof\n\n{file}", "Ring"
    )
    assert (
        "Checked.spec ∧ Stated.assertion.Holds ∧ Stated.assertion.HoldsGiven Stated.given3 ∧"
        in both
    )
    assert "Checked.meets, Stated.Ring, Stated.Ring3, Stated.Ring4⟩" in both
    # and the rate for every such decoder next to it
    every = "theorem Ring : assertion.Holds :=\n  a\n\ntheorem RingEvery : assertion.HoldsForFewest 5 :=\n  b\n"
    link = whole.linked(ONE_PROGRAM, f"{every}\n{file}", "Ring")
    assert "Stated.assertion.Holds ∧ Stated.assertion.HoldsForFewest 5 ∧ Stated" in link
    assert "Stated.Ring, Stated.RingEvery, Stated.Ring3, Stated.Ring4⟩" in link
