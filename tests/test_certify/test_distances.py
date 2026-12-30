"""One theorem for every distance of the surface code, and which distance is enough for a rate."""

import json
import math
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest
import stim

from scalerqec import NoiseModel, SD6NoiseModel, SI1000NoiseModel, codes, logical_error_rate
from scalerqec.certify import (
    Distances,
    LeanError,
    Unsupported,
    distance_for,
    every_surface_memory,
    surface_memory,
)
from scalerqec.certify import _every as module
from scalerqec.certify import _noise as models
from scalerqec.certify._noise import Rates, Strength, rates_of, strengths_of

EVERY = every_surface_memory()
SUPER = every_surface_memory(SI1000NoiseModel)
NAME = "every_surface_memory()"


def memory(d, rounds, p, noise=SD6NoiseModel):
    ideal = codes.surface_code(d).memory(rounds, basis="Z", common_readout=True)
    return noise(p).apply(ideal)


def waiting(p):
    """No noise at the gates: only what waits and what is measured."""
    return NoiseModel(p, p_1q=0, p_2q=0, p_reset=0, p_resonator_idle=p)


class Uneven(NoiseModel):
    """More noise than its rates say."""

    def apply(self, circuit, **options):
        return NoiseModel(2 * self.error_rate).apply(circuit, **options)


@pytest.fixture
def on_trust(monkeypatch):
    """A theorem for noise of one's own, as if Lean had checked it."""
    monkeypatch.setattr(module.lean.RULES.__class__, "find", lambda self: self)
    monkeypatch.setattr(module, "prove", module.EveryDistance)
    monkeypatch.setattr(module, "_every", cache(module._every.__wrapped__))


def test_the_numbers_of_the_theorem():
    one = next(x for x in EVERY.strengths if x.limit == Fraction(1, 10_000))
    low, high = EVERY.at("1/10000", 25)
    assert high <= 26 * 13 * one.constant / one.gain**25 and 1e-24 < high < 4e-24
    a = math.comb(25, 13) * (2e-4 / 3) ** 13 * (1 - 2e-4 / 3) ** 12
    assert float(low) == pytest.approx(26 * 25 * a, rel=1e-9)
    assert EVERY(1e-4, 25, 1000)[1] == high * 1001 / 26
    assert EVERY.at(0, 3) == (0, 0) and EVERY.at("1/580", 3)[1] < 1


@pytest.mark.parametrize("p", ["1/1000", "1/3000", 1e-4, 3e-5, 1e-6])
def test_it_agrees_with_the_theorems_for_one_distance(p):
    """The ends of `surface_memory` are closer, and both theorems are about the same circuits."""
    before = Fraction(1)
    for d in (3, 5, 7, 9, 11):
        one = surface_memory(d)
        for rounds in (1, d, 1000):
            low, high = EVERY.at(p, d, rounds)
            assert max(low, one.least(p, rounds)) < one.at(p, rounds)[1] < high
            if rounds > 1:  # with one round `surface_memory` has no lower end
                assert 0 < low < one.least(p, rounds)
        assert EVERY.at(p, d)[1] < before
        before = EVERY.at(p, d)[1]


def test_every_line_can_be_the_best_one():
    """For a large distance the own line of each strength has the smallest upper end."""
    assert [x.limit for x in EVERY.strengths] == sorted({x.limit for x in EVERY.strengths})[::-1]
    assert all(x.gain > 1 for x in EVERY.strengths) and EVERY.limit == Fraction(1, 580)
    for x in EVERY.strengths:
        assert replace(EVERY, strengths=(x,)).at(x.limit, 201) == EVERY.at(x.limit, 201)


def test_what_it_is_not_about():
    for asked, why in (
        ((1e-3, 4), "odd distances"),
        ((1e-3, 1), "odd distances"),
        ((0.002, 3), "p from 0 to 1/580"),
        ((1e-3, 3, 0), "1 round or more"),
        ((1e-3, 301), "too large for the 32 bits"),
    ):
        with pytest.raises(ValueError, match=why):
            EVERY.at(*asked)
    assert EVERY.least(0.3, 3) > 0.4 and EVERY.least(0.5, 101) <= Fraction(1, 2)
    with pytest.raises(ValueError, match="p from 0 to 1/2"):
        EVERY.least(0.6, 3)
    assert module.fits(291, 291) and not module.fits(293, 293)


def test_the_text():
    text, derivation = str(EVERY), EVERY.derivation()
    for part in (
        "theorem SurfaceMemory   for every odd d ≥ 3 and every r ≥ 1",
        "{ ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ (r + 1) · h · K · (p/p₀)ʰ / μᵈ }",
        "p₀ = 1/580      μ = 1.121",
        "○ proof recorded (Lean",
        "the threshold is at least 0.17%",
    ):
        assert part in text
    assert EVERY.says == text == repr(EVERY) and len(text.splitlines()) < 24
    assert "H-promise ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ (r + 1) * h * K * (p / p₀) ^ h / μ ^ d" in derivation
    assert (
        "{ any s } c ← matching(s) { c = ⊥ ∨ ∃ C, ∂C = s ∧ C is lightest ∧ c = L(C) }" in derivation
    )
    assert "H-noise   ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ (1 - (1 - 2 * ((d choose h)" in derivation
    assert not any(x in derivation for x in ("__src", "Memory.net", "Error := Nat", "↑", "⋯"))


def test_the_record():
    data = json.loads(module.RECORD.read_text(encoding="utf-8"))
    assert [module.written(x) for x in (EVERY, SUPER)] == data
    assert [module.read(x) for x in data] == [EVERY, SUPER]


# other noise


def test_the_rates_of_a_model():
    assert rates_of(SD6NoiseModel) == Rates(15, 1, 5, (5,), 15, 15)
    super_ = rates_of(SI1000NoiseModel)
    assert super_ == Rates(30, 2, 1, (1, 20), 150, 60)
    assert str(super_) == "gate p, idle p/10, wait p/10 and 2p, measure 5p, reset 2p"
    assert (super_.name, super_.called, super_.most) == ("SI1000", "SI1000", Fraction(1, 10))
    own = rates_of(lambda p: NoiseModel(p, p_2q=2 * p / 3, p_idle=p / 7))
    assert str(own) == "gate 2p/3, idle p/7, wait p/7, measure p, reset p"
    assert own.name == "Noise" and own.called == f"({own})"
    assert str(rates_of(waiting)) == "gate 0, idle 0, wait p, measure p, reset 0"


def test_the_prices_are_those_of_the_proof_for_sd6():
    """`spaced` in ``EverySteps.lean`` has them as numbers."""
    r = rates_of(SD6NoiseModel)
    assert (r.side, r.ahead, r.level, r.inner) == (99, 95, 132, 91)
    assert (r.shakes, r.most) == (Fraction(2, 3), Fraction(1, 2))


@pytest.mark.parametrize(
    "noise, error, why",
    [
        pytest.param(
            lambda p: NoiseModel(p, p_meas=0.01), ValueError, "not: .'p_meas'.", id="fixed"
        ),
        pytest.param(
            lambda p: NoiseModel(p, p_idle=p**0.5), ValueError, "not: .'p_idle'.", id="root"
        ),
        pytest.param(
            lambda p: NoiseModel(p, p_idle=math.pi * p), ValueError, "small denominator", id="pi"
        ),
        pytest.param(
            lambda p: NoiseModel(p, p_after_meas=p), ValueError, "p_after_meas", id="after"
        ),
        pytest.param(lambda p: NoiseModel(0), ValueError, "no noise", id="nothing"),
        pytest.param(lambda p: p, TypeError, "gives float", id="no model"),
        pytest.param(Uneven, ValueError, "one rate for each", id="no table"),
    ],
)
def test_noise_that_the_theorem_does_not_know(noise, error, why):
    with pytest.raises(error, match=why):
        every_surface_memory(noise)


def test_si1000():
    assert SUPER.limit == Fraction(1, 1200) and SUPER.noise.name == "SI1000"
    text = str(SUPER)
    for part in (
        "Memory(d, r) ∥ SI1000(p)",
        "p₀ = 1/1200     μ = 1.215",
        "for p ≤ 1/10 and every decoder D",
        "A = (d choose h) · (4p/3)ʰ · (1 − 4p/3)ʰ⁻¹",
        "SI1000(p): gate p, idle p/10, wait p/10 and 2p, measure 5p, reset 2p.",
        "the threshold is at least 0.08%",
    ):
        assert part in text
    low, high = SUPER.at("1/1300", 3)
    found = logical_error_rate(
        memory(3, 3, 1 / 1300, SI1000NoiseModel), decoder=SUPER.decoder, seed=1
    )
    assert float(low) < found.ler < float(high)
    a = 3 * (4e-4 / 3) ** 2 * (1 - 4e-4 / 3)
    assert float(SUPER.least(1e-4, 3)) == pytest.approx(12 * a, rel=1e-3)


def test_the_distance_for_si1000():
    found = distance_for(1e-12, p=1e-4, noise=SI1000NoiseModel)
    name = "every_surface_memory(SI1000NoiseModel)"
    assert found.distance == 17 and found.theorem == SUPER and found.enough.theorem == name
    assert "the noise SI1000, p = 1/10000" in str(found) and "(SI1000, d rounds)" in (
        found.summary().title
    )
    assert distance_for(1e-12, p=1e-4).distance < found.distance


def test_noise_of_ones_own(on_trust):
    every = every_surface_memory(waiting)
    assert every is every_surface_memory(waiting) and every.limit == Fraction(1, 170)
    assert every.at("1/200", 5)[0] == 0 and "every decoder D" not in str(every)
    assert "Memory(d, r) ∥ Noise(p)" in str(every) and "lower_derived" not in every.text
    found = distance_for(1e-9, p="1/1000", noise=waiting)
    assert found.distance == 15 and found.enough.theorem == "every_surface_memory(noise)"
    assert "the noise (gate 0, idle 0, wait p, measure p, reset 0), p = 1/1000" in str(found)
    # its errors do not make all edges, and the program has all of them
    model = memory(3, 2, 1e-3, waiting).detector_error_model(decompose_errors=True)
    full = memory(3, 2, 1e-3).detector_error_model(decompose_errors=True)
    assert len(module.matching_graph(model)) < len(module.matching_graph(full))
    assert module._equal(model) == module._equal(full)
    assert isinstance(every.decoder(model), type(EVERY.decoder(full)))


def test_noise_of_ones_own_needs_lean(monkeypatch):
    monkeypatch.setattr(module.lean.RULES.__class__, "find", lambda self: None)
    with pytest.raises(LeanError, match="scalerqec lean --build rates"):
        every_surface_memory(waiting)


def test_the_strengths():
    lines = strengths_of(rates_of(SI1000NoiseModel))
    assert lines == SUPER.strengths
    for x in lines:  # rounded to the safe side, and each line is good for its p₀ only
        prices = tuple(
            Fraction(y, 30) for y in (SUPER.noise.ahead, SUPER.noise.level, SUPER.noise.inner)
        )
        assert models._closes(x.x, x.gain, x.limit, prices) <= 1
        assert models._closes(x.x, x.gain * Fraction(11, 10), x.limit, prices) > 1
    assert models.strength(SUPER.noise, Fraction(1, 1000)) is None


def test_the_decoder():
    """The weight 1 for every edge. No sample can tell that a theorem holds, but one could tell that this is another decoder or circuit."""
    circuit = memory(3, 3, 1 / 600)
    found = logical_error_rate(circuit, decoder=EVERY.decoder, seed=1)
    low, high = map(float, EVERY.at("1/600", 3))
    assert low < found.ler < high
    model = memory(5, 2, 1e-3).detector_error_model(decompose_errors=True)
    edges = module._equal(model)
    assert {e.weight for e in edges} == {1} and len({v for e in edges for v in e.detectors}) == 36
    with pytest.raises(Unsupported, match="no memory of a rotated surface code"):
        EVERY.decoder(
            stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) D1 D2 L0\nerror(0.1) D0")
        )


def test_the_distance_for_a_rate():
    found = distance_for(1e-12, p=1e-4)
    assert found.distance == 11 and found.open == () and found.theorem is surface_memory(11)
    assert [x.distance for x in found.too_small] == [3, 5, 7, 9]
    assert found.enough.value == surface_memory(11).at(1e-4)[1] <= Fraction(1, 10**12)
    assert all(x.value > found.rate for x in found.too_small)
    assert str(found) == found.says == repr(found)
    assert "✓ d = 11 is enough:   ℙ[ c ≠ ⊥ ∧ c ≠ L(T) ] ≤ 5.82e-13" in str(found)
    assert "✓ d = 3 to 9 are not" in str(found) and "open" not in str(found)
    assert distance_for("1e-12", "1/10000") == found


def test_a_distance_without_a_theorem_of_its_own():
    found = distance_for(1e-12, p=1e-3, rounds=1000)
    assert found.theorem == EVERY and found.enough.rounds == 1000
    d = found.distance
    assert EVERY.at(1e-3, d, 1000)[1] <= Fraction(1, 10**12) < EVERY.at(1e-3, d - 2, 1000)[1]
    assert found.open == tuple(range(13, d, 2)) and f"? d = 13 to {d - 2}: open" in str(found)
    assert "with 1000 rounds" in str(found)
    one = distance_for(1e-9, "1/600")  # no theorem of `surface_memory` is about so much noise
    assert {x.theorem for x in (*one.too_small, one.enough)} == {NAME}


def test_a_smaller_distance_that_is_only_too_small_for_this_decoder():
    """Here the lower end for every decoder is below the rate, and the one for the decoder of the theorem is not."""
    one, p = surface_memory(9), Fraction(1, 100_000)
    rate = (one.least(p) + one.at(p)[0]) / 2
    found = distance_for(rate, p)
    last = found.too_small[-1]
    assert (last.distance, last.every, last.value) == (9, False, one.at(p)[0])
    assert "with the decoder of surface_memory(9)" in str(found)


def test_no_distance_is_enough():
    found = distance_for(1e-12, p=1e-4, rounds=10**6)
    assert found.distance is None and "No distance is proved to be enough, up to d = 3" in str(
        found
    )
    with pytest.raises(ValueError, match="no distance is proved"):
        found.decoder(None)
    assert "no distance is proved to be enough" in found.summary().title


def test_what_can_not_be_asked():
    for asked, why in (
        ((0, 1e-4), "between 0 and 1"),
        ((1, 1e-4), "between 0 and 1"),
        ((1e-9, 0.01), "proved for p up to 1/580 = 0.17%"),
        ((1e-9, 0), "proved for p up to"),
        ((1e-9, 1e-4, 0), "1 round or more"),
    ):
        with pytest.raises(ValueError, match=why):
            distance_for(*asked)


def test_the_decoder_for_which_it_is_enough():
    found = distance_for(1e-2, 1e-3)
    assert found.distance == 3
    model = memory(3, 3, 1e-3).detector_error_model(decompose_errors=True)
    assert type(found.decoder(model)) is type(surface_memory(3).decoder(model))


def test_the_pictures():
    found = distance_for(1e-12, 1e-4)
    data = found.summary().to_dict()
    assert data["even"] and data["goal"] == 1e-12 and "d = 11 is enough" in data["title"]
    assert [e["x"] for e in data["ends"]] == [3, 5, 7, 9, 11, 13]
    assert list(data["says"]) == [*(f"surface_memory({d})" for d in (3, 5, 7, 9, 11)), NAME]
    two = EVERY.summary("1/2000", (3, 13)).to_dict()
    assert [e["high"] for e in two["ends"]] == [float(EVERY.at("1/2000", d)[1]) for d in (3, 13)]
    assert "goal" in found._repr_html_() and "iframe" in EVERY._repr_html_()
    pyplot = pytest.importorskip("matplotlib.pyplot")
    axes = found.summary().plot()
    assert axes.get_xscale() == "linear" and axes.get_yscale() == "log"
    assert any(line.get_ydata()[0] == 1e-12 for line in axes.lines)
    pyplot.close(axes.figure)


def test_odd_numbers_as_text():
    assert module._runs([3, 5, 9, 11, 13, 15, 21]) == "3, 5, 9 to 15, 21"
    assert (module._plain(1e-12), module._plain("1/600"), module._plain(0.01)) == (
        "1e-12",
        "1/600",
        "1/100",
    )


def test_the_page():
    """The texts and the table of the documentation are those of today."""
    page = (Path(__file__).parents[2] / "docs" / "certify.md").read_text(encoding="utf-8")
    assert str(distance_for(1e-12, p=1e-4)) in page and str(EVERY) in page
    rows = page.partition("<!-- distances -->\n")[2].partition("<!-- end -->")[0].splitlines()
    strengths = [x.strip().removeprefix("p = ") for x in rows[0].split("|")[2:-1]]
    for row in rows[2:]:
        rate, *cells = (x.strip() for x in row.strip("|").split("|"))
        for p, cell in zip(strengths, cells, strict=True):
            found = distance_for(rate, p)
            small = max((x.distance for x in found.too_small), default="–")
            assert cell == f"{found.distance}, {small}"


def test_the_page_about_other_noise(on_trust):
    page = (Path(__file__).parents[2] / "docs" / "certify.md").read_text(encoding="utf-8")
    table = page.partition("### Other noise")[2].partition("\n\n- ")[0].splitlines()[-3:]
    for row, noise in zip(table, (SD6NoiseModel, SI1000NoiseModel, waiting), strict=True):
        every, found = every_surface_memory(noise), distance_for(1e-12, 1e-4, noise=noise)
        percent = str(every).partition("the threshold is at least ")[2].partition("%")[0]
        assert float(percent) / 100 <= every.limit
        for part in (
            f" | {every.limit} = {percent} % |",
            f" d = {found.distance} for p = 10⁻⁴ |",
            " every decoder |" if every.noise.shakes else " none |",
        ):
            assert part in row


# with Lean


@pytest.mark.parametrize("every", [EVERY, SUPER], ids=lambda x: x.noise.name)
def test_lean_proves_it_again(library, every):
    again = every.check(tell=lambda text: None)
    assert again.source == "checked now" and "✓ proved, checked by Lean now" in str(again)
    assert (again.upper, again.lower) == (every.upper, every.lower)


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda x: x._replace(gain=x.gain * Fraction(101, 100)), id="more gain"),
        pytest.param(lambda x: x._replace(constant=x.constant * Fraction(99, 100)), id="smaller"),
        pytest.param(lambda x: x._replace(limit=x.limit * Fraction(101, 100)), id="more noise"),
        pytest.param(lambda x: Strength(x.limit, Fraction(1), x.constant, x.x), id="no gain"),
    ],
)
def test_lean_refuses_other_numbers(library, change):
    one = next(x for x in EVERY.strengths if x.limit == Fraction(1, 1000))
    with pytest.raises(LeanError):
        module.prove(EVERY.noise, (change(one),))


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param(f"< {module.ROOM})", f"< {module.ROOM + 1})", id="too large"),
        pytest.param("⟨15, 1, 5, [5], 15, 15⟩", "⟨15, 1, 5, [5], 16, 15⟩", id="other noise"),
        pytest.param("(odd : d + 1 = 2 * h)", "(odd : d + 2 = 2 * h)", id="even"),
        pytest.param(
            "(low : (a : Rat) / b ≤ p₀)", "(low : (a : Rat) / b ≤ 2 * p₀)", id="more noise"
        ),
        pytest.param("(small : a * 2 ≤ 1 * b)", "(small : a ≤ b)", id="p over 1/2"),
        pytest.param("^ ((r + 1) * d)) / 2)", "^ ((r + 2) * d)) / 2)", id="one more round"),
    ],
)
def test_lean_refuses_another_statement(library, monkeypatch, old, new):
    text = module._theorem(EVERY.noise, EVERY.strengths[:1])
    assert old in text
    monkeypatch.setattr(module, "_theorem", lambda noise, strengths: text.replace(old, new))
    with pytest.raises(LeanError):
        module.prove(EVERY.noise, EVERY.strengths[:1])


def test_lean_proves_it_for_noise_of_ones_own(library, monkeypatch):
    monkeypatch.setattr(module, "_every", cache(module._every.__wrapped__))
    every = every_surface_memory(waiting)
    assert every.source == "checked now" and every.upper and not every.lower
    found = logical_error_rate(memory(3, 3, 0.005, waiting), decoder=every.decoder, seed=1)
    assert found.ler < float(every.at("1/200", 3)[1])


def test_the_answer_is_made_of_plain_values():
    import pickle

    found = distance_for(1e-12, 1e-4)
    assert isinstance(found, Distances) and pickle.loads(pickle.dumps(found)) == found
