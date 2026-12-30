"""One theorem for each distance and decoder, about every p up to 1/1000 and each number of rounds: its records, what they say, and Lean on it."""

import pickle
import re
from dataclasses import replace
from fractions import Fraction
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scalerqec import SD6NoiseModel, Summary, codes, logical_error_rate
from scalerqec.certify import LeanError, Unsupported, surface_memory
from scalerqec.certify import _curves as curves
from scalerqec.certify import _lean as lean
from scalerqec.certify._exact import DIGITS

DISTANCES = [3, 5, 7, 9, 11]
ALL = [*product(DISTANCES, curves.WEIGHTS)]
SOME = [Fraction(1, 1000), Fraction(1, 3000), Fraction(1, 10**4), Fraction(1, 10**6)]


def test_the_records_are_there():
    assert sorted(curves._records()) == sorted(ALL)
    for (d, weights), one in curves._records().items():
        assert (one.distance, one.weights) == (d, weights)
        assert one.limit == Fraction(1, 1000) and one.source == "record"
        assert curves.read(d, weights, curves.written(one), one.lean) == one
        # the lower end for every decoder is the same in both theorems
        assert one.least(1e-4) == surface_memory(d).least(1e-4)
    assert surface_memory(3) is surface_memory(3, weights="uneven")


def quiet(d: int, r: int, x: float) -> float:
    """How likely it is at least that nothing else happens."""
    return (
        (1 - (8 * x / 15) ** 2) ** (4 * d * (d - 1) * r)
        * (1 - x) ** ((d * d - 1) * r)
        * (1 - 2 * x / 5) ** (2 * d * d)
        * (1 - 4 * x / 15) ** ((d - 1) * (11 * d - 1) * r)
        * (1 - 2 * x / 3) ** ((d * d + 6 * d - 2) * r + d * d)
    )


@pytest.mark.parametrize("d, weights", ALL)
def test_the_ends(d, weights):
    one, before = surface_memory(d, weights=weights), None
    h = (d + 1) // 2
    for p in SOME:
        for rounds in (one.window, d, 1000):
            low, high = one.at(p, rounds=rounds)
            assert 0 < low < high <= 1 and one.least(p, rounds=rounds) <= low
        assert one.at(p, rounds=one.window - 1)[0] == 0
        # what the formulas say, with floats
        low, high = map(float, one.at(p))
        x = float(p)
        a, out = (
            sum(float(c) * x**i for i, c in enumerate(some))
            for some in (one.coefficients, one.leaving)
        )
        assert np.isclose(high, x**h * ((d + 1) * a - out))
        for rounds in (1, one.short - 1):  # the second bracket is not about a shorter memory
            assert np.isclose(float(one.at(p, rounds=rounds)[1]), x**h * (rounds + 1) * a)
        A = (1 - 4 * x / 15) ** one.four * (1 - 10 * x / 15) ** one.ten * x**h
        A *= float(one.first) - float(one.second) * x
        assert np.isclose(float(one.least(p)), (d + 1) // (one.window + 1) * A, rtol=0.01)
        each, less = map(float, one.sets)
        own = quiet(d, d, x) * x**h * (each * (d + 1) - less)
        others = [float(e.at(d, one.sets, p, d)) for e in one.others if p <= e.limit]
        assert np.isclose(low, max([float(one.least(p)), own, *others]))
        # with less noise both ends fall like p to the power of the fewest errors, and they come closer
        if before:
            assert high / low <= before * 1.0001
        before = high / low
    assert before < {"balanced": 2, "uneven": 3}[weights]


@pytest.mark.parametrize("d, weights", ALL)
def test_the_lower_end_is_rounded_down(d, weights):
    c, h = replace(surface_memory(d, weights=weights), others=()), (d + 1) // 2
    for p in SOME:
        for r in (d - 1, d, 40):
            A = (1 - 4 * p / 15) ** c.four * (1 - 10 * p / 15) ** c.ten * p**h
            A *= c.first - c.second * p
            exact = (1 - (1 - 2 * A) ** ((r + 1) // (c.window + 1))) / 2
            assert exact * (1 - Fraction(1, 10**15)) <= c.least(p, r) <= exact
            if r >= d:
                exact = max(exact, quiet(d, r, p) * p**h * (c.sets[0] * (r + 1) - c.sets[1]))
            assert exact * (1 - Fraction(1, 10**15)) <= c.at(p, r)[0] <= exact
    assert c.at(0) == (0, 0)
    assert 0 < c.at(1e-5, 100_000)[0] < c.at(1e-5, 100_000)[1]


def test_what_the_theorem_does_not_say():
    one = surface_memory(3)
    for p, rounds in ((0.0011, 3), (-0.001, 3), (0.001, 0), (0.001, 10**6)):
        for ends in (one.at, one.least):
            with pytest.raises(ValueError, match="the theorem is about"):
                ends(p, rounds=rounds)
    with pytest.raises(KeyError, match="check=True"):
        surface_memory(21)
    with pytest.raises(KeyError, match="up to p = 1/500"):
        surface_memory(3, limit=0.002)
    with pytest.raises(ValueError, match="odd distances"):
        surface_memory(4)
    with pytest.raises(ValueError, match="'uneven', 'balanced', and not 'equal'"):
        surface_memory(3, weights="equal")
    assert surface_memory(3, limit=1e-4) is surface_memory(3)


def test_it_can_be_read():
    text = str(surface_memory(5))
    assert "for every p ≤ 1/1000\n" in text
    # as the hypotheses `most` and `long` of the theorems in Lean
    assert "c ← matching(s)     for 1 ≤ r ≤ 100000\n" in text
    assert "}     for r ≥ 5\n" in text
    assert "c ← D(s)     for every r ≥ 1 and every decoder D\n" in text
    assert "≤ p³ · ((r + 1) · (6.652·10⁴ + 2.791·10⁷ p + 1.166·10¹⁰ p²) − [r ≥ 4] · (" in text
    assert "≥ Q · p³ · (3.969·10⁴ (r + 1) − 8.341·10⁴)" in text
    for d, weights in ALL:
        one = surface_memory(d, weights=weights)
        of = one._formulas
        assert all(x in str(one) for x in of)
        assert str(one).endswith(f"{curves.WEIGHTS[weights].says}.")
        # the last lines of the derivations are printed by Lean, and they say the same
        assert (one.upper[-1].rule, one.lower[-1].rule) == ("H-promise", "H-noise")
        assert one.upper[-1].formula == f"ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ {of.high}"
        assert one.sure[-1].formula == f"ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ {of.sure}"
        assert one.lower[-1].formula == f"ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ {of.low}"
        assert "H-differ" in [x.rule for x in one.sure]
        shown = one.derivation()
        for unread in ("let", "Exists", "⋯", "Error :=", "poly", "↑", "fun ", "none", "Within"):
            assert unread not in shown


def test_the_formula_of_the_quiet_part_is_the_one_that_at_uses():
    raised = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹ʳ⁺", "0123456789r+")
    for d in DISTANCES:
        text = surface_memory(d)._formulas.quiet
        factors = re.findall(r"\((1 − [^ ()]*(?:\([^)]*\)²)?[^ ()]*)\)([⁰¹²³⁴⁵⁶⁷⁸⁹ʳ⁺]+)", text)
        assert len(factors) == 5
        for r, p in ((d, Fraction(1, 1000)), (40, Fraction(1, 7))):
            value = Fraction(1)
            for one, power in factors:
                x = {
                    "1 − (8p/15)²": 1 - (8 * p / 15) ** 2,
                    "1 − p": 1 - p,
                    "1 − 2p/5": 1 - 2 * p / 5,
                    "1 − 4p/15": 1 - 4 * p / 15,
                    "1 − 2p/3": 1 - 2 * p / 3,
                }[one]
                each, _, more = power.translate(raised).partition("+")
                n = int(each[:-1]) * r if each.endswith("r") else int(each)
                value *= x ** (n + int(more or 0))
            assert np.isclose(float(value), quiet(d, r, float(p)))


def test_the_numbers_of_the_text_are_those_of_the_theorem():
    """A number is shown with four digits, and it has not more."""
    for d, weights in ALL:
        one = surface_memory(d, weights=weights)
        for x in (*one.coefficients, *one.leaving, *one.sets, one.first, one.second):
            shown = curves._shown(x)
            digits, _, power = shown.partition("·10")
            up = int(power.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")) or 0)
            assert Fraction(digits) * Fraction(10) ** up == x


@pytest.mark.parametrize(
    "name, weights, times",
    [("uneven", "uneven", 1), ("balanced", "balanced", 1), ("long", "uneven", 10)],
)
def test_the_tables_of_the_page(name, weights, times):
    """Their lower ends are rounded down, and their upper ends up."""
    page = (Path(__file__).parents[2] / "docs" / "certify.md").read_text(encoding="utf-8")
    assert "\n".join(str(surface_memory(7)).splitlines()) in page
    head, _, *rows = (
        page.partition(f"<!-- {name} -->\n")[2].partition("<!-- end -->")[0].splitlines()
    )
    some = [Fraction(x) for x in re.findall(r"p = (\S+)", head)]
    assert len(rows) == len(DISTANCES) and len(some) == 3
    for d, row in zip(DISTANCES, rows, strict=True):
        first, *cells = row.strip("| ").split(" | ")
        assert int(first) == d
        for p, cell in zip(some, cells, strict=False):
            low, high = surface_memory(d, weights=weights).at(p, rounds=times * d)
            shown = [Fraction(x) for x in cell.split(" … ")]
            assert low * Fraction(99, 100) <= shown[0] <= low
            assert high <= shown[1] <= high * Fraction(101, 100)


def test_in_a_picture():
    one = surface_memory(3)
    picture = Summary("Surface code").measured("d = 3", {0.001: (1.2e-3, 1.1e-3, 1.3e-3)})
    picture = picture.proved("d = 3", one)
    assert picture.says["d = 3"] == str(one) and picture.findings[0].startswith("All 1 values fit")
    assert max(e.x for e in picture.ends) == pytest.approx(0.001)
    assert "SurfaceMemory(3)" in one._repr_html_() and one.summary(rounds=9).ends[0].high


# the decoder of the theorem


def memory(d: int, rounds: int, p: float):
    return SD6NoiseModel(p).apply(
        codes.surface_code(d).memory(rounds, basis="Z", common_readout=True)
    )


@pytest.mark.parametrize("d, rounds, weights", [(3, 3, "balanced"), (5, 2, "uneven")])
def test_the_decoder_has_the_weights_of_the_theorem(d, rounds, weights):
    """Compared with a graph that another test makes from the same circuit."""
    from .test_every_count import FAR, NEAR, graph

    one, circuit = surface_memory(d, weights=weights), memory(d, rounds, 1e-3)
    model = circuit.detector_error_model(decompose_errors=True)
    around, uneven, _ = graph(d, rounds)
    names = {5: "across", 6: "level", 4: "time"}
    of, found = curves.WEIGHTS[weights], {}
    for e in one.decoder(model).edges:
        u, v = (
            e.detectors if len(e.detectors) == 2 else (*e.detectors, NEAR if e.observables else FAR)
        )
        found.setdefault(u, {})[v] = found.setdefault(v, {})[u] = e.weight
    assert found == {
        u: {v: of.side if min(u, v) < 0 else getattr(of, names[w]) for v, w in ends.items()}
        for u, ends in uneven.items()
    }
    assert {u: set(ends) for u, ends in found.items()} == {u: set(x) for u, x in around.items()}


def test_the_decoder_of_another_circuit():
    with pytest.raises(Unsupported, match="distance 5, and not about this circuit"):
        surface_memory(5).decoder(memory(3, 3, 1e-3).detector_error_model(decompose_errors=True))
    again = pickle.loads(pickle.dumps(surface_memory(3).decoder))
    assert again.__self__ == surface_memory(3)


@pytest.mark.parametrize("d, rounds, p, shots", [(3, 3, 1e-3, 400_000), (3, 9, 5e-4, 400_000)])
@pytest.mark.parametrize("weights", curves.WEIGHTS)
def test_samples_of_the_real_circuit_fit(d, rounds, p, shots, weights):
    """No sample is in a bound. This compares the theorem with the circuit and the decoder that a user has."""
    one, circuit = surface_memory(d, weights=weights), memory(d, rounds, p)
    decoder = one.decoder(circuit.detector_error_model(decompose_errors=True))
    fired, flipped = circuit.compile_detector_sampler(seed=5).sample(
        shots, separate_observables=True
    )
    rate = (decoder.decode_batch(fired) != flipped).any(axis=1).mean()
    error = 4 * np.sqrt(rate / shots)
    low, high = map(float, one.at(p, rounds=rounds))
    assert low <= rate + error and rate - error <= high


def test_the_decoder_in_the_usual_function():
    found = logical_error_rate(memory(3, 3, 1e-3), decoder=surface_memory(3).decoder, seed=1)
    low, high = map(float, surface_memory(3).at(1e-3))
    assert low <= found.high and found.low <= high


# without Lean: what the search makes of the sums that Lean gives


@pytest.mark.parametrize(
    "value", [Fraction(1, 3), Fraction(22222, 7), Fraction(9999, 10**9), Fraction(12, 1)]
)
def test_rounded_to_one_side(value):
    low, high = curves.rounded(value, up=False), curves.rounded(value, up=True)
    assert low <= value <= high and high - low <= value / 10 ** (DIGITS - 1)
    assert curves.rounded(low, up=True) == low and curves.rounded(high, up=False) == high
    assert curves.rounded(-value, up=True) == 0


def test_few_coefficients_stay_above_the_whole_sum():
    count, rate, start, limit = (
        [0, 700, 900_000, 80_000_000],
        200,
        curves.GRAIN**3,
        Fraction(1, 1000),
    )
    given = count, rate, start, Fraction(2)
    found = curves.few(2, *given, limit)
    assert 1 < len(found) < 4 and found[0] >= Fraction(700, 15**2)
    for k in range(1, 9):
        p = limit * k / 8
        whole = curves._left(*given, p, 0)
        assert whole <= curves._upper(2, found, p) <= whole * Fraction("1.03")
    with pytest.raises(ValueError, match="has no end"):
        curves.few(2, count, 10**6, start, Fraction(2), limit)


def test_the_theorem_from_the_sums(monkeypatch):
    """`search` asks Lean for sums. Here they are made up, and each number of the theorem has to come from them."""
    asked = []

    def numbers(text):
        asked.append(text)
        return {
            "Windowed": [5000, 70, 20, 30],
            "Counted": [[0, 700, 90_000, 8_000_000], 200, curves.GRAIN**3],
            "certain": [90_000 if " 3 3 " in text else 60_000],
            "spins": [[0, 2000, 300_000, 20_000_000]],
        }[text.split()[0]]

    monkeypatch.setattr(curves, "numbers", numbers)
    one = curves.search(3, tell=asked.append)
    assert {x.split()[0] for x in asked} == {"Windowed", "Counted", "certain", "spins", "distance"}
    each = curves.rounded(Fraction(30_000, 15**2), up=False)
    assert one.sets == (each, curves.rounded(4 * each - Fraction(90_000, 15**2), up=True))
    assert (one.four, one.ten) == (20, 30)
    assert one.first == curves.rounded(Fraction(5000, 15**2), up=False)
    assert one.coefficients[0] == curves.rounded(Fraction(700, 15**2), up=True)
    assert one.leaving[0] == curves.rounded(Fraction((one.short + 1) * 700 - 2000, 15**2), up=False)
    for x in (*one.coefficients, *one.leaving, one.first, one.second, *one.sets):
        assert curves._text(x) in one.text


def test_a_proof_that_uses_other_axioms_is_none(monkeypatch):
    one, made = surface_memory(3), []

    def compile_file(folder, name, **_):
        made.append(folder)
        assert (folder / f"{name}.lean").read_text(encoding="utf-8") == one.text
        return SimpleNamespace(messages=["'upper' depends on axioms: [sorryAx]"], seconds=1)

    monkeypatch.setattr(lean, "compile_file", compile_file)
    with pytest.raises(LeanError, match="other axioms: .*sorryAx"):
        curves.prove(one)
    assert not made[0].exists()


# with Lean


def test_lean_proves_it_again(library):
    one = surface_memory(3)
    again = one.check()
    assert again.source == "checked now" and "✓ proved, checked by Lean now" in str(again)
    for name in curves.ENDS:
        assert getattr(again, name) == getattr(one, name)
    assert again.lean == one.lean


@pytest.mark.parametrize("weights", curves.WEIGHTS)
def test_the_search_finds_what_is_recorded(library, weights):
    found, one = curves.search(3, weights=weights), surface_memory(3, weights=weights)
    for name in (
        "coefficients",
        "leaving",
        "short",
        "sets",
        "first",
        "second",
        "four",
        "ten",
        "window",
    ):
        assert getattr(found, name) == getattr(one, name)


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("3079 / 5", "3078 / 5", id="a smaller upper end"),
        pytest.param("3286 / 5", "3287 / 5", id="more ways that leave the memory"),
        pytest.param("3 ≤ r then", "2 ≤ r then", id="a second bracket for fewer rounds"),
        pytest.param("Fewer uneven 3 3", "Fewer uneven 3 2", id="ways in a shorter memory"),
        pytest.param("(408)", "(409)", id="more sets in each round"),
        pytest.param("(3174 / 5)", "(3173 / 5)", id="more sets"),
        pytest.param("(long : 3 ≤ r)", "(long : 2 ≤ r)", id="fewer rounds"),
        pytest.param("(24 * r)", "(23 * r)", id="fewer other errors"),
        pytest.param("(3061 / 5)", "(3063 / 5)", id="a larger lower end for every decoder"),
        pytest.param("(1 / 1000)", "(1 / 100)", id="more noise"),
        pytest.param("Least 3 144 75", "Least 3 143 75", id="fewer flips"),
        pytest.param("(r + 1) / 4", "(r + 1) / 3", id="more windows"),
    ],
)
def test_lean_refuses_what_does_not_follow(library, tmp_path, old, new):
    text = surface_memory(3).text
    assert old in text
    (tmp_path / "Curve.lean").write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    with pytest.raises(LeanError):
        lean.compile_file(tmp_path, "Curve")
