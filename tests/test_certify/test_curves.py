"""One theorem for each distance, about every p up to 1/1000 and each number of rounds: its records, what they say, and Lean on it."""

from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

from scalerqec import SD6NoiseModel, Summary, codes
from scalerqec.certify import LeanError, surface_memory
from scalerqec.certify import _curves as curves
from scalerqec.certify import _lean as lean

DISTANCES = [3, 5, 7, 9, 11]
SOME = [Fraction(1, 1000), Fraction(1, 3000), Fraction(1, 10**4), Fraction(1, 10**6)]


def test_the_records_are_there():
    assert [*curves._records()] == DISTANCES
    for d, one in curves._records().items():
        assert one.distance == d and one.limit == Fraction(1, 1000) and one.source == "record"
        assert curves.read(d, curves.written(one), one.lean) == one


@pytest.mark.parametrize("d", DISTANCES)
def test_the_ends(d):
    one, before = surface_memory(d), None
    h = (d + 1) // 2
    for p in SOME:
        for rounds in (one.window, d, 1000):
            low, high = one.at(p, rounds=rounds)
            assert 0 < low < high <= 1
        assert one.at(p, rounds=one.window - 1)[0] == 0
        # what the formula says, with floats
        low, high = map(float, one.at(p))
        x = float(p)
        a = sum(float(c) * x**i for i, c in enumerate(one.coefficients))
        assert np.isclose(high, (d + 1) * x**h * a)
        A = (1 - 4 * x / 15) ** one.four * (1 - 10 * x / 15) ** one.ten * x**h
        A *= float(one.first) - float(one.second) * x
        windows = (d + 1) // (one.window + 1)
        assert np.isclose(low, windows * A, rtol=0.01)
        # with less noise both ends fall like p to the power of the fewest errors, and they come closer
        if before:
            assert high / low <= before * 1.0001
        before = high / low
    assert before < 30


@pytest.mark.parametrize("d", DISTANCES)
def test_the_lower_end_is_rounded_down(d):
    c = surface_memory(d)
    for p in SOME:
        for r in (d, 40):
            A = (1 - 4 * p / 15) ** c.four * (1 - 10 * p / 15) ** c.ten * p**c.errors
            A *= c.first - c.second * p
            exact = (1 - (1 - 2 * A) ** ((r + 1) // (c.window + 1))) / 2
            assert exact * (1 - Fraction(1, 10**15)) <= c.at(p, r)[0] <= exact
    assert c.at(0) == (0, 0)
    assert 0 < c.at(1e-5, 100_000)[0] < c.at(1e-5, 100_000)[1]


def test_what_the_theorem_does_not_say():
    one = surface_memory(3)
    for p, rounds in ((0.0011, 3), (-0.001, 3), (0.001, 0), (0.001, 10**6)):
        with pytest.raises(ValueError, match="the theorem is about"):
            one.at(p, rounds=rounds)
    with pytest.raises(KeyError, match="check=True"):
        surface_memory(21)
    with pytest.raises(KeyError, match="up to p = 1/500"):
        surface_memory(3, limit=0.002)
    with pytest.raises(ValueError, match="odd distances"):
        surface_memory(4)
    assert surface_memory(3, limit=1e-4) is surface_memory(3)


def test_it_can_be_read():
    text = str(surface_memory(5))
    assert "for every p ≤ 1/1000\n" in text
    assert (
        "c ← matching(s)     for 1 ≤ r ≤ 100000\n" in text
    )  # as the hypothesis `most` of the theorem in Lean
    assert "c ← D(s)     for every r ≥ 1 and every decoder D\n" in text
    assert "≤ (r + 1) · p³ · (6.652·10⁴ + 2.791·10⁷ p + 1.166·10¹⁰ p²)" in text
    for d in DISTANCES:
        one = surface_memory(d)
        high, low, _ = one._formulas
        assert high in str(one) and low in str(one)
        # the last lines of both derivations are printed by Lean, and they say the same
        assert one.upper[-1].rule == "H-promise" and one.lower[-1].rule == "H-noise"
        assert one.upper[-1].formula == f"ℙ[c ≠ ⊥ ∧ c ≠ L(T)] ≤ {high}"
        assert one.lower[-1].formula == f"ℙ[c = ⊥ ∨ c ≠ L(T)] ≥ {low}"
        shown = one.derivation()
        for unread in ("let", "Exists", "⋯", "Error :=", "poly", "↑"):
            assert unread not in shown


def test_the_numbers_of_the_text_are_those_of_the_theorem():
    """A number is shown with four digits, and it has not more."""
    for d in DISTANCES:
        one = surface_memory(d)
        for x in (*one.coefficients, one.first, one.second):
            shown = curves._shown(x)
            digits, _, power = shown.partition("·10")
            up = int(power.translate(str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹", "0123456789")) or 0)
            assert Fraction(digits) * Fraction(10) ** up == x


def test_the_table_of_the_page():
    """Its lower ends are rounded down, and its upper ends up."""
    page = (Path(__file__).parents[2] / "docs" / "certify.md").read_text(encoding="utf-8")
    _, *rows = page.partition("<!-- curves -->\n")[2].partition("<!-- end -->")[0].splitlines()
    assert "\n".join(str(surface_memory(7)).splitlines()) in page
    assert len(rows) == 1 + len(DISTANCES)
    for d, row in zip(DISTANCES, rows[1:], strict=True):
        first, *cells, _ = row.strip("| ").split(" | ")
        assert int(first) == d
        for p, cell in zip(
            (Fraction(1, 10**3), Fraction(1, 10**4), Fraction(1, 10**6)), cells, strict=True
        ):
            low, high = surface_memory(d).at(p)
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


@pytest.mark.parametrize("d, rounds, p, shots", [(3, 3, 1e-3, 400_000), (3, 9, 5e-4, 400_000)])
def test_samples_of_the_real_circuit_fit(d, rounds, p, shots):
    """No sample is in a bound. This compares the theorem with the circuit that a user has."""
    pymatching = pytest.importorskip("pymatching")
    memory = codes.surface_code(d).memory(rounds, basis="Z", common_readout=True)
    circuit = SD6NoiseModel(p).apply(memory)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    fired, flipped = circuit.compile_detector_sampler(seed=5).sample(
        shots, separate_observables=True
    )
    rate = (matching.decode_batch(fired) != flipped).any(axis=1).mean()
    error = 4 * np.sqrt(rate / shots)
    low, high = map(float, surface_memory(d).at(p, rounds=rounds))
    assert low <= rate + error and rate - error <= high


# with Lean


def test_lean_proves_it_again(library):
    one = surface_memory(3)
    again = one.check()
    assert again.source == "checked now" and "✓ proved, checked by Lean now" in str(again)
    assert (again.upper, again.lower) == (one.upper, one.lower) and again.lean == one.lean


def test_the_search_finds_what_is_recorded(library):
    found, one = curves.search(3), surface_memory(3)
    assert curves.written(found)["coefficients"] == curves.written(one)["coefficients"]
    assert (found.first, found.second, found.four, found.ten) == (
        one.first,
        one.second,
        one.four,
        one.ten,
    )


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("616", "615", id="a smaller upper end"),
        pytest.param("(3061 / 5)", "(3063 / 5)", id="a larger lower end"),
        pytest.param("(1 / 1000)", "(1 / 100)", id="more noise"),
        pytest.param("Least 3 144 75", "Least 3 143 75", id="fewer flips"),
        pytest.param("(r + 1) / 4", "(r + 1) / 3", id="more windows"),
    ],
)
def test_lean_refuses_what_does_not_follow(library, tmp_path, old, new):
    text = surface_memory(3).text
    if old == "616":  # the first coefficient is 615.8
        old, new = "3079 / 5", "3078 / 5"
    assert old in text
    (tmp_path / "Curve.lean").write_text(text.replace(old, new), encoding="utf-8", newline="\n")
    with pytest.raises(LeanError):
        lean.compile_file(tmp_path, "Curve")
