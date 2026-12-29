"""The unit of a paper: a formula of the proved rate as the last line of the derivation."""

import re
from fractions import Fraction

import pytest

from scalerqec.certify import LeanError, error_rate
from scalerqec.certify import _syndromes as syndromes
from scalerqec.certify import _unit as unit

from .circuits import surface


def formula(rate, rounds, copies):
    return 1 - ((1 + (1 - 2 * float(rate)) ** (1 / rounds)) / 2) ** copies


@pytest.mark.parametrize("rounds, copies", [(3, 1), (1, 9), (3, 9), (25, 2)])
@pytest.mark.parametrize("rate", [Fraction(7, 10**9), Fraction(1, 1000), Fraction(2, 5)])
def test_the_ends_of_the_formula(rate, rounds, copies):
    low, high = (unit.ends(rate, upper, rounds, copies) for upper in (False, True))
    # what Lean checks: the rate of one round is on the right side, and so is the end
    assert (1 - 2 * low[0]) ** rounds >= 1 - 2 * rate >= (1 - 2 * high[0]) ** rounds
    assert Fraction(*low[1:]) <= 1 - (1 - low[0]) ** copies
    assert Fraction(*high[1:]) >= 1 - (1 - high[0]) ** copies
    assert float(Fraction(*low[1:])) == pytest.approx(formula(rate, rounds, copies), rel=1e-7)
    assert (
        Fraction(*low[1:]) <= Fraction(*high[1:]) <= Fraction(*low[1:]) * Fraction(10**8 + 1, 10**8)
    )


def test_the_formula_needs_a_check():
    for more in (dict(rounds=3), dict(copies=2, check=True, decoder="correlated"), dict(rounds=0)):
        with pytest.raises(ValueError, match="`rounds` and `copies` need check=True"):
            error_rate(surface(2), **more)


def test_lean_proves_the_formula(library, tmp_path):
    circuit = surface(2)
    found = error_rate(
        circuit, "blossom", rounds=2, copies=3, check=True, directory=tmp_path, tell=lambda m: None
    )
    for end in (found.lower, found.upper):
        (born, last) = end.steps[-2:]
        rate = Fraction(re.search(r"\S+$", born.formula)[0])
        assert (
            Fraction(
                *map(int, last.formula.rpartition(" ")[2].replace("10^13", str(10**13)).split("/"))
            )
            == end.value
        )
        assert last.rule == "H-unit" and last.uses == (len(end.steps) - 2,)
        assert last.formula.startswith(f"1 − ((1 + (1 − 2·ℙ[{end.event}])^(1/2))/2)^3 ")
        assert "which is not proved" in last.because
        assert float(end.value) == pytest.approx(formula(rate, 2, 3), rel=1e-7)
    assert found.lower.value < found.upper.value and "2·ℙ[c = ⊥ ∨ " in str(found)
    assert any("independently" in a for a in found.assumed)


def test_lean_refuses_another_end(library, tmp_path, monkeypatch):
    ends = unit.ends

    def more(rate, upper, rounds, copies):
        one, top, whole = ends(rate, upper, rounds, copies)
        return one, top + (-2 if upper else 2), whole

    monkeypatch.setattr(unit, "ends", more)
    with pytest.raises(LeanError):
        syndromes.prove_sum(tmp_path, surface(2), unit=(2, 3), tell=lambda m: None)
    assert (tmp_path / "Claim.olean").exists()  # the rate itself was accepted
    assert not (tmp_path / "Unit.olean").exists()
