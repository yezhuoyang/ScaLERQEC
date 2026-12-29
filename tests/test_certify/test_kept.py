"""Shots that are kept only if no detector fires: the sums against the law of small circuits, and what Lean proves."""

import math
from dataclasses import replace
from fractions import Fraction

import pytest
import stim

from scalerqec.certify import LeanError, Unsupported
from scalerqec.certify import _kept as kept
from scalerqec.certify import _lean as lean

from .circuits import NOISE, capacity, distribution, lean_table, surface, uneven

_PROOF = """import LerProof.Kept
open DecoderProof LerProof
set_option maxRecDepth 100000

{table}
def steps : List Kept.Step := {steps}

{theorem}
example := rate.given (by decide +kernel)
#print axioms rate
"""
CASES = {
    "capacity": capacity(3, 1e-2),
    "one round": surface(1, p=0.002),
    "each its own": uneven(surface(1, p=0.01), 2, (0, 0.4, 0.8)),
}


@pytest.mark.parametrize("name", CASES)
def test_the_ends_against_the_law(name):
    circuit = CASES[name]
    none, one = map(float, distribution(circuit)[0])
    found = kept.kept_rate(kept.table_of(circuit))
    assert math.isclose(found.kept[0], none + one, rel_tol=1e-9)
    assert math.isclose(found.rate[0], one / (none + one), rel_tol=1e-8, abs_tol=1e-20)
    for low, high in (found.kept, found.rate):
        assert low <= high <= low * (1 + Fraction(1, 10**8))


def test_the_order_of_the_places_does_not_matter():
    table = kept.table_of(NOISE["phenomenological"])
    ends = kept.kept_rate(table)
    turned = kept.kept_rate(replace(table, rows=table.rows[::-1]))
    assert abs(ends.rate[0] - turned.rate[0]) <= 2 * (
        ends.rate[1] - ends.rate[0] + turned.rate[1] - turned.rate[0]
    )


def test_an_observable_that_is_never_flipped():
    circuit = stim.Circuit("X_ERROR(0.1) 0\nM 0 1\nDETECTOR rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    found = kept.kept_rate(kept.table_of(circuit))
    assert found.rate[0] == 0 and found.kept[0] <= Fraction(9, 10) <= found.kept[1]


def test_what_is_not_covered(monkeypatch):
    with pytest.raises(Unsupported, match="2 observables"):
        kept.table_of(
            stim.Circuit("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(1) rec[-2]")
        )
    monkeypatch.setattr(kept, "MOST", 5)
    with pytest.raises(Unsupported, match="10 sets of detectors are open at a time, and at most 5"):
        kept.kept_rate(kept.table_of(surface(3)))


def proof(table, found):
    return _PROOF.format(
        table=lean_table("table", table),
        steps=kept.steps_text(found),
        theorem=kept.theorem_text(found, "rate", "table", "steps"),
    )


def test_lean_proves_the_ends(library, tmp_path):
    table = kept.table_of(CASES["each its own"])
    found = kept.kept_rate(table)
    (tmp_path / "Kept.lean").write_text(proof(table, found), encoding="utf-8", newline="\n")
    said = " ".join(lean.compile_file(tmp_path, "Kept").messages)
    assert "[propext, Classical.choice, Quot.sound]" in said


def test_lean_refuses_what_is_not_so(library, tmp_path):
    table = kept.table_of(CASES["one round"])
    found = kept.kept_rate(table)
    low, high = found.rate
    i, row = next((i, row) for i, row in enumerate(table.rows) if row[0][0])
    other = replace(
        table, rows=(*table.rows[:i], ((row[0][0], row[0][1] + 1), *row[1:]), *table.rows[i + 1 :])
    )
    leave = next(i for i, step in enumerate(found.steps) if step[0] == "leave")
    changed = {
        "Higher": (table, replace(found, rate=(high, high))),
        "Lower": (table, replace(found, rate=(low, low))),
        "Other": (other, found),
        "Early": (table, replace(found, steps=(*found.steps[:leave], *found.steps[leave + 1 :]))),
    }
    for name, case in changed.items():
        (tmp_path / f"{name}.lean").write_text(proof(*case), encoding="utf-8", newline="\n")
        with pytest.raises(LeanError, match="rejected"):
            lean.compile_file(tmp_path, name)
