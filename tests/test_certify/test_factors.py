"""How likely it is that several conditions hold: the sums against the law of small circuits, and what Lean proves."""

from dataclasses import replace
from fractions import Fraction
from functools import cache

import pytest

from scalerqec.certify import LeanError, Unsupported
from scalerqec.certify import _factors as factors
from scalerqec.certify import _kept as kept
from scalerqec.certify import _lean as lean
from scalerqec.certify._factors import bit

from .circuits import capacity, lean_table, surface, uneven

_PROOF = """import LerProof.Factors
open DecoderProof LerProof
set_option maxRecDepth 100000

{table}
def steps : List Factors.Step := {steps}

{theorem}
#print axioms ends
"""
TABLES = {
    "capacity": kept.table_of(capacity(3, 1e-2)),
    "one round": kept.table_of(surface(1, p=0.002)),
    "each its own": kept.table_of(uneven(surface(1, p=0.01), 2, (0, 0.4, 0.8))),
}
CONDITIONS = {
    "one": [bit(0)],
    "none": [~bit(0), ~bit(1), ~bit(2)],
    "a decision": [bit(0) | bit(1), ~bit(2)],
    "a majority": [(bit(0) & bit(1)) ^ (bit(0) & bit(3)) ^ (bit(1) & bit(3))],
    "twice the same": [bit(0, 1), ~bit(1, 0) | bit(2)],
    "a contradiction": [bit(0), ~bit(0)],
    "an answer that differs": [bit(0) | bit(3), ~(bit(4) ^ (bit(1) & ~bit(2)))],
}


@cache
def law(table):
    """How likely each set of flipped results is, one place after the other."""
    out = {0: Fraction(1)}
    for row in table.rows:
        new = {}
        for flips, share in [*row, (0, table.denominator - sum(share for _, share in row))]:
            for v, p in out.items():
                new[v ^ flips] = new.get(v ^ flips, 0) + p * Fraction(share, table.denominator)
        out = new
    return out


@pytest.mark.parametrize("name", CONDITIONS)
def test_the_ends_against_the_law(name):
    tests = CONDITIONS[name]
    for table in TABLES.values():
        exact = sum(p for v, p in law(table).items() if all(t.holds(v) for t in tests))
        found = factors.chance(table, tests)
        assert found.low <= exact <= found.high <= found.low + Fraction(1, 10**8)


def test_the_conditions_of_a_step_need_few_sets():
    table = TABLES["capacity"]
    apart = [~bit(i) for i in range(table.detectors)]
    assert factors.chance(table, apart).slots <= table.detectors


def test_too_many_sets(monkeypatch):
    with pytest.raises(Unsupported, match="sets of results are open at a time, at most 1"):
        factors.chance(TABLES["one round"], CONDITIONS["none"], most=1)


def proof(table, found):
    return _PROOF.format(
        table=lean_table("table", table),
        steps=factors.steps_text(found),
        theorem=factors.theorem_text(found, "ends", "table", "steps"),
    )


def test_lean_proves_the_ends(library, tmp_path):
    table = TABLES["each its own"]
    for i, name in enumerate(("a decision", "an answer that differs")):
        found = factors.chance(table, CONDITIONS[name])
        text = proof(table, found)
        (tmp_path / f"Ends{i}.lean").write_text(text, encoding="utf-8", newline="\n")
        said = " ".join(lean.compile_file(tmp_path, f"Ends{i}").messages)
        assert "[propext, Classical.choice, Quot.sound]" in said


def test_lean_refuses_what_is_not_so(library, tmp_path):
    table = TABLES["one round"]
    found = factors.chance(table, CONDITIONS["a decision"])
    kinds = [step[0] for step in found.steps]
    enter, errors = kinds.index("enter"), kinds.index("errors")
    less = tuple(reversed(found.tests))
    changed = {
        "Higher": replace(found, low=found.high),
        "Lower": replace(found, high=found.low),
        "NoSet": replace(found, steps=(*found.steps[:enter], *found.steps[enter + 1 :])),
        "NoErrors": replace(found, steps=(*found.steps[:errors], *found.steps[errors + 1 :])),
        "Fewer": replace(found, tests=less[:1]),
    }
    for name, case in changed.items():
        text = proof(table, case)
        (tmp_path / f"{name}.lean").write_text(text, encoding="utf-8", newline="\n")
        with pytest.raises(LeanError, match="rejected"):
            lean.compile_file(tmp_path, name)
