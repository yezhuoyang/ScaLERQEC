"""Theorems about the kept shots for every p: the code and the program are those of the paper, and the numbers are those that it prints."""

import json
import math
import sys
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

import p1905_06903 as litinski  # noqa: E402

from scalerqec.claims.schemes.kept_exactly import KeptExactly  # noqa: E402

FIGURES = {"15-to-1": litinski.FIGURE_4, "20-to-4": litinski.FIGURE_7}
"""The qubits on which each rotation of the figures acts, with a minus in front if its angle is −π/8."""


@cache
def published() -> dict[tuple[float, str, str], dict[str, float]]:
    data = json.loads(
        (ROOT / "reproductions/published/1905.06903.json").read_text(encoding="utf-8")
    )
    (item,) = (x for x in data["items"] if x["name"] == "Perfect logical gates")
    return {(x["p"], x["protocol"], x["error"]): x for x in item["points"]}


THEOREMS = [*litinski.THEOREMS.items()]
IDS = [of.name for _, of in THEOREMS]


def rows(of: KeptExactly) -> tuple[list[int], list[int]]:
    """On which qubits the logical X̄ and the measured checks are X, as numbers with one bit for each qubit."""
    assert not any(w.z for w in (*of.logical, *of.measured))
    return [w.x for w in of.logical], [w.x for w in of.measured]


@pytest.mark.parametrize("labels, of", THEOREMS, ids=IDS)
def test_the_code_is_made_of_the_rotations_of_the_paper(labels, of):
    figure = FIGURES[labels[1]]
    outputs, checks = rows(of)
    for i, on in enumerate(figure):
        flips = [r >> i & 1 for r in (*outputs, *checks)]
        assert "".join(str(k + 1) for k, x in enumerate(flips) if x) == on.lstrip("−")
    assert max(map(int, "".join(figure).replace("−", ""))) == len(outputs) + len(checks)


def test_the_rotations_are_those_of_the_script():
    from s1905_06903 import LEVEL_2

    for protocol, figure in FIGURES.items():
        found = [
            "".join(str(k + 1) for k, a in enumerate(word.partition(":")[0]) if a == "Z")
            for step, _ in LEVEL_2[protocol]
            for word in step.split()
        ]
        assert sorted(found) == sorted(x.lstrip("−") for x in figure)


@pytest.mark.parametrize("labels, of", THEOREMS, ids=IDS)
def test_the_published_number_is_the_proved_one(labels, of):
    point = published()[labels]
    low, high = of.ends
    assert low <= of.value <= high <= low * (1 + Fraction(1, 10**8))
    digits = len(str(point["value"]).partition("e")[0].replace(".", ""))
    assert float(f"{float(of.value):.{digits}g}") == point["value"]


@pytest.mark.parametrize("p", [Fraction(1, 10), Fraction(3, 4)], ids=str)
@pytest.mark.parametrize("of", [x for _, x in THEOREMS[:2]], ids=IDS[:2])
def test_the_formulas_are_the_sums_over_all_errors(of, p):
    """All 2¹⁵ sets of flips, one after the other."""
    q = of.few * p / of.parts
    flips = [max(row) for row in of.places]
    chances: dict[int, Fraction] = {0: Fraction(1)}
    for v in flips:
        new: dict[int, Fraction] = {}
        for u, x in chances.items():
            new[u] = new.get(u, 0) + x * (1 - q)
            new[u ^ v] = new.get(u ^ v, 0) + x * q
        chances = new
    size = len(of.measured)
    kept = sum(x for u, x in chances.items() if not u % 2**size)
    here = eval(of.kept.replace("^", "**"), {"p": p})
    rate = eval(of.rate.replace("^", "**"), {"p": p})
    assert here == kept
    assert rate == 1 - chances[0] / kept


@pytest.mark.parametrize("of", [x for _, x in THEOREMS], ids=IDS)
def test_other_errors_give_other_numbers(of):
    """The value at p uses `few` and `parts`, so a theorem about another model has another number."""
    assert replace(of, p=2 * of.p).value > 3 * of.value


def test_the_assertion_as_people_read_it():
    assert litinski.FIFTEEN.spec.splitlines() == [
        "theorem Fifteen_to_one (p : ℝ)",
        "0 ≤ p ≤ 1",
        "{ q : Fifteen, X̄(q) = 1 }",
        "{ ℙ[ d = 0 ] = (1 + 15·(1 − 2·p)⁸)/16,",
        "  ℙ[ X̄(q) ≠ 1 | d = 0 ] = (1 − 15·(1 − 2·p)⁷ + 15·(1 − 2·p)⁸ − (1 − 2·p)¹⁵)/(2·(1 + 15·(1 − 2·p)⁸)) }",
        "q, d ← Distill15(q)",
        "Rotations(p)",
        "no decoder: only the shots with d = 0 count",
    ]


def test_the_codes():
    assert [(c.sheet.n, c.sheet.k) for c in (litinski.Fifteen, litinski.Twenty)] == [
        (15, 1),
        (20, 4),
    ]


@pytest.mark.parametrize("figure, outputs", [(litinski.FIGURE_4, 1), (litinski.FIGURE_7, 4)])
def test_the_rotations_prepare_the_ideal_state(figure, outputs):
    """All rotations together turn each qubit that comes out by −π/8, as density matrices without errors."""
    n = max(map(int, "".join(figure).replace("−", "")))
    found = set()
    for x in range(2**n):
        value = [1 - 2 * (x >> q & 1) for q in range(n)]
        turns = sum(
            (-1 if r.startswith("−") else 1) * math.prod(value[int(q) - 1] for q in r.lstrip("−"))
            for r in figure
        )
        found.add((turns + sum(value[:outputs])) % 16)
    assert len(found) == 1


@pytest.mark.parametrize("labels, of", THEOREMS, ids=IDS)
def test_the_density_matrices_of_the_paper(labels, of):
    """The state of 5 or 7 qubits, one rotation after the other, as section 3 of the paper says."""
    n = len(of.logical) + len(of.measured)
    k, p = len(of.logical), 0.05
    x = np.arange(2**n)
    value = [1 - 2.0 * (x >> q & 1) for q in range(n)]
    errors = {
        "zErrors": [(1 - p, 0), (p, np.pi / 2)],
        "pauliErrors": [(1 - p, 0), (p / 3, -np.pi / 4), (p / 3, np.pi / 4), (p / 3, np.pi / 2)],
    }[of.errors]
    rho = np.full((2**n, 2**n), 2.0**-n, dtype=complex)
    for r in of.figure:
        z = np.prod([value[int(q) - 1] for q in r.lstrip("−")], axis=0)
        angle = -np.pi / 8 if r.startswith("−") else np.pi / 8
        turns = [(w, np.exp(-1j * (angle + delta) * z)) for w, delta in errors]
        rho = sum(w * rho * np.outer(u, u.conj()) for w, u in turns)
    same = (x[:, None] ^ x) % 2**k == 0
    project = same / 2.0 ** (n - k)
    magic = np.prod([np.where(value[q] < 0, np.exp(-1j * np.pi / 4), 1) for q in range(k)], axis=0)
    ideal = np.outer(magic, magic.conj()) / 2**n
    out = project @ rho @ project / np.trace(project @ rho)
    found = 1 - np.trace(ideal @ out).real
    assert found / of.each == pytest.approx(float(replace(of, p=Fraction(1, 20)).value), rel=1e-9)
