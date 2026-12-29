"""Theorems about the kept shots for every p: the code and the program are those of the paper, and the numbers are those that it prints."""

import json
import sys
from dataclasses import replace
from fractions import Fraction
from functools import cache
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "reproductions"))

import p1905_06903 as litinski  # noqa: E402
from kept_exactly import KeptExactly  # noqa: E402

FIGURES = {
    "15-to-1": [
        # figure 4: qubit 1 is the output, and the checks are X on the qubits 2 to 5
        *("2", "3", "4", "5", "234", "123", "124", "134", "145", "125", "135", "12345"),
        *("345", "245", "235"),
    ],
    "20-to-4": [
        # figure 7: the qubits 1 to 4 are the outputs, and the checks are X on 5, 6 and 7
        *("5", "6", "7", "567", "156", "167", "157", "256", "12346", "257", "12345", "267"),
        *("1234567", "356", "12347", "357", "367", "456", "457", "467"),
    ],
}
"""The qubits on which each rotation of the figures acts."""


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
        assert "".join(str(k + 1) for k, x in enumerate(flips) if x) == on
    assert max(map(int, "".join(figure))) == len(outputs) + len(checks)


def test_the_rotations_are_those_of_the_script():
    from s1905_06903 import LEVEL_2

    for protocol, figure in FIGURES.items():
        found = [
            "".join(str(k + 1) for k, a in enumerate(word.partition(":")[0]) if a == "Z")
            for step, _ in LEVEL_2[protocol]
            for word in step.split()
        ]
        assert sorted(found) == sorted(figure)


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
