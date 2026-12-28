"""The rules for the probability of an event, on a case that anybody can derive by hand.

Three qubits flip with the probability 1/10 each. The rate is 3p² − 2p³ = 28/1000: at most that for `matching`, and at least that for every decoder.
"""

from fractions import Fraction
from pathlib import Path

import pytest

from scalerqec.certify import LeanError
from scalerqec.certify import _lean as lean

TEXT = Path(__file__).with_name("derives.lean").read_text(encoding="utf-8")
"""Both ends of the three qubits, each with `Derives` and its rules."""


def compiled(folder: Path, text: str) -> list[str]:
    (folder / "Three.lean").write_text(text, encoding="utf-8", newline="\n")
    return lean.compile_file(folder, "Three").messages


def test_both_ends_meet(library, tmp_path):
    p = Fraction(1, 10)
    assert TEXT.count("28 / 1000") > 3 and 3 * p**2 - 2 * p**3 == Fraction(28, 1000)
    assert lean.axioms_of(compiled(tmp_path, TEXT), "both") <= lean.AXIOMS


@pytest.mark.parametrize(
    "old, new",
    [
        pytest.param("(1 / 1000, 0, 0, 1)", "(2 / 1000, 0, 0, 1)", id="more than its probability"),
        pytest.param("(1 / 1000, 0, 0, 1)", "(1 / 1000, 0, 0, 0)", id="no twins"),
        pytest.param("otherAnswer .le (28", "otherAnswer .le (27", id="smaller upper end"),
        pytest.param("noneOrOther .ge (28", "noneOrOther .ge (29", id="larger lower end"),
        pytest.param("T = (0, 0) ∨", "T = (0, 1) ∨", id="another promise"),
    ],
)
def test_lean_refuses_what_does_not_follow(library, tmp_path, old, new):
    assert TEXT.count(old) == 1
    with pytest.raises(LeanError):
        compiled(tmp_path, TEXT.replace(old, new))
