"""The rate in the unit of a paper: for one of several rounds, or for one of several copies.

Papers often print another number than the probability P of a logical error in a run, such as
``1 - ((1 + (1 - 2 P) ** (1 / rounds)) / 2) ** copies``. :func:`in_unit` has Lean prove both ends of
this formula from the theorems about P, as one line more of their derivations. That the rounds and the
copies are independent is what the formula assumes, and nothing here proves it.
"""

from __future__ import annotations

from collections.abc import Mapping
from fractions import Fraction
from pathlib import Path

from . import _lean as lean

UNIT = "H-unit"
"""The rule of the last line."""
_HEAD = """import Claim
import LerProof.ShowUnit
open LerProof

set_option maxRecDepth 100000
"""
_FINE = 10**24


def _rate_of_one(rate: Fraction, rounds: int, upper: bool) -> Fraction:
    """A fraction q close to the solution of (1 - 2q)^rounds = 1 - 2·rate: not below it for an upper
    end, and not above it for a lower one.
    """
    low, high = 0, _FINE // 2
    while high - low > 1:
        middle = (low + high) // 2
        if (1 - Fraction(2 * middle, _FINE)) ** rounds >= 1 - 2 * rate:
            low = middle
        else:
            high = middle
    return Fraction(high if upper else low, _FINE)


def ends(rate: Fraction, upper: bool, rounds: int, copies: int) -> tuple[Fraction, int, int]:
    """The rate of one round for Lean, and the end of the formula as a numerator and a denominator. It
    has at least nine digits.
    """
    one = _rate_of_one(rate, rounds, upper)
    value = 1 - (1 - one) ** copies
    unit = 10 ** (len(str(value.denominator // value.numerator)) + 9)
    top = -(-value.numerator * unit // value.denominator) if upper else value * unit // 1
    return one, int(top), unit


def in_unit(
    folder: Path,
    found: Mapping[tuple[str, str], tuple[str, lean.Proved]],
    rounds: int,
    copies: int,
) -> dict[tuple[str, str], lean.Proved]:
    """Both ends of the formula, for the theorems in ``folder/Claim.lean``.

    Args:
        folder: Where ``Claim.lean`` is compiled.
        found: The sign and the decoder of each end, with the name of its theorem and what it says.
        rounds: How many rounds the run has, in the formula.
        copies: How many copies the formula is about.
    """
    text = [_HEAD]
    for (sign, _), (name, proof) in found.items():
        if proof.value >= Fraction(1, 2):
            raise lean.LeanError("the formula needs a rate below one half")
        one, top, unit = ends(proof.value, sign == "≤", rounds, copies)
        text.append(
            f"rate_per_round {name}_unit from {name} {rounds} {copies} root {one.numerator} {one.denominator} "
            f'bound {top} {unit} "{name}_unit.txt"\n#print axioms {name}_unit\n'
        )
    (folder / "Unit.lean").write_text("\n".join(text), encoding="utf8", newline="\n")
    said = lean.compile_file(folder, "Unit")
    return {
        key: lean.proved(folder, f"{name}_unit", said, round(proof.seconds + said.seconds, 1))
        for key, (name, proof) in found.items()
    }
