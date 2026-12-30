"""Fractions: rounded to one side, as text in Lean and for people, and the numbers that Lean's kernel finds."""

from __future__ import annotations

import json
import shutil
import tempfile
from fractions import Fraction
from pathlib import Path
from typing import Any

from ..language.reader import RAISED
from . import _lean as lean

DIGITS = 4
FINE = Fraction(1, 10**30)


def text(x: Fraction) -> str:
    return str(x.numerator) if x.denominator == 1 else f"{x.numerator} / {x.denominator}"


def shown(x: Fraction) -> str:
    """A number with few digits as a factor and a power of ten, such as 6.571·10⁶."""
    if Fraction(1, 1000) <= x < 10_000 or not x:
        return f"{float(x):.{DIGITS}g}"
    digits, up = f"{float(x):.{DIGITS - 1}e}".split("e")
    digits = digits.rstrip("0").rstrip(".")
    return f"{digits}·10{str(int(up)).translate(RAISED)}" if int(up) else digits


def power(base: str, n: int) -> str:
    return "" if n == 0 else base if n == 1 else base + str(n).translate(RAISED)


def times(x: Fraction, n: int, unit: Fraction = FINE, *, up: bool) -> Fraction:
    """``x ** n`` for ``x`` from 0 to 1, or a little more if ``up``, and else a little less. Every product is a multiple of ``unit``."""

    def near(value: Fraction) -> Fraction:
        return min((-(-value // unit) if up else value // unit) * unit, Fraction(1))

    found, x = Fraction(1), near(x)
    while n:
        if n % 2:
            found = near(found * x)
        x, n = near(x * x), n // 2
    return found


def rounded(value: Fraction, up: bool, digits: int = DIGITS) -> Fraction:
    """The nearest number with so many digits that is not on the other side."""
    if value <= 0:
        return Fraction(0)
    unit = Fraction(10) ** (len(str(value.numerator)) - len(str(value.denominator)) - digits)
    while value / unit >= 10**digits:
        unit *= 10
    return (-(-value // unit) if up else value // unit) * unit


def numbers(term: str, before: str = "") -> list[Any]:
    """What the kernel finds for ``show_numbers`` of this sum, as lists of numbers. ``before`` are definitions that it needs."""
    at = Path(tempfile.mkdtemp(prefix="scalerqec-"))
    try:
        (at / "Numbers.lean").write_text(
            "import LerProof.EveryCertain\nimport LerProof.EveryShort\nimport LerProof.EveryOthers\nimport LerProof.ShowNumbers\n"
            f"open LerProof Memory Ways\nset_option maxRecDepth 100000\n{before}show_numbers {term}\n",
            encoding="utf-8",
            newline="\n",
        )
        messages = lean.compile_file(at, "Numbers", memory=16_000).messages
        return json.loads(next(m for m in messages if m.startswith("[")))
    finally:
        shutil.rmtree(at, ignore_errors=True)
