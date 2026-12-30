"""Looks for the numbers of `scalerqec.certify.every_surface_memory`, has Lean prove the theorem with them, and writes it into the package.

    python verified/rates/every.py            looks for the numbers, and proves the theorem with them
    python verified/rates/every.py --again    proves again what is recorded
    python verified/rates/every.py --show     only shows the numbers

This needs `scalerqec lean --build rates`. Lean takes less than a minute.
"""

import argparse
import json
from fractions import Fraction
from math import ceil, exp, floor, log

from scalerqec.certify import _every as every
from scalerqec.certify import _lean as lean

STRENGTHS = [580, 600, 650, 700, 800, 900, 1000, 1200, 1500, 2000, 2500, 3000, 4000, 5000, 7000]
STRENGTHS += [a * 10**n for n in (4, 5) for a in (1, 2, 5)] + [10**6]
"""The inverses of p₀."""
SIDE, LEVEL, FORTH, BACK = Fraction(99, 15), Fraction(132, 15), Fraction(95, 15), Fraction(91, 15)
"""The prices of the errors in units of p: all from a place to a side, all in a level, and all to the next level and back."""


def squares(z, k, n):
    """All gaps that lead n levels: `squares` in Lean."""
    i = 1 / (1 - z)
    return (n + k) ** 2 * i + 2 * (n + k) * z * i**2 + z * (1 + z) * i**3


def closes(x, gain, p):
    """What all gaps from one place and one error behind them cost. It has to be at most 1."""
    error, k, down, up = (
        FORTH * gain + LEVEL + BACK / gain,
        1 + 2 / (x - 1),
        1 / (gain * x),
        gain / x,
    )
    return p * x * error * (down * squares(down, k, 1) + squares(up, k, 0))


def largest(x, p):
    """The largest gain for this x, as a float."""
    low, high = 1.0, x * 0.9999
    if closes(x, low, p) > 1:
        return 0.0
    for _ in range(50):
        middle = (low + high) / 2
        low, high = (middle, high) if closes(x, middle, p) <= 1 else (low, middle)
    return low


def search(p: Fraction) -> every.Strength:
    """The numbers with the largest gain, rounded to the safe side."""
    most = log(3 / float(p) ** 0.6)
    places = [exp(0.2 + i / 400 * (most - 0.2)) for i in range(1, 400)]
    x = Fraction(round(100 * max(places, key=lambda x: largest(x, float(p)))), 100)
    gain = Fraction(floor(1000 * largest(float(x), float(p))), 1000)
    while closes(x, gain, p) > 1:
        gain -= Fraction(1, 1000)
    error = FORTH * gain + LEVEL + BACK / gain
    constant = p * x * SIDE * gain + p * x * error * gain / (x - gain)
    return every.Strength(p, gain, Fraction(ceil(10000 * constant), 10000), x)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--again", action="store_true")
    parser.add_argument("--show", action="store_true")
    asked = parser.parse_args()
    if asked.again:
        lines = every.every_surface_memory().strengths
    else:
        lines = tuple(search(Fraction(1, n)) for n in STRENGTHS)
    if asked.show:
        for x in lines:
            print(*x)
        return
    lean.library()
    found = every.prove(lines)
    print(found, found.derivation(), sep="\n")
    every.RECORD.write_text(
        json.dumps(every.written(found), ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
        newline="\n",
    )


if __name__ == "__main__":
    main()
