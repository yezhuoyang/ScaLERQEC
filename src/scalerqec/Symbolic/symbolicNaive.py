"""The example of :mod:`~scalerqec.Symbolic.symbolic` by brute force: all 4^4 = 256 combinations of
errors.

This takes 4^N steps for N fault sites, so it only serves to check the recursion.
"""

from itertools import product

from sympy import Expr, expand, symbols

from .symbolic import FLIPS

p = symbols("p")


def calculate_LER(failing: list[int]) -> Expr:
    """The logical error rate of a decoder that fails for the given patterns v = 2 D0 + O0 of
    flipped outputs.
    """
    ler = 0
    # at every site: 0 for no error, 1, 2, 3 for X, Y, Z
    for errors in product(range(4), repeat=len(FLIPS)):
        weight = sum(error > 0 for error in errors)
        flipped = 0
        for flips, error in zip(FLIPS, errors):
            flipped ^= flips[error - 1] if error else 0
        if flipped in failing:
            ler += (p / 3) ** weight * (1 - p) ** (len(FLIPS) - weight)
    return expand(ler)


if __name__ == "__main__":
    print(calculate_LER([1, 3]))
