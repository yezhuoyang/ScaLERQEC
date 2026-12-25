"""scalerqec.util.binomial against whole numbers and decimals with 60 digits."""

import math
from decimal import Decimal, localcontext

import pytest

from scalerqec.util import binomial_weight, subspace_size


def test_subspace_size():
    assert [subspace_size(5, w) for w in range(7)] == [1, 5, 10, 10, 5, 1, 0]
    assert subspace_size(0, 0) == 1
    assert subspace_size(1000, 3) == 1000 * 999 * 998 // 6
    # Too large for a float, and still a whole number without rounding.
    assert subspace_size(2000, 1000) == subspace_size(1999, 999) + subspace_size(1999, 1000)


@pytest.mark.parametrize(
    "n, p", [(5, 0.3), (10, 0.5), (50, 0.9), (1000, 1e-4), (9121, 1e-3), (454225, 5e-4)]
)
def test_binomial_weight(n, p):
    """Eleven right digits, also far out in the tails."""
    mean, sigma = n * p, math.sqrt(n * p * (1 - p))
    weights = {0, 1, 2, *(int(mean + z * sigma) for z in range(-10, 21))}
    with localcontext() as context:
        context.prec = 60
        exact_p = Decimal(p)
        for w in weights & set(range(n + 1)):
            exact = math.comb(n, w) * exact_p**w * (1 - exact_p) ** (n - w)
            assert binomial_weight(n, w, p) == pytest.approx(float(exact), rel=1e-11, abs=0)


@pytest.mark.parametrize("n", [0, 10])
def test_certain_and_impossible(n):
    assert [binomial_weight(n, w, 0.0) for w in range(n + 1)] == [1.0] + [0.0] * n
    assert [binomial_weight(n, w, 1.0) for w in range(n + 1)] == [0.0] * n + [1.0]
    assert binomial_weight(n, n + 1, 0.5) == 0
