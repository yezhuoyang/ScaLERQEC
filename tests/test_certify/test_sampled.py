"""Tests for the upper limits of samples."""

import pytest
from scipy.stats import binom

from scalerqec.certify.sampled import round_up, upper_limit

# shots, failures, confidence, and the limit that Lean has found with ``LerProof.Load.leastLimit``
# and checked
LEAN = [
    (10**6, 0, "0.999999", 1382, 10**8),
    (10**7, 37, "0.999999", 7479, 10**9),
    (10**8, 10**4, "0.999999", 1049, 10**7),
    (10**10, 0, "0.999999", 1382, 10**12),
    (10**10, 10**4, "0.95", 1017, 10**9),
    (10**5, 10**4, "0.999999999999", 1069, 10**4),
    (2 * 10**4, 10**4, "0.999999999999", 5249, 10**4),
    (10**9, 3 * 10**4, "0.999999", 3084, 10**8),
    (18, 6, "0.99999998", 8941, 10**4),
    (32231, 267, "0.5", 8305, 10**6),
]


@pytest.mark.parametrize(("shots", "failures", "confidence", "top", "ten"), LEAN)
def test_same_as_lean(shots: int, failures: int, confidence: str, top: int, ten: int) -> None:
    """All four digits agree."""
    assert round_up(upper_limit(shots, failures, confidence)) == (top, ten)


def test_meaning() -> None:
    """At the limit, at most so many failures have the probability that is left."""
    for shots, failures in [(100, 0), (100, 7), (5000, 200)]:
        assert binom.cdf(failures, shots, upper_limit(shots, failures, 0.99)) == pytest.approx(0.01)


def test_no_failure() -> None:
    """Then the limit has a simple formula."""
    assert upper_limit(1000, 0) == pytest.approx(1 - 0.05 ** (1 / 1000))


def test_only_failures() -> None:
    """Such a sample excludes no failure rate."""
    assert upper_limit(10, 10) == upper_limit(0, 0) == 1.0


def test_round_up() -> None:
    """Four digits, and never below the limit."""
    assert round_up(0.1) == (1001, 10**4)  # the floating-point number is a little larger than 1/10
    assert round_up(0.125) == (1250, 10**4)
    assert round_up(2.9e-7) == (2900, 10**10)


@pytest.mark.parametrize(
    ("shots", "failures", "confidence"), [(10, 11, 0.9), (10, -1, 0.9), (10, 1, 0), (10, 1, 1)]
)
def test_nonsense(shots: int, failures: int, confidence: float) -> None:
    """More failures than shots, or no confidence at all."""
    with pytest.raises(ValueError, match="failures in|expected"):
        upper_limit(shots, failures, confidence)
