"""What a sample says about a logical error rate.

A decoder has failed ``failures`` times in ``shots`` independent runs of a circuit. The upper limit
of Clopper and Pearson is the rate for which at most so many failures have exactly the probability
``1 - confidence``. For every larger rate they are less likely than that.

The Lean command ``sampled_certificate`` proves this for the limit rounded up to four digits, see
``round_up``.
"""

from fractions import Fraction
from math import ceil

from scipy.stats import beta


def upper_limit(shots: int, failures: int, confidence: float | str = 0.95) -> float:
    """Upper limit for the failure rate. A string such as ``"0.999999"`` gives the confidence
    without a rounding error.
    """
    if not 0 <= failures <= shots:
        raise ValueError(f"{failures} failures in {shots} shots")
    risk = 1 - Fraction(str(confidence))
    if not 0 < risk < 1:
        raise ValueError(f"a confidence between zero and one is expected instead of {confidence}")
    if failures == shots:
        return 1.0
    return float(beta.isf(float(risk), failures + 1, shots - failures))


def round_up(limit: float) -> tuple[int, int]:
    """The least fraction ``m / 10^e`` with four digits that is at least ``limit``."""
    ten = 10**4
    while Fraction(limit) * ten <= 1000:
        ten *= 10
    return ceil(Fraction(limit) * ten), ten
