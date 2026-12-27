"""CONFIRMED, REFUTED or OPEN: when a claim gets which word."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaincinv, ndtri, stdtrit

from ..language.reader import RAISED
from ..rare.estimate import Share
from .syntax import STATISTICS, Claim, fraction

CONFIRMED, REFUTED, OPEN = "CONFIRMED", "REFUTED", "OPEN"
"""What a claim about numbers is. The signs ✓, ○ and ✗ are for proofs."""
SURE = 0.001
"""A claim that is true, or whose limit is just the truth, gets the wrong word with a smaller probability, however many
numbers a test has, and however often it is measured again.
"""


def surely(
    found: Share, tail: float, df: float = np.inf, *, share: bool = True
) -> tuple[float, float]:
    """The interval that belongs to other tails than the 95 % interval: the truth is below it with this probability,
    and above it, too.

    It counts as if n equal events had been seen, where n follows from the 95 % interval. For Monte Carlo and rare
    failures this is exact.

    Args:
        found: The value with its 95 % interval.
        tail: The probability of each side, such as 0.0005 for 99.9 %.
        df: The degrees of freedom of the standard error, if it was estimated from few numbers.
        share: Whether it is a probability. A share near 1 counts by what is missing. Any other mean has a symmetric
            interval.
    """
    value, low, high = float(found), found.low, found.high
    if low == high:
        return low, high
    normal, wide = (ndtri(1 - tail) / ndtri(0.975), stdtrit(df, 1 - tail) / stdtrit(df, 0.975))
    nothing = np.log(tail) / np.log(0.025)  # so much wider if nothing was seen
    if not share:
        wide = max(wide, nothing)
        return value - wide * (value - low), value + wide * (high - value)
    if value > 1 / 2:
        low, high = surely(Share(1 - value, 1 - high, 1 - low), tail, df)
        return 1 - high, 1 - low
    if value == 0:
        return low, high * nothing
    fewer = (normal / wide) ** 2 if np.isfinite(df) else 1.0

    def end(size: float, more: int, usual: float, other: float) -> float:
        """This end of the interval, if `size` is its ratio to the value for the tail `usual`."""

        def ratio(n: float, tail: float) -> float:
            return float(gammaincinv(n + more, tail) / n)

        n = fewer * np.exp(brentq(lambda x: ratio(np.exp(x), usual) - size, -50, 60))
        return value * ratio(n, other)

    return (
        end(low / value, 0, 0.025, tail) if low > 0 else low,
        end(high / value, 1, 0.975, 1 - tail) if high > value else high,
    )


@dataclass(frozen=True)
class Outcome:
    """What a claim is after the test: CONFIRMED, REFUTED or OPEN, and why."""

    claim: Claim
    word: str
    why: str

    def __str__(self) -> str:
        return f"{self.claim}   {self.word}: {self.why}"

    __repr__ = __str__


def judged(claim: Claim, found: Share, tail: float, df: float = np.inf) -> Outcome:
    """Compares a claim with what was found.

    Args:
        claim: The claim, for one case.
        found: What was found.
        tail, df: See `surely`.
    """
    low, high = claim.limits
    least, most = surely(found, tail, df, share=claim.of.sign == "ℙ" or bool(claim.at))
    why = f"{claim.at} {number(found)}".strip()
    if least == most:  # computed: only floating-point numbers can be wrong
        low, high = low - 1e-9 * abs(least), high + 1e-9 * abs(least)
    if claim.published:
        far, decided = _apart(claim, float(found), (least, most), tail)
        if far:
            return Outcome(claim, REFUTED, why)
        more = "a longer run can" if decided else "the number in the paper is not exact enough"
    else:
        if most < low or least > high:
            return Outcome(claim, REFUTED, why)
        more = "a longer run can"
    if not claim.by:
        why += ", which is no proof, and the claim does not say 'by measure'"
    elif low <= least and most <= high:
        return Outcome(claim, CONFIRMED, why)
    else:
        why += f". This does not decide it: {more}"
    return Outcome(claim, OPEN, why)


def _apart(claim: Claim, found: float, sure: tuple[float, float], tail: float) -> tuple[bool, bool]:
    """Whether a published number is farther from ours than both errors explain, and whether a longer run can decide it."""
    assert claim.value
    value = fraction(claim.value)
    within = float(claim.within.of(value)) if claim.within else 0.0
    error = float(claim.error.of(value)) if claim.error else 0.0  # of 95 %
    beyond = abs(found - float(value)) - within
    own = found - sure[0] if found > value else sure[1] - found
    theirs = error * ndtri(1 - tail) / ndtri(0.975)
    return beyond > np.hypot(own, theirs), not STATISTICS * error < beyond <= theirs


def number(found: Share) -> str:
    """``= 7.89·10⁻³`` if it was computed, ``≈ 7.92·10⁻³ (7.84 to 8.00)`` if it was measured."""
    value, low, high = float(found), found.low, found.high
    if value == 0 and high >= 1:
        return "is unknown: no shot was kept"
    if value == 0 < high:
        return f"≈ 0: nothing was seen, so it is below {number(Share(high, high, high))[2:]}"
    exponent = int(np.floor(np.log10(abs(value)))) if value else 0
    exponent = 0 if -3 < exponent < 6 else exponent
    # what shall be seen: the width of the interval, or 3 digits and how far it is from 1
    step = (high - low) / 10 or min(abs(value) / 100, abs(1 - value) / 10 or 1) or 1
    digits = int(np.clip(np.ceil(exponent - np.log10(step)), 0, 15))
    text, *ends = (f"{x / 10.0**exponent:.{digits}f}" for x in (value, low, high))
    text += f"·10{str(exponent).translate(RAISED)}" if exponent else ""
    return f"≈ {text} ({ends[0]} to {ends[1]})" if high > low else f"= {text}"
