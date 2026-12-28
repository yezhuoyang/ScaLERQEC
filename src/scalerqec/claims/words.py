"""CONFIRMED, REFUTED or OPEN: which word a measurement gives to a claim. None of them is a proof."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaincinv, ndtri, stdtrit

from ..language.reader import RAISED
from ..rare.estimate import Share
from .syntax import Claim, Interval, fraction

CONFIRMED, REFUTED, OPEN = "CONFIRMED", "REFUTED", "OPEN"
"""What a claim about numbers is after a measurement. The signs ✓, ○ and ✗ are for proofs."""
SURE = 0.001
"""A claim that is true, or just true, gets the wrong word with a smaller probability, however many
numbers a test has, and however often it is measured again.
"""
TINY = 1e-300  # instead of a distance that is 0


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
    """What a claim is after the test: CONFIRMED, REFUTED or OPEN, and the number that was measured or computed for it."""

    claim: Claim
    word: str
    why: str
    more: str = ""  # the last part of it: what an open claim needs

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
    value, (low, high) = float(found), claim.limits
    least, most = surely(found, tail, df, share=claim.share)
    why = _found(claim, found)
    if least == most:  # computed: only floating-point numbers can be wrong
        low, high = low - 1e-9 * abs(least), high + 1e-9 * abs(least)
    center, beyond, theirs = _published(claim, tail, value)
    far = abs(value - center) - beyond  # how far it is outside, and how far that must be
    own = value - least if value > center else most - value
    if far > np.hypot(own, theirs) if claim.published else most < low or least > high:
        return Outcome(claim, REFUTED, why)
    if not claim.by:
        why += ", which is no proof, and the claim does not say 'by measure'"
        return Outcome(claim, OPEN, why)
    if low <= least and most <= high:
        return Outcome(claim, CONFIRMED, why)
    # how much smaller must our error be?
    if low <= value <= high:
        ratio = max(
            (value - least) / (value - low or TINY), (most - value) / (high - value or TINY)
        )
    elif claim.published:
        ratio = own / max(far**2 - theirs**2, 0) ** 0.5 if far > theirs else np.inf
    else:
        ratio = (most - value) / (low - value) if value < low else (value - least) / (value - high)
    more = _wider(found, least, most) if least < most else ""
    if np.isinf(ratio):
        more += "the number in the paper is not exact enough"
    else:  # the next run must be surer
        times = (min(ratio, 1e9) * ndtri(1 - tail / 3) / ndtri(1 - tail)) ** 2
        many = f"about {float(f'{times:.2g}'):g}" if times < 1000 else "more than 1000"
        more += f"{many} times more shots can decide it"
    return Outcome(
        claim, OPEN, f"{why}. {more[0].upper()}{more[1:]}", f"{more[0].upper()}{more[1:]}"
    )


def _published(claim: Claim, tail: float, ours: float) -> tuple[float, float, float]:
    """A number of a paper, the difference that is allowed besides, and its error for this tail, on the side of ours."""
    if not claim.published or not claim.value:
        return 0.0, 0.0, 0.0
    theirs = claim.theirs
    within = float(claim.within.of(fraction(claim.value))) if claim.within else 0.0
    if isinstance(claim.error, Interval):
        low, high = surely(theirs, tail, share=claim.share)
        return float(theirs), within, high - theirs if ours > theirs else theirs - low
    return float(theirs), within, (theirs.high - theirs) * float(ndtri(1 - tail) / ndtri(0.975))


def _found(claim: Claim, found: Share) -> str:
    """``measured ≈ 7.92·10⁻³ (7.84 to 8.00)``, so that nobody takes it for a proof."""
    said = number(found)
    how = {"≈": "measured", "=": "computed"}.get(said[0], "")
    return " ".join(filter(None, (how, claim.at, said)))


def _wider(found: Share, least: float, most: float) -> str:
    """The interval that decides, for a claim that is open though the one of 95 % may look good."""
    ends = number(Share(float(found), least, most)).partition("(")[2]
    return f"the interval that decides is wider, ({ends}: " if ends else ""


def number(found: Share) -> str:
    """``= 7.89·10⁻³`` or ``= 3`` if it was computed, ``≈ 7.92·10⁻³ (7.84 to 8.00)`` if it was measured."""
    value, low, high = float(found), found.low, found.high
    if low == high == value < 1e6 and value == round(value):  # such as a distance
        return f"= {value:.0f}"
    if value == 0 and high >= 1:
        return "is unknown: no shot was kept"
    if value == 0 < high:
        return (
            f"≈ 0: nothing was seen, so it is probably below {number(Share(high, high, high))[2:]}"
        )
    exponent = int(np.floor(np.log10(abs(value)))) if value else 0
    exponent = 0 if -3 < exponent < 6 else exponent
    # what shall be seen: the width of the interval, or 3 digits and how far it is from 1
    step = (high - low) / 10 or min(abs(value) / 100, abs(1 - value) / 10 or 1) or 1
    digits = int(np.clip(np.ceil(exponent - np.log10(step)), 0, 15))
    text, *ends = (f"{x / 10.0**exponent:.{digits}f}" for x in (value, low, high))
    text += f"·10{str(exponent).translate(RAISED)}" if exponent else ""
    return f"≈ {text} ({ends[0]} to {ends[1]})" if high > low else f"= {text}"
