"""Intervals for importance samples that hold for every number of shots, also if no shot failed.

An observation is a likelihood ratio, or 0 if the decoder was right. The largest ratio that any
history can have is computed exactly (`LinearNoiseModel._largest_ratio`), so an observation divided
by it lies between 0 and 1. For such numbers two inequalities hold without any assumption on their
distribution: Chernoff's, which is the better one if hardly any shot fails, and the empirical
Bernstein inequality of Maurer and Pontil (2009, theorem 4), which is the better one if all
observations are alike.

What comes out is a measured rate with a confidence interval, and no proved bound.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .noise_polynomial import integer

ROUNDING = 1e-11  # relative error of the calculated probabilities, generously


@dataclass(frozen=True)
class GeneralNoiseConfidenceBounds:
    """An interval that contains the logical error rate at p with probability `confidence`."""

    p: float
    confidence: float
    lower: float
    upper: float
    zero_failure_weights: tuple[int, ...]  # the Pauli weights of which no sample failed


def _checked(mean, n, delta, smallest):
    integer(n, "n", smallest)
    mean = np.asarray(mean, float)
    if not ((mean >= 0) & (mean <= 1)).all() or not 0 < delta < 1:
        raise ValueError("mean must be in [0,1] and delta in (0,1).")
    return mean


def _pair(lower, upper):
    return (float(lower), float(upper)) if np.ndim(lower) == 0 else (lower, upper)


def bounded_empirical_interval(mean, variance, n, delta):
    """Two-sided empirical Bernstein interval for the mean of n independent numbers in [0, 1].

    `variance` is the unbiased sample variance. n must be chosen before looking at the numbers;
    whoever looks several times, or at several intervals, has to divide delta among them.
    """
    mean, variance = _checked(mean, n, delta, 2), np.asarray(variance, float)
    if not (np.isfinite(variance) & (variance >= 0)).all():
        raise ValueError("variance must be finite and nonnegative.")
    log_delta = math.log(4 / delta)
    radius = np.sqrt(2 * variance * log_delta / n) + 7 * log_delta / (3 * (n - 1))
    return _pair(np.maximum(0.0, mean - radius), np.minimum(1.0, mean + radius))


def bounded_kl_interval(mean, n, delta):
    """Two-sided Chernoff interval for the mean of n independent numbers in [0, 1].

    The numbers need not be 0 or 1: the moment generating function of a number in [0, 1] is at most
    that of a Bernoulli variable with the same mean. n and delta as in `bounded_empirical_interval`.
    """
    mean = _checked(mean, n, delta, 1)
    threshold = math.log(2 / delta) / n
    entropy = np.where(mean > 0, mean * np.log(np.where(mean > 0, mean, 1)), 0) + (
        1 - mean
    ) * np.log1p(-np.where(mean < 1, mean, 0))

    def inside(q):  # is the relative entropy of `mean` and q at most the threshold?
        return entropy - mean * np.log(q) - (1 - mean) * np.log1p(-q) <= threshold

    # Bisection from the mean towards 0 and 1; the outer ends of the last brackets are taken.
    near, far = np.stack([mean, mean]), np.stack([np.zeros_like(mean), np.ones_like(mean)])
    for _ in range(60):
        middle = (near + far) / 2
        good = inside(np.clip(middle, 1e-300, 1 - 1e-16))
        near, far = np.where(good, middle, near), np.where(good, far, middle)
    return _pair(
        np.where(mean == 1, math.exp(-threshold), far[0]),
        np.where(mean == 0, -math.expm1(-threshold), far[1]),
    )


def bounded_interval(mean, variance, n, delta):
    """Where both intervals overlap, each of them with half of delta."""
    lower, upper = bounded_kl_interval(mean, n, delta / 2)
    if n > 1:
        low, high = bounded_empirical_interval(mean, variance, n, delta / 2)
        lower, upper = np.maximum(lower, low), np.minimum(upper, high)
    return _pair(lower, upper)


def confidence_bounds(profile, p, *, confidence: float = 0.95) -> GeneralNoiseConfidenceBounds:
    """An interval for the full logical error rate at p, from a `GeneralNoiseProfile`.

    It includes failures that no sample has hit, and the weights that were not sampled. The numbers
    of shots, p and the decoder must have been chosen before looking at these samples. For M values
    of p that shall all be right at the same time, use the confidence 1 - (1 - confidence) / M for
    each of them.
    """
    model, few, strata = profile.model, profile.few, profile._strata
    p, confidence = model._validate_p(p), float(confidence)
    if not 0 < confidence < 1:
        raise ValueError("confidence must be strictly between zero and one.")
    limit = int(profile.sampled_weights.max(initial=0))
    mass = profile._masses([p], limit)[0]  # of the weights 0, ..., limit, and of all larger ones
    largest = model._largest_ratio([p], model.reference_p, limit, few.most + 1)[0, :, -1]
    lower = float(few.total(model, [p])[0])
    upper = lower + float(np.delete(mass, profile.sampled_weights).sum())
    for s in strata:
        if mass[s.weight] == 0:
            continue
        keys, _, failures = s.records
        values = np.exp(np.minimum(0.0, model._log_ratio(keys, [p])[:, 0] - largest[s.weight]))
        mean = float(failures @ values) / s.shots
        squares = float(failures @ (values - mean) ** 2) + (s.shots - int(failures.sum())) * mean**2
        low, high = bounded_interval(
            min(1.0, mean), squares / (s.shots - 1), s.shots, (1 - confidence) / len(strata)
        )
        scale = profile._log_mass[s.weight] + largest[s.weight]
        lower += math.exp(scale + math.log(low)) if low > 0 else 0.0
        upper += min(math.exp(min(0.0, scale + math.log(high))), float(mass[s.weight]))
    silent = tuple(s.weight for s in strata if not s.records[2].any())
    return GeneralNoiseConfidenceBounds(
        p, confidence, min(1.0, lower * (1 - ROUNDING)), min(1.0, upper * (1 + ROUNDING)), silent
    )
