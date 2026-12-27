"""Stratified sampling by the number of fault events, the idea of ScaLER.

LER = sum over n of Pois(n; total_rate) f(n), and f(n) = P(failure | n events) is measured directly,
with most shots where they reduce the error of the sum most. Nothing is extrapolated: a stratum in
which no failure was seen contributes to the upper limit.
"""

from __future__ import annotations

import time
from collections.abc import Sequence

import numpy as np

from .classes import by_classes
from .estimate import Estimate, Stratum, poisson_top, poisson_weights
from .experiment import Experiment, tells_doubts
from .strata import Run, TooLittleTime, allocate, imprecise, longest, not_too_many, sampled_strata


@tells_doubts
@by_classes
def stratified(
    experiment: Experiment,
    *,
    shots: int | None = None,
    seconds: float | None = None,
    rel_err: float | None = None,
    scales: Sequence[float] = (1.0,),
    seed: int = 0,
) -> Estimate:
    """Logical error rate from shots with prescribed numbers of fault events.

    It ends after `shots` shots, after `seconds`, or when the relative standard error is expected to
    be `rel_err`, whichever is first (default: 1,000,000 shots). The shots are distributed so that
    the result is good at all noise `scales`; it is reported for the first of them, and
    `Estimate.at(scale)` gives the others.

    f(1), and f(2) and so on if that is cheap, are computed exactly by trying all faults, and strata
    that matching provably corrects are zero. About 15 % of the shots go into a pilot run that only
    decides how to distribute the rest, so that the estimate is unbiased.
    """
    start = time.perf_counter()
    if shots is None and seconds is None and rel_err is None:
        shots = 1_000_000
    not_too_many(experiment.total_rate, scales)
    deadline = np.inf if seconds is None else start + seconds
    run = Run(experiment, seed, seconds)
    if seconds is not None:
        # with as many events as the first shots below have on average
        run.affordable(seconds, poisson_top(max(scales) * experiment.total_rate, 1e-30) // 2)

    def budget() -> float:
        """How many shots like the last ones there can be altogether."""
        return min(
            1e8 if shots is None else shots,
            np.inf if seconds is None else run.speed * experiment.workers * seconds,
        )

    exact = run.known(min(0.1 * budget(), 50_000), 0.1 * (seconds or np.inf))
    top = longest(experiment.total_rate, scales, exact)
    exact = exact[: top + 1]
    weights = np.array([poisson_weights(s * experiment.total_rate, top) for s in scales])
    fewest = 40 * (top + 1)  # ten per stratum in each of the four runs below
    if seconds is not None and (needed := fewest / (run.speed * experiment.workers)) > seconds:
        raise TooLittleTime("stratified sampling", needed, "`monte_carlo`")

    # Pilot: a few shots everywhere, then twice more where the first ones say that they matter.
    known = np.arange(top + 1) < len(exact)
    f = np.append(exact, np.zeros(top + 1 - len(exact)))
    m = np.where(known, 0, int(np.clip(0.03 * budget() / (top + 1), 10, 200)))
    k = run.count(m, deadline)
    for part in (0.05, 0.1):
        guess = np.where(known, f, (k + 0.5) / (m + 1))
        enough = (
            np.inf
            if rel_err is None
            else (allocate(weights, guess, _spread(guess, known), 1.0)[1] / rel_err) ** 2
        )
        more, _ = allocate(
            weights,
            guess,
            _spread(guess, known),
            max(10 * (top + 1), min(part * budget(), 2 * part * enough, 1e6)),
        )
        k += run.count(more, deadline)
        m += run.done

    # Final run, independent of the pilot.
    guess = np.where(known, f, (k + 0.5) / (m + 1))
    left = max(budget() - run.shots, 0.5 * budget())
    if seconds is not None:
        left = min(left, run.speed * experiment.workers * (deadline - time.perf_counter()))
    if rel_err is not None:
        left = min(left, (allocate(weights, guess, _spread(guess, known), 1.0)[1] / rel_err) ** 2)
    plan, _ = allocate(weights, guess, _spread(guess, known), max(left, 10 * (top + 1)))
    k = run.count(plan, deadline, repeat=shots is None and rel_err is None)
    spectrum, strata = sampled_strata(experiment.total_rate, k, run.done)
    spectrum.f[known] = exact
    strata = [
        Stratum(n, *[float(exact[n])] * 3, source="enumerated") for n in range(len(exact))
    ] + strata
    result = run.finish(spectrum, strata, [], scales, "stratified")
    result.warnings += imprecise(experiment, result, scales, rel_err)
    result.seconds = time.perf_counter() - start
    return result


def _spread(f: np.ndarray, known: np.ndarray) -> np.ndarray:
    """Standard deviation of the outcome of one shot in every stratum."""
    return np.where(known, 0, np.sqrt(np.maximum(f * (1 - f), 0)))
