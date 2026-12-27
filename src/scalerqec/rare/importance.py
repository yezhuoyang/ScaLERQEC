"""Importance sampling with event rates that are learned from failing shots (the cross-entropy
method).

Shots are drawn with other rates r'(c) than those of the circuit, r(c), such that failures are
frequent. A shot with events c_1 ... c_n then counts with the weight exp(R' - R) prod r(c_i) /
r'(c_i), where R and R' are the total rates, and the average of weight * failure is an unbiased
estimate of the logical error rate for any r' > 0. Its error is smallest, among laws with
independent events, if r'(c) is the mean number of events c in failing shots. That is learned step
by step, from a noise scale where failures are frequent down to the one that is wanted.

Learned rates can be wrong: if a kind of failure did not occur while they were learned, its shots
are rare in the final run and have huge weights when they do occur, so a finite run misses them and
claims a small error. Therefore the final run draws from a mixture that contains the circuit's own
law at the target scale and at every scale on the way, and a shot is weighted with the density of
the whole mixture. This bounds the weights, but it does not make every kind of failure frequent. A
kind that is rare at the strong noise where the learning begins, but needs fewer faults than the
others, can cause most failures at weak noise and still be missed. So the interval allows for one
more failure than was seen, of a kind that needs as few faults as is possible. Only shots from the
circuit's own law at some noise can show every such kind. This makes the interval wide in short
runs, and if many faults happen in every shot. Always compare with another method (`cross_check`).

The method pays off when a few faults cause most failures. In a code of distance d whose faults are
all alike, the learned rates are nearly proportional to the original ones, and the method is not
better than `stratified`.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import replace
from itertools import count
from typing import Any

import numpy as np

from .classes import by_classes
from .estimate import Estimate, gamma_interval, not_met
from .experiment import Draws, Experiment, tells_doubts
from .strata import Run, TooLittleTime, acceptance, frequent_failures, imprecise

EASY = 0.03  # failure rate at which the learning starts, at least
MANY = 1e7  # the learning draws at most so many faults at once, which takes 120 MB
# with fewer effective failures there is no result, with fewer than three times as many a warning
FEW = 20


@tells_doubts
@by_classes
def importance(
    experiment: Experiment,
    *,
    shots: int | None = None,
    seconds: float | None = None,
    rel_err: float | None = None,
    scales: Sequence[float] = (1.0,),
    seed: int = 0,
) -> Estimate:
    """Logical error rates at all noise `scales` from shots with learned event rates.

    It ends after about `shots` shots, after `seconds`, or when the relative standard error is
    expected to be `rel_err` at all `scales`, whichever is first (default: 1,000,000 shots). A
    quarter of the shots serves to learn the rates; the estimate uses only the others. The result is
    reported for the first of the `scales`; `Estimate.curve` holds all of them.

    `std_err` and the interval allow for a kind of failure that was not met, see the top of the
    module. If the learned rates produce too few failures of the wanted kind, a ValueError says so.
    """
    start = time.perf_counter()
    if experiment.total_rate == 0:
        raise ValueError("the circuit has no faults that matter: there is nothing to reweight")
    if shots is None and seconds is None and rel_err is None:
        shots = 1_000_000
    budget = 1e8 if shots is None else shots
    before = experiment.decoder.decoded
    if seconds is not None:
        possible = Run(experiment, seed).affordable(seconds)
        if possible < 6000:
            raise TooLittleTime(
                "importance sampling, which learns the rates from 6000 shots,",
                6000 * seconds / possible,
            )
        budget = min(budget, possible)
    law, share, judged, variance = _learn(
        experiment,
        np.random.default_rng([seed, 0x1E]),
        np.array(sorted(set(scales), reverse=True)),
        0.25 * budget,
        start,
        seconds,
    )
    speed = judged / (time.perf_counter() - start)
    run = Run(experiment, seed)
    known = run.known(min(0.1 * budget, 50_000), 0.05 * (seconds or np.inf))
    judged += run.shots
    decodes = experiment.decoder.decoded - before

    left = max(budget - judged, 1000)
    if seconds is not None:
        left = min(left, speed * experiment.workers * (seconds - (time.perf_counter() - start)))
    if rel_err is not None:
        left = min(left, variance / rel_err**2)
    # The results depend on the size of the jobs. So this depends on the number of processes only if
    # they are up to the clock anyway.
    size = int(
        np.clip(
            left / (8 if seconds is None else 8 * experiment.workers),
            200,
            min(experiment.decoder.batch, 5000),
        )
    )
    jobs = np.inf if shots is None and rel_err is None else max(4, int(left / size))
    deadline = np.inf if seconds is None else start + seconds

    def work():
        for j in count():
            if j >= jobs:
                return
            yield (seed, j), size, law, share, scales

    # of the weights and their squares, and the largest weight
    sums, drawn = np.zeros((3, len(scales))), 0
    failures = 0
    for one, two, largest, failed, decoded in experiment.map(_weigh, work(), deadline):
        sums[0] += one
        sums[1] += two
        sums[2] = np.maximum(sums[2], largest)
        failures += failed
        decodes += decoded
        drawn += size
    judged += drawn

    accepted = acceptance(experiment, scales, seed, seconds) if experiment.postselect else None
    # What one more failure adds that needs as few faults as are not known to be harmless, and that
    # no shot showed. A shot at noise u with such a failure counts for the scale s only if it does
    # not have many more other faults than usual there: exp(-R (u - s)^2 / u) of the shots do. Its
    # other faults let it survive the post-selection as often as any shot. All shots with the rates
    # of the circuit, at any noise, count together.
    noise = law.sum(axis=1) / experiment.total_rate
    plain = np.isclose(law, noise[:, None] * experiment.rates, rtol=1e-6, atol=0).all(axis=1)
    noise, shown = noise[plain], share[plain] * max(drawn, 1)
    fewest, kept = (
        int(np.argmax(known > 0)) if known.any() else len(known),
        np.ones((len(scales), len(noise))),
    )
    if (whole := getattr(experiment, "whole", experiment)).postselect:
        everywhere = acceptance(whole, (*scales, *noise), seed, seconds)
        kept = np.array(
            [[everywhere.total(s)[0] / everywhere.total(u)[0] for u in noise] for s in scales]
        )
    # if the chosen rare faults alone are fatal, the learned rates can be 0: such shots count for
    # nothing here
    with np.errstate(divide="ignore"):
        missed = [
            1
            / np.sum(
                shown
                / k
                * (noise / s) ** fewest
                * np.exp(-experiment.total_rate * (noise - s) ** 2 / noise)
            )
            for s, k in zip(scales, kept)
        ]
    curve: list[Estimate] = []
    lost = []
    for scale, one, two, largest, more in zip(scales, *sums, missed):
        effective = one**2 / two if two else 0.0
        if effective < FEW:
            lost.append(
                f"no result at noise scale {scale:g}: only {effective:.1f} effective failures, the "
                "learned rates do not suit it"
            )
            if not curve:
                raise ValueError(lost[0] + ". Use more shots, or `ladder`")
            continue
        value, spread = one / drawn, (two / drawn - (one / drawn) ** 2) / drawn
        low, high = gamma_interval(value, spread, max(largest / drawn, more))
        warnings = (
            [f"only {effective:.0f} effective failures: the error may be larger than claimed"]
            if effective < 3 * FEW
            else []
        )
        if more > value and whole is experiment:  # else the sum over all classes of faults decides
            warnings.append(not_met([scale], [np.sqrt(spread) / value]))
        error = np.hypot(np.sqrt(spread), more)
        if accepted is not None:
            kept, doubt = accepted.total(scale)[:2]
            error = np.hypot(error, value * np.sqrt(doubt) / kept) / kept
            value, low, high = (
                value / kept,
                low / (kept + 2 * np.sqrt(doubt)),
                min(1.0, high / max(kept - 2 * np.sqrt(doubt), 1e-300)),
            )
        curve.append(
            Estimate(
                float(value),
                low,
                high,
                "importance",
                float(error),
                judged,
                decodes,
                warnings=tuple(warnings),
                scale=scale,
                acceptance=accepted,
            )
        )
        curve[-1].warnings += imprecise(experiment, curve[-1], (scale,), rel_err)
    curve[0].warnings += tuple(lost)
    seconds_ = time.perf_counter() - start
    details = {
        "failures": failures,
        "laws": len(share),
        "learned events": float(law[0].sum()),
        "learned rates": law[0],
    }
    return replace(
        curve[0],
        curve=tuple(replace(c, seconds=seconds_) for c in curve),
        details=details,
        seconds=seconds_,
        max_scale=max(scales),
    )


def _draw(
    experiment: Experiment, rng: np.random.Generator, shots: int, law: np.ndarray, share: np.ndarray
) -> tuple:
    """Shots from a mixture of laws, a fixed number from each: law[j] holds the event rates,
    share[j] adds up to 1. For the failing shots: the events and their numbers, log of the density
    that `_density` gives, and all counts.
    """
    counts, events = [], []
    parts = np.diff(np.round(np.cumsum(np.append(0, share)) * shots)).astype(int)
    law, parts = law[parts > 0], parts[parts > 0]
    for rates, part in zip(law, parts):
        n = rng.poisson(rates.sum(), part)
        counts.append(n)
        events.append(Draws(rates)(rng, int(n.sum())))
    counts, events = np.concatenate(counts), np.concatenate(events)
    seeds = rng.integers(0, 2**64, len(counts), np.uint64) if experiment.seeded else None
    failed = experiment.fails(events, counts, seeds)
    events, counts = events[np.repeat(failed, counts)], counts[failed]
    # with the numbers really drawn: unbiased
    each = (
        np.array([_density(events, counts, rates) for rates in law])
        + np.log(parts / shots)[:, None]
    )
    top = each.max(axis=0, initial=-np.inf)
    return events, counts, top + np.log(np.exp(each - top).sum(axis=0))


def _density(events: np.ndarray, counts: np.ndarray, rates: np.ndarray) -> np.ndarray:
    """Log of the density of shots (lists of events) when events come with these rates, up to a
    common factor.
    """
    with np.errstate(divide="ignore"):
        each = np.log(rates)[events]  # -inf for events that this law never gives
    return np.bincount(np.repeat(np.arange(len(counts)), counts), each, len(counts)) - rates.sum()


def _learn(
    experiment: Experiment,
    rng: np.random.Generator,
    targets: np.ndarray,
    budget: float,
    start: float,
    seconds: float | None,
) -> tuple:
    """A mixture of laws for the final run and its shares, the number of all shots used, and the
    relative variance that one shot of the final run is expected to give.
    """
    rates = experiment.rates
    scale, _, judged = frequent_failures(
        experiment,
        lambda s: len(_draw(experiment, rng, 500, s * rates[None], np.ones(1))[1]),
        500,
        float(targets[0]),
        1.5,
        EASY,
        seconds or np.inf,
        "importance sampling",
    )
    size = int(np.clip(min(budget / 12, MANY / (scale * experiment.total_rate)), 500, 50_000))
    law, share = scale * rates[None], np.ones(1)
    events, counts, density = _draw(experiment, rng, size, law, share)
    judged += size

    laws = [law[0]]
    goal = float(targets[-1])
    for step in range(40):
        # with rotations, failures can need no fault at all: then there is nothing to learn from
        if not len(counts):
            raise ValueError(
                f"no failure among {size} shots with the learned rates: use more shots or "
                "`stratified`"
            )

        # The lowest scale for which these failures still say something, or the goal.
        def effective(
            s: float, events: Any = events, counts: Any = counts, density: Any = density
        ) -> float:
            weight = _density(events, counts, s * rates) - density
            weight = np.exp(weight - weight.max())
            return weight.sum() ** 2 / (weight**2).sum()

        enough = min(100.0, len(counts) / 3)
        reached = goal
        if effective(goal) < enough:
            low, high = np.log(goal), np.log(scale)
            for _ in range(20):
                middle = (low + high) / 2
                low, high = (low, middle) if effective(np.exp(middle)) >= enough else (middle, high)
            reached = min(float(np.exp(high)), 0.98 * scale)
        weight = _density(events, counts, reached * rates) - density
        weight = np.exp(weight - weight.max())
        learned = np.bincount(events, np.repeat(weight, counts), len(rates)) / weight.sum()
        broad = rates * learned.sum() / rates.sum()
        laws += [0.8 * learned + 0.2 * broad, broad]
        done = reached == goal
        scale = reached
        law = np.array([laws[-2], laws[-1], *laws[-4:-2], goal * rates])
        share = np.full(len(law), 0.1)
        share[0] += 1 - share.sum()
        if judged + size > budget or (
            seconds is not None and time.perf_counter() - start > 0.25 * seconds
        ):
            break
        events, counts, density = _draw(experiment, rng, size, law, share)
        judged += size
        if done and step:
            break

    # The last tilted law gets half of the shots; all other laws on the way and the targets
    # themselves share the rest.
    others = [*laws[:-2], laws[-1], *(s * rates for s in targets)]
    law = np.array([laws[-2], *others])
    share = np.append(0.5, np.full(len(others), 0.5 / len(others)))
    events, counts, density = _draw(experiment, rng, size, law, share)
    variance = 0.0
    for s in targets:
        weight = _density(events, counts, s * rates) - density
        weight = np.exp(weight - weight.max(initial=-np.inf))
        variance = max(
            variance, size * (weight**2).sum() / weight.sum() ** 2 if len(weight) else np.inf
        )
    return law, share, judged + size, variance


def _weigh(
    experiment: Experiment,
    seed: tuple,
    shots: int,
    law: np.ndarray,
    share: np.ndarray,
    scales: Sequence[float],
) -> tuple:
    """For every scale: the sum of the weights of the failing shots, of their squares, and the
    largest one.
    """
    before = experiment.decoder.decoded
    events, counts, density = _draw(
        experiment, np.random.default_rng([*seed, 0x1F]), shots, law, share
    )
    weight = np.exp(
        np.array([_density(events, counts, s * experiment.rates) for s in scales]) - density
    )
    return (
        weight.sum(axis=1),
        (weight**2).sum(axis=1),
        weight.max(axis=1, initial=0),
        len(counts),
        experiment.decoder.decoded - before,
    )
