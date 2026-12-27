"""The S-curve: f(n) = P(failure | n events) is fitted where failures are frequent, and continued to
fewer events.

This is an extrapolation: where nothing was measured, the result is what the assumed form says. All
other methods of this package measure what decides the logical error rate; this one is here to be
compared with them, and for circuits that are too expensive for them.

The result is that of the curve that `Scaler` draws, :class:`scalerqec.Stratified.ScurveModel`. What
it assumes about the strata without data was learned from circuits whose f(n) is known. For
comparison, three forms of arXiv:2511.15177, section 3, are fitted to the same strata. They are zero
below the onset n0, saturate at a = 1 - 2^-K, the failure rate of random guessing for K observables,
and in between

    f(n) = a (1 - exp(-exp(g(n)) / a)),     which is close to exp(g(n)) if that is small, with

    "f2"        g = log f0 + n0 log(n / n0)                                             (eq. 10 of the paper)
    "f3"        g = log f0 + c1 log(n / n0)
    "f5"        g = log f0 + c1 log(n / n0) + (c2 - c1) / 2 * log((1 + (n / nc)^2) / (1 + (n0 / nc)^2))

For given n0 and nc every g is linear in the other parameters, so that the maximum of the likelihood
is found by Fisher scoring, for many bootstrap samples at once.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import chdtrc, xlogy

from .classes import part_of
from .estimate import Estimate, Stratum, binomial_interval, poisson_weights, sensible
from .experiment import Experiment, tells_doubts
from .strata import Run, TooLittleTime, longest

FORMS = ("f2", "f3", "f5")
CROSSOVERS = 16  # values of nc that are tried
BOOTSTRAP = 200


@dataclass(frozen=True)
class Fit:
    """A form with its parameters; `parameters` may hold many sets of them, one per row."""

    form: str
    onset: int  # n0
    saturation: float  # a
    parameters: np.ndarray  # log f0, and c1, c2
    crossover: np.ndarray  # nc of the form "f5"
    # twice the logarithm of the likelihood ratio between a perfect fit and this one
    deviance: np.ndarray
    freedom: int  # number of strata minus number of fitted parameters

    def f(self, n: np.ndarray | int) -> np.ndarray:
        """P(failure | n events); one row per set of parameters if there are several."""
        n = np.asarray(n)
        above = np.maximum(n, self.onset)
        design, offset = _design(
            self.form, above, self.onset, np.asarray(self.crossover)[..., None]
        )
        g = (design * self.parameters[..., None, :]).sum(axis=-1) + offset
        return np.where(n < self.onset, 0.0, _failing(g, self.saturation))

    @property
    def quality(self) -> float:
        """How likely a deviance as large as this one is if the form is right.

        Below 0.001 it is not.
        """
        return float(chdtrc(self.freedom, self.deviance)) if self.freedom > 0 else 1.0


def fit(
    n: np.ndarray,
    shots: np.ndarray,
    failures: np.ndarray,
    form: str = "f5",
    onset: int | None = None,
    saturation: float = 0.5,
) -> Fit:
    """The most likely parameters, given `failures` among `shots` shots with `n` events (arrays over
    the strata).

    `failures` may have one more axis in front, for many samples at once. The onset is the smallest
    n that can fail; the default is the smallest one at which failures were seen.
    """
    n, shots, failures = np.asarray(n), np.asarray(shots, float), np.asarray(failures, float)
    if form not in FORMS:
        raise ValueError(f"unknown form {form!r}: choose from {', '.join(FORMS)}")
    seen = failures.reshape(-1, len(n)).sum(axis=0) > 0
    if not seen.any():
        raise ValueError("no failures, nothing to fit")
    if onset is None:
        onset = int(n[seen].min())
    if not 1 <= onset <= n[seen].min():
        raise ValueError(
            f"the onset must lie between 1 and {n[seen].min()}, the smallest number of faults with "
            "failures"
        )
    use = (n >= onset) & (shots > 0)
    n, shots, failures = n[use], shots[use], failures[..., use]
    crossovers = np.geomspace(onset, 2 * n.max(), CROSSOVERS) if form == "f5" else [1.0]
    best: Fit | None = None
    for nc in crossovers:
        design, offset = _design(form, n, onset, nc)
        freedom = len(n) - design.shape[1] - (form == "f5")
        if freedom < 0:
            raise ValueError(f"{len(n)} strata are too few for the form {form}")
        beta = _maximize(design, offset, shots, failures, saturation)
        f = np.clip(_failing(beta @ design.T + offset, saturation), 1e-300, 1 - 1e-15)
        ratio = failures / shots
        deviance = 2 * (
            xlogy(failures, ratio / f) + xlogy(shots - failures, (1 - ratio) / (1 - f))
        ).sum(axis=-1)
        new = Fit(form, onset, saturation, beta, np.full(np.shape(deviance), nc), deviance, freedom)
        if best is None:
            best = new
        else:
            better = deviance < best.deviance
            best = replace(
                best,
                parameters=np.where(better[..., None], beta, best.parameters),
                crossover=np.where(better, nc, best.crossover),
                deviance=np.minimum(deviance, best.deviance),
            )
    return best


def _failing(g: np.ndarray, a: float) -> np.ndarray:
    return -a * np.expm1(-np.exp(np.minimum(g, 50.0)) / a)


def _design(form: str, n: np.ndarray, onset: int, crossover) -> tuple[np.ndarray, np.ndarray]:
    """g(n) = design @ parameters + offset."""
    x, one = np.log(n / onset), np.ones(np.shape(n))
    if form == "f2":
        return one[..., None], onset * x
    if form == "f3":
        return np.stack([one, x], axis=-1), 0 * one
    bend = 0.5 * np.log((1 + (n / crossover) ** 2) / (1 + (onset / crossover) ** 2))
    return np.stack(np.broadcast_arrays(one, x - bend, bend), axis=-1), 0 * one


def _maximize(
    design: np.ndarray, offset: np.ndarray, shots: np.ndarray, failures: np.ndarray, a: float
) -> np.ndarray:
    """Fisher scoring for the binomial likelihood, for all samples at once."""
    observed = np.clip((failures + 0.5) / (shots + 1), 1e-300, 0.98 * a)
    g = np.log(-a * np.log1p(-observed / a))
    for step in range(60):
        f = np.clip(_failing(g, a), 1e-300, 1 - 1e-12)
        slope = np.exp(g - np.exp(np.minimum(g, 50.0)) / a) + 1e-300
        weight = shots * slope**2 / (f * (1 - f))
        target = g - offset + (0 if step == 0 else np.clip((failures / shots - f) / slope, -2, 2))
        matrix = np.einsum("...i,ij,ik->...jk", weight, design, design) + 1e-9 * np.eye(
            design.shape[1]
        )
        beta = np.linalg.solve(
            matrix, np.einsum("...i,ij,...i->...j", weight, design, target)[..., None]
        )[..., 0]
        old, g = g, beta @ design.T + offset
        if step and np.abs(g - old).max() < 1e-9:
            break
    return beta


@tells_doubts
def ansatz(
    experiment: Experiment,
    *,
    shots: int | None = None,
    seconds: float | None = None,
    scales: Sequence[float] = (1.0,),
    seed: int = 0,
    onset: int | None = None,
) -> Estimate:
    """Logical error rates at all noise `scales` from an S-curve, fitted to strata that can be
    sampled: an extrapolation.

    f(1), f(2), ... are computed exactly as far as that is cheap. About `shots` shots (default
    1,000,000) are distributed so that about the same number of failures is seen for every one of a
    series of numbers of events, down to the smallest one that is affordable. The curve is the one
    that `Scaler` draws, and the interval is that of the curve. If a few special sets of faults fail
    before the curve begins, these strata are added as they were measured. No fit can tell whether
    f(n) has the assumed form where nothing was measured. `details["forms"]` has what other,
    published forms give for the same data, with their bootstrap intervals.

    `onset` is the smallest number of faults that can fail. If you do not give it, it follows from
    the distance if matching can decode the circuit, and otherwise all possible ones are tried.
    """
    sensible(scales, shots=shots, seconds=seconds, seed=seed)
    start = time.perf_counter()
    # here, because that package needs this one
    from ..Stratified.fitting import (
        UNCOUNTED,
        Strata,
        count_chains,
        extrapolate,
        half_distance,
        is_graphlike,
    )

    if experiment.postselect:
        raise ValueError(
            "with post-selection the failure spectrum does not have the forms that are fitted here"
        )
    if experiment.total_rate == 0:
        raise ValueError("the circuit has no faults that matter: there is nothing to fit")
    if shots is None and seconds is None:
        shots = 1_000_000
    deadline = np.inf if seconds is None else start + seconds
    run, saturation = Run(experiment, seed), 1 - 0.5 ** _observables(experiment)
    # it finds its strata with about 5000 shots
    if seconds is not None and (possible := run.affordable(seconds)) < 10_000:
        raise TooLittleTime("a fit", 10_000 / possible * seconds)
    budget = np.inf if shots is None else shots
    exact = run.known(min(0.05 * budget, 50_000), 0.05 * (seconds or np.inf))

    def sample(
        points: Sequence[int], numbers: Sequence[float], share: float | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Failures and shots.

        With a `share`, they take this part of the time that is left, however many shots that is.
        """
        plan, now = np.zeros(max(points) + 1, np.int64), time.perf_counter()
        plan[list(points)] = np.ceil(numbers)
        failures = run.count(
            plan,
            *(
                (deadline,)
                if shots is not None or share is None
                else (now + share * (deadline - now), True)
            ),
        )
        return failures[list(points)], run.done[list(points)]

    # Up to where failures are half as frequent as they can get, then down in small steps, as far as
    # f(n) is not known already.
    high, probe = max(1, len(exact)), min(400, max(64, experiment.decoder.batch // 10))
    while sample([high], [probe])[0][0] < 0.5 * saturation * probe:
        high = high + max(1, high // 2)
        if time.perf_counter() > deadline:
            raise TooLittleTime("a fit", 2 * seconds)
        if high > 10_000:
            raise ValueError(
                "failures stay rare, however many faults there are: this is no S-curve"
            )
    if seconds is not None:
        budget = min(budget, 0.9 * run.speed * experiment.workers * seconds)
    points, measured, found, lowest = [high], [0.5 * saturation], 0, max(1, len(exact))
    while points[-1] > lowest:
        n = max(lowest, min(points[-1] - 1, round(points[-1] / 1.2)))
        guess = measured[-1] * (n / points[-1]) ** 3
        number = min(30 / guess, 0.04 * budget)
        found = sample([n], [number])[0][0]
        if found < 5:
            break
        points.append(n)
        measured.append(found / np.ceil(number))

    # The same number of failures at all points, and one more point below them for as many shots as
    # all others get, if so few faults can fail. (A rare fault that is dangerous does not tell where
    # the curve of the others begins.)
    half, graphlike = (
        half_distance(part_of(experiment)) if onset is None else onset,
        is_graphlike(experiment),
    )
    below = points[-1] > lowest and (points[-1] != half or found > 0)
    number, share = 1 / np.array(measured), 0.7 if below else 1.0
    failures, done = sample(
        points, share * max(budget - run.shots, 0.5 * budget) * number / number.sum(), share
    )
    n = np.array(points)
    if below:
        more, tried = sample([points[-1] - 1], [0.3 * done.sum() / 0.7], 1.0)
        if more[0]:
            n, failures, done = (
                np.append(n, points[-1] - 1),
                np.append(failures, more),
                np.append(done, tried),
            )
    failures, n, done = failures[failures > 0], n[failures > 0], done[failures > 0]
    if onset is not None and not 1 <= onset <= n.min(initial=onset):
        raise ValueError(
            f"the onset must lie between 1 and {n.min()}, the smallest number of faults with "
            "failures"
        )

    strata = [Stratum(i, *[float(f)] * 3, source="enumerated") for i, f in enumerate(exact)]
    strata += [
        Stratum(int(i), k / m, *binomial_interval(int(k), int(m)), int(m), int(k), "sampled")
        for i, m, k in sorted(zip(n, done, failures))
    ]
    data = Strata(tuple(strata))
    if not (failing := [i for i in data.failing if i]):
        raise ValueError("no failure was seen: there is nothing to fit")
    onsets = data.onsets(half, graphlike) if onset is None else [onset]
    expected = count_chains(experiment, onsets, 0.1 * (seconds or np.inf)) if graphlike else None
    curve = data.fit(onsets, 0.05, saturation, graphlike, expected)
    if not curve.is_fitted:
        raise ValueError(
            f"f(n) was measured for {', '.join(map(str, failing))} faults, and that is no S-curve, "
            "or not enough of one: use more shots, or `stratified` for a small code"
        )
    results = [
        extrapolate(
            curve,
            scale * experiment.total_rate,
            data.zeros,
            min(i for i in failing if i > curve.t),
            early=strata,
        )
        for scale in scales
    ]
    forms = {"onset": [(scale, r.ler, r.low, r.high) for scale, r in zip(scales, results)]}

    # The published forms, for the same shots.
    top, onset = longest(experiment.total_rate, scales, np.zeros(1)), curve.t + 1
    weights = np.array([poisson_weights(s * experiment.total_rate, top) for s in scales])
    used = n >= onset
    n, failures, done = n[used], failures[used], done[used]
    resampled = np.random.default_rng([seed, 0xB007]).binomial(
        done, failures / done, (BOOTSTRAP, len(n))
    )
    resampled[resampled.sum(axis=1) == 0] = failures
    fits = {}
    for form in FORMS:
        if len(n) <= {"f2": 1, "f3": 2, "f5": 4}[form]:
            continue
        fits[form] = best = fit(n, done, failures, form, onset, saturation)
        value = best.f(np.arange(top + 1)) @ weights.T
        many = np.log(
            fit(n, done, resampled, form, onset, saturation).f(np.arange(top + 1))
            @ weights.T
            / value
        )
        # larger errors for a form that misses the data
        misfit = np.sqrt(max(1.0, float(best.deviance) / best.freedom)) if best.freedom else 1.0
        low, high_ = value * np.exp(misfit * np.percentile(many, [2.5, 97.5], axis=0))
        forms[form] = [
            (scale, *map(float, x))
            for scale, x in zip(scales, zip(value, low, np.minimum(high_, 1)))
        ]

    warnings: tuple[str, ...] = ()
    if graphlike and expected is None:
        warnings += (UNCOUNTED,)
    if curve.misfit > 2:
        warnings += ("the curve does not describe the data, so its interval means little",)
    if part_of(experiment) is not experiment:
        warnings += (
            "some faults are much rarer than the others: if one of them is dangerous, f(n) has "
            "another form",
        )
    details = {"curve": curve, "onset": onset, "strata": n.tolist(), "fits": fits, "forms": forms}
    common = {
        "method": "ansatz",
        "shots": run.shots,
        "decodes": run.decodes,
        "seconds": time.perf_counter() - start,
        "strata": tuple(s for s in strata if s.n),
    }
    results = [
        replace(r, scale=scale, warnings=r.warnings + warnings, **common)
        for scale, r in zip(scales, results)
    ]
    return replace(results[0], curve=tuple(results), details=details, max_scale=max(scales))


def _observables(experiment: Experiment) -> int:
    """How many observables can be wrong independently of each other: the rank of their columns in
    the fault table.
    """
    if not experiment.cancels:
        return experiment.model.num_observables
    table, basis = experiment.table, []
    for a, b in zip(table.start.astype(int), table.start[1:].astype(int)):
        bits = table.bits[a:b].astype(int)
        column = sum(1 << int(bit) - table.detectors for bit in bits if bit >= table.detectors)
        for vector in basis:
            column = min(column, column ^ vector)
        if column:
            basis.append(column)
    return max(1, len(basis))
