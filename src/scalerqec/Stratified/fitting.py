"""Strata (shots with the same number n of faults) that were measured, the S-curve through them, and
what the curve would say where nothing was measured.
"""

from __future__ import annotations

import math
import re
import time
import warnings
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypeVar

import numpy as np

from ..auto import MANY
from ..rare.chains import chains_of
from ..rare.classes import part_of
from ..rare.cross_check import _distance
from ..rare.estimate import (
    UNMEASURED,
    Z95,
    Estimate,
    Spectrum,
    Stratum,
    binomial_interval,
    poisson_weights,
)
from ..rare.experiment import Experiment
from ..rare.min_weight import _tables as chain_tables
from ..rare.strata import Run, allow_for_possible, longest, sampled_strata
from .scurve import ScurveModel

# the source of strata with f(n) = failures / shots. Other methods sample only a part of a stratum
COUNTED = "sampled"
DIRECT = COUNTED, "exact"  # f(n) is known for itself, not from f(n + 1)
# strata that are used for a fit: all of the first ones, and fewer and fewer of the others
MOST = 200
# standard errors between the extrapolated and the measured value that are worth a warning
APART = 3
# If the curve begins at n, f(n + k) is about C(n + k, n) f(n), because there are so many sets of n
# faults among n + k. With k = 3 and the smallest n that can fail it was 0.9 to 1.5 times this value
# in 12 circuits, and 5 to 1700 times in 16 others: there, only a few special sets of so many faults
# can fail
SPECIAL = 4
STARTS = 20  # at most so many places where a curve may begin are tried
# a curve that is less likely than another one by a factor of exp(RARE) = 150 does not matter
RARE = 5
# 1 / variance of the height of a curve, in log f. If shots with rare failures cannot tell it so
# well in time, they are left out
ENOUGH = 10
# the "distance" of a circuit without a logical error that consists of graph-like faults
NO_GRAPH = 1 << 30
BLOCK = 512  # places where a search begins at the same time
# f(n0) divided by its upper limit from `count_chains`. In 109 circuits with surface and repetition
# codes that matching decodes, n0 = 2 to 13, it was MISSED (5 / n0)^(1/2), within a factor of 0.8 to
# 2.2. Other decoders use that Y errors are seen by both kinds of checks. The more faults, the more
# this helps: by a factor of up to exp(2 HELP (n0 - 1)) in surface codes, and not at all in
# repetition codes.
MISSED, HELP = 0.5, 0.55
ABOUT = 0.4  # the standard deviation of its logarithm
UNCOUNTED = (  # a warning
    "the smallest sets of faults that can fail were not counted, and the curve cannot tell how f(n) "
    "falls towards them. For repetition codes this is much steeper than for surface codes, and the "
    "interval may not contain the logical error rate"
)
SINGLES = 20_000  # single faults that matching is tried with
Result = TypeVar("Result", bound=Estimate)


@dataclass(frozen=True)
class Strata:
    """Measured f(n) = P(failure | n faults), sorted by n.

    An n that was measured by two methods occurs twice.
    """

    strata: tuple[Stratum, ...]
    spectrum: Spectrum | None = None  # with the errors of those that were not measured by counting

    @classmethod
    def collect(cls, estimate: Estimate, more: Sequence[Stratum] = ()) -> Strata:
        """The strata behind a logical error rate, and `more`, which were sampled with other random
        numbers. Counts for the same n are added.
        """
        strata, others = [], {s.n: s for s in more}
        for s in estimate.strata:
            if s.source == COUNTED and s.n in others and others[s.n].source == COUNTED:
                other = others.pop(s.n)
                shots, failures = s.shots + other.shots, s.failures + other.failures
                s = Stratum(
                    s.n,
                    failures / shots,
                    *binomial_interval(failures, shots),
                    shots,
                    failures,
                    COUNTED,
                )
            strata.append(s)
        return cls(tuple(sorted((*strata, *others.values()), key=lambda s: s.n)), estimate.spectrum)

    @property
    def best(self) -> dict[int, Stratum]:
        """For every n the value with the smallest relative error."""
        return {
            s.n: s
            for s in sorted(
                self.strata, key=lambda s: (s.n, s.low / s.high if s.high else 1, -s.high)
            )
        }

    @property
    def zeros(self) -> int:
        """How many of f(0), f(1), ... are zero beyond doubt."""
        exact = {s.n for s in self.strata if s.high == 0}
        return next(n for n in range(len(exact) + 1) if n not in exact)

    @property
    def failing(self) -> list[int]:
        """The n for which failures were seen."""
        return [n for n, s in self.best.items() if s.f > 0]

    @property
    def onset(self) -> int | None:
        """Where the curve begins: with the smallest number of faults that can fail, or later if
        only a few special sets of so many do. None if the strata do not tell it: failures with
        fewer faults may have been missed, or nothing is known about the strata after the first one
        that fails.
        """
        first, last = self.bounds
        return first if first == last else None

    @property
    def bounds(self) -> tuple[int, int]:
        """The smallest and the largest number of faults with which the curve may begin, as far as
        the strata tell.
        """
        f = {n: self.best[n].f for n in self.failing}

        # whether f(n) <= highest is too small for the beginning of the curve
        def special(n: int, highest: float) -> bool:
            return next(
                (
                    f[n + k] > SPECIAL * math.comb(n + k, n) * highest
                    for k in (3, 2, 1)
                    if n + k in f
                ),
                False,
            )

        n0, *others = f
        if self.alone:
            return max(1, self.zeros), others[0]
        while n0 in f and special(n0, f[n0]):
            n0 += 1
        # the first one that was seen to fail and is not special
        last = max(1, next(n for n in f if n >= n0))
        missed = n0 == min(f) > self.zeros and not special(
            n0 - 1, min((s.high for s in self.strata if s.n == n0 - 1), default=1.0)
        )
        return max(1, self.zeros if missed else n0), last

    @property
    def alone(self) -> bool:
        """Whether the first stratum that fails was computed, and the next ones were not measured.

        Then nothing tells whether only a few special sets of so many faults fail.
        """
        n, *others = self.failing
        return not self.best[n].shots and bool(others) and others[0] > n + 3

    def onsets(self, half: int, graphlike: bool) -> list[int]:
        """The numbers of faults with which the curve may begin (if there are many, only some of
        them). `half` is the one that follows from the distance, or NO_GRAPH if that is not known.
        """
        first, last = self.bounds
        last = max(first, min(half, last))
        if graphlike and half < NO_GRAPH and not self.alone:  # then the distance is right
            first = last
        return np.unique(np.geomspace(first, last, STARTS).round().astype(int)).tolist()

    def direct_from(self, n: int) -> Strata:
        """Only the strata from n upwards that were sampled directly or computed exactly."""
        return Strata(tuple(s for s in self.strata if s.source in DIRECT and s.n >= n))

    def first_with(self, often: float) -> int | None:
        """The smallest n among them for which failures are at least so frequent."""
        return min((s.n for s in self.strata if s.source in DIRECT and s.f >= often), default=None)

    def fit(
        self,
        onsets: Sequence[int],
        gamma: float,
        saturation: float,
        graphlike: bool = True,
        expected: tuple[float, float] | None = None,
    ) -> ScurveModel:
        """The curve through the strata.

        It is ``is_fitted`` if they determine it. If it may begin with several numbers of faults,
        this is the most likely one, and the others are its rivals. If there is only one, `expected`
        tells what is known about f there, see `count_chains`.
        """
        if not onsets:
            return ScurveModel(gamma=gamma, saturation=saturation, graphlike=graphlike)
        strata = [s for s in self.strata if s.n >= max(onsets) or not s.f]
        if len(strata) > MOST:
            strata = [
                strata[i - 1]
                for i in np.unique(np.geomspace(1, len(strata), MOST).round().astype(int))
            ]
        n, shots, failures = (
            np.array(
                [
                    (s.n, s.shots, s.failures) if s.source == COUNTED else (s.n, 0, 0)
                    for s in strata
                ],
                int,
            )
            .reshape(-1, 3)
            .T
        )
        errors, other = np.zeros((len(n), len(n))), np.flatnonzero(shots == 0)
        if self.spectrum is not None and len(other):
            errors[np.ix_(other, other)] = self.spectrum.cov[np.ix_(n[other], n[other])] + np.diag(
                self.spectrum.more[n[other]] ** 2
            )
        curves = [ScurveModel(n0 - 1, gamma, saturation, graphlike) for n0 in onsets]
        for curve in curves:
            curve.fit(
                n,
                [s.f for s in strata],
                shots,
                failures,
                covariance=errors,
                expected=expected if len(curves) == 1 else None,
            )
        best, *others = sorted(curves, key=lambda curve: (not curve.is_fitted, -curve.evidence))
        best.rivals = tuple(
            curve for curve in others if curve.is_fitted and curve.evidence > best.evidence - RARE
        )
        return best


def extrapolate(
    curve: ScurveModel,
    total_rate: float,
    zeros: int,
    start: int,
    measured: Estimate | None = None,
    early: Sequence[Stratum] = (),
) -> Estimate:
    """The logical error rate if f(n) were the curve everywhere, also where nothing was measured.

    Args:
        curve: A fitted curve.
        total_rate: Mean number of faults in a shot.
        zeros: How many of f(0), f(1), ... are known to be zero.
        start: The smallest number of faults that the curve was fitted to.
        measured: The logical error rate, to warn if the curve contradicts it.
        early: Measured strata. Those with fewer faults than the curve begins with are added: there,
            a few special sets of faults fail.
    """
    n0 = curve.t + 1
    n = np.arange(longest(total_rate, (1.0,), np.zeros(n0)) + 1)
    weights, f = poisson_weights(total_rate, n[-1]), curve.predict(n)
    value, (low, high) = float(weights @ f), np.quantile(curve.curves(n) @ weights, (0.025, 0.975))
    before = {s.n: (s.f, s.low, s.high) for s in early}
    # if failures begin earlier than assumed
    limits = [
        before.get(i, (0.0, 0.0, x))
        for i, x in zip(range(zeros, n0), curve.interval(n[zeros:n0])[1])
    ]
    # Special sets that were first seen among m faults may need fewer. If they need k, f(i) = f(m)
    # C(i, k) / C(m, k), which is largest for the smallest k.
    m = min((s.n for s in early if s.f > 0), default=n0)
    unseen = [i for i in range(zeros, n0) if i not in before]
    for i in unseen if m < n0 else ():
        limits[i - zeros] = (
            0.0,
            0.0,
            max(limits[i - zeros][2], before[m][2] * math.comb(i, zeros) / math.comb(m, zeros)),
        )
    value, low, high = (value, low, high) + weights[zeros:n0] @ np.reshape(limits, (-1, 3))
    beyond = weights[:start] @ f[:start] / value
    if beyond >= 0.005:
        warning = (
            f"this is an extrapolation: {100 * beyond:.0f} % of it comes from fewer than {start} "
            "faults, where the curve was not fitted to anything"
        )
    elif unseen:
        warning = f"this comes from a curve that was fitted to {start} faults and more"
    else:
        warning = (
            "this comes from a fitted curve, though it was fitted to all numbers of faults that "
            "matter"
        )
    if unseen:
        some = " to ".join(str(i) for i in dict.fromkeys((unseen[0], unseen[-1])))
        plural = "s" if unseen[-1] > 1 else ""
        missing = "were not looked for" if early else "are not in it"
        warning += (
            f". Failures of {some} fault{plural} {missing}: they count as 0, and only the upper "
            "limit allows for them"
        )
    result = Estimate(
        float(value),
        float(min(value, low)),
        min(1.0, float(high)),
        "extrapolation",
        float(high - low) / 2 / Z95,
        warnings=(warning,),
    )
    if measured is not None and abs(_distance(result, measured)) > APART:
        result.warnings += (f"it is NOT consistent with the measured value {measured.ler:.3g}",)
    return result


def sample_strata(
    e: Experiment,
    number: int,
    often: float,
    saturation: float,
    seconds: float,
    seed: int,
    known: Estimate,
) -> Estimate:
    """Shots with `number` different numbers of faults, from the smallest one with which a fraction
    `often` of them fails up to saturation. If the decoder is too slow for that, they begin where
    failures are more frequent. They are for a curve: only `strata` and `spectrum` of the result
    mean something.

    `known` is the logical error rate that was measured before. Its strata tell where to begin. If
    it has none, f(0), f(1),
    ... are computed exactly as far as that is cheap.
    """
    run, start, few = Run(e, seed), time.perf_counter(), min(400, max(64, e.decoder.batch // 10))
    before = known.strata
    first = min((s.n for s in before if s.n and s.f >= often), default=None)
    begin = max([1, *(s.n for s in before)])
    # f(mean number of faults) is about that, and fewer fail more rarely
    if not before and known.ler < saturation / 2:
        begin = max(1, round(e.total_rate if known.ler < often else e.total_rate / 4))

    def left() -> float:
        return seconds - (time.perf_counter() - start)

    def probe(n: int) -> tuple[int, int, float]:
        """Failures, shots, and the seconds that these took: about 0.03 of the time, unless a single
        shot takes more.
        """
        now, failures, shots, size = left(), 0, 0, 1
        while size > 0:
            failures, shots = failures + int(run.count(np.bincount([n]) * size)[n]), shots + size
            took = now - left()
            size = min(3 * shots, few - shots, int(shots * (0.03 * seconds / max(took, 1e-9) - 1)))
        return failures, shots, took

    n, half = first or begin, np.inf  # half: where f reaches half of the saturation
    run.count(np.bincount([n]))  # the first shot takes longer
    seen = {n: probe(n)}
    while (rising := (f := seen[n][0] / seen[n][1]) < 0.9 * saturation and n < 8 * half) and (
        left() > 0.5 * seconds or len(seen) == 1
    ):
        half = min(half, n if f > saturation / 2 else np.inf)
        n += max(1, n // 2)
        seen[n] = probe(n)
    exact = (
        np.zeros(0) if before else run.known(min(0.1 * run.speed * left(), 50_000), 0.1 * seconds)
    )
    k, probed, (failures, shots, took) = (
        len(exact),
        np.array(list(seen)),
        np.array(list(seen.values())).T,
    )
    cost = took / shots
    # with more faults a shot takes longer, but if it seemed to take more than that,
    cost[1:] = np.minimum(cost[1:], 4 * cost[:-1])
    # or longer than with even more faults, the computer did something else
    cost[:-1] = np.minimum(cost[:-1], cost[1:])
    rates = {s.n: s.f for s in before if s.n and s.f > 0} or {
        e.total_rate: known.ler or known.high or 1.0
    }
    rates |= {m: x / y for m, x, y in zip(probed, failures, shots) if x}
    # at least two faults must come together, or there were more failures
    rates.setdefault(1, rates[min(rates)] / min(rates) ** 2)

    def guess(m: np.ndarray | int) -> np.ndarray:
        """f(m), from straight lines between the known values, in logarithms."""
        return np.exp(
            np.interp(np.log(m), np.log(sorted(rates)), np.log([rates[i] for i in sorted(rates)]))
        )

    # a few shots without a failure say little
    rates |= {m: min(0.5 / y, float(guess(m))) for m, x, y in zip(probed, failures, shots) if not x}
    first = max(k, first or next((m for m in range(1, n) if guess(m) >= often), n))
    n = max(first, 3 * n if rising else n)  # perhaps there was no time to look for the saturation
    rest = 0.9 * max(left(), 0) * e.workers

    def design(first: int) -> tuple[np.ndarray, np.ndarray, float]:
        """Numbers of faults, how many shots with them there is time for, and how well these will
        tell the height of the curve.
        """
        points = np.unique(np.geomspace(first, n, number).round().astype(int))
        f = np.minimum(guess(points), 0.99 * saturation)
        # about the same number of failures everywhere
        size = np.rint(rest / (np.interp(points, probed, cost) / f).sum() / f)
        return points, size, size @ (f * (1 - f / saturation) ** 2 / (1 - f))

    if design(first)[2] < ENOUGH:
        first += int(np.argmax([min(design(m)[2], ENOUGH) for m in range(first, n + 1)]))
    points, size, _ = design(first)
    plan = np.zeros(max(n, longest(e.total_rate, (1.0,), np.zeros(1))) + 1, np.int64)
    plan[points] = size
    failures = run.count(plan, start + seconds, repeat=True)
    used = np.flatnonzero(run.done)
    sampled, strata = sampled_strata(e.total_rate, failures[used], run.done[used])
    f, variance, more = (
        np.full(max(len(plan), k), np.nan),
        np.zeros(max(len(plan), k)),
        np.zeros(max(len(plan), k)),
    )
    f[used], variance[used], more[used] = sampled.f, np.diag(sampled.cov), sampled.more
    f[:k], variance[:k], more[:k] = exact, 0, 0
    strata = [Stratum(n, *[float(x)] * 3, source="enumerated") for n, x in enumerate(exact)] + [
        replace(s, n=int(used[s.n])) for s in strata if used[s.n] >= k
    ]
    # the errors are independent, and a matrix of them can be too large: a shot can have 50,000
    # faults
    spectrum = Spectrum(e.total_rate, f, variance, more)
    return Estimate(
        np.nan,
        0,
        1,
        "strata for the curve",
        shots=run.shots,
        decodes=run.decodes,
        seconds=time.perf_counter() - start,
        strata=tuple(strata),
        spectrum=spectrum,
    )


def not_measured(run: Estimate) -> float:
    """What the strata without a single shot can add to a logical error rate.

    This is in the upper limit, not in the value.
    """
    if run.spectrum is None:
        return 0.0
    kept = run.acceptance.total()[0] if run.acceptance is not None else 1.0
    return min(run.high - run.ler, run.spectrum.total()[3] / (kept or 1.0))


def mean_of(runs: Sequence[Result]) -> Result:
    """The mean of independent results, and the interval that follows from theirs.

    The distances to the limits add up like independent errors. For the lower limits they are taken
    on a logarithmic scale: with few failures in every run, the lower limit of the mean would
    otherwise exceed the truth in up to 8 % of the cases instead of 2.5 %. What none of the runs has
    measured does not get smaller in the mean. But failures that need fewer faults than all that
    were met would have shown up in one of the runs: their chances add up, so less is `possible`
    than in a single run.
    """
    ler, r = float(np.mean([run.ler for run in runs])), len(runs)
    # so that the errors can be squared, however small they are
    unit = max(run.high for run in runs) or 1.0
    # the upper limits contain this
    allowed = [run.possible if run.possible <= UNMEASURED * run.ler else 0.0 for run in runs]
    value, low, high, error, unknown = (
        np.array(
            [
                (run.ler, run.low, run.high - x, run.std_err, not_measured(run))
                for run, x in zip(runs, allowed)
            ]
        ).T
        / unit
    )
    seen = value > 0
    with np.errstate(divide="ignore"):  # a lower limit can be 0
        down = np.linalg.norm(value[seen] * np.log(value[seen] / low[seen])) / (value.sum() or 1.0)
    up = np.linalg.norm(high - value - unknown) / r + unknown.mean()
    checks = (
        {"checks": tuple(check for run in runs for check in run.checks)}
        if hasattr(runs[0], "checks")
        else {}
    )
    # not for Monte Carlo, which meets everything as often as it happens
    unmet = [run.possible for run in runs if run.possible]
    # once, not once for every run
    said = {
        re.sub(r"\d[\d.e+-]*", "", w): w
        for run in runs
        for w in run.warnings
        if not w.startswith("nothing excludes")
    }
    mean = replace(
        min(runs, key=lambda run: run.rel_err),
        ler=ler,
        low=float(ler * np.exp(-down)),
        high=float(ler + unit * up),
        std_err=float(unit * np.linalg.norm(error) / r),
        **checks,
        method=" and ".join(dict.fromkeys(run.method for run in runs)),
        warnings=tuple(said.values()),
        possible=len(unmet) / r / sum(1 / x for x in unmet) if unmet else 0.0,
        strata=(),
        spectrum=None,
        curve=(),
        details={"runs": [run.ler for run in runs]},
        **{
            name: sum(getattr(run, name) for run in runs)
            for name in ("shots", "decodes", "seconds")
        },
    )
    return allow_for_possible(mean)


def half_distance(e: Experiment) -> int:
    """Half the smallest number of faults that flip an observable unseen, rounded up: so many can
    make matching fail if all faults are equally likely. Only faults that flip at most two detectors
    count, and that can happen. NO_GRAPH if they cannot do it.

    These faults are the edges of a graph, in which the boundary is one node. Together, the smallest
    set is a closed walk that crosses the observable an odd number of times. So from every node of
    it, another one can be reached with an even and with an odd number of crossings, both within
    half of its length. (stim.Circuit.shortest_graphlike_error finds the same distance, but it takes
    19 s for a surface code with d = 17, where this takes 0.03 s.)
    """
    if not e.cancels:  # with leakage, there is no table of what a fault flips
        return NO_GRAPH
    table, best = e.table, NO_GRAPH
    boundary, fault, bits = (
        table.detectors,
        np.repeat(np.arange(len(table.rate)), np.diff(table.start.astype(int))),
        table.bits.astype(int),
    )
    seen = bits < table.detectors
    at, detector = fault[seen], bits[seen]
    rank, number = (
        np.arange(len(at)) - np.searchsorted(at, at),
        np.bincount(at, minlength=len(table.rate)),
    )
    ends = np.full((2, len(number)), boundary)
    ends[rank[rank < 2], at[rank < 2]] = detector[rank < 2]
    for i in range(table.observables):
        odd = np.zeros(len(number), int)  # whether a fault crosses this observable
        odd[fault[bits == table.detectors + i]] = 1
        a, b, odd = np.unique(np.stack([*ends, odd])[:, (number <= 2) & (e.rates > 0)], axis=1)
        # reached with an even number of crossings; the next state means an odd one
        a, b, size = 2 * a, 2 * b, 2 * boundary + 2
        tail, head = (
            np.concatenate([a, a + 1, b + odd, b + 1 - odd]),
            np.concatenate([b + odd, b + 1 - odd, a, a + 1]),
        )
        order = np.argsort(head, kind="stable")
        tail, head = tail[order], head[order]
        first = np.flatnonzero(np.diff(head, prepend=-1))
        # the walk contains an edge that crosses, so it contains one of these
        starts = np.unique(np.maximum(a, b)[odd == 1])
        for block in np.split(starts, range(BLOCK, len(starts), BLOCK)):
            bit, reached = (
                np.arange(len(block), dtype=np.uint64),
                np.zeros((size, len(block) // 64 + 1), np.uint64),
            )
            reached[block, bit // 64] = np.uint64(1) << bit % 64  # one bit for every start
            for steps in range(1, best):
                old = reached[head[first]]
                new = old | np.bitwise_or.reduceat(reached[tail], first, axis=0)
                if (new == old).all():
                    break
                reached[head[first]] = new
                if (reached[::2] & reached[1::2]).any():
                    best = steps
                    break
    return best


def count_chains(
    e: Experiment, onsets: Sequence[int], seconds: float = np.inf
) -> tuple[float, float] | None:
    """What to expect for f(n0) if the curve begins with n0 faults, the only one of the `onsets`,
    and the standard deviation of its logarithm.

    If matching fails, the shot contains the faults of a chain (rare/chains.py). So n0! times the
    sum over all chains of n0 faults of the products of their shares is an upper limit of f(n0). It
    counts a set of faults twice if two chains lead through it, and also those for which the decoder
    decides right between two corrections of the same weight.

    None if this takes more time or memory than there is, or if there are no such chains: because
    a fault flips more than two detectors of the same kind, or the circuit has leakage.
    """
    if len(onsets) != 1:
        return None
    n0, start, other = onsets[0], time.perf_counter(), False
    chains = chains_of(part_of(e), seconds)
    if chains is None:
        try:
            twin = Experiment(e.text, "pymatching")
        except ValueError:
            return None
        other, chains = True, chains_of(part_of(twin), seconds)
    if chains is None:
        return None
    tables, end = chains.tables, start + seconds
    if not tables or tables[0].longest < n0:
        try:
            tables = chain_tables(chains, n0, n0, start, end, end, 1)
        except ValueError:
            return None
    most = math.factorial(n0) * float(sum(t.total[n0] for t in tables))
    helped = HELP * (n0 - 1) if other else 0.0
    f = min(most, 1.0) * MISSED * (5 / n0) ** 0.5 * math.exp(-helped)
    return (f, math.hypot(ABOUT, 0.6 * helped)) if f > 0 else None


def is_graphlike(e: Experiment) -> bool:
    """Whether matching decodes this circuit, or would do it well: then the errors flip at most two
    detectors, or they split into such parts and matching finds these parts again. For small color
    codes, there are parts, too, but matching gets 2 to 8 % of the single faults wrong. For surface
    codes it gets all of them right.
    """
    if e.decoder.name.startswith("PyMatching"):
        return True
    try:
        matching = Experiment(e.text, "pymatching")
    except ValueError:  # some errors do not split
        return False
    # no error flips an observable: only a decoder of one's own can fail
    if not len(matching.rates):
        return False
    return Run(matching, 0).count(np.array([0, SINGLES]))[1] < 0.01 * SINGLES


def not_too_many(faults: float) -> None:
    """Refuse a circuit with so many faults in a shot that strata make no sense: f(n) would need
    gigabytes, and it is hardly anything but 1/2.
    """
    if faults > MANY:
        raise ValueError(
            f"about {faults:.0f} faults happen in every shot, which are too many for strata: use "
            "Scaler, which then counts failures of ordinary shots"
        )


def without_effect(**options: object) -> None:
    """A warning for every option of an older version that was given but does nothing any more."""
    for name, value in options.items():
        if value is not None:
            warnings.warn(
                f"{name} has no effect any more: the program finds the strata that matter by "
                "itself",
                DeprecationWarning,
                stacklevel=3,
            )
