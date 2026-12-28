"""Strata: shots with a given number n of fault events, and f(n) = P(failure | n events), measured
or exact.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from itertools import count
from math import comb
from math import factorial as factorial_

import numpy as np

from .chains import chains_of
from .estimate import (
    UNMEASURED,
    Estimate,
    Spectrum,
    Stratum,
    binomial_interval,
    never_met,
    poisson_top,
    poisson_weights,
    two_digits,
    unmeasured,
)
from .experiment import Experiment

# share of the logical error rate that long lists may have if they are not sampled at all
NEGLIGIBLE = 1e-7
SHRINK = 300  # longer lists are not searched for the smallest set of faults that fails
# faults in a shot. With more of them, the matrix for the errors of all f(n) needs more than 130 MB
MANY = 4000


class TooLittleTime(ValueError):
    """A method cannot give a result in the time that it was given.

    It would need about `seconds`.
    """

    def __init__(self, what: str, seconds: float, instead: str = "`ladder`"):
        super().__init__(what, seconds, instead)
        self.what, self.seconds, self.instead = what, float(seconds), instead

    def __str__(self) -> str:
        units = ((365.25 * 86400, "years"), (86400, "days"), (3600, "hours"))
        time = next(
            (
                f"{self.seconds / size:.3g} {name}"
                for size, name in units
                if self.seconds >= 2 * size
            ),
            f"{np.ceil(self.seconds):.0f} s",
        )
        return f"{self.what} needs about {time} here: give it more time or use {self.instead}"


class TooFewShots(ValueError):
    """A method cannot give a result with so few shots. It would need about `shots`."""

    def __init__(self, what: str, shots: float, instead: str):
        super().__init__(what, shots, instead)
        self.what, self.shots, self.instead = what, float(shots), instead

    def __str__(self) -> str:
        return (
            f"{self.what} needs about {two_digits(self.shots)} shots here: give it more or use "
            f"{self.instead}"
        )


class Run:
    """Counts failures in strata and keeps the books, also for the other methods that need strata."""

    def __init__(self, experiment: Experiment, seed: int, seconds: float | None = None):
        # `seconds`: the time that the method has
        self.experiment, self.seed, self.seconds = experiment, seed, seconds
        self.stage = self.shots = self.decodes = 0
        self.speed = 1e4  # shots per second and process, measured as we go
        self.proved = False  # whether theory tells how few faults can fail, see `known`
        # after so many steps `min_weight` goes on with half of what a try has begun
        self.patience = 1_000_000

    def affordable(self, seconds: float, events: int = 0) -> float:
        """How many shots can be judged in this time, from a short test with so many events, but at
        least a few more than usual.
        """
        if not self.experiment.total_rate:
            return np.inf  # there is nothing to draw
        n, size, took = max(events, int(self.experiment.total_rate) + 3), 0, 0.0
        while not size or took < min(0.02 * seconds, 0.05):
            # a decoder can need a second for one shot
            size, start = 4 * size or 1, time.perf_counter()
            self.decodes += _count(
                self.experiment,
                (self.seed, self.stage, 0),
                np.where(np.arange(n + 1) == n, size, 0),
            )[1]
            self.stage += 1
            self.shots += size
            took = time.perf_counter() - start
        self.speed = size / took
        return self.speed * self.experiment.workers * seconds

    def known(self, budget: float, seconds: float = np.inf) -> np.ndarray:
        """f(0), f(1), ... as far as they are known without sampling: found by trying all faults, or
        zero because matching always corrects so few of them, which `chains` finds. This search and
        the trying may take `seconds` each. With the search, no more than 50,000 sets of faults are
        tried. Without it all single faults are, even if they are up to ten times the `budget`, if
        there is time: they are judged much faster than typical shots.
        """
        # A shot with some chosen rare faults besides its n events has more than n faults.
        whole, chosen = (
            getattr(self.experiment, "whole", self.experiment),
            len(getattr(self.experiment, "chosen", ())),
        )
        chains = chains_of(whole if chosen else self.experiment, seconds)
        self.proved = chains is not None
        budget, singles = (
            min(budget, 50_000 if chains else 2_000_000, self.speed * seconds),
            np.flatnonzero(self.experiment.rates),
        )
        # a test of how long they take, itself in a tenth of the time
        few = int(min(500, budget, 0.1 * self.speed * seconds))
        if (
            not chains
            and seconds < np.inf
            and budget <= len(singles) < 10 * budget
            and not self.experiment.seeded
        ):
            some, start = (
                singles[:: len(singles) // (few + 1) + 1].astype(np.uint32),
                time.perf_counter(),
            )
            self.experiment.fails(some, np.ones(len(some), np.uint32))
            if (time.perf_counter() - start) * len(singles) / len(some) < seconds:
                budget = len(singles) + 1
        exact, self.failing_sets, tried = enumerate_strata(self.experiment, budget)
        self.shots += tried
        self.decodes += tried
        return np.append(
            exact, np.zeros(max(0, chains.bound(64) - chosen - len(exact)) if chains else 0)
        )

    def fewest(self, known: np.ndarray, met: int) -> tuple[int, int]:
        """How few faults a kind of failure that was not met may need: a number for the interval,
        and one that nothing excludes. It is the smallest one that is not `known` to be harmless, if
        such failures do exist: known, or by the theory of matching. A failure without any fault
        must be expected, too, if not even such shots are all alike (rotations). Else a failure with
        fewer faults than all that were `met` is only a possibility: no sample can exclude that some
        pair among millions of pairs of usual faults fails.
        """
        smallest = int(np.argmax(known > 0)) if known.any() else len(known)
        return smallest if known.any() or self.proved or not len(known) else max(
            smallest, met
        ), smallest

    def count(
        self,
        plan: np.ndarray,
        deadline: float = np.inf,
        repeat: bool = False,
        discarded: bool = False,
    ) -> np.ndarray:
        """Failures among plan[n] shots with n events, or, with `discarded`, all shots about which
        the decoder is wrong, kept or not. Stops early at the deadline, and with `repeat` it starts
        again and again until then. `done` tells how many shots there were.
        """
        # at most 5 million events at a time: 100 MB
        size = max(plan.sum() / self.experiment.decoder.batch, plan @ np.arange(len(plan)) / 5e6)
        # A job is at most a sixteenth of what every process has to do, to end in time, but some
        # decoders judge 16 shots at once.
        jobs = max(
            1,
            int(np.ceil(size)),
            0 if deadline == np.inf else min(16 * self.experiment.workers, int(plan.sum()) // 16),
        )
        parts: list[np.ndarray] = []
        # so that single shots of many strata do not all end up in the same job
        shift = np.arange(len(plan)) % jobs

        def work() -> Iterator[tuple]:
            for j in count() if repeat and plan.any() else range(jobs):
                i = j % jobs
                parts.append(((i + 1) * plan + shift) // jobs - (i * plan + shift) // jobs)
                yield (self.seed, self.stage, j), parts[-1], discarded

        k, took = np.zeros(len(plan), np.int64), 0.0
        for failures, decodes, seconds in self.experiment.map(_count, work(), deadline):
            k += failures
            self.decodes += decodes
            took += seconds
        self.done = np.sum(parts, axis=0)
        self.shots += int(self.done.sum())
        self.stage += 1
        if self.done.sum():
            self.speed = self.done.sum() / max(took, 1e-9)
        return k

    def finish(
        self,
        spectrum: Spectrum,
        strata: list[Stratum],
        warnings: list[str],
        scales: Sequence[float],
        method: str,
        details: dict | None = None,
    ) -> Estimate:
        """The result at the first of the `scales`, from f(n) and all that is known about it."""
        accepted = (
            acceptance(self.experiment, scales, self.seed, self.seconds)
            if self.experiment.postselect
            else None
        )
        everything = Estimate(
            np.nan,
            0,
            1,
            method,
            np.nan,
            self.shots,
            self.decodes,
            0.0,
            tuple(strata),
            tuple(warnings),
            details or {},
            spectrum,
            accepted,
            max_scale=max(scales),
        )
        # then the sum over all classes of faults decides what matters
        part = hasattr(self.experiment, "whole")
        return replace(
            everything.at(scales[0]),
            warnings=everything.warnings
            + (() if part else unmeasured(spectrum, scales, accepted=accepted)),
        )


def shrunk(
    fails: Callable, lists: Sequence[np.ndarray], seeds: np.ndarray | None
) -> tuple[int, int]:
    """How few faults are enough: these failing lists lose one fault after the other, if the rest
    still `fails`. The smallest number that is left, and how many lists were judged. The order of
    the others stays the same, because of exclusive faults only the first one counts.
    """
    todo, judged = [x.tolist() for x in lists], 0
    for j in reversed(range(max((len(x) for x in todo if len(x) <= SHRINK), default=0))):
        some = [i for i, x in enumerate(todo) if j < len(x) <= SHRINK]
        rest = [todo[i][:j] + todo[i][j + 1 :] for i in some]
        failed = fails(
            np.array(sum(rest, []), np.uint32),
            np.array([len(x) for x in rest]),
            None if seeds is None else seeds[some],
        )
        judged += len(some)
        for i, x, still in zip(some, rest, failed):
            todo[i] = x if still else todo[i]
    return min(map(len, todo)), judged


def not_too_many(total_rate: float, scales: Sequence[float]) -> None:
    """Refuse circuits for which it makes no sense to look at every number of faults."""
    if (faults := max(scales) * total_rate) > MANY:
        raise ValueError(
            f"about {faults:.0f} faults happen in every shot, which are too many to look at every "
            "number of them: use `monte_carlo`"
        )


def allow_for_possible(e: Estimate, met: int = 0) -> Estimate:
    """The same with what is `possible` in the interval if it is little, else in a warning, as in
    Spectrum.interval and `unmeasured`.
    """
    if e.possible <= UNMEASURED * e.ler:
        return replace(e, high=e.high + e.possible)
    return replace(e, warnings=(*e.warnings, *never_met(met, [e.scale], [e.possible], [e.ler])))


def hardly_met(e: Estimate) -> tuple[str, ...]:
    """The warning if the result rests on about one failure."""
    return (
        (
            f"the failures that matter at noise scale {e.scale:g} were hardly met: the rate is "
            "probably below `high`, and more is not known",
        )
        if e.rel_err > 1
        else ()
    )


def imprecise(
    experiment: Experiment, result: Estimate, scales: Sequence[float], rel_err: float | None
) -> tuple[str, ...]:
    """The warning if the precision that was asked for was not reached at all scales.

    Of a part nobody asked for one: the sum over all classes of faults decides.
    """
    if rel_err is None or hasattr(experiment, "whole"):
        return ()
    worst, scale = max((result.at(s).rel_err, s) for s in scales)
    there = f" at noise scale {scale:g}" if len(scales) > 1 else ""
    return (
        (f"the relative error is {worst:.2g}{there}, not {rel_err:g}",)
        if worst > 1.5 * rel_err
        else ()
    )


def longest(
    total_rate: float, scales: Sequence[float], known: np.ndarray, precision: float = 1e-10
) -> int:
    """The largest number of events that is looked at, if f(0), f(1), ... are `known`: all longer
    lists together are less probable than 1e-30, and than `precision` times the shortest lists that
    may fail.
    """
    first = int(np.argmax(known > 0)) if known.any() else len(known)
    return max(
        poisson_top(
            s * total_rate, min(1e-30, precision * poisson_weights(s * total_rate, first)[first])
        )
        for s in scales
    )


def random_from(experiment: Experiment) -> float:
    """With so many events per shot, every detector and every observable that can flip at all is
    random (it flips with probability 1/2, to within 2e-4). More of them hardly change anything.
    """
    if not experiment.cancels:
        return np.inf  # with leakage the table does not tell which bits a fault flips
    table = experiment.table
    flips = np.bincount(
        table.bits, np.repeat(experiment.rates, np.diff(table.start).astype(np.int64))
    )
    return 4 * experiment.total_rate / flips[flips > 0].min() if flips.any() else np.inf


def frequent_failures(
    experiment: Experiment,
    judge: Callable[[float], int],
    shots: int,
    scale: float,
    step: float,
    easy: float,
    seconds: float,
    what: str,
) -> tuple[float, float, int]:
    """A noise scale, from the given one upwards, at which failures are frequent, which part of the
    shots fails there, and how many shots the search took. `judge(scale)` counts the failures among
    `shots` shots.

    The first scale is taken at which a fraction `easy` of the shots fails. So many may never do so
    if post-selection discards most of the random shots. If more noise gives no more failures, or if
    everything is random already, it is the first scale with nearly as many failures as the best
    one: much stronger noise says little about the wanted one.
    """
    start, enough, failures = time.perf_counter(), min(7000, random_from(experiment)), []
    while True:
        failures.append(judge(scale))
        if failures[-1] >= easy * shots:
            return scale, failures[-1] / shots, shots * len(failures)
        random = scale * experiment.total_rate > enough
        if (
            sum(failures[-6:-3]) >= 15
            and sum(failures[-3:]) < 1.3 * sum(failures[-6:-3])
            or random
            and max(failures) >= 5
        ):
            first = next(i for i, found in enumerate(failures) if found >= 0.75 * max(failures))
            return (
                scale / step ** (len(failures) - 1 - first),
                failures[first] / shots,
                shots * len(failures),
            )
        if random:
            raise ValueError(
                f"failures stay rare, however strong the noise is: {what} has no place to start. "
                "Use `ladder` or `stratified`"
            )
        if (spent := time.perf_counter() - start) > seconds:
            raise TooLittleTime(what, 4 * spent)
        scale *= step


def _count(
    experiment: Experiment, seed: tuple, shots: np.ndarray, discarded: bool = False
) -> tuple[np.ndarray, int, float]:
    """Failures among shots[n] independent shots with n events, for every n; how many shots were
    decoded, and the time that this took.
    """
    rng, start = np.random.default_rng([*seed, 0x57]), time.perf_counter()
    counts = np.repeat(np.arange(len(shots)), shots)
    seeds = rng.integers(0, 2**64, len(counts), np.uint64) if experiment.seeded else None
    before = experiment.decoder.decoded
    events = experiment.draw(rng, int(counts.sum()))
    failed = (
        experiment.judge(events, counts, seeds)[0]
        if discarded
        else experiment.fails(events, counts, seeds)
    )
    return (
        np.bincount(counts[failed], minlength=len(shots)),
        experiment.decoder.decoded - before,
        time.perf_counter() - start,
    )


def sampled_strata(
    total_rate: float, failures: np.ndarray, shots: np.ndarray
) -> tuple[Spectrum, list[Stratum]]:
    """What failures[n] among shots[n] shots with n events say about f(n)."""
    seen = shots > 0
    f = np.full(len(shots), np.nan)
    f[seen] = failures[seen] / shots[seen]
    variance, more = np.zeros(len(shots)), np.zeros(len(shots))
    variance[seen] = f[seen] * (1 - f[seen]) / shots[seen]
    # if all of them failed, the next one need not
    variance[f > 0.5] = np.maximum(variance, 1 / np.maximum(shots, 1) ** 2.0)[f > 0.5]
    more[seen] = 1 / shots[seen]
    strata = [
        Stratum(
            int(n),
            float(f[n]),
            *binomial_interval(int(failures[n]), int(shots[n])),
            int(shots[n]),
            int(failures[n]),
            "sampled",
        )
        for n in np.flatnonzero(seen)
    ]
    return Spectrum(total_rate, f, np.diag(variance), more), strata


def allocate(
    weights: np.ndarray,
    f: np.ndarray,
    spread: np.ndarray,
    shots: float,
    cost: np.ndarray | float = 1.0,
) -> tuple[np.ndarray, float]:
    """Neyman's distribution of the shots over the strata, and the largest relative error of the
    sums over n of weights[j, n] f(n) that one shot in total would give. A shot in stratum n has the
    given spread and cost.
    """
    ler = np.maximum((weights * f).sum(axis=1), 1e-300)
    matter = (weights / ler[:, None]).max(axis=0) * spread / np.sqrt(cost)
    beyond = np.append(
        np.cumsum(weights[:, ::-1], axis=1)[:, ::-1][:, 1:], np.zeros((len(weights), 1)), axis=1
    )
    # all strata above it together do not matter
    top = int(np.argmax((beyond <= NEGLIGIBLE * ler[:, None]).all(axis=0)))
    matter[top + 1 :] = 0
    if not matter.any():
        return np.zeros(len(f), np.int64), 0.0
    share = matter / matter.sum()
    error = np.sqrt(
        ((weights * spread / ler[:, None]) ** 2 / np.where(share > 0, share, np.inf))
        .sum(axis=1)
        .max()
    )
    return np.ceil(shots * share).astype(np.int64), float(error)


def missing(error: np.ndarray, doubt: np.ndarray, rel_err: float) -> float:
    """How many more islands or families of lists are needed for this relative error, in units of
    the present number: the error falls with its root, the doubt in proportion. No more than ten
    times what the error alone needs is spent on the doubt.
    """
    a, b = (error / rel_err) ** 2, doubt / rel_err
    factor = float(np.minimum((a + np.sqrt(a**2 + 4 * b**2)) / 2, 10 * np.maximum(a, 1)).max())
    return max(factor - 1, 0.25) if factor > 1.05 else 0.0


def contradiction(
    f: np.ndarray, error: np.ndarray, more: np.ndarray, exact: np.ndarray
) -> int | None:
    """The smallest n > 0 for which the estimate f(n) with its errors cannot be reconciled with the
    exact value.
    """
    for n in range(1, min(len(exact), len(f))):
        if abs(f[n] - exact[n]) > 5 * error[n] + 12 * more[n] + 1e-9 * exact[n] or (
            exact[n] == 0 and f[n] > 0
        ):
            return n
    return None


def enumerate_strata(experiment: Experiment, budget: float) -> tuple[np.ndarray, list[int], int]:
    """The exact f(0), f(1), ... as far as they need fewer than `budget` decodes, the numbers of
    failing sets of 0, 1, ... faults, and the number of sets tried.

    What n events do depends on the set E of faults that remain when pairs of equal events cancel
    and, in a group of exclusive faults, only the first event counts. A fault without a group is in
    E with the generating function sinh(q z) and not in E with cosh(q z), where q is its share of
    the rate. A fault of a group with share g is in E with (exp(g z) - 1) q / g. So n! times the
    coefficient of z^n in the sum over all failing E is f(n). With fair coins, every E is tried with
    all their outcomes, and in shots with one chosen rare fault with all choices of that fault. With
    leakage, or two chosen faults, only f(0) can be found in this way.
    """
    worlds = experiment.worlds(int(min(budget, 4096)))
    if worlds is None:  # even f(0) is a random matter
        return np.zeros(0), [], 0
    seeds, weights = worlds

    def chance(events: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """P(failure) of every shot."""
        total = np.zeros(len(counts))
        for part in _split(
            np.arange(len(seeds)), max(1, experiment.decoder.batch // max(1, len(counts)))
        ):
            failed = experiment.fails(
                np.tile(events, len(part)),
                np.tile(counts, len(part)),
                np.repeat(seeds[part], len(counts)),
            )
            total += weights[part] @ failed.reshape(len(part), len(counts))
        return total

    columns = np.flatnonzero(experiment.rates)
    # then E decides
    top, tried, simple = 0, 1, experiment.sets and len(getattr(experiment, "chosen", ())) < 2
    while (
        simple
        and top < len(columns)
        and (tried + comb(len(columns), top + 1)) * len(seeds) <= budget
    ):
        top += 1
        tried += comb(len(columns), top)
    q, group = (
        experiment.rates[columns] / max(experiment.total_rate, 1e-300),
        experiment.table.group[columns],
    )
    order = np.arange(top + 1)
    factorial = np.array([factorial_(n) for n in order], float)
    share = np.bincount(group, q)[group] if len(q) else q
    powers = np.where(group > 0, share, q)[:, None] ** order / factorial  # exp(q z) or exp(g z)
    even = powers * (order % 2 == 0)
    # becomes tanh: the factor cosh of every fault is taken out of the sum
    inside = powers * (order % 2 == 1)
    for n in order[2:]:
        inside[:, n] -= (even[:, 2 : n + 1] * inside[:, n - 2 :: -1][:, : n - 1]).sum(axis=1)
    inside = np.where(group[:, None] > 0, powers * (order > 0) * (q / share)[:, None], inside)
    outside = np.eye(1, top + 1)[0]
    for row in even[group == 0]:
        outside = np.convolve(outside, row)[: top + 1]

    total, found = np.zeros(top + 1), [0] * (top + 1)
    for size, sets in enumerate(_sets(len(columns), top)):
        alone = np.ones(len(sets), bool)  # no two faults of one group
        for i in range(size):
            for j in range(i):
                alone &= (group[sets[:, i]] != group[sets[:, j]]) | (group[sets[:, i]] == 0)
        sets = sets[alone]
        for part in _split(sets, experiment.decoder.batch):
            p = chance(columns[part].astype(np.uint32).ravel(), np.full(len(part), size, np.uint32))
            failing = part[p > 0]
            found[size] += len(failing)
            series = p[p > 0, None] * np.eye(1, top + 1 - size)  # in units of z^size
            for i in range(size):
                series = sum(
                    series[:, [k]]
                    * np.pad(inside[failing[:, i], 1 : top + 2 - size - k], ((0, 0), (k, 0)))
                    for k in range(top + 1 - size)
                )
            total[size:] += series.sum(axis=0)
    if simple and not experiment.sets:  # it has found out something else about itself
        return enumerate_strata(experiment, budget)
    # rounding: 1 + 2e-16
    return (
        np.clip(factorial * np.convolve(total, outside)[: top + 1], 0, 1),
        found,
        tried * len(seeds),
    )


def _sets(columns: int, top: int) -> Iterator[np.ndarray]:
    """All sets of 0, 1, ... top out of so many columns, as arrays with one sorted set per row."""
    sets = np.zeros((1, 0), np.int64)
    yield sets
    for size in range(1, top + 1):
        last = sets[:, -1] if size > 1 else np.array([-1])
        more = columns - 1 - last
        rows = np.repeat(np.arange(len(sets)), more)
        sets = np.column_stack(
            [
                sets[rows],
                np.arange(len(rows)) - np.repeat(np.cumsum(more) - more, more) + last[rows] + 1,
            ]
        )
        yield sets


def _split(array: np.ndarray, size: int) -> list[np.ndarray]:
    return np.array_split(array, max(1, -(-len(array) // size)))


def acceptance(
    experiment: Experiment,
    scales: Sequence[float],
    seed: int,
    seconds: float | None = None,
    shots: int = 400_000,
) -> Spectrum:
    """P(a shot survives post-selection | n events), by sampling: without decoding, or with fewer
    shots. A quarter more of them, with few events, are for weaker noise than that of all `scales`,
    for `Estimate.at`. It ends early if it would take more than a twentieth of the `seconds` that
    the method has. Raises a ValueError if none survives.
    """
    if experiment.slow_to_keep:
        shots //= 10
    top = poisson_top(max(scales) * experiment.total_rate, 1e-30)
    weight, weaker = (
        np.mean([poisson_weights(s * experiment.total_rate, top) for s in some], axis=0)
        for some in (scales, min(scales) * 0.5 ** np.arange(1, 8))
    )
    plan = np.maximum(np.ceil(shots * (weight + weaker / 4)), 1).astype(np.int64)
    rng = np.random.default_rng([seed, 0xACC])
    kept, done, share, start = (
        np.zeros(top + 1, np.int64),
        np.zeros(top + 1, np.int64),
        0,
        time.perf_counter(),
    )
    for more in (1, 2, 4, 8, 16, 32, *range(64, 513, 64)):  # of 512
        if (
            share
            and seconds is not None
            and (time.perf_counter() - start) * more / share > 0.05 * seconds
        ):
            break
        wanted = -(-more * plan // 512)
        counts, done, share = np.repeat(np.arange(top + 1), wanted - done), wanted, more
        seeds = rng.integers(0, 2**64, len(counts), np.uint64) if experiment.seeded else None
        kept += np.bincount(
            counts[experiment.accepts(experiment.draw(rng, int(counts.sum())), counts, seeds)],
            minlength=top + 1,
        )
    spectrum = sampled_strata(experiment.total_rate, kept, done)[0]
    if worlds := experiment.worlds(1024):  # without events, nothing is left to chance but the coins
        seeds, chances = worlds
        spectrum.f[0], spectrum.more[0], spectrum.cov[0], spectrum.cov[:, 0] = (
            chances
            @ experiment.accepts(np.zeros(0, np.uint32), np.zeros(len(seeds), np.int64), seeds),
            0,
            0,
            0,
        )
    for s in scales:
        if not spectrum.total(s)[0]:
            raise ValueError(
                f"the post-selection discards (nearly) every shot at noise scale {s:g}, so there "
                "is no logical error rate"
            )
    return spectrum
