"""Splitting: failing shots are followed from strong noise, where they are frequent, down to weak
noise.

A shot is a list of fault events at random times, scale * total_rate of them on average (a Poisson
process), and LER(scale) is the probability that it fails. A family of failing lists starts with
independent failures at a noise scale s_0 where Monte Carlo finds them easily. Then it goes down
through the scales s_0 > s_1 > ... in small steps:

1. A list of n events is (s_j+1 / s_j)^n exp((s_j - s_j+1) total_rate) times as probable at s_j+1 as
   at s_j. The mean of these weights over the family estimates LER(s_j+1) / LER(s_j), and the family
   is drawn again with them.
2. Every list makes some Metropolis moves: each event is removed with probability x, Poisson(x s_j+1
   total_rate) new ones happen, and the new list replaces the old one if it fails. These changes are
   reversible for random lists, so with this condition they are for failing ones. Faults that are
   much rarer than others are a class of their own, and the classes take turns, each with its own x.
   If the checks of a code are often wrong, for example, but only rare faults of its data make it
   fail, then all wrong checks can change at the same time, and only few of the rare faults. A pilot
   run finds for every class the x that changes most of it. (At first every move changed all
   classes, and the best x together were those of the class that hardly matters. The others froze,
   and with noise that is biased by a factor of 100, five of six results for a surface code with
   distance 9 were 3 to 5,000,000 times too small.)

If some faults are much rarer than others, s_0 can be so large that the frequent ones happen many
times in every shot. With two of them on average it is already nearly a fair coin whether their
number is odd. More of them say nothing new and make the weights uneven. So above the wanted noise
scales no rate is larger than two, and the weights are products of the ratios of the rates, with one
factor for every event. (Any path of rates that ends at the wanted ones would do.)

If the post-selection discards most of the failures at s_0, its victims are followed as well, at
first, with a weight of q for every detector that ought to be silent and is not. From s_0 on, q
falls from 1 to 0, and the discarded lists die out gradually. The last ones are gone when a shot has
two faults on average. With more of them the kept lists could hardly change any more: one fault
less, and a detector fires. (Families that begin with the few kept failures of strong noise are
frozen in the same way: they can miss nearly everything, and hardly show it.) And at less noise it
would take long until a list wins the faults that silence its last detector.

Splitting began with one Markov chain at every scale, which has to forget its start before it counts
(Bravyi and Vargo, arXiv:1308.6270). Beverland et al. (arXiv:2511.15177, section 5) start chains
from several failures, because one alone can be caught in one kind of failure. A family that is
weighed and drawn again need not forget anything: the product of the mean weights is an unbiased
estimate of LER(s_j) / LER(s_0), however few lists and moves there are (sequential Monte Carlo: Del
Moral, Doucet and Jasra, J. R. Stat. Soc. B 68, 411, 2006). More of them only make it more precise.
Independent families give the errors.

Failures that need few faults can decide everything at low noise, although hardly any list contains
them at s_0. So the interval allows for one more list of such a kind than the families began with.
If nobody knows whether there are failures with so few faults, a warning tells how much they could
add. And the short lists at the last scale have to agree with those f(n) that are known without
sampling.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from dataclasses import replace

import numpy as np
from scipy.special import stdtrit

from .classes import by_classes, far_rarer, needed
from .estimate import Estimate, divide, gamma_interval, poisson_weights
from .experiment import Draws, Experiment, tells_doubts
from .ladder import USUAL, resample
from .strata import (
    Run,
    TooLittleTime,
    acceptance,
    allow_for_possible,
    contradiction,
    frequent_failures,
    hardly_met,
    imprecise,
    missing,
    shrunk,
)

EASY = 0.04  # failure rate at the first scale, at least
FAMILIES = 16  # half of them if the time turns out to be short
# per family, at least and at most: large families are more precise than many. On long paths more
# are needed, see `_fewest`
LISTS = 8, 1000
MOVES = 16  # of every list at every scale; fewer where hardly any succeeds
WORTH = 0.02  # fraction of successful moves below which fewer are made
CHANGE = 2.5  # events that the first moves of the pilot run remove from a list, on average
# expected number of events of one fault in a shot, at noise scales above the wanted ones
MOST = 2.0
CLASS = 0.03  # faults that are less probable than others by this factor get moves of their own
# how much the weights differ from one scale to the next (standard deviation, in units of their
# mean)
STEP = 0.5
# if the post-selection keeps this part of the failures at the first scale, only kept lists are
# followed
KEPT = 0.2
# otherwise: events in a shot, on average, where the path begins and where all lists must be kept
START, STRICT = 3.0, 2.0
# the weight for every detector that discards a list falls no lower in one step, in units of its
# last value
FALL = 0.2
SPARE = 1.1  # so many times the shots that should be enough are drawn at the first scale
EVENTS = 5_000_000  # in memory at a time: 100 MB


@tells_doubts
@by_classes
def splitting(
    experiment: Experiment,
    *,
    shots: int | None = None,
    seconds: float | None = None,
    rel_err: float | None = None,
    scales: Sequence[float] = (1.0,),
    seed: int = 0,
    keep: list[tuple] | None = None,
) -> Estimate:
    """Logical error rates at all noise `scales`, from families of failing shots that are taken down
    from stronger noise.

    It ends after about `shots` judged lists of faults, after `seconds`, or when the relative
    standard error is `rel_err` at all `scales`, whichever is first (default: 1,000,000 lists). It
    needs some 50,000 lists for small codes and more for larger ones, even if `shots` is smaller.
    The result is reported for the first of the `scales`; `Estimate.curve` holds all of them. `keep`
    gets the failing lists at the lowest scale: see `failing_shots`.
    """
    if experiment.total_rate == 0:
        raise ValueError(
            "the circuit has no faults that matter: there are no lists of them to follow"
        )
    start = time.perf_counter()
    if shots is None and seconds is None and rel_err is None:
        shots = USUAL
    deadline = np.inf if seconds is None else start + seconds
    run, rng, before = (
        Run(experiment, seed),
        np.random.default_rng([seed, 0x5B117]),
        experiment.decoder.decoded,
    )
    # lists that the time allows, roughly
    possible = np.inf if seconds is None else run.affordable(seconds)
    # of the main process, which makes the pilot run
    budget = min(np.inf if shots is None else shots, possible / experiment.workers)
    if possible < 5000:  # the search for the first scale would already take too long
        raise TooLittleTime("splitting", 10_000 / possible * (seconds or 0))

    # The first scale, and a pilot that finds the others and measures what a list costs on its way
    # down.
    top, look = max(scales), int(np.clip(0.005 * budget, 200, 1000))
    # a part without rare faults does not know what is discarded
    whole = getattr(experiment, "whole", experiment)

    def failures(scale: float) -> np.ndarray:
        """Which of `look` shots fail, and by how many detectors they are discarded."""
        run.shots += look
        alarms, failed = _shots(
            _Noise(experiment, top, scale, 0.0 if whole.postselect else scale), rng, look
        )[-2:]
        return alarms[failed]

    high, easy, _ = frequent_failures(
        experiment,
        lambda scale: len(failures(scale)),
        look,
        top,
        1.25,
        EASY,
        seconds or np.inf,
        "splitting",
    )
    noise = _Noise(experiment, top, high, high)
    if whole.postselect:
        alarms = failures(high)
        if (kept := np.count_nonzero(alarms == 0)) > KEPT * len(alarms):
            easy = kept / look
        else:
            noise = _Noise(
                experiment,
                top,
                max(high, START / experiment.total_rate, 1.25 * top),
                max(STRICT / experiment.total_rate, top),
            )
    began, judged = time.perf_counter(), run.shots
    pilot, _, drawn = _start(
        noise, rng, easy, int(np.clip(0.001 * budget, 32 if seconds else 100, 400))
    )
    high = noise.high
    between = np.geomspace(min(scales), high, 50)
    # roughly
    steps = (
        np.mean([max(noise.rates(s).sum() ** 0.5, 0.6) for s in between])
        * np.log(high / min(scales))
        / STEP
    )
    least = FAMILIES * _fewest(steps)
    need = (least + len(pilot.counts) / 3) * MOVES * steps + least * SPARE / easy
    if possible < 0.5 * need:
        raise TooLittleTime("splitting", need / possible * (seconds or 0))
    path, moves, typical, cost = _plan(pilot, sorted(set(scales), reverse=True))
    cost += SPARE / easy
    run.shots += drawn + pilot.judged
    # seconds that a list takes
    each = (time.perf_counter() - began) / (run.shots - judged) * cost / experiment.workers
    known = run.known(
        np.clip(0.1 * budget, 0 if seconds else 5000, 50_000), 0.05 * (seconds or np.inf)
    )
    run.decodes = experiment.decoder.decoded - before

    # The main run: families of equal size, in several rounds if a precision is asked for.
    fewest = _fewest(len(path) - 1)
    in_time, least = 0.85 * (deadline - time.perf_counter()) / each, FAMILIES * fewest  # lists
    if in_time < 0.8 * least:
        raise TooLittleTime("splitting", time.perf_counter() - start + 1.3 * least * each)
    asked = np.inf if shots is None else max(0.0, shots - run.shots) / cost
    # so many are enough for small codes
    lists = min(in_time, max(asked, 32 * FAMILIES), np.inf if rel_err is None else 4 / rel_err**2)
    size = int(np.clip(lists / FAMILIES, fewest, max(fewest, LISTS[1])))
    most = max(FAMILIES, asked / size)
    # families per job
    together = int(
        np.clip(
            min(500, EVENTS / (pilot.counts.mean() + 10), 0.05 * (seconds or np.inf) / each) / size,
            1,
            FAMILIES // (2 if seconds is None else 2 * experiment.workers) or 1,
        )
    )
    log, few, seen, tried = (
        np.zeros((0, len(path))),
        np.zeros((0, len(known))),
        np.zeros((3, len(path))),
        0,
    )

    def jobs(number: float) -> Iterator[tuple]:
        done = 0
        while done < number:
            yield (
                (seed, len(log) + done),
                top,
                noise.strict,
                path,
                moves,
                easy,
                together,
                size,
                len(known),
                not (known.any() or run.proved),
                keep is not None,
            )
            done += together

    here, kept = [path.index(s) for s in scales], np.ones(len(path))
    accepted = acceptance(whole, scales, seed, seconds) if whole.postselect else None
    if accepted is not None:
        kept[here] = [accepted.total(s)[0] for s in scales]
    met, rare = 1 << 30, far_rarer(experiment)  # the number of faults of the smallest failure
    number, few_jobs = most if rel_err is None else FAMILIES, -(-FAMILIES // 2 // together)
    # a family needs time for all of its way
    end = deadline - 0.05 * (seconds or 0) - 0.5 * together * size * each * experiment.workers
    begun = time.perf_counter()
    while number >= 1 and (results := list(experiment.map(_follow, jobs(number), end, few_jobs))):
        log, few = (
            np.concatenate([old, *new])
            for old, new in ((log, [r[0] for r in results]), (few, [r[1] for r in results]))
        )
        seen += sum(r[2] for r in results)
        tried += sum(r[3] for r in results)
        run.shots += sum(r[4] for r in results)
        run.decodes += sum(r[5] for r in results)
        met = min(met, *(r[6] for r in results))
        if keep is not None:
            keep += (r[7] for r in results)
        expected, smallest = run.fewest(known, met)
        # the lists hardly find the smallest failures if these need several rare faults
        if rare.any():
            expected = np.array(
                [
                    smallest
                    if needed(len(log) * size, seen[2, j], np.exp(-noise.rates(s)[rare].sum()))
                    else expected
                    for j, s in enumerate(path)
                ]
            )
        expected = np.broadcast_to(expected, len(path))
        ler, error, doubt, beyond = _combine(log, size, tried, _one_more(typical, expected, kept))
        # another round has no more families than the time allows
        few_jobs, now = 0, time.perf_counter()
        number = (
            0
            if rel_err is None
            else min(
                most - len(log),
                len(log) * missing(error[here], doubt[here], rel_err),
                len(log) * (end - now) / max(now - begun, 1e-9),
            )
        )
    if min(ler[here]) < 1e-300:
        raise ValueError(
            "the lists lost all failures that matter, or the logical error rate at noise scale "
            f"{min(scales):g} is too small for floating-point numbers"
        )
    _check(
        ler[-1],
        log[:, -1],
        few,
        size,
        tried,
        known * poisson_weights(path[-1] * experiment.total_rate, len(known) - 1),
    )

    curve = []
    for s, j in zip(scales, here):
        relative = np.hypot(error[j], doubt[j])
        interval = (
            ler[j],
            *(
                min(1.0, ler[j] * x)
                for x in gamma_interval(1.0, error[j] ** 2, max(doubt[j], beyond[j]), len(log) - 1)
            ),
        )
        if experiment.postselect and accepted is not None:
            share, variance = accepted.total(s)[:2]
            relative = np.hypot(relative, np.sqrt(variance) / share)
            interval = divide(interval, accepted.interval(s))
        unmet = (
            gamma_interval(
                0.0, 0.0, interval[0] * doubt[j] * typical[j] ** (smallest - expected[j])
            )[1]
            if smallest < expected[j]
            else 0.0
        )
        e = Estimate(
            *map(float, interval),
            "splitting",
            float(interval[0] * relative),
            run.shots,
            run.decodes,
            scale=s,
            possible=min(1.0, float(unmet)),
            acceptance=accepted if experiment.postselect else None,
        )
        if whole is experiment:  # else the sum over all classes of faults decides
            e = allow_for_possible(
                replace(e, warnings=imprecise(experiment, e, (s,), rel_err) + hardly_met(e)), met
            )
        curve.append(e)
    lists = len(log) * size
    details = (
        {"path": path, "families": len(log), "lists": size}
        | ({"fewest faults": met} if met < 1 << 30 else {})
        | {
            "mean faults": (seen[0] / lists).round(1).tolist(),
            "accepted": (seen[1, 1:] / lists / [number for _, number in moves]).round(3).tolist(),
        }
    )
    spent = time.perf_counter() - start
    return replace(
        curve[0],
        curve=tuple(replace(c, seconds=spent) for c in curve),
        details=details,
        seconds=spent,
        max_scale=top,
    )


class _Noise:
    """The rates of all faults at the noise scales of the path, and what the post-selection does
    there.
    """

    def __init__(self, experiment: Experiment, top: float, high: float, strict: float):
        """The rates are proportional to the noise scale up to `top`, the largest scale that is
        asked for. The path begins at `high`, and from `strict` on only lists are followed that
        survive the post-selection.
        """
        self.experiment, self.top, self.high, self.strict, self.limit = (
            experiment,
            top,
            high,
            strict,
            np.maximum(MOST, top * experiment.rates),
        )

    def rates(self, scale: float) -> np.ndarray:
        return np.minimum(scale * self.experiment.rates, self.limit)

    def ratio(self, scale: float, before: float) -> np.ndarray:
        """Logarithm of the ratios of the rates at two scales."""
        old = self.rates(before)
        return np.log(np.divide(self.rates(scale), old, out=np.ones(len(old)), where=old > 0))

    def mercy(self, scale: float) -> float:
        """The weight of a list for every detector that discards it: 1 at the beginning of the path,
        0 from `strict` on.
        """
        return (
            max(0.0, float(np.log(scale / self.strict) / np.log(self.high / self.strict)))
            if self.high > self.strict
            else 0.0
        )


def _shots(noise: _Noise, rng: np.random.Generator, shots: int) -> tuple:
    """Shots at the first noise scale: their events, how many each of them has, their seeds, how
    many detectors discard them, and which of them fail. Discarded shots can fail, too, if they are
    followed.
    """
    experiment, rates = noise.experiment, noise.rates(noise.high)
    counts = rng.poisson(rates.sum(), shots)
    events = Draws(rates)(rng, int(counts.sum()))
    seeds = rng.integers(0, 2**64, shots, np.uint64) if experiment.seeded else None
    if noise.high <= noise.strict:
        return (
            events,
            counts,
            seeds,
            np.zeros(shots, np.int64),
            experiment.fails(events, counts, seeds),
        )
    wrong, alarms = experiment.judge(events, counts, seeds)
    return events, counts, seeds, alarms, wrong


def _spans(starts: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """The numbers starts[i], starts[i] + 1, ..., counts[i] of them, for all i one after the other."""
    return np.repeat(starts - np.cumsum(counts) + counts, counts) + np.arange(counts.sum())


def _start(
    noise: _Noise, rng: np.random.Generator, easy: float, size: int
) -> tuple[_Lists, int, int]:
    """`size` independent failing lists at the first scale.

    If nearly this fraction `easy` of the shots fails, one look is enough. Also returns how many
    shots it takes to find so many, and how many were drawn.
    """
    found, tried, drawn, parts = 0, 0, 0, []
    while found < size:
        shots = int(
            min(SPARE * (size - found) / easy + 20, EVENTS / (noise.rates(noise.high).sum() + 1))
        )
        events, counts, seeds, alarms, failed = _shots(noise, rng, shots)
        some = np.flatnonzero(failed)[: size - found]
        found, drawn = found + len(some), drawn + shots
        tried += int(some[-1]) + 1 if found == size else shots
        parts.append(
            (
                events[_spans((np.cumsum(counts) - counts)[some], counts[some])],
                counts[some],
                alarms[some],
                None if seeds is None else seeds[some],
            )
        )
    events, counts, alarms = (np.concatenate(x) for x in list(zip(*parts))[:3])
    seeds = np.concatenate([part[3] for part in parts]) if noise.experiment.seeded else None
    return _Lists(noise, rng, noise.high, events, counts, alarms, seeds), tried, drawn


class _Lists:
    """Failing lists at one noise scale: the events of all lists one after the other, sorted by
    their times, and for every list the number of its events and that of the detectors that discard
    it.
    """

    def __init__(
        self,
        noise: _Noise,
        rng: np.random.Generator,
        scale: float,
        events: np.ndarray,
        counts: np.ndarray,
        alarms: np.ndarray,
        seeds: np.ndarray | None,
    ):
        self.noise, self.experiment, self.rng, self.scale = noise, noise.experiment, rng, scale
        self.events, self.counts, self.alarms, self.seeds = events, counts, alarms, seeds
        rows = np.repeat(np.arange(len(counts)), counts)
        times = rng.random(len(events))
        self.times, self.judged = times[np.lexsort((times, rows))], 0
        rates = self.experiment.rates
        self.classes = np.zeros(len(rates), np.int64)
        self.classes[rates > 0] = np.maximum(
            np.log(rates[rates > 0] / (rates @ rates / rates.sum())) / np.log(CLASS), 0
        )

    def _pick(
        self, starts: np.ndarray, counts: np.ndarray, events: np.ndarray, times: np.ndarray
    ) -> None:
        """List i becomes the counts[i] events from starts[i] on."""
        index = _spans(starts, counts)
        self.events, self.times, self.counts = events[index], times[index], counts

    def sums(self, of: np.ndarray) -> np.ndarray:
        """The sum of `of` over the events of every list."""
        return np.bincount(
            np.repeat(np.arange(len(self.counts)), self.counts), of[self.events], len(self.counts)
        )

    def weights(self, scale: float) -> np.ndarray:
        """The logarithms of the weights that the lists get on the way to this noise scale, without
        a factor that is the same for all.
        """
        log_weight, alarms = self.sums(self.noise.ratio(scale, self.scale)), self.alarms > 0
        if alarms.any():
            after, before = self.noise.mercy(scale), self.noise.mercy(self.scale)
            log_weight[alarms] += self.alarms[alarms] * np.log(after / before) if after else -np.inf
        return log_weight

    def next(self, lowest: float) -> float:
        """The next noise scale, not below the `lowest`: the weights differ by STEP of their mean
        (standard deviation).
        """
        scale = lambda step: self.scale * float(np.exp(-step))

        def far(step: float) -> bool:
            log_weight, mercy = self.weights(scale(step)), self.noise.mercy(scale(step))
            weight = (
                np.exp(log_weight - log_weight.max()) if log_weight.max() > -np.inf else np.zeros(1)
            )
            return (
                weight.std() > STEP * weight.mean()
                or not weight.any()
                or 0 < mercy < FALL * self.noise.mercy(self.scale)
            )

        most, end = STEP / 0.6, float(np.log(self.scale / lowest))
        low, high = 0.0, min(most, end)
        if not far(high):
            return lowest if end <= most else scale(most)
        while high - low > 0.02 * high:
            middle = (low + high) / 2
            low, high = (low, middle) if far(middle) else (middle, high)
        return scale(low)

    def go_to(self, scale: float, families: int) -> np.ndarray:
        """To the next noise scale: every family is drawn again with the weights of its lists.

        Returns the logarithm of their mean, for every family. A family of which nothing is left
        keeps its lists, but they do not count any more.
        """
        size = len(self.counts) // families
        log_weight = self.weights(scale).reshape(families, size)
        most = log_weight.max(axis=1)
        log_weight = np.where(
            most[:, None] > -np.inf, log_weight - np.maximum(most, -1e300)[:, None], 0.0
        )
        weight = np.exp(log_weight)
        chosen = resample(
            self.rng, weight.ravel(), np.repeat(np.arange(families), size), families, size
        )
        self._pick(
            (np.cumsum(self.counts) - self.counts)[chosen],
            self.counts[chosen],
            self.events,
            self.times,
        )
        self.alarms = self.alarms[chosen]
        if self.seeds is not None:
            self.seeds = self.seeds[chosen]
        gain = (
            most
            + np.log(weight.mean(axis=1))
            + self.noise.rates(self.scale).sum()
            - self.noise.rates(scale).sum()
        )
        self.scale = scale
        return gain

    def move(self, change: np.ndarray, number: int) -> tuple[int, int]:
        """One Metropolis move of every list.

        It is the turn of class k = number % len(change): each of its events is removed with
        probability change[k], and new ones happen at the same rate. What does not depend on the
        events changes in every fourth move. Returns how many lists moved, and how many events they
        have lost and won.
        """
        rng, size = self.rng, len(self.counts)
        rows, share = (
            np.repeat(np.arange(size), self.counts),
            np.where(self.classes == number % len(change), change[number % len(change)], 0.0),
        )
        rates = share * self.noise.rates(self.scale)
        stays = rng.random(len(rows)) >= share[self.events]
        left, more = np.bincount(rows[stays], minlength=size), rng.poisson(rates.sum(), size)
        new, new_rows = Draws(rates)(rng, int(more.sum())), np.repeat(np.arange(size), more)
        times = np.append(self.times[stays], rng.random(len(new)))
        order = np.lexsort((times, np.append(rows[stays], new_rows)))
        events, times, counts = np.append(self.events[stays], new)[order], times[order], left + more
        good, alarms = self._judge(events, counts, self.seeds, (left < self.counts) | (more > 0))
        won = int(np.count_nonzero(~stays & good[rows]) + np.count_nonzero(good[new_rows]))
        ends, new_ends = np.cumsum(self.counts), np.cumsum(counts) + len(self.events)
        self._pick(
            np.where(good, new_ends - counts, ends - self.counts),
            np.where(good, counts, self.counts),
            np.append(self.events, events),
            np.append(self.times, times),
        )
        self.alarms = alarms
        if self.seeds is not None and number % 4 == 3:
            seeds = rng.integers(0, 2**64, size, np.uint64)
            new_seed, self.alarms = self._judge(
                self.events, self.counts, seeds, np.ones(size, bool)
            )
            self.seeds = np.where(new_seed, seeds, self.seeds)
        return int(good.sum()), won

    def fewest_faults(self, families: int) -> int:
        """How few faults the shortest failure of every family needs, at least."""
        size, ends = len(self.counts) // families, np.cumsum(self.counts)
        best = np.arange(families) * size + self.counts.reshape(families, size).argmin(axis=1)
        fewest, judged = shrunk(
            self.experiment.fails,
            [self.events[ends[i] - self.counts[i] : ends[i]] for i in best],
            None if self.seeds is None else self.seeds[best],
        )
        self.judged += judged
        return fewest

    def _judge(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None, some: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Which of `some` new lists take the place of the old ones, and how many detectors discard
        the lists after that. A new list has to fail, and if more detectors discard it than the old
        one, it gets the place with the probability that fits their weights.
        """
        good, alarms, mercy = (
            np.zeros(len(counts), bool),
            self.alarms.copy(),
            self.noise.mercy(self.scale),
        )
        new = events[np.repeat(some, counts)], counts[some], None if seeds is None else seeds[some]
        good[some], alarms[some] = (
            self.experiment.judge(*new) if mercy else (self.experiment.fails(*new), 0)
        )
        self.judged += int(some.sum())
        if (worse := good & (alarms > self.alarms)).any():
            good[worse] = self.rng.random(int(worse.sum())) < mercy ** (alarms - self.alarms)[worse]
        return good, np.where(good, alarms, self.alarms)


def _plan(
    lists: _Lists, targets: list[float]
) -> tuple[list[float], list[tuple[np.ndarray, int]], np.ndarray, float]:
    """Takes one family down to the lowest target.

    Returns the noise scales on its way; for the way to each of them the fraction of the events of
    every class that a move of this class changes, and the number of moves; by which factor the rate
    of the events in the lists has fallen until there, on average; and how many lists are judged for
    one that goes this way.
    """
    path, moves, typical, cost = [lists.scale], [], [0.0], 0.0
    size, kinds = len(lists.counts), np.arange(lists.classes.max() + 1)
    change = np.full(len(kinds), min(0.5, CHANGE / max(lists.counts.mean(), 1)))
    while path[-1] > targets[-1]:
        lists.go_to(lists.next(max(t for t in targets if t < path[-1])), 1)
        if lists.scale == path[-1]:
            raise ValueError(
                "splitting did not find failing shots that the post-selection keeps. Use "
                "`min_weight` or `ladder`"
            )
        # The moves that renew most of the events of a class are the best ones for it. In doubt they
        # are large: hardly any list has faults of a very rare class.
        for k in kinds:
            tries = [np.minimum(1, factor * change) for factor in (2, 1, 0.5)]
            change[k] = tries[int(np.argmax([lists.move(x, k)[1] for x in tries]))][k]
        before, twice = lists.judged, max(2, len(kinds))
        # one more, because there are not many lists
        accepted = (
            (sum(lists.move(change, number)[0] for number in range(2, 2 + twice)) + 1)
            / size
            / twice
        )
        path.append(lists.scale)
        moves.append((change.copy(), int(np.clip(np.ceil(MOVES * accepted / WORTH), 2, MOVES))))
        cost += (lists.judged - before) / size / twice * moves[-1][1]
        typical.append(
            float(lists.noise.ratio(lists.scale, path[0])[lists.events].mean())
            if len(lists.events)
            else 0.0
        )
    return path, moves, np.exp(typical), cost


def _follow(
    experiment: Experiment,
    seed: tuple,
    top: float,
    strict: float,
    path: list[float],
    moves: list[tuple[np.ndarray, int]],
    easy: float,
    families: int,
    size: int,
    short: int,
    shrink: bool = False,
    keep: bool = False,
) -> tuple:
    """Takes families of failing lists down the path.

    Returns log(LER(scale) / LER(path[0])) as every family sees it; the fractions of its lists that
    have 0, 1, ... short - 1 events at the end; the numbers of events and of accepted moves of all
    lists at every scale, and how many of them have no fault that is far rarer than the others; how
    many shots it took to find the first lists; the numbers of lists judged and decoded; and, if it
    is asked to `shrink` the shortest ones, how few faults are enough for a failure; and, if they
    are to be kept, the lists at the end with the weight of every family.
    """
    rng = np.random.default_rng([*seed, 0x5B117])
    before = experiment.decoder.decoded
    lists, tried, drawn = _start(
        _Noise(experiment, top, path[0], strict), rng, easy, families * size
    )
    log, seen, rare = (
        np.zeros((families, len(path))),
        np.zeros((3, len(path))),
        far_rarer(experiment),
    )
    seen[::2, 0] = lists.counts.sum(), np.count_nonzero(lists.sums(rare) == 0)
    for j in range(1, len(path)):
        log[:, j] = log[:, j - 1] + lists.go_to(path[j], families)
        change, moves_ = moves[j - 1]
        seen[1, j] = sum(lists.move(change, number)[0] for number in range(moves_))
        seen[::2, j] = lists.counts.sum(), np.count_nonzero(lists.sums(rare) == 0)
    few = lists.counts < short
    place = (np.repeat(np.arange(families), size) * short + lists.counts)[few]
    met = lists.fewest_faults(families) if shrink else 1 << 30
    kept = (lists.events, lists.counts, lists.seeds, log[:, -1]) if keep else ()
    return (
        log,
        np.bincount(place, minlength=families * short).reshape(families, short) / size,
        seen,
        tried,
        drawn + lists.judged,
        experiment.decoder.decoded - before,
        met,
        kept,
    )


def _one_more(typical: np.ndarray, m: np.ndarray, kept: np.ndarray) -> np.ndarray:
    """How much one list of a kind of failure that needs m faults gains on its way down the path:
    its part of LER falls like the m-th power of their rates. The other faults of a shot let it
    survive the post-selection as often as any shot: with probability `kept`.
    """
    return typical**m * kept


def _fewest(steps: float) -> int:
    """So many lists must be in a family on a path with so many steps.

    The logarithms of the weights that a list and its descendants collect add up, and with m lists
    the relative variance of a family is about exp(spread / m) - 1: small families miss the few
    lists that carry everything. For surface and repetition codes with distances from 5 to 15 the
    spread was 0.4 to 2.2 times steps^2 / 10. For distance 13 (22 and 31 steps), 95 % of 136
    intervals were right with families of this size, and 83 % of 60 with a third of it.
    """
    return max(LISTS[0], round(steps**2 / 40))


def _first_rate(found: int, tried: int) -> tuple[float, float]:
    """The failure rate at the first scale, if it took so many shots until `found` of them had
    failed, and its relative variance.
    """
    rate = (found - 1) / (tried - 1)  # this is unbiased
    return rate, max(1 - rate, 1 / found) / found


def _combine(
    log: np.ndarray, size: int, tried: int, one_more: np.ndarray
) -> tuple[np.ndarray, ...]:
    """LER at every scale and its relative standard error; how much one more of the first lists
    could add if it needs few faults; and how much could be missing if there are families beyond the
    largest one that was met, as with a long upper tail: twice the distance of that one from the
    mean.
    """
    found, most = len(log) * size, np.maximum(log.max(axis=0), -1e300)
    ratio = np.exp(log - most)
    mean, (first, variance) = np.maximum(ratio.mean(axis=0), 1e-300), _first_rate(found, tried)
    error = np.sqrt((ratio.std(axis=0, ddof=1) / mean) ** 2 / len(log) + variance)
    gain = np.exp(most) * mean
    return (
        first * gain,
        error,
        one_more / np.maximum(gain, 1e-300) / found,
        2 * (ratio.max(axis=0) / mean - 1) / len(log),
    )


def _check(
    ler: float, log: np.ndarray, few: np.ndarray, size: int, tried: int, exact: np.ndarray
) -> None:
    """Compares the probabilities that a shot at the last scale has 0, 1, ... events and fails with
    the exact values.
    """
    ratio, families, found = np.exp(log - log.max()), len(log), len(log) * size
    part = ler * ratio[:, None] * few / ratio.mean()
    mean, spread = part.mean(axis=0), part.std(axis=0, ddof=1) / np.sqrt(families)
    # few families can agree by chance: the limit below is five errors
    spread *= max(1.0, -stdtrit(families - 1, 1e-5) / 5)
    error, more = (
        np.hypot(spread, mean * np.sqrt(_first_rate(found, tried)[1])),
        np.full(len(exact), ler / found),
    )
    if (n := contradiction(*(np.append(0.0, x) for x in (mean, error, more, exact)))) is not None:
        raise ValueError(
            "splitting misses failures or finds impossible ones: at the lowest noise, shots with "
            f"{n - 1} fault events fail with probability {mean[n - 1]:.2e}, "
            f"and the exact value is {exact[n - 1]:.2e}. Use `ladder` or `stratified`"
        )
