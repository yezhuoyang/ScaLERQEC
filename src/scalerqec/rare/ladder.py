"""The ladder: failure probabilities of ever shorter lists of fault events, by one unbiased downward
sweep.

Let F(n) be the set of failing lists of n events, and f(n) its probability for independent events.
Delete a random entry of a list, or insert a fresh event at a random place: these two moves are the
reverse of each other. So if x is a random member of F(n), and x' is x with one random entry
deleted,

    E[ 1 / a(x') if x' still fails, else 0 ] = f(n - 1) / f(n),      a(x') = P(x' fails after a random insertion),

and with these weights the x' are distributed like F(n - 1). The number of random insertions into x'
that are tried until one fails has the mean 1 / a(x'), so it serves as the weight and a(x') need not
be known. The same holds when k entries are deleted and k are inserted.

A sweep starts with independent members of F(top), where failures are frequent enough to be found
directly. At every length it changes one entry of each list at random (and keeps the change if the
list still fails), then deletes, weighs and resamples. The product of the mean weights is an
unbiased estimate of f(n) / f(top) for every n, for any number of lists, and however slowly the
lists forget where they came from. Separate "islands" of lists give independent estimates, hence the
errors.

With post-selection, few of the failing lists are only one event away from another one that is kept
as well, and a sweep through such lists alone would lose its way. So "to fail" means here that the
decoder is wrong about the list, kept or not, and the sweep measures at every length how many of its
lists are kept.

One assumption remains: from every failing list some insertion must lead to another failing list.
Lists for which this is wrong are never seen. An unusual decoder can cause that. The start of a run
tests for it, and at the end direct sampling must confirm the strata where it can.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace

import numpy as np
from scipy.special import betainc, betaincc

from .classes import by_classes, far_rarer, needed
from .estimate import Estimate, Spectrum, Stratum, gamma_interval, poisson_top, poisson_weights
from .experiment import Experiment, tells_doubts
from .strata import (
    NEGLIGIBLE,
    Run,
    TooFewShots,
    TooLittleTime,
    contradiction,
    imprecise,
    missing,
    not_too_many,
    random_from,
    sampled_strata,
    shrunk,
)
from .stratified import stratified

# start where at least this fraction of the lists fails: with 0.05 the errors were 1.3 to 1.5 times
# as large in the same time, for surface, color and
EASY = 0.015
# bicycle codes, and with 0.005 on average the same
ISLANDS = 16  # at least: fewer of them do not tell how much they differ
USUAL = 1_000_000  # judged lists, if nothing else is said
# the lengths between two steps are measured with a fourth of the lists, or with a 32nd if they do
# not matter for the wanted scales
MANY, FEW = 4, 32
ROUNDS = 4  # of additional islands, at most, if a precision is asked for and not reached
# the relative error at the scales `rough` because of the longest lists: that of 200 failures
ROUGH = 0.07
# a small set of faults that fails alone does so in at least every second longer list that contains
# it (52 to 73 % for surface and repetition codes, d = 5 to 17)
ALONE = 2.0
# At least this share of the lists should survive a step, or it is made shorter. With steps of a
# seventh of the length, 25 to 50 % survive in surface codes, but only 0.1 % in a repetition code
# with d = 51: its islands died out before they came to the lengths that matter.
SURVIVE = 0.2
# share of the logical error rate that longer lists may have if most of their lengths are measured
# with few lists
BETWEEN = 1e-4


@tells_doubts
@by_classes
def ladder(
    experiment: Experiment,
    *,
    shots: int | None = None,
    seconds: float | None = None,
    rel_err: float | None = None,
    scales: Sequence[float] = (1.0,),
    rough: Sequence[float] = (),
    seed: int = 0,
) -> Estimate:
    """Logical error rates at all noise scales up to max(scales), from one run.

    It ends after about `shots` judged lists, after `seconds`, or when the relative standard error
    is expected to be `rel_err` at all `scales`, whichever is first (default: 1,000,000 lists). The
    result is reported for the first of the `scales`; `Estimate.at(scale)` gives the others. At the
    scales `rough` the result can be less precise: usually these are larger ones, where failures are
    frequent enough to be counted for a comparison. The run takes hardly any longer because of them:
    the numbers of faults that matter only there are measured with few lists.

    A few paths often carry much of the result. A run that ends as soon as a rough `rel_err` is
    reached (0.3, say) may not have met them yet, so its value is more often too low than too high.
    The interval allows for this.

    f(1), and f(2) and so on if that is cheap, are computed exactly by trying all faults, and strata
    that matching provably corrects are zero. A tenth of the work goes into a pilot run that only
    plans the rest.

    Dangerous sets of faults that no list met can cause much of the LER at very low noise. The
    interval allows for them, and `std_err` for one more failing list than were found. If both are
    large there, use `min_weight`, which counts such sets one by one.

    A decoder can be wrong about some faults only as long as no other fault comes along (a table
    with a wrong entry). Then no longer list leads to them. The ladder refuses if this is so for a
    tenth of its first failing lists. Fewer of them go unnoticed: only `exact` and `stratified` can
    tell how much they add.
    """
    start = time.perf_counter()
    if experiment.total_rate == 0:  # there are no lists
        return replace(
            stratified(
                experiment, shots=shots, seconds=seconds, scales=(*scales, *rough), seed=seed
            ),
            method="ladder",
        )
    not_too_many(experiment.total_rate, (*scales, *rough))
    if shots is None and seconds is None and rel_err is None:
        shots = USUAL
    deadline = np.inf if seconds is None else start + seconds
    run = Run(experiment, seed, seconds)
    top, easy = _find_top(run, 0.4 * (seconds or np.inf))
    # lists that the time allows, roughly
    possible = np.inf if seconds is None else run.speed * experiment.workers * seconds
    budget = min(np.inf if shots is None else shots, possible)
    exact = run.known(min(0.1 * budget, max(50_000, 2 * run.speed)), 0.1 * (seconds or np.inf))

    # The pilot measures what a list costs, which lengths matter, how long the steps can be, and how
    # much the islands differ.
    usual = len(list(_lengths(top)))
    fewest = _fewest(usual)
    size = max(1, fewest // ISLANDS)
    lists = np.clip(
        0.1 * budget * _share(top, easy),
        ISLANDS,
        max(16 * ISLANDS, 0.05 * _spread(usual) / rel_err**2 if rel_err else 0),
    )
    first = int(np.clip(lists / size, ISLANDS // 2, 2 * ISLANDS))
    pilot, size = _Sweeps(run, top, easy, scales, rough, learn=True), int(lists / first)
    # Results depend on the number of jobs. So this depends on the number of processes only if they
    # are up to the clock anyway.
    jobs = 8 if seconds is None else 2 * experiment.workers
    part, before = -(-first // (jobs // 2)), time.perf_counter() - start
    try:
        pilot.run(
            [(min(part, first - i), size) for i in range(0, first, part)], 0.3 * (seconds or np.inf)
        )
    except TooLittleTime as error:  # where failures need rare faults, most insertions are in vain
        raise TooLittleTime(
            "the ladder",
            before + error.seconds * (1 + 1.2 * fewest / part / size / experiment.workers),
            "`monte_carlo` or `stratified`",
        ) from None
    main = _Sweeps(run, top, easy, scales, rough, pilot.matter(exact), pilot.survival())
    spread, fewest = _spread(len(main.steps)), _fewest(len(main.steps))
    cost, each = pilot.per_list(main.between)
    # Longer lists than `top` are simply sampled. This deserves so many times the work of the
    # sweeps, and adds so many times their variance.
    beyond, now = pilot.beyond(exact, cost), time.perf_counter()
    lists, end = (
        np.inf,
        deadline
        - max(
            0.1 * (seconds or 0), 0 if seconds is None else (deadline - now) * beyond / (1 + beyond)
        ),
    )
    if seconds is not None:
        lists = 0.85 * (deadline - now) * experiment.workers / each / (1 + beyond)
        if lists < 0.9 * fewest:
            raise TooLittleTime(
                "the ladder",
                now - start + 1.2 * fewest * each / experiment.workers * (1 + beyond),
                "`monte_carlo` or `stratified`",
            )
    if shots is not None:
        lists = min(lists, 0.9 * (shots - run.shots) / cost / (1 + beyond))
        if lists < 0.5 * fewest:
            raise TooFewShots(
                "the ladder",
                run.shots + 1.1 * fewest * cost * (1 + beyond),
                "`monte_carlo` or `stratified`",
            )
    if rel_err is not None:
        lists = min(lists, pilot.lists_for(rel_err / np.sqrt(1 + beyond), exact, cost, spread))
    # The relative error will be about sqrt(spread / lists). One island more must not add as much as
    # that, so there are six times as many as its inverse.
    lists = max(lists, fewest)
    islands = int(np.clip(6 * np.sqrt(lists / spread), ISLANDS, lists))
    size = max(1, int(lists / islands))
    most = min(max(ISLANDS // 4, islands // 16), -(-islands // jobs))  # islands per job
    together = int(
        np.clip(
            min(
                experiment.decoder.batch // 40, np.inf if seconds is None else 0.05 * seconds / each
            )
            / size,
            1,
            most,
        )
    )

    def work(islands: float, least: int) -> Iterator[tuple[int, int]]:
        """If only the time is limited, all of it is used."""
        # until the next job is done, there may be another one before it
        done, ahead = 0, together * size * each * (1 if experiment.workers == 1 else 2)
        while (done < islands or shots is None and rel_err is None) and (
            done < least or time.perf_counter() + ahead < end
        ):
            yield together, size
            done += together

    main.run(work(islands, ISLANDS))
    # the small islands of the pilot may have promised too much
    for _ in range(0 if rel_err is None else ROUNDS):
        more = main.missing(rel_err / np.sqrt(1 + beyond), exact) * len(main.ratios)
        if shots is not None:
            more = min(more, 0.9 * (shots - run.shots) / cost / (1 + beyond) / size)
        if more < 1:
            break
        main.run(work(more, 0))
    result = main.estimate(exact, deadline, beyond, shots, rel_err)
    result.warnings += imprecise(experiment, result, scales, rel_err)
    result.seconds = time.perf_counter() - start
    return result


def _find_top(run: Run, seconds: float, most: int = 1 << 13, few: int = 800) -> tuple[int, float]:
    """The smallest length at which the decoder is wrong about a fraction EASY of the lists, and
    that fraction, roughly: from at most `few` lists of every length that is tried. If failures stay
    rarer than that up to the length `most`: the smallest length at which they are about as frequent
    as they get.
    """
    start, few = time.perf_counter(), min(few, max(200, run.experiment.decoder.batch // 10))
    seen: dict[int, float] = {}

    def needed(n: int, each: float) -> float:
        """About so many seconds are enough for a short run, if a list of n events adds `each` to
        it: the search is allowed 0.4 of the time, and most of the lists are as long as the first
        ones. If failures are still rare, the ladder begins with lists four times as long, say.
        """
        lists = (ISLANDS + _fewest(len(list(_lengths(n))))) / _share(n, EASY)
        return (
            each
            * (1 if max(seen.values(), default=0) >= EASY else 4)
            * max(6 * few / 0.4, 1.3 * (6 * few + lists))
        )

    def f(n: int, shots: int = few) -> float:
        plan, failures, done = np.zeros(n + 1, np.int64), 0, 0
        plan[n] = max(1, shots // 8)
        # until it is clear enough
        while (
            done < shots
            and failures < max(EASY * shots, 1)
            and not (done >= shots / 2 and failures < EASY * shots / 8)
        ):
            failures += run.count(plan, start + seconds, discarded=True)[n]
            done += run.done[n]
            if time.perf_counter() - start > seconds:
                raise TooLittleTime(
                    "the ladder",
                    max(1.5 * seconds / 0.4, needed(n, 1 / run.speed / run.experiment.workers)),
                    "`monte_carlo` or `stratified`",
                )
        seen[n] = failures / max(1, done)
        return seen[n]

    low, high, enough = 0, 1, min(most, random_from(run.experiment))
    while f(high) < EASY:
        low, high = high, 2 * high
        if low >= enough:
            break
    else:
        while high - low > max(1, high // 16):
            middle = (low + high) // 2
            low, high = (middle, high) if f(middle) < EASY else (low, middle)
        return high, seen[high]
    best = min(n for n in seen if seen[n] >= 0.6 * max(seen.values()))
    if f(best, 20 * few) < 0.002:
        raise ValueError(
            "less than 0.2 % of the shots fail, whatever the number of faults: the ladder has no "
            "place to start. Use `stratified`"
        )
    return best, seen[best]


def _lengths(top: int, survival: np.ndarray | None = None) -> Iterator[tuple[int, int]]:
    """(n, k): from lists of n events the sweep goes to n - k.

    Long lists allow longer steps, but SURVIVE of them should still fail afterwards. `survival` [n]
    is the logarithm of the share of the lists of n events that still fail without one of them. It
    is read as late as possible, so it can be filled in on the way.
    """
    n = top
    while n > 0:
        k = max(1, n // 7)
        if survival is not None:
            enough = np.cumsum(survival[n : n - k : -1]) >= np.log(SURVIVE)
            k = max(1, int(np.count_nonzero(enough)))
        yield n, k
        n -= k


def _share(top: int, easy: float) -> float:
    """One list on its way down costs about 1 / _share judged lists: some to find it, and five for
    every step.
    """
    return 1 / (1 / easy + 5 * len(list(_lengths(top))))


def _spread(steps: int) -> float:
    """The lists of an island drift apart on their way: with m lists, the relative variance of an
    island is about exp(spread / m) - 1, and small islands miss the few paths that carry everything.
    This rough formula was compared with repetition codes (distances from 9 to 51), surface codes
    (5 to 13) and a bicycle code: the spread was 0.2 to 0.6 times as large at the usual noise, 0.5
    to 3 times at a tenth of it, and 1 to 8 times at a hundredth. In a small color code it was 1, 8
    and 23 times as large.
    """
    return steps**2 / 10


def _fewest(steps: int) -> int:
    """So many lists are needed for a result with an error bar: ISLANDS islands that are large
    enough.
    """
    return ISLANDS * max(1, round(_spread(steps) / 2.5))


class _Sweeps:
    """Runs sweeps and combines them."""

    def __init__(
        self,
        run: Run,
        top: int,
        easy: float,
        scales: Sequence[float],
        rough: Sequence[float] = (),
        dense: int | None = None,
        survival: np.ndarray | None = None,
        learn: bool = False,
    ):
        """Above the length `dense` (default: the top), those lengths at which the sweeps do not
        stop are measured with a few lists only. `survival` tells how long the steps can be, see
        `_lengths`. To `learn` it, every job changes its steps while it goes down. The estimates are
        unbiased only if the steps are known beforehand.
        """
        self.books, self.top, self.easy, self.scales, self.rough = run, top, easy, scales, rough
        # the share of these faults
        self.rare = (
            float(run.experiment.rates[far_rarer(run.experiment)].sum()) / run.experiment.total_rate
        )
        self.weights = np.array(
            [poisson_weights(s * run.experiment.total_rate, top) for s in scales]
        )
        self.dense = top if dense is None else dense
        self.given, self.learn, self.steps = survival, learn, list(_lengths(top, survival))
        # these lengths
        self.between = [n - j for n, k in self.steps if n - k >= self.dense for j in range(1, k)]
        self.found = self.tried = self.judged = 0
        self.fewest_faults = 1 << 30  # of all failures that were met
        self.seconds, self.counts = 0.0, np.zeros((9, top + 1))
        self.ratios = self.wrong = np.zeros((0, top + 1))

    def run(self, jobs, limit: float = np.inf) -> None:
        """More sweeps.

        Every job is (number of islands, lists per island). Raises TooLittleTime if one takes more
        than `limit` seconds.
        """
        books, wrong, kept = self.books, [self.wrong], [self.ratios]
        stage, books.stage = books.stage, books.stage + 1
        work = (
            (
                (books.seed, stage, j),
                self.top,
                self.easy,
                self.dense,
                *job,
                limit,
                not books.proved,
                self.given,
                self.learn,
            )
            for j, job in enumerate(jobs)
        )
        for (
            ratios,
            good,
            found,
            tried,
            counts,
            shots,
            decodes,
            seconds,
            fewest,
        ) in books.experiment.map(_sweep, work):
            wrong.append(ratios)
            kept.append(good)
            self.found += found
            self.tried += tried
            self.counts += counts
            self.judged += shots
            self.seconds += seconds
            self.fewest_faults = min(self.fewest_faults, fewest)
            books.shots += shots
            books.decodes += decodes
        self.ratios, self.wrong = np.concatenate(kept), np.concatenate(wrong)
        # The number of lists tried until `found` of them had failed: this estimate is unbiased.
        self.f_top = (self.found - 1) / (self.tried - 1) if self.tried > 1 else 1.0

    def survival(self) -> np.ndarray:
        """The logarithms of the shares of the lists of n events that still fail without one of
        them, for `_lengths`. Where no list came, only the shortest step is safe.
        """
        lists, logs = self.counts[[5, 8]]
        return np.divide(logs, lists, out=np.full(self.top + 1, -np.inf), where=lists > 0)

    def matter(self, exact: np.ndarray) -> int:
        """Longer lists than this have hardly any share (BETWEEN) of the logical error rates."""
        f = self.spectrum(exact)[0]
        f[: len(exact)] = exact[: len(f)]
        share = np.cumsum((self.weights * f)[:, ::-1], axis=1)[:, ::-1]  # of n and all longer lists
        if share[:, 0].min() < 1e-290:  # no list has reached the lengths that matter
            return self.top
        return int(np.flatnonzero((share > BETWEEN * share[:, :1]).any(axis=0))[-1])

    def spectrum(self, exact: np.ndarray, corrected: bool = True) -> tuple[np.ndarray, ...]:
        """f(n) for n = 0 ... top as the sweeps measured it, its covariance matrix, what one more
        failure adds, and what one more of the first lists adds to all f(n) at once: a list of a
        kind that must be expected, and of one that is only possible.

        The sweeps also measure strata that are known exactly. If the last one of these comes out
        wrong, the lists that led to it, slightly longer ones, were not typical either. So f(n) is
        `corrected` in proportion, with the factor of a linear regression over the islands. A
        deviation of z standard errors also shows that the islands differ more than they seem to:
        the errors grow with z as those of every regression.
        """
        f, m, islands = self.f_top * self.ratios.mean(axis=0), self.top + 1, len(self.ratios)
        cov = (
            self.f_top**2 * np.cov(self.ratios.T).reshape(m, m) / islands
            + np.outer(f, f) * max(1 - self.f_top, 1 / self.found) / self.found
        )
        last = min(len(exact), m) - 1
        if corrected and islands > 2 and last >= 0 and exact[last] > 0 and cov[last, last] > 0:
            off, slope = f[last] - exact[last], np.clip(cov[last] / cov[last, last], 0, f / f[last])
            grow = (islands - 1 + off**2 / cov[last, last]) / (islands - 2)
            cov = grow * (
                cov
                - np.outer(slope, cov[last])
                - np.outer(cov[last], slope)
                + np.outer(slope, slope) * cov[last, last]
            )
            f = f - slope * off
        more, first, hidden = self._one_more(f, np.diag(cov), exact)
        return f, cov, np.maximum(more, first), first, hidden

    def joined(self, exact: np.ndarray) -> Spectrum:
        """What the sweeps measured, together with what is known exactly."""
        f, cov, more, first, hidden = self.spectrum(exact)
        known, islands = min(len(exact), self.top + 1), self.f_top / len(self.ratios) * self.ratios
        f[:known] = exact[:known]
        for errors in (more, first, hidden, cov, cov.T, islands.T):
            errors[:known] = 0
        return Spectrum(
            self.books.experiment.total_rate,
            f,
            cov,
            more,
            max(1, len(self.ratios) - 2),
            islands,
            first,
            hidden,
            self.fewest(exact)[0],
        )

    def variance(self, weights: np.ndarray, cov: np.ndarray) -> np.ndarray:
        """The relative variance that a single list would give, if the `weights` of the strata at
        every scale are in units of the logical error rate.
        """
        islands = len(self.ratios)
        # variance of the logarithm of an island
        scatter = np.log1p(np.einsum("si,ij,sj->s", weights, cov, weights) * islands)
        # Among few islands there are often none of the largest ones, and they seem to differ too
        # little. For normal logarithms, this makes up for most of it.
        return (
            self.found / islands * scatter / np.maximum(1 - scatter / (np.log(islands) + 0.7), 0.1)
        )

    def longer(self, spectrum: Spectrum, scales: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
        """The strata beyond `top`: their weights at all `scales`, in units of the logical error
        rates, and what every one of them needs: if shots are shared in proportion to it, the square
        of the sum is the relative variance that a single one would give, or a little more.
        """
        top, f = self.top, spectrum.f
        below = [spectrum.total(s) for s in scales]
        ler = np.maximum([value + EASY * unknown for value, _, _, unknown in below], 1e-300)
        longest = max(
            top,
            *(
                poisson_top(s * spectrum.total_rate, NEGLIGIBLE * value)
                for s, value in zip(scales, ler)
            ),
        )
        matter = np.array(
            [
                poisson_weights(s * spectrum.total_rate, longest) / value
                for s, value in zip(scales, ler)
            ]
        )
        matter[:, : top + 1] = 0
        # from one length to the next, and less among longer lists
        grows = min(f[top] / f[top - 1], 1e3) if top and f[top - 1] > 0 else 1e3
        often = np.minimum(
            0.5,
            self.f_top
            * np.exp(np.minimum((np.arange(longest + 1) - top) * np.log(max(grows, 1.0)), 700)),
        )
        return matter, matter[: len(self.scales)].max(axis=0) * np.sqrt(often * (1 - often))

    def beyond(self, exact: np.ndarray, cost: float) -> float:
        """How much work the longer lists deserve, in units of that for the sweeps, if one list of
        these costs `cost` shots: with this the variance is smallest. The variances have the same
        ratio.
        """
        spectrum = self.joined(exact)
        ler = self.weights @ spectrum.f
        if ler.min() < 1e-290:  # no list has reached the lengths that matter
            return 0.0
        own = self.variance(self.weights / ler[:, None], spectrum.cov).max()
        return float(
            min(self.longer(spectrum, self.scales)[1].sum() / np.sqrt(max(own * cost, 1e-300)), 9)
        )

    def per_list(self, between: Sequence[int]) -> tuple[float, float]:
        """How many lists are judged for one on its way down, and how many seconds that takes, if
        the lengths `between` are measured with few lists. In a short run many islands die out on
        the way, so this is counted for those that are left.
        """
        judged, seconds, lists = self.counts[3:6]
        steps = np.divide(self.counts[3:5], lists, out=np.zeros((2, self.top + 1)), where=lists > 0)
        steps[:, between] *= MANY / FEW
        cost, each = (
            steps.sum(axis=1)
            + np.array([self.judged - judged.sum(), self.seconds - seconds.sum()]) / self.found
        )
        return float(cost), float(each)

    def lists_for(self, rel_err: float, exact: np.ndarray, cost: float, spread: float) -> float:
        """How many lists give this relative standard error at all scales, as far as lists up to
        `top` matter. To exclude rare kinds of failure can take very long. No more than ten times
        what the statistical error needs, or the usual length of a run, is spent on it. For one list
        on its way down, `cost` lists are judged. `spread` belongs to the steps of the main run.
        """
        f, cov, *_ = self.spectrum(exact)
        (more, first, _), known = (
            self._one_more(f, np.zeros(len(f)), exact),
            min(len(exact), len(f)),
        )
        f[:known], more[:known], first[:known], cov[:known], cov[:, :known] = (
            exact[:known],
            0,
            0,
            0,
            0,
        )
        ler = self.weights @ f
        if ler.min() < 1e-290:  # no list has reached the lengths that matter
            return USUAL / cost
        # With x lists the variance is a / x. One of 6 sqrt(x / spread) islands adds b sqrt(spread /
        # x) / 6, one more list b a / x, and one more of the first lists c / x, see `_one_more`.
        weights = self.weights / ler[:, None]
        a = self.variance(weights, cov)
        # they can be too large for their squares
        b, c = (
            np.minimum(x, 1e9)
            for x in ((weights * more).max(axis=1) * len(self.ratios), weights @ first * self.found)
        )
        x = np.geomspace(1, 1e12, 1000)[:, None]
        one = np.maximum(b * (np.sqrt(spread / x) / 6 + a / x), c / x)
        # a little more than is needed, because this is a forecast
        enough = x[np.argmax(a / x + one**2 < 0.8 * rel_err**2, axis=0), 0]
        return float(np.minimum(enough, np.maximum(10 * a / rel_err**2, USUAL / cost)).max())

    def missing(self, rel_err: float, exact: np.ndarray) -> float:
        """How many more islands give this relative standard error, in units of those that there
        are.
        """
        spectrum = self.joined(exact)
        value, variance, more = np.array(
            [spectrum.total(s, spectrum.unit(s))[:3] for s in self.scales]
        ).T
        if value.min() <= 0:  # no list has reached the lengths that matter
            return 1.0
        return missing(np.sqrt(variance) / value, more / value, rel_err)

    def estimate(
        self,
        exact: np.ndarray,
        deadline: float,
        beyond: float = 0.0,
        shots: int | None = None,
        rel_err: float | None = None,
    ) -> Estimate:
        """The result of the sweeps and of longer lists: `shots` lists in all, with those that are
        judged already. See the function `beyond` for this number.
        """
        books, top, total = self.books, self.top, self.books.experiment.total_rate
        f, cov, more, _, hidden = self.spectrum(exact, corrected=False)
        self._check(f, np.sqrt(np.diag(cov)), np.maximum(more, hidden), exact, deadline)
        spectrum = self.joined(exact)
        f, cov, more, islands, first, hidden = (
            spectrum.f,
            spectrum.cov,
            spectrum.more,
            spectrum.groups,
            spectrum.joint,
            spectrum.hidden,
        )
        kind = np.where(np.arange(top + 1) < len(exact), "enumerated", "ladder")
        strata = [
            Stratum(
                n,
                float(f[n]),
                *gamma_interval(f[n], cov[n, n], more[n], spectrum.df),
                source=str(kind[n]),
            )
            for n in range(top + 1)
            if n not in self.between
        ]

        # Longer lists fail so often that they are simply sampled.
        scales, wanted = (*self.scales, *self.rough), len(self.scales)
        matter, need = self.longer(spectrum, scales)
        longest, error = (
            len(need) - 1,
            min(
                np.sqrt(variance) / max(value, 1e-300)
                for value, variance, *_ in map(spectrum.total, self.scales)
            ),
        )
        limit = np.inf if shots is None else max(2000, shots - books.shots)
        if deadline < np.inf:
            limit = min(
                limit,
                max(200, books.speed * books.experiment.workers * (deadline - time.perf_counter())),
            )
        elif shots is None:  # only a precision is asked for
            limit = max(2000, max(0.5, beyond) * books.shots)
        # variance
        enough = max(
            max(0.1, beyond) * error**2,
            0.8 * max(0.1, beyond / (1 + beyond)) * (rel_err or 0) ** 2,
            1e-12,
        )
        plan = np.zeros(longest + 1)
        # one more failure should add less than a third of the error
        if matter[:wanted].sum() > NEGLIGIBLE:
            plan = np.maximum(
                need.sum() / enough * need, 3 / max(error, 1e-3) * matter[:wanted].max(axis=0)
            )
            plan = np.ceil(
                plan * (limit / plan.sum() if rel_err is None else min(1.0, limit / plan.sum()))
            )
        # as many as Monte Carlo would need
        plan = np.maximum(plan, np.ceil(matter[wanted:].max(axis=0, initial=0) / ROUGH**2)).astype(
            np.int64
        )
        if plan.any():
            k = books.count(plan, deadline)
            above, sampled = sampled_strata(total, k, books.done)
            f = np.append(f, above.f[top + 1 :])
            cov = np.pad(cov, (0, longest - top)) + np.diag(
                np.where(np.arange(longest + 1) > top, np.diag(above.cov), 0)
            )
            first, hidden = (np.append(x, np.zeros(longest - top)) for x in (first, hidden))
            spectrum = Spectrum(
                total,
                f,
                cov,
                np.append(more, above.more[top + 1 :]),
                spectrum.df,
                islands,
                first,
                hidden,
                spectrum.met,
            )
            strata += sampled
        details = {"top": top, "islands": len(self.ratios), "lists": self.found}
        return books.finish(spectrum, strata, [], scales, "ladder", details)

    def _one_more(
        self, f: np.ndarray, variance: np.ndarray, exact: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """What could have been added to f(n) by one more failing list, or by one more island with a
        rare kind of failure; and by one more of the `found` first lists: if it needs as few faults
        as must be expected, and if it needs even fewer, see `Run.fewest`. f(n) counts the lists
        that are kept, and `wrong` below all of them: a kind that was not met may be kept always.

        An estimate f with variance v is worth K = f^2 / v counted failures, and v / f is what one
        more adds. That is not enough for a kind of failure that no island met, or a single one by
        chance. The short lists of an island descend from one or two of its first ones, so nearly
        all of them show this kind, or none. If one island more had met it, f(n + 1) would be larger
        by f(n + 1) / islands. How much this adds to f(n) depends on the number m of faults that
        this kind needs: n + 1 - m of the n + 1 possible deletions leave the list failing, and an
        insertion does so with probability a, hence the factor (n + 1 - m) / ((n + 1) a). It is
        largest for the `smallest` m that is possible, because shorter lists are known never to
        fail.

        A kind that one island missed further up is not allowed for at n, because the lists change
        on their way down, and with the usual noise they do meet what matters at n. But if failures
        need faults that are far rarer than the others, see `need_rare`, they may never do. Then
        what one island adds is carried down to all shorter lists. This is more than is missing in
        most cases.

        But a kind of failure can be so rare among the longest lists that not one of the first ones
        shows it. Then all islands miss it, and if it needs fewer faults than the others, its share
        grows from length to length until it decides. So what one more of the first lists would have
        added is carried down to all shorter ones, with the same factors. Only the product of the 1
        / a is at most ALONE, here and for the islands: it is large if many chains of faults are
        only just long enough to fail, but this kind needs few faults, and with others it fails
        nearly as often as alone.

        On its way a list finds failures with fewer faults, but hardly those that need several rare
        ones. So where failures `need_rare` faults, the smallest ones that nothing excludes must be
        expected.
        """
        wrong = self.f_top * self.wrong.mean(axis=0)
        rare = self.need_rare()
        needs = np.array(self.fewest(exact))
        # the few lists of these lengths have no shorter ones that descend from them
        aside = np.isin(np.arange(self.top + 1), self.between)
        children, survivors, trials = np.where(aside, 0, self.counts[:3])
        more, first = (
            np.tile(np.divide(variance, f, out=np.zeros(len(f)), where=f > 0), (2, 1)),
            np.full((2, len(f)), self.f_top / self.found),
        )
        island, a, one, grown = np.zeros(2), 1.0, np.full(2, self.f_top / self.found), 1.0
        # what one island more would have added at every length so far, and the products of the 1 /
        # a from there
        islands, factors = np.zeros((0, 2)), np.zeros(0)
        for n in range(self.top, -1, -1):
            if n < self.top:
                a = survivors[n] / trials[n] if trials[n] else a
                left = np.maximum(n + 1 - needs, 0) / (n + 1)
                island, one, grown = island * left / a, one * left, min(grown / a, ALONE)
                first[:, n] = np.minimum(one * grown, 1.0)
                islands, factors = islands * left, np.minimum(factors / a, ALONE)
                if rare[n]:
                    island = np.maximum(
                        island, (islands * factors[:, None]).max(axis=0, initial=0.0)
                    )
                # not all deletions were tried if the lists are long
                if wrong[n] == 0 and children[n]:
                    island = np.where(
                        n >= needs, np.maximum(island, wrong[n + 1] / (a * children[n])), island
                    )
                island = np.minimum(island, 1.0)  # f(n) is a probability
            seen, more[:, n] = more[0, n], np.maximum(more[:, n], island)
            if wrong[n] > 0:
                island = np.full(2, (0.0 if aside[n] else seen) + wrong[n] / len(self.ratios))
                if self.rare:
                    islands, factors = np.vstack([islands, island]), np.append(factors, 1.0)
        hidden = (
            np.where(np.arange(len(f)) < needs[0], np.maximum(first[1], more[1]), first[1])
            if needs[1] < needs[0]
            else np.zeros(len(f))
        )
        return (
            np.where(rare, more[1], more[0]),
            np.where(rare, first[1], first[0]),
            np.where(rare, 0.0, hidden),
        )

    def fewest(self, exact: np.ndarray) -> tuple[int, int]:
        """How few faults a kind of failure that was not met may need, see `Run.fewest`."""
        return self.books.fewest(
            exact, min(self.fewest_faults, int(np.argmax((self.wrong > 0).any(axis=0))))
        )

    def need_rare(self) -> np.ndarray:
        """At which lengths failures need faults that are far rarer than the others.

        This is counted where the sweeps stop. The lengths in between, and those that no list
        reached, are like the next longer one.
        """
        answer = np.zeros(self.top + 1, bool)
        if self.rare:
            without, lists = self.counts[6:8]
            met = np.flatnonzero(lists)
            answer[met] = [needed(lists[n], without[n], (1 - self.rare) ** n) for n in met]
            answer = answer[met[np.searchsorted(met, np.arange(self.top + 1))]]
        return answer

    def _check(
        self, f: np.ndarray, error: np.ndarray, more: np.ndarray, exact: np.ndarray, deadline: float
    ) -> None:
        """Compares the sweeps with what is known without them: exact strata, and a twentieth of the
        shots spent on direct sampling of all others. Failing lists that the sweeps cannot reach are
        found out here.
        """
        # what the sweeps still allow
        low, high = np.maximum(f - 5 * error - 12 * more, 0), f + 5 * error + 12 * more

        def refuse(n: int, how: str, value: float) -> None:
            raise ValueError(
                f"the ladder misses failures or finds impossible ones: for {n} fault events it "
                f"gives f = {f[n]:.2e}, and {how} {value:.2e}. Use `stratified`"
            )

        if (n := contradiction(f, error, more, exact)) is not None:
            refuse(n, "the exact value is", exact[n])
        unknown = np.arange(self.top) >= len(exact)
        unknown[self.between] = False
        if unknown.any():
            plan = np.where(unknown, int(np.ceil(0.05 * self.books.shots / unknown.sum())), 0)
            failures = self.books.count(plan, deadline)
            for n in np.flatnonzero(self.books.done):
                k, m = int(failures[n]), int(self.books.done[n])
                self.fewest_faults = min(self.fewest_faults, n) if k else self.fewest_faults
                if (
                    k > high[n] * m
                    and betainc(k, m - k + 1, high[n]) < 1e-5
                    or k < low[n] * m
                    and betaincc(k + 1, m - k, low[n]) < 1e-5
                ):
                    refuse(n, "direct sampling gives", k / m)


def _sweep(
    experiment: Experiment,
    seed: tuple,
    top: int,
    easy: float,
    dense: int,
    islands: int,
    size: int,
    limit: float = np.inf,
    shrink: bool = False,
    survival: np.ndarray | None = None,
    learn: bool = False,
) -> tuple:
    """f(n) / f(top) for n = 0 ... top from every island, and the part of it that belongs to kept
    lists; how many failing lists of length `top` were found among how many; for every n the numbers
    of lists tested after a deletion, of those that failed, and of insertions into them, then how
    many lists were judged and seconds spent on the step from n to the next length (or on n itself
    if it lies in between), with how many lists it began, how many of them had no fault that is far
    rarer than the others, how many lists stopped there, and the logarithm of the share of them that
    survive one deletion, summed over the lists; judged lists, decodes and seconds; and, if it is
    asked to `shrink` the shortest failing lists, how few faults are enough for one of them. `easy`
    is a guess of f(top). For `survival` see `_lengths`; to `learn` it means to take what every step
    shows for the next one. After `limit` seconds the sweep gives up, and the TooLittleTime says how
    long all of it would take.
    """
    rng, began = np.random.default_rng([*seed, 0x1ADD]), time.perf_counter()
    survival = np.zeros(top + 1) if survival is None else survival.copy()
    # `behind`: the sum of the lengths at which it has been, a step takes about as long as its lists
    # are
    before, judged, behind, at = experiment.decoder.decoded, 0, 0, top

    def judge(lists: np.ndarray, seeds: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
        """Which lists fail, and which are kept."""
        nonlocal judged
        judged += len(lists)
        wrong, alarms = experiment.judge(
            lists.ravel(), np.full(len(lists), lists.shape[1], np.uint32), seeds
        )
        return wrong, alarms == 0

    def fails(lists: np.ndarray, seeds: np.ndarray | None) -> np.ndarray:
        return judge(lists, seeds)[0]

    def weigh(lists: np.ndarray, seeds: np.ndarray | None, k: int) -> tuple[np.ndarray, np.ndarray]:
        """0 if a list does not fail, else how often k insertions were tried until it still failed.

        And which lists are kept.
        """
        n = lists.shape[1]
        weight = np.zeros(len(lists))
        wrong, kept = judge(lists, seeds)
        todo = np.flatnonzero(wrong)
        counts[0, n] += len(lists)
        counts[1, n] += len(todo)
        while len(todo):
            if (now := time.perf_counter()) - began > limit:
                ahead = sum(length for length, _ in _lengths(at, survival))
                raise TooLittleTime(
                    "this sweep",
                    ready - began + (now - ready) * (behind + ahead) / (behind + at / 2),
                )
            longer = lists[todo]
            for _ in range(k):
                longer = _insert(experiment, rng, longer)
            weight[todo] += 1
            counts[2, n] += len(todo)
            todo = todo[~fails(longer, None if seeds is None else seeds[todo])]
        return weight, kept

    def per_island(weight: np.ndarray, member: np.ndarray) -> np.ndarray:
        return np.bincount(member, weight, islands) / np.bincount(member, minlength=islands).clip(1)

    counts, rare = np.zeros((9, top + 1)), far_rarer(experiment)
    x, s, kept, tried = _start(experiment, rng, top, easy, islands * size, judge)
    island = np.repeat(np.arange(islands), size)
    ratios, good = np.zeros((islands, top + 1)), np.zeros((islands, top + 1))
    ratios[:, top], good[:, top] = 1, per_island(kept, island)
    children, ready = 2, time.perf_counter()
    for n, k in _lengths(top, survival):
        begin, at = (judged, time.perf_counter()), n
        y = _replace(experiment, rng, x)
        x = np.where(fails(y, s)[:, None], y, x)
        if s is not None:  # the outcome depends on a seed, too: try a new one
            t = _seeds(experiment, rng, len(s))
            s = np.where(fails(x, t), t, s)
        for j in range(1, k):  # the lengths in between, with some lists of every island
            few, mark = (
                max(1, size // (MANY if n - k < dense else FEW)),
                (judged, time.perf_counter()),
            )
            some = (
                (rng.integers(size) + np.arange(few) * (size // few)) % size
                + np.arange(0, len(x), size)[:, None]
            ).ravel()
            weight, kept = weigh(_delete(rng, x[some], j, 1), None if s is None else s[some], j)
            ratios[:, n - j] = ratios[:, n] * per_island(weight, island[some])
            good[:, n - j] = ratios[:, n] * per_island(weight * kept, island[some])
            counts[3:6, n - j] = judged - mark[0], time.perf_counter() - mark[1], len(x)
        children = min(n, children)
        y, member = _delete(rng, x, k, children), np.repeat(island, children)
        t = None if s is None else np.repeat(s, children)
        weight, kept = weigh(y, t, k)
        ratios[:, n - k] = ratios[:, n] * per_island(weight, member)
        good[:, n - k] = ratios[:, n] * per_island(weight * kept, member)
        counts[3:6, n] += np.array(
            [judged - begin[0], time.perf_counter() - begin[1], len(x)]
        ) - np.append(counts[3:5, n - k + 1 : n].sum(axis=1), 0)
        if rare.any():
            counts[6, n] = np.count_nonzero(~rare[x].any(axis=1))
        survivors, behind = np.count_nonzero(weight), behind + n
        share = np.log(max(float(survivors), 0.5) / len(weight)) / k
        counts[7, n] = len(x)
        counts[8, n - k + 1 : n + 1] = len(x) * share
        if learn:
            survival[: n - k + 1] = share
        if not survivors:
            break
        # about one survivor per list at the next length
        children = max(2, -(-len(weight) // survivors))
        pick = resample(rng, weight, member, islands, size)
        x, island, s = y[pick], member[pick], None if t is None else t[pick]
    fewest = 1 << 30
    if shrink:
        last = np.unique(island, return_index=True)[1]  # a list of every island that got so far
        fewest, more = shrunk(
            lambda *lists: experiment.judge(*lists)[0], x[last], None if s is None else s[last]
        )
        judged += more
    return (
        ratios,
        good,
        islands * size,
        tried,
        counts,
        judged,
        experiment.decoder.decoded - before,
        time.perf_counter() - began,
        fewest,
    )


def _start(
    experiment: Experiment,
    rng: np.random.Generator,
    top: int,
    easy: float,
    size: int,
    judge: Callable,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, int]:
    """`size` independent failing lists of length `top`, their seeds, which of them are kept, and
    how many lists were drawn for them.
    """
    found, tried, lists, seeds, kept = 0, 0, [], [], []
    while found < size:
        most = max(16, min(experiment.decoder.batch, 5_000_000 // max(1, top)))  # 20 MB
        x = experiment.draw(rng, (min(int(1.2 * (size - found) / easy) + 10, most), top))
        s = _seeds(experiment, rng, len(x))
        wrong, good = judge(x, s)
        bad = np.flatnonzero(wrong)[: size - found]
        found += len(bad)
        tried += int(bad[-1]) + 1 if found == size else len(x)
        lists.append(x[bad])
        seeds.append(None if s is None else s[bad])
        kept.append(good[bad])
    x, s = np.concatenate(lists), np.concatenate(seeds) if experiment.seeded else None

    # Failing lists that every insertion repairs would be missed at the next lower length.
    some = np.arange(min(len(x), 100))
    alone = some
    for _ in range(40):
        alone = (
            alone[~judge(_insert(experiment, rng, x[alone]), None if s is None else s[alone])[0]]
            if len(alone)
            else alone
        )
    if len(alone) > 0.1 * len(some) and len(alone) > 1:
        raise ValueError(
            f"{len(alone)} of {len(some)} failing lists of {top} faults stop failing with nearly "
            "any additional fault (is there only one "
            "fault?). The ladder would miss such failures. Use `stratified` or `importance`"
        )
    return x, s, np.concatenate(kept), tried


def _seeds(experiment: Experiment, rng: np.random.Generator, size: int) -> np.ndarray | None:
    return rng.integers(0, 2**64, size, np.uint64) if experiment.seeded else None


def resample(
    rng: np.random.Generator, weight: np.ndarray, island: np.ndarray, islands: int, size: int
) -> np.ndarray:
    """In every island that has survivors, `size` indices with expected multiplicities proportional
    to the weights (systematic resampling).
    """
    total = np.bincount(island, weight, islands)
    alive = np.flatnonzero(total)
    offset = np.cumsum(total) - total
    places = offset[alive, None] + total[alive, None] * (
        (np.arange(size) + rng.random((len(alive), 1))) / size
    )
    return np.minimum(
        np.searchsorted(np.cumsum(weight), places.ravel(), side="right"), len(weight) - 1
    )


def _replace(experiment: Experiment, rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """A fresh event at a random place of every list."""
    y = x.copy()
    y[np.arange(len(x)), rng.integers(0, x.shape[1], len(x))] = experiment.draw(rng, len(x))
    return y


def _delete(rng: np.random.Generator, x: np.ndarray, k: int, children: int) -> np.ndarray:
    """From every list, `children` lists without k random entries.

    The last entry takes the place of a deleted one.

    For k = 1 the children of a list miss different entries.
    """
    n = x.shape[1]
    y = np.repeat(x, children, axis=0)
    if k == 1 and children > 1:
        first = np.argsort(rng.random((len(x), n)), axis=1)[:, :children].ravel()
    else:
        first = rng.integers(0, n, len(y))
    rows = np.arange(len(y))
    for i in range(k):
        place = first if i == 0 else rng.integers(0, n - i, len(y))
        y[rows, place] = y[:, n - i - 1]
    return y[:, : n - k]


def _insert(experiment: Experiment, rng: np.random.Generator, x: np.ndarray) -> np.ndarray:
    """A fresh event at a random place; the entry that was there moves to the end.

    The exact reverse of `_delete` with k = 1.
    """
    n, rows = x.shape[1], np.arange(len(x))
    place = rng.integers(0, n + 1, len(x))
    y = np.empty((len(x), n + 1), x.dtype)
    y[:, :n] = x
    y[:, n] = 0  # overwritten below, in the next line or in the one after it
    y[rows, n] = y[rows, place]
    y[rows, place] = experiment.draw(rng, len(x))
    return y
