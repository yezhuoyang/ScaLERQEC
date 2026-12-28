"""The smallest sets of faults that defeat the decoder, and the logical error rate at low noise that
follows from them.

At low noise the logical error rate is decided by the failing sets with the fewest faults (Beverland
et al., arXiv:2511.15177, section 4). For minimum-weight matching, `chains` finds how many faults
are always corrected, and it shows more: every failing shot contains the faults of a closed odd
walk, a *chain*, that is not heavier to the decoder than its own faults. So instead of waiting for
failures, this method builds them. To estimate f(n) = P(failure | n events) it draws a random chain
of m <= n faults, puts n - m ordinary random events around it in random order, and asks the decoder.
A failing shot is searched for its shortest chains. If these have m faults, too, it counts with the
weight

    1 / (g_0 + g_m c r_m (n - m)! / n!) ,

where g_m is the share of the tries that draw chains of m faults, c is the number of chains of m
faults in the shot, and r_m tells how often a try finds a certain chain, divided by the product of
the probabilities of its faults. This is the same for all chains of m faults. A shot that contains a
shorter chain does not count: others stand for it, and the search never has to go on beyond the
shortest chains. A share g_0 of the tries gives ordinary shots. These count whatever chains they
have, which bounds the weights: the estimate is unbiased even if a failing shot contained no chain
at all.

A chain grows fault by fault, and most long ones turn out to be useless before they are finished:
some of their faults could be left out, or the decoder has something better. So those that are still
good go on in several ways. One try can find no chain or many, which are alike; for the error, the
sum over all shots of a try counts as one sample.

So failures are sorted by the number of events n and by the number m of faults in the shortest
chain, and shots around chains of m faults say something about failures of the kind m only. Pilot
runs tell how many tries each n and m needs. Kinds of failing shots that these did not see are not
neglected: the probability of failures changes smoothly with m, and this tells how many to expect.

The longer a chain, the more often shots around it are in vain. For large codes and strong noise,
failures whose shortest chain is long are cheaper to find with ordinary shots. And longer chains
need larger tables, which end some faults above the smallest number that can fail. So for every n
the failures with chains beyond a certain length are left to the ordinary shots, and so are those
with chains of a length that the walks do not find although they should. If all ordinary shots that
can be made are too few to find any, the number to be expected goes into the error, and no time is
spent on them.

The paper draws halves of minimum-weight logical operators from a list and divides by the number of
logical operators that contain the half; chains need no list. The paper counts the smallest failing
sets only. That is not enough in practice: a surface code of distance 7 can have a few failing sets
of 3 faults and millions of 4, and which of them cause most failures depends on the noise. So here
all numbers of faults that matter are treated.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from itertools import chain, cycle
from math import comb, factorial, lgamma
from typing import NamedTuple

import numpy as np
from scipy.special import gammaln

from .. import _engine
from .chains import LONG, TOLERANCE, Block, Chains, Tables, chains_of, publish
from .classes import part_of
from .estimate import (
    Estimate,
    Spectrum,
    Stratum,
    binomial_interval,
    gamma_interval,
    poisson_top,
    poisson_weights,
    sensible,
)
from .experiment import Experiment, tells_doubts
from .strata import NEGLIGIBLE, Run, TooLittleTime, imprecise, longest, not_too_many

ORDINARY = 0.1  # share of ordinary shots among those that are decoded, at least
CHAIN = 0.01  # part of the time for every kind of chain, at least
# part of the shots, or of the time, for pilot runs, and a larger part as long as they cost less
# than this (0.2 s)
PILOT = 0.1, 0.3, 1e5
# tries for every kind and number of events at first: at least, at most, and for all kinds together
FIRST = 4, 16, 500
# what pilot runs find for n events is used for numbers up to about exp(NEAR) times larger or
# smaller, too
NEAR = 0.125
BEYOND = 12  # chains of up to so many faults more than the shortest are built,
LEAST = 3  # but at least of so many more if the time is short
# part of the time that the tables may take, and those without which nothing works
TABLES = 1 / 3, 0.6
MEMORY = 1.5e9  # bytes that they may take
# steps of slack per weight of the most unlikely fault. With more steps fewer chains are drawn in
# vain, but the tables take longer:
FINE = 50, 25
SMALL = 1500  # the first number is for codes with fewer detectors than this
# but for large codes no more than so many for the weight of a whole chain: then a step has 64
# quanta (walks.hpp)
STEPS = 500
# the smallest failing sets are counted one by one if there are no more chains than this
SEARCH = 300_000
# if so many chains of a length should have been found, but no try found any, these are left to the
# ordinary shots
BARREN = 20
UNKNOWN = 1e300  # for the number of chains that a try should find, if none was found
# what one fault more changes in the logarithm of the share of chains that lead to a failure without
# a shorter one: see `_smooth`
SHARE = -1.35, 0.5
# if chains of the last length in the tables cause more than this part of the failures, as far as
# SHARE tells, longer tables are worth more time
MATTER = 1e-3
# so many of the largest results of single tries are kept for every n: they tell what larger ones
# may have been missed
TOPS = 300
# What things cost, in steps of about 0.1 microseconds:
# seconds that a step of `Walks.work` takes. The other steps are only compared with each other
STEP = 2.1e-7
SHOT = 13  # an ordinary shot, for each of its events
EXTEND = 17  # one more fault on a walk
# How walks branch: see `_branched`.
JUDGED = 3  # typical relative variance of what comes out of shots around the same chain
# the fewer walks become chains, the faster their value must fall: this times -log(their part) is a
# good power, up to a limit
POWER = 0.045, 0.45


@tells_doubts
def min_weight(
    experiment: Experiment,
    *,
    shots: int | None = None,
    seconds: float | None = None,
    rel_err: float | None = None,
    scales: Sequence[float] = (1.0,),
    seed: int = 0,
) -> Estimate:
    """The number of faults with which failures begin, and logical error rates from shots built
    around such faults.

    It ends after about `shots` shots, after about `seconds`, or when the relative standard error is
    `rel_err` at all `scales`, whichever is first (default: 200,000 shots; one takes 3 to 30 times
    as long as in the other methods, but is worth far more at low noise). Up to 300,000 of the
    smallest sets of faults, which are tried one by one, may come on top of `shots`. The result is
    reported for the first of the `scales`; `Estimate.at(scale)` gives the others.
    `Estimate.details` contains

      onset               the smallest number of faults for which a failure was found
      never fail below    fewer faults than this never fail, if the decoder returns a lightest correction: found by a
                          search over all sets of faults, and not proved in Lean
      failing sets        how many sets of `onset` faults fail (faults that flip the same detectors count as one)
      failing sets error  relative standard error of this number, 0 if they were counted one by one
      leading term        A, where A * scale**onset is the logical error rate for weak noise and the same decoder
      proven              the older name of "never fail below"

    This needs minimum-weight matching. For other decoders all sets of faults are tried, smallest
    first, and ordinary shots do the rest; a ValueError is raised if there are too many sets before
    the first one fails. For these decoders no theory says what the shots may have missed. So a
    number of faults without a failure makes the interval wider, as in `stratified`, and it can be
    very wide. Large codes need large tables: a ValueError says so if these take
    more than 60 % of `seconds`, or too much memory.
    """
    sensible(scales, shots=shots, seconds=seconds, rel_err=rel_err, seed=seed)
    start = time.perf_counter()
    if shots is None and seconds is None and rel_err is None:
        shots = 200_000
    not_too_many(experiment.total_rate, scales)
    deadline = np.inf if seconds is None else start + seconds
    run, total_rate = Run(experiment, seed, seconds), experiment.total_rate
    run.patience = LONG[0] if seconds is None else int(min(LONG[0], LONG[1] * seconds))
    budget = min(
        1e8 if shots is None else shots, np.inf if seconds is None else run.affordable(seconds)
    )
    exact, counted, kinds = _smallest(run, scales, budget, start, seconds)
    top = longest(total_rate, scales, exact)
    if len(kinds) > 1:  # failures can be far less probable than all that is left out there
        top = max(
            top,
            *(
                poisson_top(s * total_rate, 1e-10 * _worth(kinds, s * total_rate).sum())
                for s in scales
            ),
        )
    exact = exact[: top + 1]
    weights = np.array([poisson_weights(s * total_rate, top) for s in scales])
    known = np.arange(top + 1) < len(exact)
    kinds = _frequent(kinds, np.array(scales) * total_rate)
    pilots = _Pilots(
        run,
        kinds,
        weights,
        np.append(exact, np.zeros(top + 1 - len(exact))),
        known,
        budget,
        rel_err,
        deadline,
    )

    # Final run, independent of the pilots. It takes at least half as long as they did, also if the
    # time is over.
    pilots.deadline = deadline = max(
        deadline, time.perf_counter() + pilots.took / 2 / experiment.workers
    )
    tries, further, goal = pilots.plan()
    share, around = (
        np.divide(
            tries, tries.sum(axis=1, keepdims=True), out=np.zeros(tries.shape), where=tries > 0
        ),
        pilots.reach > 0,
    )
    # A block takes less than 0.3 s and 3 % of the time, and there are four for every n if they are
    # worth more than about 2 ms: so the run can end when it should. The first ones are smaller:
    # there must be one for every n, and tries may cost a few times more than the pilots saw.
    cost, longest_block = (
        np.maximum((share * pilots.price).sum(axis=1), 1),
        np.inf
        if seconds is None
        else 0.03 * seconds / np.maximum((share * pilots.slowest()).sum(axis=1), 1e-9),
    )

    def cut(plan: np.ndarray) -> list[tuple[int, int, np.ndarray]]:
        sizes = np.minimum(
            np.minimum(200_000 / cost, np.maximum(plan / 4, 2000 / cost)), longest_block
        )
        sizes = np.clip(sizes, 10, experiment.decoder.batch).astype(np.int64)
        small = np.clip(plan // 12, 10, sizes)
        parts = sorted(
            (k / m, n, min(k + size, m) - max(k, 0))
            for n, (m, size, first) in enumerate(zip(plan.tolist(), sizes.tolist(), small.tolist()))
            if m
            for k in range(first - size, m, size)
        )
        return [(n, size, share[n]) for _, n, size in parts]

    blocks, again = (cut(np.ceil(x.sum(axis=1)).astype(np.int64)) for x in (tries, further))
    done, failures, without, tops = (
        np.zeros(top + 1, np.int64),
        np.zeros(top + 1, np.int64),
        np.zeros(top + 1),
        np.zeros((TOPS, top + 1)),
    )
    # of the weights of each try and their squares; the logarithms of the same for the number of
    # failing sets
    sums, sets, onset = np.zeros((2, top + 1)), np.full((2, top + 1), -np.inf), top
    for j, block in enumerate(
        _shots(run, kinds, blocks, deadline, again=again if shots is None else []), 1
    ):
        i, weight = block.n, np.bincount(block.which, block.weight)
        done[i] += block.size
        failures[i] += len(weight)
        tops[:, i] = np.sort(np.append(tops[:, i], weight))[: -TOPS - 1 : -1]
        sums[:, i] += weight.sum(), (weight**2).sum()
        if len(weight) and i <= onset:  # needed only where failures begin
            onset, number = i, np.full(len(weight), -np.inf)
            np.logaddexp.at(number, block.which, np.log(block.weight) + block.surprise)
            sets[:, i] = np.logaddexp(
                sets[:, i], [np.logaddexp.reduce(number), np.logaddexp.reduce(2 * number)]
            )
        # no other kind of try could have found these
        without[i] += np.count_nonzero(block.weight * share[i, 0] > 1 - 1e-9)
        pilots.add(block)
        # The pilot runs often see too little of the variance of large codes. Then the run goes on,
        # until the precision is there.
        if (
            rel_err is not None
            and j >= len(blocks)
            and (j - len(blocks)) % (len(again) // 4 + 1) == 0
        ):
            m = np.maximum(done, 1)
            # as in the result
            variance = np.maximum(sums[1] / m - (sums[0] / m) ** 2, pilots.expect(share)[1]) / m
            if (
                run.shots > 1e8
                or (
                    weights**2 @ variance
                    <= goal * (weights @ np.where(known, pilots.f, sums[0] / m)) ** 2
                ).all()
            ):
                break
    m = np.maximum(done, 1)
    f = np.where(known, pilots.f, np.where(done > 0, sums[0] / m, np.nan))
    variance = np.where(done > 0, (sums[1] / m - (sums[0] / m) ** 2) / m, 0)
    # if nearly all of a few tries counted, that was chance: as for shares, two of either kind are
    # added
    part = (failures + 2) / (m + 4)
    variance = np.where(
        failures > done / 2,
        np.maximum(
            variance,
            (sums[0] / np.maximum(failures, 1)) ** 2
            * np.maximum(part * (1 - part) / m, (failures == done) / m**2),
        ),
        variance,
    )
    ordinary, (left, spread) = share[:, 0] * m, pilots.expect(share)
    # a run may have seen too little of what varies most
    variance = np.where(done > 0, np.maximum(variance, spread / m), 0)
    # `single` is for every stratum alone
    single, long, joint = (
        variance.copy(),
        np.flatnonzero(around & (done > 0) & (left > 0)),
        np.zeros(top + 1),
    )
    if len(long):  # some failures are left to the ordinary shots
        alone, sums, few = _unseen(long, left[long] * ordinary[long], without[long])
        single[long], variance[long], joint[long] = (
            single[long] + alone / ordinary[long] ** 2,
            variance[long] + sums / ordinary[long] ** 2,
            few / ordinary[long],
        )
    if not without[around].any():
        joint += np.where(
            around, pilots.never(np.where(around & (np.nan_to_num(f) < 0.2), ordinary, 0)), 0
        )
    variance, single = np.maximum(variance, 0), np.maximum(single, 0)
    more = np.where(
        done > 0,
        np.where(failures > 0, tops[0] / m, np.minimum(pilots.largest(share) / m, pilots.most())),
        0,
    )
    strata = [Stratum(i, *[float(exact[i])] * 3, source="enumerated") for i in range(len(exact))]
    for i in np.flatnonzero(done):
        low, high = (
            gamma_interval(f[i], single[i], more[i])
            if around[i]
            else binomial_interval(int(failures[i]), int(done[i]))
        )
        strata.append(
            Stratum(
                int(i),
                float(f[i]),
                low,
                min(1.0, high),
                int(done[i]),
                int(failures[i]),
                "chains" if around[i] else "sampled",
            )
        )

    # Where failures begin.
    begins = np.flatnonzero(np.nan_to_num(f) > 0)
    details: dict = {
        "onset": None,
        "never fail below": int(np.argmax(exact > 0)) if exact.any() else len(exact),
    }
    if len(begins):
        i = int(begins[0])
        number, error = (
            (counted, 0.0)
            if known[i]
            else (
                float(np.exp(min(sets[0, i] - np.log(m[i]), 700))),
                np.sqrt(max(0.0, np.exp(sets[1, i] - 2 * sets[0, i]) - 1 / m[i])),
            )
        )
        details |= {
            "onset": i,
            "failing sets": number,
            "failing sets error": float(error),
            "leading term": float(f[i] * total_rate**i / factorial(i)),
        }
    details["proven"] = details["never fail below"]  # the name before version 1.5
    result = run.finish(
        Spectrum(
            total_rate,
            f,
            np.diag(variance),
            more,
            joint=joint,
            tops=tops / m,
            tries=int(failures.sum()),
        ),
        strata,
        [],
        scales,
        "min_weight",
        details,
    )
    result.warnings += imprecise(experiment, result, scales, rel_err)
    result.seconds = time.perf_counter() - start
    return result


def _smallest(
    run: Run, scales: Sequence[float], budget: float, start: float, seconds: float | None
) -> tuple[np.ndarray, int, list[_Kind]]:
    """The exact f(0), f(1), ... , if possible up to the smallest number of faults that can fail,
    how many sets of that size fail, and the kinds of shots for all other numbers of faults.
    """
    experiment = run.experiment
    if experiment.seeded or not experiment.cancels:
        raise ValueError(
            "with random detectors, leakage or noise of probability 1/2 there is no smallest "
            "failing set of faults"
        )
    chains, limit = chains_of(experiment), np.inf if seconds is None else 0.1 * seconds
    exact = run.known(min(0.1 * budget, 50_000), limit)
    counted = run.failing_sets[int(np.argmax(exact > 0))] if exact.any() else 0
    if chains is None and not exact.any():
        raise ValueError(
            f"nothing tells which sets of faults to try ({experiment._no_chains}), and all "
            f"{comb(np.count_nonzero(experiment.rates), len(exact))} sets of {len(exact)} are too "
            "many "
            "(a tenth of the shots, at most 50,000). Use `ladder` to find where failures begin"
        )
    if chains is None or len(exact) > longest(experiment.total_rate, scales, exact):
        return exact, counted, [_Kind(None, 0)]
    before = time.perf_counter() - start
    try:
        kinds = _kinds(
            experiment,
            *(np.inf if seconds is None else start + part * seconds for part in TABLES),
            experiment.total_rate * max(scales),
        )
    except TooLittleTime as error:
        raise TooLittleTime(error.what, (before + error.seconds) / TABLES[1]) from None
    tables = list(dict.fromkeys(kind.tables for kind in kinds[1:]))
    while (
        not counted
        and tables
        and (n := len(exact))
        <= min(kinds[-1].faults, longest(experiment.total_rate, scales, exact))
    ):
        sets = [
            t.sets(n, int(SEARCH if seconds is None else min(SEARCH, 0.05 * budget)))
            for t in tables
        ]
        if any(s is None for s in sets):
            break
        sets = np.unique(np.concatenate(sets), axis=0)
        failing = [
            part[experiment.fails(part.ravel(), np.full(len(part), n, np.uint32))]
            for part in np.array_split(sets, len(sets) // 20_000 + 1)
        ]
        run.shots += len(sets)
        run.decodes += len(sets)
        failing = np.concatenate(failing)
        exact, counted = (
            np.append(
                exact,
                factorial(n)
                * (experiment.rates[failing] / experiment.total_rate).prod(axis=1).sum(),
            ),
            len(failing),
        )
        # if the decoder only just gets these right, it may be wrong about them and any other fault
        if len(sets):
            break
    return exact, counted, kinds


def _unseen(
    n: np.ndarray, expected: np.ndarray, found: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What must be added to the squares of these numbers of failures without a chain, for strata
    with n events, to get their variances: for every stratum alone, and for sums over all strata.
    For these also what one more observation would have added to the numbers of all strata at once.

    They are few, in most strata none, so that `found` alone would not tell the error. The
    `expected` numbers do, corrected by what was found in all strata together. If hardly one is
    expected in all strata that matter at some noise scale, a run without any is only too low by
    what they are worth on average. That is much less than the standard deviation, which is large
    because of the few runs that see one. The error is then twice this average, because the expected
    numbers are not known well.
    """
    expected = expected * (found.sum() + 4) / (expected.sum() + 4)
    # where n is the number of events of most failures, those with so many other numbers are as many
    together = expected * np.sqrt(2 * np.pi * n)
    surprise, few = found > expected + 3 * np.sqrt(expected), (found == 0) & (4 * together < 1)
    alone = expected * np.where(found == 0, np.minimum(4 * expected, 1), 1) - found
    return (
        np.where(surprise, 0, alone),
        np.where(surprise | few, 0, expected - found),
        np.where(few, 2 * expected, 0),
    )


class _Kind(NamedTuple):
    """A try of this kind draws chains of `faults` faults with the help of `tables`, on average less
    than one, and puts ordinary events around every one. 0 faults: it is an ordinary shot.
    """

    tables: Tables | None
    faults: int
    power: float = 0.0  # see `Tables.draw`
    branch: np.ndarray = np.zeros(0)
    often: float = 1.0  # how many times a try finds a chain, divided by the product of its shares
    chains: float = 1.0  # how many a try should find on average

    def density(self, n: int) -> float:
        """How often a shot with n events that contains one chain comes from a try of this kind,
        relative to an ordinary shot.
        """
        return self.often * (factorial(n - self.faults) / factorial(n))


def _worth(kinds: list[_Kind], rate: float) -> np.ndarray:
    """[m]: how probable failures are whose shortest chains have m faults, with this many faults per
    shot, compared with those for other m. The sum is less than the probability of all failures: 30
    times for a surface code of distance 5, 300 times for distance 9.
    """
    total = sum(tables.total for tables in dict.fromkeys(kind.tables for kind in kinds[1:]))
    return total * np.exp((np.log(rate) + SHARE[0]) * np.arange(len(total)))


def _kinds(
    experiment: Experiment, deadline: float = np.inf, last: float = 0.0, rate: float | None = None
) -> list[_Kind]:
    """Ordinary shots, and chains with up to BEYOND faults more than the shortest frequent ones, or
    fewer if they would not be ready at the `deadline`; the longest come last. LEAST faults more are
    necessary, and their tables may take until `last`, if this is later. All this is kept with the
    experiment. The tables are made again if there is more time now, and if longer chains seem to
    matter for `rate` faults per shot (None: as many as there are). Worker processes use the memory
    of this one.
    """
    began, chains, kinds, tables, least = (
        time.perf_counter(),
        chains_of(experiment),
        getattr(experiment, "_kinds", None),
        [],
        min(LEAST, BEYOND),
    )
    rate, last = experiment.total_rate if rate is None else rate, max(last, deadline)
    if kinds is None:
        # of ordinary faults: a rare one may fail alone
        kinds, shortest = (
            [_Kind(None, 0)],
            max(1, chains_of(part_of(experiment)).bound(1000)) if chains else 1000,
        )
        while shortest < 1000:
            tables = _tables(
                chains,
                shortest + least,
                shortest + BEYOND,
                began,
                deadline,
                last,
                experiment.workers,
            )
            total = np.sum([t.total for t in tables], axis=0)
            if (frequent := int(np.argmax(total > 0.01 * min(1, total.max())))) + least <= tables[
                0
            ].longest:
                break
            shortest, tables = frequent, []
    elif (old := chains.tables if chains else []) and (now := old[0].longest) < (
        most := old[0].ways.longest
    ):
        worth = _worth(kinds, rate)
        try:
            tables = (
                _tables(
                    chains,
                    min(now + least, most),
                    most,
                    began,
                    deadline,
                    deadline,
                    experiment.workers,
                    [t.ways for t in old],
                )
                if worth[-1] > MATTER * worth.sum()
                else []
            )
        except ValueError:  # there is no time or no memory for them
            pass
    if tables:
        chains.tables = tables
        kinds = [_Kind(None, 0)] + [
            _Kind(t, m)
            for m in range(1, tables[0].longest + 1)
            for t, sheet in zip(tables, chains.sheets)
            if t.total[m] > 0 and sheet.slack(m) >= -TOLERANCE
        ]
        kinds = _branched(kinds, experiment.total_rate)
    experiment._kinds = kinds
    return kinds


def _tables(
    chains: Chains,
    least: int,
    most: int,
    began: float,
    deadline: float,
    last: float,
    threads: int,
    near: Sequence[_engine.Ways] = (),
) -> list[Tables]:
    """Tables for chains of up to `most` faults, or fewer if these would not be ready at the
    deadline or need too much memory, but at least `least`, also if it takes until `last`. The work
    on them `began` at this time. The distances may be known from another call: `near`.
    """
    sheets, nodes, left = chains.sheets, chains.sheets[0].nodes, deadline - time.perf_counter()

    def allocate(size: int) -> np.ndarray | Block:
        return Block(size) if threads > 1 else np.empty(size, np.uint8)

    def refuse(seconds: float) -> TooLittleTime:
        return TooLittleTime(
            f"min_weight, with its tables for chains of up to {least} faults,", seconds
        )

    def too_large(what: str) -> ValueError:
        return ValueError(
            f"min_weight needs {what}, which take more than {MEMORY / 1e9:g} GB here ({nodes - 1} "
            "detectors). Use `ladder`"
        )

    if not near:
        if 4 * nodes**2 * len(sheets) > MEMORY:
            raise too_large("the distances between all detectors")
        took = []
        for node in range(0, nodes, -(-nodes // 9)):
            now = time.perf_counter()
            sheets[0].graph.distances(node)
            took.append(time.perf_counter() - now)
        ways = 1.1 * np.median(took) * nodes / threads  # seconds for the distances between all
        # as measured, within a factor of 1.5
        rough = ways * (2 * len(sheets) + 0.6 * sum(len(sheet.starts) for sheet in sheets))
        if rough > 2 * (last - time.perf_counter()):
            raise refuse(time.perf_counter() - began + rough)
        fine = (
            FINE[0]
            if nodes < SMALL and 7 * rough < left
            else min(FINE[1], max(1, STEPS // most - 1))
        )
        near = [
            _engine.Ways(
                sheet.graph, sheet.faults, sheet.hub, sheet.side, most, fine, allocate, threads
            )
            for sheet in sheets
        ]

    def plan(longest: int, every: int = 1) -> tuple[list[list[_engine.Walks]], float, np.ndarray]:
        """Tables without memory, for one out of `every` starts; the bytes that those for all starts
        need, and [k]: the seconds for chains of up to k faults.
        """
        walks = [
            [_engine.Walks(w, start, longest, threads) for start in sheet.starts[::every]]
            for w, sheet in zip(near, sheets)
        ]
        parts = [len(sheet.starts) / len(each) for each, sheet in zip(walks, sheets)]
        steps = sum(part * w.work() for part, each in zip(parts, walks) for w in each)
        return (
            walks,
            sum(part * w.bytes for part, each in zip(parts, walks) for w in each),
            STEP * np.cumsum(steps) / threads,
        )

    # The largest number of faults for which there is memory and time. The larger it is, the longer
    # the tables for fewer faults take, too.
    low, high, room = least, most + 1, MEMORY - sum(ways.bytes for ways in near)
    every = max(1, max(len(sheet.starts) for sheet in sheets) // 5)
    while high - low > 1:
        longest = (low + high) // 2 if high <= most else most
        _, size, needed = plan(longest, every)
        low, high = (
            (longest, high)
            if size < room and time.perf_counter() + needed[-1] < deadline
            else (low, longest)
        )
    walks, size, needed = plan(low)
    if size > room:
        raise too_large(f"tables for chains of up to {least} faults")
    if time.perf_counter() + needed[least] > last:
        raise refuse(time.perf_counter() - began + needed[least])
    for each in walks:
        for w in each:
            w.allocate(allocate)
    begun = time.perf_counter()
    for k in range(1, low + 1):
        spent = time.perf_counter() - begun
        # this computer is slower
        if (
            needed[k - 1] > 0.05 * needed[least]
            and begun + spent * needed[k] / needed[k - 1]
            > (deadline if k > least else last) + 0.1 * left
        ):
            if k > least:
                break
            raise refuse(begun - began + spent * needed[least] / needed[k - 1])
        for each in walks:
            for w in each:
                w.grow(threads)
    tables = [Tables(w, each, sheet.starts) for w, each, sheet in zip(near, walks, sheets)]
    if threads > 1:
        publish(tables)
    return tables


def _frequent(kinds: list[_Kind], rates: np.ndarray) -> list[_Kind]:
    """The kinds without the longest chains, if a shot contains them at none of these total rates
    more than a ten-thousandth as often as all others.
    """
    if len(kinds) == 1:
        return kinds
    faults = np.array([kind.faults for kind in kinds[1:]])
    # on average, up to a factor
    often = np.array([kind.tables.total[kind.faults] for kind in kinds[1:]]) * rates[:, None] ** (
        faults - faults[0]
    )
    last = faults[(often > 1e-4 * often.sum(axis=1, keepdims=True)).any(axis=0)].max(
        initial=faults[0]
    )
    return [kind for kind in kinds if kind.faults <= last]


def _price(n: float, kinds: list[_Kind]) -> float:
    """What it takes to judge a shot with n events around a chain, in units of what one event more
    costs.
    """
    return n + 1 + kinds[min(1, len(kinds) - 1)].faults ** 2 / 1.3


def _branched(kinds: list[_Kind], rate: float) -> list[_Kind]:
    """The kinds, with the numbers of ways in which their walks go on (see `Tables.draw`).

    If walks[j] walks with j faults go on per try, and factor and square are what `survive` returns,
    the chains of a try have a relative variance of 1 + sum of (square / factor^2 - 1) / walks[j],
    and shots around them add JUDGED / (chains per try). This times the costs is smallest for these
    numbers. Any others would give the same averages; so they are the same for all seeds.
    """
    rng, new, power = np.random.default_rng(0x3A2), kinds[:1], 0.0
    for tables, m, *_ in kinds[1:]:
        # as many more faults on walks take as long as to judge a shot
        judge = SHOT / EXTEND * _price(max(rate, m), kinds)
        for size in (300, 1000, 10_000):
            used = power if m > 1 else 0.0
            factor, square = tables.survive(rng, m, size, used)
            if factor[-1] > 0:
                power = float(
                    np.clip(
                        POWER[0]
                        * (np.log(tables.total[m] / tables.mass(m, used)) - np.log(factor).sum()),
                        0,
                        POWER[1],
                    )
                )
                if size > 300:
                    break
        else:  # there are hardly any chains
            new.append(_Kind(tables, m, 0.0, np.ones(m - 1), 1 / tables.total[m], UNKNOWN))
            continue
        spread, cost = square / factor**2 - 1 + 1 / size, np.ones(m)
        first = spread[0]
        spread[-1] += JUDGED / factor[-1]
        cost[-1] += factor[-1] * judge
        walks = np.sqrt(spread / cost / (1 + first))
        walks[0] = 1
        # as long as less than one walk is left of a try, none is given up: it would be better to
        # begin fewer
        for j in range(1, m):
            walks[j] = max(walks[j], min(1, walks[j - 1] * factor[j - 1]))
        branch = walks[1:] / (walks * factor)[:-1]
        new.append(
            _Kind(
                tables,
                m,
                used,
                branch,
                float(branch.prod()) / tables.mass(m, used),
                float(walks[-1] * factor[-1]),
            )
        )
    return new


class _Pilots:
    """Finds out how many tries of every kind the final run needs for every number n of events.

    A shot of a kind counts if it fails and if its shortest chains have as many faults as the one
    that was drawn. Let y be the sum over the shots of a try that count, of 1 / (the number of these
    chains). Then P(failure with such chains | n events) is the mean of y divided by the density of
    the kind. This mean, that of y^2 and the price of a try change slowly with n. So pilot runs try
    some n only, and what they find is used for those near them, too.
    """

    def __init__(
        self,
        run: Run,
        kinds: list[_Kind],
        weights: np.ndarray,
        f: np.ndarray,
        known: np.ndarray,
        budget: float,
        rel_err: float | None,
        deadline: float,
    ):
        (
            self.run,
            self.kinds,
            self.weights,
            self.f,
            self.known,
            self.budget,
            self.rel_err,
            self.deadline,
        ) = run, kinds, weights, f, known, budget, rel_err, deadline
        n, self.faults = np.arange(len(f)), np.array([kind.faults for kind in kinds])
        self.density = np.array(
            [[kind.density(i) if i >= kind.faults else 0.0 for kind in kinds] for i in n.tolist()]
        )
        self.possible, self.barren, self.valid, self.longer = (
            (self.density > 0) & ~known[:, None],
            np.zeros(len(kinds), bool),
            np.ones(len(kinds)),
            np.zeros(len(f)),
        )
        self.reach, self.price, self.variance, self.unit, self.took = (
            np.zeros(len(f), np.int64),
            np.ones(self.density.shape),
            np.zeros(self.density.shape),
            1.0,
            0.0,
        )
        first = max(1, int(np.argmin(known)))
        self.grid = (
            np.unique(
                np.rint(
                    np.geomspace(
                        first, len(f) - 1, int(np.log((len(f) - 1) / first) / (2 * NEAR)) + 2
                    )
                ).astype(np.int64)
            )
            if len(f) > 1
            else n
        )
        self.near = np.exp(-0.5 * (np.log((n[:, None] + 1) / (self.grid + 1)) / NEAR) ** 2)
        self.nearest = np.argmax(self.near, axis=1)
        self.often = {
            tables: _often(tables, n, self.faults[-1] + 10)
            for tables in dict.fromkeys(kind.tables for kind in kinds[1:])
        }
        # so many of every kind a shot contains on average, if all walks in the tables are chains
        self.walks = np.array(
            [
                np.exp(self.often[kind.tables][:, kind.faults]) * (n >= kind.faults)
                if kind.faults
                else 0.0 * n
                for kind in kinds
            ]
        ).T
        # tries, judged shots, those that fail and count, those without a chain, sums of y and of
        # y^2, the two parts of the cost, `sought`, `met`, `arrived`
        self.books = np.zeros((11, len(self.grid), len(kinds)))
        begun, spent, left = time.perf_counter(), 0.0, np.inf
        plan = np.where(self.possible[self.grid], np.clip(FIRST[2] // len(kinds), *FIRST[:2]), 0)
        while plan.any():
            # a block costs a twentieth of a round at most
            costs, sizes = (plan * self.price[self.grid]).sum(axis=1), plan.sum(axis=1)
            parts = np.where(
                sizes > 0,
                np.ceil(
                    np.maximum(
                        sizes / 2000, 20 * costs / max(costs.sum(), 1e-300) * (left < np.inf)
                    )
                ),
                0,
            ).astype(np.int64)
            blocks = sorted(
                (k / p, n, (k + 1) * size // p - k * size // p, i)
                for i, (n, size, p) in enumerate(
                    zip(self.grid.tolist(), sizes.tolist(), parts.tolist())
                )
                for k in range(p)
            )
            for block in _shots(
                run,
                kinds,
                [(n, size, plan[i] / sizes[i]) for _, n, size, i in blocks if size],
                begun + PILOT[1] * (deadline - begun),
            ):
                self.add(block)
                self.took += block.seconds
                # a few tries cost very much, and this round has more of them than those before
                if self.books[6:8].sum() > spent + 1.5 * left:
                    break
            spent = self.books[6:8].sum()
            self.unit = self.took / spent
            self._learn()
            # Every round costs a few times as much as those before. Half of it is divided as the
            # final run will be, the other half goes in equal parts to all kinds, to the n where
            # they matter most.
            wanted = self.plan(pilot=True)[0] * self.price
            left = min(wanted.sum() - spent, 4 * spent)
            if left < 0.2 * spent or time.perf_counter() > begun + PILOT[1] * (deadline - begun):
                break
            wanted = (
                np.array([np.bincount(self.nearest, row, len(self.grid)) for row in wanted.T]).T
                * self.possible[self.grid]
            )
            every = (
                np.bincount(self.nearest, self.needed().max(axis=0), len(self.grid))[:, None]
                * self.effort[self.grid]
            )
            every /= np.maximum(every.sum(axis=0), 1e-300) * np.count_nonzero(every.any(axis=0))
            plan = left / 2 * (wanted / wanted.sum() + every) / self.price[self.grid]
            plan = np.ceil(np.minimum(plan, 20 * self.books[0])).astype(np.int64)

    def add(self, block: _Block) -> None:
        """Writes into the books what came out of these shots."""
        kind = np.zeros(block.which.max(initial=-1) + 1, np.int64)
        kind[block.which], y = block.kind, np.bincount(block.which, block.y)
        size = len(self.faults)
        self.books[:, self.nearest[block.n]] += (
            block.tried,
            block.judged,
            np.bincount(block.kind, minlength=size),
            block.lost,
            np.bincount(kind, y, size),
            np.bincount(kind, y**2, size),
            *block.cost,
            block.sought,
            block.met,
            block.arrived,
        )

    def means(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """For every n and kind the probability of the failures that this kind of try finds, and the
        mean square of its estimate from one try. For every n the probability of failures with
        chains that are longer than those in the tables.

        What was not found may exist, so half a failing shot is added. And of the shots around long
        chains hardly one in a hundred counts, so that pilot runs may find none; `_smooth` compares
        their number with those of the others. The ordinary shots that failed tell the lengths of
        their shortest chains, too. In no case there are more failures than chains.
        """
        tried, _, _, lost, y, square, _, _, sought, met, _ = (
            self.near @ book for book in self.books
        )
        # that no try arrives does not mean that these chains never lead to a failure
        tried = np.where(self.barren, 0, tried)
        chains, share = self.faults > 0, np.maximum(tried, 1e-300) * self.density
        # at most so many failures are lost, because it takes too long to count their chains
        longer = np.divide(lost, share, out=np.zeros(y.shape), where=self.possible).sum(axis=1)
        # what a try adds to y, if anything
        size = np.divide(
            square, y, out=np.ones(y.shape), where=chains & (np.minimum(y, square) > 1e-290)
        )
        # If the walks of a try branch very often, it can add a thousand times as much as others.
        # This says nothing about other kinds: so the usual size is a geometric mean. It was between
        # 0.5 and 2 in all codes that were tried, and one hit of size 1 is counted in case there are
        # hardly any.
        hits = y / size * chains
        usual = np.exp((hits * np.log(size)).sum(axis=1) / (1 + hits.sum(axis=1)))[:, None]
        size = np.where(chains, (square + usual**2) / (y + usual), 1)  # one more, of the usual size
        count, expected = y / size, share / size  # `expected` if the probability were one
        chance = np.divide(
            count + 0.5, expected, out=np.zeros(y.shape), where=self.possible & ~self.barren
        )
        # chains have at most as many faults as the shot
        room = np.arange(len(y))[:, None] > self.faults[-1] + np.arange(10)
        for tables, often in self.often.items():
            own = np.array([kind.tables is tables for kind in self.kinds]) & chains
            these = np.append(self.faults[own], self.faults[-1] + 1 + np.arange(10))
            logs = _smooth(
                (count + met)[:, own],
                np.where(self.possible, expected + sought, 0)[:, own],
                met[:, 0] / len(self.often),
                sought[:, :1] * room,
                often[:, these],
                these,
            )
            logs = np.exp(np.minimum(logs, np.minimum(often[:, these], 0)))
            chance[:, own] = np.where(self.possible[:, own], logs[:, :-10], 0)
            longer += np.where(room, logs[:, -10:], 0).sum(axis=1)
        chance = np.where(self.barren, np.minimum(chance, self.walks * self.valid), chance)
        if self.often:  # there are never more failures than chains
            chance[:, 0] = np.minimum(chance[:, 0], self.walks @ self.valid + longer)
        return (
            chance,
            np.divide(chance * size, self.density, out=np.zeros(y.shape), where=self.possible),
            longer,
        )

    def expect(self, share: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For every n the probability of failures that only ordinary shots can find (their chains
        have more than `reach` faults, or the walks do not find them), and the variance of what a
        try tells about all others, if tries are divided with these shares.
        """
        chance, second, longer = self.means()
        own = (self.faults > 0) & (self.faults <= self.reach[:, None]) & ~self.barren & (share > 0)
        return np.where((self.faults > 0) & ~own, chance, 0).sum(axis=1) + longer, np.divide(
            np.maximum(second - chance**2, 0), share, out=np.zeros(share.shape), where=own
        ).sum(axis=1)

    def never(self, ordinary: np.ndarray) -> np.ndarray:
        """What one failing shot more with a chain that the walks did not find would have added to
        all f(n), if there was none among these numbers of `ordinary` shots. These contain some such
        chains, and the more there are the fewer of them can lead to failures. If there are less
        than three, all may do that.
        """
        chains = self.walks[:, self.barren] * self.valid[self.barren]
        return (chains / np.maximum(ordinary @ chains, 3)).sum(axis=1)

    def most(self) -> np.ndarray:
        """What one more failure can add to f(n) at most, for every n: three of them would add as
        many failures as there are chains. If the decoder is not matching, nobody knows of any
        chains, and nothing limits a kind of failure that was not met.
        """
        if chains_of(self.run.experiment) is None:
            return np.full(len(self.f), np.inf)
        return self.walks @ self.valid / 3 + self.longer

    def ordinary(self) -> np.ndarray:
        """So many ordinary shots can still be made with n events, for every n, if nothing else is
        done. Failures that are so rare that hardly one is expected in all these add twice their
        probability to the error, and more shots do not change that. (See `_unseen`: the variance,
        which is huge, is that of runs that see one.)
        """
        shots = max(self.budget - self.run.shots, 0.5 * self.budget)
        return np.minimum(shots, self.left() / self.price[:, 0])

    def left(self) -> float:
        """The time that is left, in the units of `price`: at least half of what the pilot runs
        took, because the final run gets so much in any case.
        """
        return (
            max(
                0.95 * (self.deadline - time.perf_counter()) * self.run.experiment.workers,
                self.took / 2,
            )
            / self.unit
        )

    def _learn(self) -> None:
        tried, chains = self.books[0].sum(axis=0), np.array([kind.chains for kind in self.kinds])
        self.barren = (
            (self.faults > 0) & (self.books[10].sum(axis=0) == 0) & (tried * chains > BARREN)
        )
        # Which part of the walks in the tables are chains. If none of those that were tried is one,
        # there may be a few.
        walks = [
            kind.often * kind.tables.total[kind.faults] if kind.faults else np.inf
            for kind in self.kinds
        ]
        self.valid = np.minimum(
            np.where(chains < UNKNOWN, chains, 3 / np.maximum(tried, 1)) / walks, 1
        )
        chance, second, longer = self.means()
        self.longer = longer + chance[:, self.barren].sum(axis=1)
        tried, judged, cost = (
            self.near @ x for x in (self.books[0], self.books[1], self.books[6:8].sum(axis=0))
        )
        self.price, self.judged = (
            np.where(self.possible, x, 1) / np.maximum(tried, 1e-300) for x in (cost, judged)
        )
        self.variance = np.maximum(second - chance**2, 0.01 * chance**2)
        self.effort = np.sqrt(self.variance * self.price)
        # Up to which length are chains worth their price? Failures whose chains are longer are left
        # to the ordinary shots.
        effort, seen = (
            np.cumsum(np.where((self.faults > 0) & ~self.barren, x, 0), axis=1)
            for x in (self.effort, chance)
        )
        every = seen[:, -1]
        f = every + self.longer
        rest = np.maximum(f[:, None] - seen, 0)
        rest[:, 0] *= 1 - np.minimum(f, 0.99)
        # whether this is the last kind of its length
        last = np.append(np.diff(self.faults) > 0, True)
        best = np.argmin(
            np.where(
                last,
                effort
                + np.sqrt(
                    rest * np.minimum(4 * rest * self.ordinary()[:, None], 1) * self.price[:, :1]
                ),
                np.inf,
            ),
            axis=1,
        )
        self.reach = self.faults[best]
        self.f = np.where(self.known, self.f, np.where(best > 0, f, np.minimum(chance[:, 0], 1)))
        self.variance[:, 0] = np.where(
            best > 0, np.maximum(every - seen[np.arange(len(f)), best], 0), self.variance[:, 0]
        )
        self.variance[(self.faults > self.reach[:, None]) | self.barren] = 0

    def needed(self) -> np.ndarray:
        """[scale, n]: by which part of itself the result changes if f(n) changes by one, 0 where
        f(n) is known or does not matter.
        """
        weights = self.weights / np.maximum(self.weights @ self.f, 1e-300)[:, None]
        beyond = np.append(
            np.cumsum(weights[:, ::-1], axis=1)[:, ::-1][:, 1:], np.zeros((len(weights), 1)), axis=1
        )
        # all these together do not matter
        weights[:, int(np.argmax((beyond <= NEGLIGIBLE).all(axis=0))) + 1 :] = 0
        weights[:, self.known] = 0
        # with 700 faults per shot few events are next to impossible, and their numbers of tries
        # would be too small for the computer
        return np.where(weights > 1e-280, weights, 0)

    def slowest(self) -> np.ndarray:
        """So many seconds a try takes at most, for every n and kind, whatever drawing chains and
        judging shots cost compared with each other here.
        """
        tried = np.maximum(self.near @ self.books[0], 1e-300)
        return self.took * sum(
            self.near @ part / tried / max(part.sum(), 1e-300) for part in self.books[6:8]
        )

    def plan(self, pilot: bool = False) -> tuple[np.ndarray, np.ndarray, float]:
        """How many tries of every kind to make for every n in the final run, or in all pilot runs
        together, how many in every further round if the precision is not there then, and the
        relative variance that `rel_err` leaves to them.
        """
        plans = [(np.inf, np.zeros(self.density.shape), np.zeros(self.density.shape), 0.0)]
        if self.known.all():
            return plans[0][1:]
        weights, around = self.needed(), self.reach > 0
        # whether ordinary shots look for failures with longer chains than the tables know. Else
        # these are a part of the error
        for look in (False, True):
            variance = self.variance.copy()
            variance[around, 0] += self.longer[around] if look else 0
            # by the ordinary shots: the variance of rare failures is their probability
            sought = variance[:, 0].copy()
            vain = 4 * sought * self.ordinary() < 1
            variance[vain, 0] = sought[vain] ** 2
            missing = (
                2 * weights @ (sought * vain + (0 if look else self.longer * around))
            ).max() ** 2
            tries = weights.max(axis=0)[:, None] * np.sqrt(variance / self.price)
            spent = (tries * self.price).sum(axis=1, keepdims=True)
            tries[:, 1:] = np.maximum(tries, np.where(variance > 0, CHAIN * spent / self.price, 0))[
                :, 1:
            ]
            tries[:, 0] = np.maximum(
                tries[:, 0], ORDINARY / (1 - ORDINARY) * (tries * self.judged)[:, 1:].sum(axis=1)
            )
            judged, cost = (tries * self.judged).sum(axis=1), (tries * self.price).sum(axis=1)
            if not judged.any():
                continue
            error, goal = (
                (
                    weights**2
                    @ np.divide(variance, tries, out=np.zeros(tries.shape), where=tries > 0).sum(
                        axis=1
                    )
                ).max(),
                0.0,
            )
            factor = most = min(
                max(self.budget - self.run.shots, 0.5 * self.budget) / judged.sum(),
                self.left() / cost.sum(),
            )
            if self.rel_err is not None:
                goal = max(0.9 * self.rel_err**2 - missing, 0.25 * self.rel_err**2)
                factor = min(most, error / goal)
            left = error / max(factor, 1e-300) + missing
            if pilot:
                factor = max(PILOT[0] * factor, min(PILOT[1] * most, PILOT[2] / cost.sum()))
            # so many shots for every n in any case, also if the precision is reached with less
            least = 0.2 * (factor if pilot else most) * judged.sum() / np.count_nonzero(judged)
            # not where hardly any try finds a chain
            least = np.divide(
                min(100, least),
                judged,
                out=np.zeros(len(judged)),
                where=judged > 1e-3 * tries.sum(axis=1),
            )
            # and fewer where failures would not matter if they were a hundred times as frequent as
            # the pilot runs say
            if not pilot:
                least *= np.minimum(
                    1, 1000 * (weights * self.f).max(axis=0) / np.sqrt(max(left, 1e-300))
                )
            # and where these are rare, not for more than a fifth of the time
            least *= min(
                1, 0.2 * (factor if pilot else most) * cost.sum() / max(least @ cost, 1e-300)
            )
            plans.append((left, tries * np.maximum(factor, least)[:, None], tries * factor, goal))
        return min(plans, key=lambda plan: plan[0])[1:]

    def largest(self, share: np.ndarray) -> np.ndarray:
        """The largest weight of a failing shot that contains one chain, for every n."""
        with np.errstate(divide="ignore", over="ignore"):
            weight = 1 / (share[:, :1] + share * self.density)
        return np.where(
            self.reach > 0, np.where(self.variance > 0, weight, 0)[:, 1:].max(axis=1, initial=0), 1
        )


class _Block(NamedTuple):
    """What came out of `size` tries with n events."""

    n: int
    size: int
    tried: np.ndarray  # so many tries of every kind
    arrived: np.ndarray  # so many of them found a chain, also with a shorter one
    judged: np.ndarray  # so many shots
    # the largest possible `y` of failing shots in which it would have taken too long to count the
    # chains
    lost: np.ndarray
    # so many ordinary shots that were searched for chains as long as those of each kind if they
    # failed; 0: for all in the tables
    sought: np.ndarray
    met: np.ndarray  # so many of them had such chains, and none shorter; 0: none at all
    # For every failing shot that counts:
    kind: np.ndarray
    which: np.ndarray  # the number of its try, among those with such shots
    length: np.ndarray  # number of faults in the shortest chains, 0 if none was found
    weight: np.ndarray
    y: np.ndarray  # how often it counts / (number of the shortest chains), 1 for ordinary shots
    surprise: np.ndarray  # -log(probability that ordinary events are the same set of faults)
    decodes: int
    # of the tries of every kind, for chains and for judging. An ordinary shot costs n + 1; unlike
    # the time this is the same in every run
    cost: np.ndarray
    seconds: float


def _shots(
    run: Run,
    kinds: list[_Kind],
    blocks: list[tuple[int, int, np.ndarray]],
    deadline: float = np.inf,
    again: Sequence[tuple[int, int, np.ndarray]] = (),
) -> Iterator[_Block]:
    """Blocks of so many tries with n events, mixed of all kinds with the given shares.

    Ends early to meet the deadline, but not before there was one for every n: these come first.
    Then come those of `again`, over and over until then.
    """
    stage, run.stage = run.stage, run.stage + 1
    jobs = (
        ((run.seed, stage, j), *block, kinds, run.patience)
        for j, block in enumerate(chain(blocks, cycle(again if blocks else ())))
    )
    for block in run.experiment.map(_sample, jobs, deadline, least=len({n for n, *_ in blocks})):
        run.shots += int(block.judged.sum())
        run.decodes += block.decodes
        yield block


def _sample(
    experiment: Experiment,
    seed: tuple,
    n: int,
    size: int,
    share: np.ndarray,
    kinds: list[_Kind],
    patience: int = LONG[0],
) -> _Block:
    """`size` tries with n events, of which each is of kind i with probability share[i]."""
    rng, decoded, began = (
        np.random.default_rng([*seed, 0x3A1]),
        experiment.decoder.decoded,
        time.perf_counter(),
    )
    shots, which, times, tried, (steps, arrived, judged) = (
        [],
        [],
        [],
        rng.multinomial(size, share),
        np.zeros((3, len(kinds))),
    )
    first, judged = np.cumsum(tried) - tried, judged.astype(np.int64)
    for i in np.flatnonzero(tried).tolist():
        kind, k = kinds[i], int(tried[i])
        chains, tries, often = np.zeros((k, 0), np.uint32), np.arange(k), np.ones(k)
        if kind.faults:
            # 0.1 n^2: for the search in shots that fail
            chains, tries, often, arrived[i], steps[i] = kind.tables.draw(
                rng,
                kind.faults,
                k,
                kind.power,
                kind.branch,
                SHOT * _price(n, kinds) + 0.1 * n**2,
                patience,
            )
        judged[i] = len(chains)
        shots.append(
            np.concatenate(
                [chains, experiment.draw(rng, (len(chains), n - chains.shape[1]))], axis=1
            )
        )
        which.append(first[i] + tries)
        times.append(often)
    which, times = np.concatenate(which), np.concatenate(times)
    kind, x = np.repeat(np.arange(len(kinds)), judged), rng.permuted(np.concatenate(shots), axis=1)
    failed = experiment.fails(x.ravel(), np.full(len(x), n, np.uint32))
    x, kind, which, times, faults = (
        x[failed],
        kind[failed],
        which[failed],
        times[failed],
        np.array([k.faults for k in kinds]),
    )
    length, ratio, lost, sought, met = (
        np.zeros(len(x), np.int64),
        np.eye(len(kinds), 1) * np.ones(len(x)),
        *np.zeros((3, len(kinds))),
    )
    density = np.array([k.density(n) if k.faults <= n else 0.0 for k in kinds])
    if share[1:].any():
        reach, found = faults[share > 0].max(), {}
        limit = np.where(kind > 0, faults[kind], reach)
        most = np.ones(len(x))  # what a shot in which no chain is found would count at most
        for tables in dict.fromkeys(k.tables for k in kinds[1:]):
            own, number, more = tables.shortest(x, limit, counted=faults[kind])
            found[tables] = own, number
            most /= np.where(own == 0, np.maximum(number, 1), 1)
            length = np.where(own > 0, own, length)
            limit = np.where(own > 0, own, limit)
            steps += more * np.bincount(kind, minlength=len(kinds)) / max(1, len(x))
        for j in np.flatnonzero((faults > 0) & (faults <= n)):
            own, number = found[kinds[j].tables]
            here = (own == faults[j]) & (length == faults[j])
            ratio[j, here] = density[j] * number[here]
        lost = np.bincount(kind, times * most * (length == 0), len(kinds)) * (faults > 0)
        sought = tried[0] * (np.where(faults > 0, faults, faults[-1]) <= reach)
        met = np.where(
            faults > 0,
            (ratio[:, kind == 0] > 0).sum(axis=1),
            np.count_nonzero(length[kind == 0] == 0) * (reach == faults[-1]),
        )
        # a shot that contains a chain shorter than its own does not count
        counts = ratio[kind, np.arange(len(x))] > 0
        x, kind, which, times, length, ratio = (
            x[counts],
            kind[counts],
            which[counts],
            times[counts],
            length[counts],
            ratio[:, counts],
        )
    surprise = -lgamma(n + 1) - np.log(experiment.rates[x] / experiment.total_rate).sum(axis=1)
    cost = np.array([steps / SHOT, judged * np.where(faults > 0, _price(n, kinds), n + 1)])
    return _Block(
        n,
        size,
        tried,
        arrived,
        judged,
        lost,
        sought,
        met,
        kind,
        np.unique(which, return_inverse=True)[1],
        length,
        times / (share @ ratio),
        times * density[kind] / ratio[kind, np.arange(len(x))],
        surprise,
        experiment.decoder.decoded - decoded,
        cost,
        time.perf_counter() - began,
    )


def _often(tables: Tables, n: np.ndarray, most: int) -> np.ndarray:
    """[n, m]: the logarithm of the number of chains of m = 0 ...

    `most` faults that a shot with n events contains on average. (Where there are fewer events than
    faults it is some number that fits to the others.) For more faults than in the tables the number
    is not known. With every fault more it grows by a smaller factor, so its logarithm goes on with
    half of the last bend.
    """
    number = np.log(np.maximum(tables.total, 1e-300))[: most + 1]
    step, bend = (
        np.diff(number, k)[-1] if len(number) > k and (tables.total[-k - 1 :] > 0).all() else 0.0
        for k in (1, 2)
    )
    beyond = np.arange(1, most + 2 - len(number))
    number = np.append(
        number, number[-1] + beyond * step + min(bend, 0) / 4 * beyond * (beyond + 1)
    )
    m = np.arange(most + 1)
    return number + gammaln(n[:, None] + 1) - gammaln(np.maximum(n[:, None] - m, 0) + 1)


def _smooth(
    count: np.ndarray,
    expected: np.ndarray,
    others: np.ndarray,
    searched: np.ndarray,
    often: np.ndarray,
    faults: np.ndarray,
) -> np.ndarray:
    """The logarithms of the probabilities p[n, length] that a shot with n events fails and that its
    shortest chains have this length, one of `faults`, if `count` such shots were found where p *
    expected should be there on average. The last lengths are longer than all in the tables:
    `others` were found with any of these, in `searched` ordinary shots for each. `often` has the
    logarithms of the numbers of chains of every length in such a shot.

    With every fault more a smaller share of the chains leads to a failure without a shorter chain,
    and this share falls by nearly the same factor from one length to the next, exp(-1.0 ... -2.0),
    for all codes and any noise. Only at the shortest lengths it is different. (Measured with twenty
    codes of distance 6 to 17 and 2 to 120 faults per shot: from the fourth length on, the logarithm
    bends by 0.0 +- 0.1.) Other numbers are possible, but the larger the deviation, the less it
    counts: some lengths may be missing altogether. And where a new kind of chains begins (another
    block, or frequent faults instead of rare ones), the rule begins anew. That is so after a gap,
    and where the number of chains suddenly grows faster.
    """
    known, size, step = count.shape[1], often.shape[1], np.diff(often[-1])
    new = np.append(True, np.diff(faults) > 1)
    new[2:] |= np.diff(step) > 1
    new[1:2] |= step[:1] > 6
    new[known:] = False  # nothing tells what begins there
    begin = np.flatnonzero(new)
    end = np.append(begin[1:], size)
    age, line = np.minimum(np.arange(size) - np.repeat(begin, end - begin), 3), np.eye(size)
    rules, aim = [], []  # rules @ logs should be `aim`, each up to one or two
    for i in np.flatnonzero(~new[1:-1] & ~new[2:]):
        width = (2, 0.7, 0.2, 0.12)[age[i]]
        rules.append((line[i] - 2 * line[i + 1] + line[i + 2]) / width)
        aim.append((-2, -0.5, -0.1, 0)[age[i]] / width)
    for i, j in zip(begin.tolist(), end.tolist()):
        second = min(i + 1, j - 1, max(i, known - 1))
        rules.append(line[second] / 2)
        aim.append(-2.5 / 2)
        if j - i > 1:
            # the first length that is not in the tables, or the last one of this kind
            last = known if i < known < j else j - 1
            mean, width = SHARE if last - i > 1 else (0.0, 2.0)
            rules.append((line[last] - line[last - 1]) / width)
            aim.append(mean / width)
    rules, aim = np.array(rules), np.array(aim)
    expected = np.append(expected, searched, axis=1)
    count = np.where(expected > 0, np.pad(count + 0.5 / known, ((0, 0), (0, size - known))), 0)
    # of the shares
    logs = np.log(np.divide(count, expected, out=np.ones(count.shape), where=count > 0)) - often
    logs = np.linalg.solve(
        rules.T @ rules + count[:, :, None] * np.eye(size), (aim @ rules + count * logs)[:, :, None]
    )[:, :, 0]
    # Newton's method for the most likely ones: `count` has a Poisson distribution
    for _ in range(30):
        beyond = np.where(
            searched > 0,
            np.exp(
                (logs + often)[:, known:] - (logs + often)[:, known:].max(axis=1, keepdims=True)
            ),
            0,
        )
        count[:, known:] = (
            others[:, None] * beyond / np.maximum(beyond.sum(axis=1, keepdims=True), 1e-300)
        )
        off, mean = logs @ rules.T - aim, expected * np.exp(np.minimum(logs + often, 50))
        trust = 1 / (1 + off**2 / 4)
        curve = (rules.T * trust[:, None, :]) @ rules + mean[:, :, None] * np.eye(size)
        change = np.linalg.solve(curve, (count - mean - (off * trust) @ rules)[:, :, None])[:, :, 0]
        logs += np.clip(change, -2, 2)
        if np.abs(change).max(initial=0) < 0.05:
            break
    # the average of p is larger than the most likely one
    return logs + often + np.minimum(np.diagonal(np.linalg.inv(curve), axis1=1, axis2=2) / 2, 1)
