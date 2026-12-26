"""Faults that are much rarer than the others get shots of their own.

Methods that learn from random faults share a blind spot: a fault that does not occur in their
samples leaves no trace in the result, not even in the error bar. Usually this is harmless. But a
burst that flips a whole row of qubits with probability 1e-9 is a logical error by itself, and it
decides the logical error rate as soon as that is smaller than 1e-9. So faults whose rate is less
than SELDOM times the typical one are sorted into classes 1, 2, ... of similar rates, and shots with
no, with one, and with several rare faults are studied one after the other. With the total rate r_k
of class k and R = r_1 + r_2 + ...,

    LER = exp(-R) LER_0 + exp(-R) sum over k of r_k LER_k + sum over k <= l of r_k r_l (1/2 if k =
    l) LER_kl .

LER_0 belongs to shots with ordinary faults only, and LER_k to such shots with one more fault, of
class k, at a random place. The shots of LER_kl have one more fault of class k and one of class l,
and besides them all faults occur, the rare ones, too. A failure with m rare faults then counts with
probability 1 / C(m, 2) only, because this pair is one of so many that could have been chosen. The
same method estimates all these numbers.

A failure that needs three rare faults at once can still be overlooked. Such shots have a
probability below R^3 / 6, and the result has a warning if this is not negligible.
"""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from functools import reduce, wraps
from itertools import combinations_with_replacement
from typing import Any

import numpy as np

from .estimate import Z95, Estimate, Spectrum, Stratum, divide, gamma_interval, sensible, unmeasured
from .experiment import KEPT, Draws, Experiment, random_words
from .strata import (
    Run,
    TooFewShots,
    TooLittleTime,
    acceptance,
    allow_for_possible,
    contradiction,
    hardly_met,
    imprecise,
)

# times the typical rate. With uniform noise, SD6 or SI1000, 3 to 25 % of all faults are rarer than
# that, and none of them needs help
SELDOM = 0.3
# the rarest fault of the usual codes has 0.036 to 0.28 times the typical rate with this noise. The
# classes 2, 3, ... begin at RARE, RARE^2, ...
RARE = 0.03
FEW = 0.01  # a class with more than this share of all faults needs no help: every method sees it
FIRST = 0.7  # share of the budget for the shots without rare faults
# what is less than this fraction of the logical error rate only goes into the upper limit
SMALL = 1e-3
# failures need the rare faults if the others alone fail less than this times as often: 0 for codes
# whose data errors are 100 times rarer than wrong checks, 0.57 to 0.9 for
NEED = 0.25
# surface codes with crosstalk (d = 5 to 17), whose rare faults only help


class Part(Experiment):
    """Shots with one fault of every class in `chosen` in addition to the ordinary ones, or, if
    these are two, in addition to all others.
    """

    def __init__(self, whole: Experiment, classes: np.ndarray, chosen: tuple[int, ...]):
        """`classes` holds the class of every fault, 0 for the ordinary ones."""
        self.__dict__.update(
            (name, value) for name, value in whole.__dict__.items() if name not in KEPT
        )
        # that one keeps this one, and a circle would stay in memory
        self.whole = weakref.proxy(whole)
        self.chosen, self.cancels = chosen, whole.cancels
        # `fails` means "is kept and fails" anyway; `_join` divides by the share of the kept shots
        self.postselect = ()
        self.rates = whole.rates if len(chosen) == 2 else np.where(classes == 0, whole.rates, 0.0)
        self.total_rate = float(self.rates.sum())
        self._draws = Draws(self.rates)
        self._rare = classes > 0
        members = [np.flatnonzero(classes == k) for k in chosen]
        self._choice = [(faults, np.cumsum(whole.rates[faults])) for faults in members]
        self.rate = float(np.prod([sums[-1] for _, sums in self._choice])) / (
            1 + (len(set(chosen)) < len(chosen))
        )

    @property
    def seeded(self) -> bool:
        """As in `Experiment`; the seed also says which rare faults a shot has."""
        return len(self.chosen) > 0 or self.whole.seeded

    def worlds(self, limit: int) -> tuple[np.ndarray, np.ndarray] | None:
        """The same with all choices of the rare faults.

        (Of exclusive faults the first one counts. So if a chosen one is among them, its place
        matters, too, and the answer is None.)
        """
        whole = self.whole.worlds(limit)
        if whole is None or not self.chosen:
            return whole
        shares = [np.diff(sums, prepend=0.0) / sums[-1] for _, sums in self._choice]
        chances = reduce(np.multiply.outer, shares, whole[1])  # by coins, first and second fault
        tries = 64 / chances.min()  # every outcome will occur about 64 times or more
        if (
            not self.cancels
            or self.table.group[np.concatenate([faults for faults, _ in self._choice])].any()
            or chances.size > limit
            or tries > 1 << 22
        ):
            return None
        seeds = np.arange(int(tries), dtype=np.uint64)
        outcome = np.ravel_multi_index(
            (self.whole._outcomes(seeds).astype(np.int64), *self._chosen(seeds)), chances.shape
        )
        which, first = np.unique(outcome, return_index=True)
        return seeds[first], chances.ravel()[which]

    def _chosen(self, seeds: np.ndarray) -> list[np.ndarray]:
        """Which faults of the classes in `chosen` occur in every shot (their numbers within the
        class).
        """
        return [
            np.searchsorted(sums[:-1], _uniform(seeds, j) * sums[-1], side="right")
            for j, (_, sums) in enumerate(self._choice)
        ]

    def fails(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None = None
    ) -> np.ndarray:
        """As in `Experiment`, with the rare faults added to the events."""
        events, counts, counted = self._complete(events, counts, seeds)
        return self.whole.fails(events, counts, seeds) & counted

    def judge(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """As in `Experiment`, with the rare faults added to the events."""
        events, counts, counted = self._complete(events, counts, seeds)
        wrong, alarms = self.whole.judge(events, counts, seeds)
        return wrong, alarms + ~counted

    def _complete(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The shots with their chosen faults, and which of them count."""
        counts = np.asarray(counts, np.int64)
        if not self.chosen:
            return events, counts, np.ones(len(counts), bool)
        rare = len(self.chosen) + np.bincount(
            np.repeat(np.arange(len(counts)), counts), self._rare[events], len(counts)
        )
        for j, ((faults, _), which) in enumerate(zip(self._choice, self._chosen(seeds))):
            place = _uniform(seeds, 2 + j) * (counts + 1)
            events = np.insert(
                events,
                np.cumsum(counts) - counts + place.astype(np.int64),
                faults[which].astype(np.uint32),
            )
            counts = counts + 1
        return (
            events,
            counts,
            _uniform(seeds, 4) * rare * (rare - 1) < 2
            if len(self.chosen) == 2
            else np.ones(len(counts), bool),
        )

    def factor(self, scale: float) -> float:
        """What stands before this part of LER(scale). The part is less probable than this."""
        return (
            scale ** len(self.chosen)
            * self.rate
            * float(np.exp(-scale * (self.whole.total_rate - self.total_rate)))
        )

    def factors(self, n: np.ndarray) -> np.ndarray:
        """The same for f(n): among n random events, the expected number of ways to choose the
        faults of this part, if the others suit it.
        """
        total, extra = self.whole.total_rate, len(self.chosen)
        places = np.prod([n - i for i in range(extra)], axis=0)
        return (
            places
            * self.rate
            / total**extra
            * (self.total_rate / total) ** np.maximum(n - extra, 0)
        )

    def map(self, function: Callable, jobs: Iterable[tuple], *limits: float) -> Iterator:
        """As in `Experiment`, with this part as the first argument of the function."""
        return self.whole.map(_on_part, ((self.chosen, function, *job) for job in jobs), *limits)


def _uniform(seeds: np.ndarray, j: int) -> np.ndarray:
    """A random number in [0, 1) for every seed, independent of those with another j and of the
    coins.
    """
    return (random_words(seeds, (1 << 40) + j) >> np.uint64(11)) * 2.0**-53


def _on_part(experiment: Experiment, chosen: tuple[int, ...], function: Callable, *job: Any) -> Any:
    return function(part_of(experiment, chosen), *job)


def part_of(experiment: Experiment, chosen: tuple[int, ...] = ()) -> Experiment:
    """The part with these rare faults, or without any; the experiment itself if it has no rare
    faults. It is kept with the experiment.
    """
    if not hasattr(experiment, "_parts"):
        experiment._classes, experiment._parts = _find_classes(experiment), {}
    if not (chosen or experiment._classes.any()):
        # not from `_parts`: an experiment that contains itself stays in memory with its tables, up
        # to 1.5 GB, when nobody uses it any more
        return experiment
    if chosen not in experiment._parts:
        experiment._parts[chosen] = Part(experiment, experiment._classes, chosen)
    return experiment._parts[chosen]


def _find_classes(experiment: Experiment) -> np.ndarray:
    """The class of every fault: 0 for the ordinary ones, 1, 2, ... for the rare ones, the rarest
    last.
    """
    rates, classes = experiment.rates, np.zeros(len(experiment.rates), np.int64)
    if experiment.total_rate == 0:
        return classes
    # the mean rate of the fault that a random event is
    typical = rates @ rates / experiment.total_rate
    happens = rates > 0
    x = rates[happens] / typical
    classes[happens] = np.where(x < RARE, np.floor(np.log(x) / np.log(RARE)) + 1, x < SELDOM)
    share = np.bincount(classes, rates, 2) / experiment.total_rate
    # seldom faults are special only if there are few even with all rarer ones
    share[1] = share[1:].sum()
    classes[share[classes] >= FEW] = 0
    # every failure needs faults of the next class
    while classes.any() and not _can_fail(Part(experiment, classes, ())):
        classes[classes == classes[classes > 0].min()] = 0
    return np.unique(classes, return_inverse=True)[1]


def far_rarer(experiment: Experiment) -> np.ndarray:
    """Which faults are RARE times rarer than the typical one and get no shots of their own, because
    every failure needs some of them, or because there are so many.
    """
    rates, alone = (
        experiment.rates,
        getattr(experiment, "_rare", np.zeros(len(experiment.rates), bool)),
    )
    return (
        (rates > 0) & (rates < RARE * (rates @ rates) / max(experiment.total_rate, 1e-300)) & ~alone
    )


def needed(lists: float, without: float, chance: float) -> bool:
    """Whether failures need the faults that are `far_rarer`.

    Of so many failing `lists`, so many are `without` any of them. Of all lists of this kind,
    failing or not, that is so with this `chance`. The ratio tells how often the usual faults alone
    fail, compared with all. If less than ten lists without rare faults are to be expected, it says
    nothing, and the answer is yes.
    """
    return without < NEED * lists * chance or lists * chance < 10


def _can_fail(experiment: Experiment) -> bool:
    rng, shots = np.random.default_rng(0), 100
    for n in 1 << np.arange(13):
        seeds = rng.integers(0, 2**64, shots, np.uint64) if experiment.seeded else None
        if experiment.fails(experiment.draw(rng, shots * n), np.full(shots, n), seeds).any():
            return True
    return False


def by_classes(method: Callable[..., Estimate]) -> Callable[..., Estimate]:
    """Lets `method` treat shots with rare faults separately.

    For circuits without such faults nothing changes.
    """

    @wraps(method)
    def run(
        experiment: Experiment,
        *,
        shots: int | None = None,
        seconds: float | None = None,
        rel_err: float | None = None,
        scales: Sequence[float] = (1.0,),
        seed: int = 0,
        **options: Any,
    ) -> Estimate:
        sensible(scales, shots=shots, seconds=seconds, rel_err=rel_err, seed=seed)
        start = time.perf_counter()
        ordinary = part_of(experiment)
        if ordinary is experiment:
            return method(
                experiment,
                shots=shots,
                seconds=seconds,
                rel_err=rel_err,
                scales=scales,
                seed=seed,
                **options,
            ).at_most_one()
        if shots is None and seconds is None and rel_err is None:
            shots = 1_000_000

        def estimate(part: Experiment, share: float, left: int | None) -> Estimate:
            """With a share of the time and of the shots that are left.

            If it refuses, it only knows its own share.
            """
            shots_ = None if left is None else max(1, int(share * left))
            time_ = seconds and share * max(0.1 * seconds, seconds - (time.perf_counter() - start))
            seed_ = int(
                np.random.SeedSequence([seed, len(part.chosen), *part.chosen]).generate_state(1)[0]
            )
            own = dict(options)
            # with rare faults, all shots together can add this much. If that is little, a rough
            # value costs more than it tells
            if part.chosen and "rough" in own:
                own["rough"] = tuple(
                    s for s in own["rough"] if part.factor(s) > FEW * results[ordinary].at(s).ler
                )
            try:
                return method(
                    part,
                    shots=shots_,
                    seconds=time_,
                    rel_err=rel_err,
                    scales=scales,
                    seed=seed_,
                    **own,
                )
            except TooLittleTime as error:
                raise TooLittleTime(
                    error.what, error.seconds * seconds / time_, error.instead
                ) from None
            except TooFewShots as error:
                raise TooFewShots(
                    error.what, error.shots * (shots or left) / shots_, error.instead
                ) from None

        def matters(part: Experiment) -> bool:
            """Whether this part could contribute much if all its shots failed."""
            return any(
                part.factor(s)
                > SMALL * sum(p.factor(s) * r.at(s).ler for p, r in results.items() if _has(r, s))
                for s in scales
                if _has(results[ordinary], s)
            )

        results = {ordinary: estimate(ordinary, FIRST, shots)}
        classes = range(1, experiment._classes.max() + 1)
        others = [
            part_of(experiment, chosen)
            for size in (1, 2)
            for chosen in combinations_with_replacement(classes, size)
        ]
        # If a part takes more shots than its share, the others still get theirs.
        left = None if shots is None else max(shots - results[ordinary].shots, (1 - FIRST) * shots)
        if shots is None and seconds is None:
            # the rare faults need not be known as well as the ordinary ones
            left = max(results[ordinary].shots, 100_000)
        todo = others
        while todo := [part for part in todo if matters(part)]:
            part, *todo = todo
            share = 1 / (1 + len(todo))
            results[part] = estimate(part, share, left)
            left = None if left is None else max(left - results[part].shots, (1 - share) * left)
        result = _join(
            experiment,
            results,
            [part for part in others if part not in results],
            scales,
            options.get("rough", ()),
            seed,
            seconds,
        )
        result.seconds = time.perf_counter() - start
        for e in result.curve or (result,):
            e.warnings = (
                imprecise(experiment, e, (e.scale,) if result.curve else scales, rel_err)
                + e.warnings
            )
        return result.at_most_one()

    return run


def _has(result: Estimate, scale: float) -> bool:
    return result.spectrum is not None or any(
        abs(e.scale - scale) <= 1e-9 * scale for e in (result, *result.curve)
    )


def _join(
    experiment: Experiment,
    results: dict[Experiment, Estimate],
    skipped: list[Experiment],
    scales: Sequence[float],
    rough: Sequence[float],
    seed: int,
    seconds: float | None = None,
) -> Estimate:
    """The logical error rate from its parts, also at the scales `rough`.

    Nothing is known of the skipped ones, so they go into the upper limit.
    """
    first = next(iter(results.values()))
    shots, decodes = (
        sum(r.shots for r in results.values()),
        sum(r.decodes for r in results.values()),
    )
    warnings = tuple(dict.fromkeys(w for r in results.values() for w in r.warnings))
    accepted = (
        acceptance(experiment, (*scales, *rough), seed, seconds) if experiment.postselect else None
    )
    rare = experiment.total_rate - part_of(experiment).total_rate
    details = first.details | {
        "rare faults": int((experiment._classes > 0).sum()),
        "rate of rare faults": rare,
        "parts": {part.chosen: r for part, r in results.items()},
    }

    if first.spectrum is not None:
        spectrum = _join_spectra(experiment, results, skipped)
        run = Run(experiment, seed)
        exact = run.known(min(0.1 * shots, 50_000))[: len(spectrum.f)]
        error, m = np.sqrt(np.diag(spectrum.cov)), len(exact)
        if (n := contradiction(spectrum.f, error, spectrum.more, exact)) is not None:
            raise ValueError(
                f"{first.method} misses failures or finds impossible ones: for {n} fault events it "
                f"gives f = {spectrum.f[n]:.2e}, and the exact value is {exact[n]:.2e}"
            )
        (
            spectrum.f[:m],
            spectrum.more[:m],
            spectrum.joint[:m],
            spectrum.hidden[:m],
            spectrum.cov[:m],
            spectrum.cov[:, :m],
        ) = exact, 0, 0, 0, 0, 0
        if spectrum.groups is not None:
            spectrum.groups[:, :m] = 0
        guessed = {*range(len(first.spectrum.f))} - {s.n for s in first.strata}
        strata = tuple(
            Stratum(
                n,
                float(f),
                *gamma_interval(f, v, more, spectrum.df),
                source="enumerated" if n < m else first.method,
            )
            for n, (f, v, more) in enumerate(zip(spectrum.f, np.diag(spectrum.cov), spectrum.more))
            if np.isfinite(f) and n not in guessed
        )
        everything = Estimate(
            np.nan,
            0,
            1,
            first.method,
            np.nan,
            shots + run.shots,
            decodes + run.decodes,
            0.0,
            strata,
            warnings,
            details,
            spectrum,
            accepted,
            max_scale=max((*scales, *rough)),
        )
        return _warn(
            replace(
                everything.at(scales[0]),
                warnings=warnings + unmeasured(spectrum, scales, True, accepted),
            ),
            rare,
            scales,
            accepted,
        )
    curve: list[Estimate] = []
    for s in scales:
        if not all(_has(r, s) for r in results.values()):
            continue
        value = variance = down = up = possible = 0.0
        said = tuple(dict.fromkeys(w for r in results.values() for w in r.at(s).warnings))
        for part, result in results.items():
            factor, e = part.factor(s), result.at(s)
            possible = max(possible, factor * e.possible)
            value, variance = value + factor * e.ler, variance + (factor * e.std_err) ** 2
            # A part whose shots nearly all fail has the upper limit 1, however large its error is.
            down, up = (
                down + (factor * (e.ler - e.low)) ** 2,
                up + (factor * max(e.high - e.ler, Z95 * e.std_err)) ** 2,
            )
        high = value + np.sqrt(up) + sum(part.factor(s) for part in skipped)
        interval, error = (value, value - np.sqrt(down), min(1.0, high)), np.sqrt(variance)
        if accepted is not None:
            share, spread = accepted.total(s)[:2]
            interval, error, possible = (
                divide(interval, accepted.interval(s)),
                np.hypot(error, value * np.sqrt(spread) / share) / share,
                possible / share,
            )
        result = Estimate(
            *map(float, interval),
            first.method,
            float(error),
            shots,
            decodes,
            details=details,
            scale=s,
            max_scale=max(scales),
            possible=min(1.0, possible),
            acceptance=accepted,
        )
        curve.append(
            _warn(
                allow_for_possible(replace(result, warnings=said + hardly_met(result))),
                rare,
                (s,),
                accepted,
            )
        )
    curve[0].curve = tuple(curve)
    return curve[0]


def _warn(
    result: Estimate, rare: float, scales: Sequence[float], accepted: Spectrum | None
) -> Estimate:
    for s in scales:
        if (
            limit := (s * rare) ** 3 / 6 / (1.0 if accepted is None else accepted.total(s)[0])
        ) > SMALL * result.at(s).ler:
            return replace(
                result,
                warnings=(
                    *result.warnings,
                    "failures that need three rare faults at once may be missing: at noise scale "
                    f"{s:g} up to {limit:.1e}",
                ),
            )
    return result


def _join_spectra(
    experiment: Experiment, results: dict[Experiment, Estimate], skipped: list[Experiment]
) -> Spectrum:
    """f(n) = sum over the parts of factors(n) times their f(n - number of chosen faults)."""
    size = max(len(result.spectrum.f) + len(part.chosen) for part, result in results.items())
    n = np.arange(size)
    f, cov, more, df, groups, (joint, hidden) = (
        np.zeros(size),
        np.zeros((size, size)),
        np.zeros(size),
        np.inf,
        [],
        np.zeros((2, size)),
    )
    for part, result in results.items():
        extra, factor, s = len(part.chosen), part.factors(n), result.spectrum
        one, error, gain = np.full(size, np.nan), np.zeros((size, size)), np.ones(size)
        here = slice(extra, extra + len(s.f))
        one[here], error[here, here], gain[here] = s.f, s.cov, np.where(np.isfinite(s.f), s.more, 1)
        # of rare faults, unknown strata raise the upper limit a little; else they stay unknown
        f += factor * (np.nan_to_num(one) if extra else one)
        cov += factor[:, None] * error * factor
        more, df = np.maximum(more, factor * gain), min(df, s.df)
        for all_, its in ((joint, s.joint), (hidden, s.hidden)):
            if its is not None:
                all_[here] = np.maximum(all_[here], factor[here] * its)
        if s.groups is not None:
            groups.append(np.zeros((len(s.groups), size)))
            groups[-1][:, extra : extra + s.groups.shape[1]] = s.groups
            groups[-1] *= factor
    more = np.maximum(more, sum((part.factors(n) for part in skipped), np.zeros(size)))
    return Spectrum(
        experiment.total_rate,
        f,
        cov,
        more,
        df,
        np.concatenate(groups) if groups else None,
        joint,
        hidden,
    )
