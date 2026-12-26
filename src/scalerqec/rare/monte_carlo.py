"""Plain Monte Carlo sampling: slow for rare events, but it assumes nothing."""

from __future__ import annotations

import time
import weakref
from collections.abc import Callable, Iterable, Iterator
from typing import Any

import numpy as np
from scipy.special import betaincinv

from .. import _engine
from ..decoding import FULL
from .estimate import NOTHING_SEEN, Estimate, binomial_interval, sensible
from .experiment import KEPT, Experiment


def _batch(experiment: Experiment, shots: int, seed: int, first: int) -> tuple[int, int, int, int]:
    before = experiment.decoder.decoded
    failures, kept = experiment.failures(shots, seed, first)
    return shots, failures, kept, experiment.decoder.decoded - before


def _fitting(experiment: Experiment, left: float, goal: float) -> tuple[float, bool]:
    """How many shots to judge at once if it shall take `goal` seconds to draw them and as many to
    decode them, and so many are `left`. The last batch tells it: its shots, how many of them the
    decoder got, how long this took, and the time to draw a shot. Also returns whether it was about
    as large as that.
    """
    shots, decoded, seconds, draw = experiment._last
    limit, size, quickest = 4 * shots, goal / (draw + 1e-9 * goal), experiment.decoder.quickest
    if quickest < np.inf:
        # Some decoders need a time for every call, to write files or to reach another computer, and
        # hardly any for one more syndrome.
        each = (
            max((seconds - quickest) / (decoded - 1), 0.1 * seconds / decoded)
            if decoded > 1
            else max(seconds, quickest)
        )
        call = max(quickest - each, 0.0)
        # Such a call may take four times as long as an empty one, and BP+OSD is faster with FULL
        # syndromes. But chance decides how many there will be.
        work = min(
            max(
                goal - call, 3 * call, min(FULL * each, left / 10 - call), 2 * each * (decoded == 1)
            ),
            (left - call) / 2,
        )
        # 100 MB: many decoders want a byte for every detector
        most = min(max(work / each, 1), 1e8 / max(1, experiment.decoder.num_detectors))
        size = 1 / (1 / size + max(decoded, 1) / shots / most)
    # A few syndromes can be unusually easy, and it can be chance that only few shots needed the
    # decoder.
    return (size if decoded >= 16 else min(size, limit)), size <= limit


def monte_carlo(
    experiment: Experiment,
    *,
    failures: int | None = None,
    shots: int | None = None,
    seconds: float | None = None,
    seed: int = 0,
) -> Estimate:
    """Sample until the given number of failures, of shots, or of seconds is reached, whichever is
    first.

    Stopping at the K-th failure makes failures / shots too large on average. Here the shot N at
    which the K-th failure happened gives the unbiased estimate (K - 1) / (N - 1) and an exact
    interval. Then N is in details["stopped_at"] and K in details["stopped_after"]: the result rests
    on these, and `shots` and details["failures"] count the rest of the last batch, too. With
    post-selection, the LER refers to the shots that were kept, and so does N.
    """
    sensible(shots=shots, seconds=seconds, seed=seed)
    if failures is None and shots is None and seconds is None:
        failures = 100
    if failures is not None and failures < 3:
        raise ValueError("stop at 3 or more failures")
    if seconds == np.inf:
        seconds = None
    start = time.perf_counter()
    chunk, decoder = experiment.chunk_shots, experiment.decoder
    planned = position = 0  # shots so far, and where the next batch begins in the random stream
    drawn = failed = kept_total = decodes = 0
    # since when the speed is measured, and the shots until then: all, and those that were kept
    measured = start, 0, 0

    def jobs(size: float) -> Iterator[tuple[int, int, int]]:
        nonlocal planned, position
        size = int(min(size, 1 << 24))
        size = max(1, size if size < chunk else size // chunk * chunk)
        while (shots is None or planned < shots) and (
            seconds is None or planned == 0 or time.perf_counter() - start < seconds
        ):
            n, first = size if shots is None else min(size, shots - planned), position
            planned, position = planned + n, position - (-n // chunk) * chunk
            yield n, seed, first

    def batches() -> Iterator[tuple[int, int, int, int]]:
        # A few batches of growing size show how many shots need the decoder, and what they cost.
        # All others have one size. Without a time limit it does not follow from the clock: the
        # result does not depend on the machine or the workers.
        nonlocal measured

        def fit() -> tuple[float, bool]:
            """A batch takes a tenth of the time that is left, or if nobody knows when there will be
            `failures` enough, a tenth of the time so far. There is none if a single call of the
            decoder would end more than 10 % or 2 s too late, or if less than half of it would be in
            time. (Not after its first one: some decoders are compiled then.)
            """
            passed = time.perf_counter() - start
            left = max(seconds - passed, 1e-9)
            if decoder.quickest - left > min(left, max(2.0, 0.1 * seconds)) and decoder.decoded > 1:
                return 0, True
            return _fitting(
                experiment,
                left,
                0.1 * min(max(left, 0.1 * seconds), np.inf if failures is None else 1 + passed),
            )

        size, enough, number = chunk, False, 0
        # as after the last batch of another run, such as a pilot. If there was none: one shot that
        # needs the decoder, at most
        if seconds is not None:
            size = (
                fit()[0]
                if "_last" in vars(experiment)
                else 1
                if experiment.seeded
                else min(chunk, 1 / (experiment.total_rate + 1e-9))
            )
        while not enough:
            began, before = time.perf_counter(), decoder.seconds
            job = next(jobs(size), None)
            if job is None:
                return
            # the first batches are small, and the first calls of a decoder can be slow
            if job[0] > drawn - measured[1]:
                measured = began, drawn, kept_total
            n, _, _, decoded = result = _batch(experiment, *job)
            spent = decoder.seconds - before
            experiment._last = n, decoded, spent, (time.perf_counter() - began - spent) / n
            yield result
            number += 1
            if seconds is None:
                size, enough = (
                    (max(decoder.batch, FULL) / decoded * n, True)
                    if decoded >= 100
                    else (4 * n, False)
                )
                continue
            size, enough = fit()
            if not size:
                return
            # one process goes on like this. The first call of a decoder can be a slow one, so it
            # does not count alone
            enough &= experiment.workers > 1 < number
        yield from experiment.map(
            _batch, jobs(size), np.inf if seconds is None else start + seconds
        )

    details: dict[str, int] = {}
    for number, (n, bad, kept, decoded) in enumerate(batches()):
        drawn, decodes = drawn + n, decodes + decoded
        if failures is not None and failed + bad >= failures:
            # The kept shots of a batch are exchangeable: given their number, the failures sit at
            # random places.
            places = np.random.default_rng([seed, number]).choice(
                kept, bad, replace=False, shuffle=False
            )
            missing = failures - failed
            total = kept_total + int(np.partition(places, missing - 1)[missing - 1]) + 1
            ler = (failures - 1) / (total - 1)
            low = betaincinv(failures, total - failures + 1, 0.025)
            high = betaincinv(failures, total - failures, 0.975) if total > failures else 1.0
            failed, kept_total = failed + bad, kept_total + kept
            details |= {"stopped_at": total, "stopped_after": failures}
            break
        failed, kept_total = failed + bad, kept_total + kept
    else:
        ler = failed / kept_total if kept_total else np.nan
        low, high = binomial_interval(failed, kept_total) if kept_total else (0.0, 1.0)
    warnings = (
        ()
        if failed
        else (
            NOTHING_SEEN if kept_total else "the post-selection kept no shot, so nothing is known",
        )
    )
    # The variance of (K - 1) / (N - 1) is close to ler^2 (1 - ler) / (K - 2), that of K / N to ler
    # (1 - ler) / N.
    count = failures - 2 if "stopped_at" in details else failed
    # If all shots failed, the next one need not.
    error = ler * np.sqrt(max(1 - ler, 1 / kept_total) / count) if count else np.inf
    since, _, kept_before = measured
    # kept shots per second
    details |= {
        "failures": failed,
        "kept": kept_total,
        "speed": max(kept_total - kept_before, 1) / max(time.perf_counter() - since, 1e-9),
    }
    return Estimate(
        float(ler),
        float(low),
        float(high),
        "monte_carlo",
        float(error),
        drawn,
        decodes,
        time.perf_counter() - start,
        warnings=warnings,
        details=details,
    )


# At another noise scale


class _Louder(Experiment):
    """The same circuit and decoder, with all rates of the noise multiplied by `scale`.

    Only for `monte_carlo`.
    """

    def __init__(self, whole: Experiment, scale: float):
        self.__dict__.update(
            (name, value) for name, value in whole.__dict__.items() if name not in (*KEPT, "_last")
        )
        # that one keeps this one, and a circle would stay in memory
        self.whole, self.scale, self.total_rate = (
            weakref.proxy(whole),
            scale,
            scale * whole.total_rate,
        )
        # then the sampler of Monte Carlo is used, which no other method shares
        self.plain = type(whole) is Experiment
        if self.plain:
            t = whole.table
            self.table = _engine.FaultTable(
                t.detectors,
                t.observables,
                t.start,
                t.bits,
                scale * t.rate,
                t.group,
                t.coin_start,
                t.coin_bits,
                t.constant,
            )
            self._sampler = None

    def failures(self, shots: int, seed: int, first: int = 0, threads: int = 1) -> tuple[int, int]:
        if self.plain:
            return super().failures(shots, seed, first, threads)
        return failures_at(self.whole, self.scale, shots, seed, first)

    def _render(self, *shots: np.ndarray) -> np.ndarray:
        return self.whole._render(*shots)

    @property
    def seeded(self) -> bool:
        return self.whole.seeded

    @property
    def chunk_shots(self) -> int:
        return super().chunk_shots if self.plain else self.whole.chunk_shots

    def map(self, function: Callable, jobs: Iterable[tuple], *limits: float):
        return self.whole.map(_on_louder, ((self.scale, function, *job) for job in jobs), *limits)


def _on_louder(experiment: Experiment, scale: float, function: Callable, *job: Any) -> Any:
    return function(louder(experiment, scale), *job)


def louder(experiment: Experiment, scale: float) -> Experiment:
    """The experiment at `scale` times the noise, for `monte_carlo`.

    It is kept with the experiment, because workers need it for every job.
    """
    if scale == 1:
        return experiment
    known = experiment.__dict__.setdefault("_louder", {})
    if scale not in known:
        known[scale] = _Louder(experiment, scale)
    return known[scale]


def failures_at(experiment: Experiment, scale: float, shots: int, *seed: int) -> tuple[int, int]:
    """(failures, kept shots) among so many shots at `scale` times the noise.

    Without the preparations of `louder`: for a few shots.
    """
    e, rng = experiment, np.random.default_rng([*seed, 0x10D])
    counts = rng.poisson(scale * e.total_rate, shots)
    rows = e._render(
        e.draw(rng, int(counts.sum())),
        counts.astype(np.uint32),
        rng.integers(0, 2**64, shots, np.uint64) if e.seeded else None,
    )
    failed, kept = e._verdicts(rows, may_guess=True)
    return int(failed.sum()), int(kept.sum())
