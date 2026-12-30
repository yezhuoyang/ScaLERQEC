"""A noisy circuit together with a decoder: what all estimators of this package work on.

One shot is a list of independent fault events. Their number n is a Poisson variable with mean
`total_rate`, and each event is column c of the fault table with probability rates[c] / total_rate.
Therefore

    LER = sum over n of Pois(n; total_rate) * f(n),    f(n) = P(failure | n events),

for every noise model, and f(n) does not change when all rates are scaled together.
"""

from __future__ import annotations

import itertools
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from functools import cached_property, wraps
from typing import Any, TypeVar, cast

import numpy as np

from .. import _engine
from ..decoding import MARKS, Decoder
from ..event import event
from ..postselection import resolved
from ..sampling import CircuitLike, FaultModel, circuit_text, unpack
from . import workers as processes
from .estimate import Doubt, Estimate, doubts

# what the methods keep with an experiment. It belongs to this one, not to its variants with other
# rates
KEPT = ("_chains", "_kinds", "_parts", "_louder", "_sectors")


class Draws:
    """Independent draws of columns with given rates.

    The engine makes them, with C code that is proved to give this law (`EventSampler.law_sample` in
    verified/README.md).
    """

    def __init__(self, rates: np.ndarray):
        n, none = len(rates), np.zeros(0, np.uint32)
        table = _engine.FaultTable(
            1,
            0,
            np.zeros(n + 1, np.uint64),
            none,
            rates,
            np.zeros(n, np.uint32),
            np.zeros(1, np.uint64),
            none,
            none,
        )
        # only its events are used, so the columns are empty
        self._sampler = _engine.EventSampler(table)

    def __call__(self, rng: np.random.Generator, size: int | tuple[int, ...]) -> np.ndarray:
        """Independent random faults, an array of this size."""
        total = int(np.prod(size))
        # it draws for shots: here with 64 events each
        counts = np.full(-(-total // 64), 64, np.uint32)
        return self._sampler.sample(counts, int(rng.integers(0, 2**64, dtype=np.uint64)), 1)[1][
            :total
        ].reshape(size)


class Experiment:
    """Shots of a circuit, judged by a decoder.

    A shot fails when the decoder predicts any observable wrongly. What is listed in `postselect`
    discards shots, and a discarded shot does not count as a failure: the number of a detector if it
    fires, the tag of some detectors, such as "flag", if any of them fires, and the name of an
    observable, such as "L2", if the decoder predicts it wrongly. The last is for logical outcomes
    that are known beforehand, such as those of a distillation: they are compared after correction.
    A condition is a function of all detection events, or of what the decoder makes of them: see
    `scalerqec.postselection`.

    Faults that neither the decoder nor the observables nor the post-selection can see are left out:
    `table`, `rates` and `total_rate` describe the others. (Matching does not use the detectors of
    the other basis in a memory experiment, for example.)

    With workers > 1, `map` runs jobs in that many processes. A script needs `if __name__ ==
    "__main__":` for this only if the decoder is defined in the script itself.

    Threads of one program should not share an Experiment: the methods count the calls of its
    decoder. If another thread calls it at the same time, the results are still right, but the same
    seed does not give the same numbers again.
    """

    # two equal faults without a group cancel each other, so a shot depends only on the set that
    # remains
    cancels = True

    noise: str  # what `scalerqec.inputs.experiment` says about it
    lines: tuple[str, ...] = ()  # of a specification, one for each observable
    _sectors: Any  # see KEPT

    def __init__(
        self, circuit: CircuitLike, decoder: Any = None, *, postselect: Any = (), workers: int = 1
    ):
        if not (isinstance(workers, (int, np.integer)) and workers >= 1):
            raise ValueError(f"workers must be a number of processes, at least 1, not {workers!r}")
        self.text = circuit_text(circuit)
        self.decoder = decoder if isinstance(decoder, Decoder) else Decoder(self.text, decoder)
        self.postselect = resolved(postselect, self.text)
        self.workers = workers
        self._pool: ProcessPoolExecutor | None = None
        self._compile()
        if self.model.num_observables == 0:
            raise ValueError("the circuit has no observable, so it cannot fail")
        self._draws = Draws(self.rates)

    def _compile(self) -> None:
        self.model = FaultModel(self.text)
        detectors = self.model.num_detectors
        if (
            self.decoder.num_detectors != detectors
            or self.decoder.num_observables != self.model.num_observables
        ):
            raise ValueError(
                "the decoder was built for a circuit with other detectors or observables"
            )
        # detectors that can change the outcome of a shot
        self.sees = self.decoder.sees | self._select(detectors, self.model.num_observables)
        self.table = table = _restrict(self.model.table, self.sees)
        self.rates, self.total_rate = table.rate, float(table.rate.sum())
        self._sampler: _engine.Sampler | None = None
        # Fair coins (noise with p = 1/2, random detectors) become a function of a per-shot seed.
        self._events = _engine.EventSampler(
            _engine.FaultTable(
                detectors,
                table.observables,
                table.start,
                table.bits,
                table.rate,
                table.group,
                np.zeros(1, np.uint64),
                np.zeros(0, np.uint32),
                table.constant,
            )
        )
        self.words = self._events.layout.words
        self._coins = np.zeros((len(table.coin_start) - 1, self.words), np.uint64)
        for row, a, b in zip(self._coins, table.coin_start, table.coin_start[1:]):
            for bit in map(int, table.coin_bits[int(a) : int(b)]):
                if bit >= detectors:  # observables start at a new byte
                    bit += -detectors % 8
                row[bit // 64] ^= np.uint64(1 << bit % 64)

    def _select(self, detectors: int, observables: int) -> np.ndarray:
        """Reads `postselect`. Returns which detectors it looks at."""
        numbers = [
            [x for x in self.postselect if isinstance(x, int)],
            [int(x[1:]) for x in self.postselect if isinstance(x, str)],
        ]
        masks = np.zeros(detectors, bool), np.zeros(observables, bool)
        for mine, mask, what in zip(numbers, masks, ("a detector", 'an observable, such as "L0",')):
            if any(not 0 <= i < len(mask) for i in mine):
                raise ValueError(f"postselect names {what} that does not exist")
            mask[mine] = True
        if observables and masks[1].all():
            raise ValueError("postselect names all observables, so none is left that can fail")
        self._discard, checks = (np.packbits(mask, bitorder="little") for mask in masks)
        self._checks = checks if checks.any() else None  # observables that discard a shot
        conditions = [x for x in self.postselect if not isinstance(x, (int, str))]
        self._conditions, seen = (
            zip(*(x.on(self.text, self.decoder) for x in conditions)) if conditions else ((), ())
        )
        # whether it takes the decoder to tell which shots are kept
        self.slow_to_keep = self._checks is not None or any(x.decodes for x in conditions)
        return np.logical_or.reduce([masks[0], *seen])

    @property
    def seeded(self) -> bool:
        """Whether the outcome of a shot depends on more than its fault events."""
        return len(self._coins) > 0

    @property
    def sets(self) -> bool:
        """Whether a shot depends on nothing but the set of faults that remains when equal ones
        cancel, and the outcomes that `worlds` lists.
        """
        return self.cancels

    def worlds(self, limit: int) -> tuple[np.ndarray, np.ndarray] | None:
        """Seeds that stand for all outcomes of the fair coins, and the probabilities of these
        outcomes. None if there are more than `limit`.

        If a shot needs its seed for more than coins (leakage: `cancels` is False), this holds for
        shots without events only.
        """
        if not self.seeded:
            return np.zeros(1, np.uint64), np.ones(1)
        if not self.cancels:
            seeds = np.arange(64, dtype=np.uint64)
            rows = self._render(np.zeros(0, np.uint32), np.zeros(64, np.uint32), seeds)
            return (seeds[:1], np.ones(1)) if (rows == rows[0]).all() else None
        coins = len(self._coins)
        if 2**coins > limit:
            return None
        seeds = np.arange(64 << coins, dtype=np.uint64)  # each outcome occurs about 64 times
        return np.unique(self._outcomes(seeds), return_index=True)[1].astype(np.uint64), np.full(
            2**coins, 0.5**coins
        )

    def _outcomes(self, seeds: np.ndarray) -> np.ndarray:
        """How the fair coins fall for every seed, one bit for each of them."""
        return sum(
            (
                (random_words(seeds, j) & np.uint64(1)) << np.uint64(j)
                for j in range(len(self._coins))
            ),
            np.zeros(len(seeds), np.uint64),
        )

    def draw(self, rng: np.random.Generator, size: int | tuple[int, ...]) -> np.ndarray:
        """Independent fault events (columns of the fault table)."""
        return self._draws(rng, size)

    def wake(self) -> None:
        """Shows a syndrome to the decoder, if there is one that it must be able to decode: some
        compile themselves then.
        """
        if self.total_rate:
            n = int(self.total_rate) + 1
            rows = self._render(
                self.draw(np.random.default_rng(0), 8 * n),
                np.full(8, n, np.uint32),
                np.arange(8, dtype=np.uint64) if self.seeded else None,
            )
            det = self._split(rows)[0]
            det = self._for_decoder(det[self._passes(det)])
            self.decoder(det[det.any(axis=1)][:1], again=True)

    def exact(self, seconds: float, wanted: bool) -> tuple[Estimate, str] | None:
        """The exact logical error rate and how it was found, if this kind of experiment has a way of
        its own that takes no longer than so many `seconds`. If it is `wanted`, an error says why
        not.
        """
        return None

    @property
    def remarks(self) -> tuple[str, ...]:
        """What the shots have shown until now that belongs into the answer, in sentences."""
        return ()

    @property
    def details(self) -> dict[str, Any]:
        """The same in numbers."""
        return {}

    def fails(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None = None
    ) -> np.ndarray:
        """Whether each shot fails; shot i has the next counts[i] entries of `events`.

        What the events leave open is a function of seeds[i] (needed only if `seeded`).
        """
        return self._judge(self._render(events, np.asarray(counts, np.uint32), seeds))

    def accepts(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None = None
    ) -> np.ndarray:
        """Whether each shot (given as in `fails`) survives post-selection.

        It is decoded only if it must be (`slow_to_keep`).
        """
        return self._kept(self._render(events, np.asarray(counts, np.uint32), seeds))

    def judge(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Whether the decoder is wrong about each shot, and how many entries of `postselect`
        discard it. A shot `fails` if the decoder is wrong and none of them does.
        """
        return self._judge_all(self._render(events, np.asarray(counts, np.uint32), seeds))

    def _render(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None
    ) -> np.ndarray:
        rows = self._events.render(counts, events, 0, 1)
        if self.seeded:
            if seeds is None:
                raise ValueError(
                    "this circuit has random detectors or noise of probability 1/2: pass one seed "
                    "per shot"
                )
            for j, coin in enumerate(self._coins):
                rows[(random_words(seeds, j) & np.uint64(1)).astype(bool)] ^= coin
        return rows

    def failures(self, shots: int, seed: int, first: int = 0, threads: int = 1) -> tuple[int, int]:
        """(failures, kept shots) among the shots first ... first + shots - 1 of the stream `seed`.

        `first` must be a multiple of `chunk_shots`. Only shots in which something happened are
        decoded.
        """
        rows = self._nonzero_rows(shots, seed, first, threads)
        quiet = shots - len(rows)
        fails, stays, marks = self._quiet if quiet else (False, False, ())
        if marks:  # such as no answer for a shot without detection events
            self.decoder.counts.update(dict.fromkeys(("shots", *marks), quiet))
        failed, kept = self._verdicts(rows, may_guess=True)
        return int(failed.sum()) + quiet * fails, int(kept.sum()) + quiet * stays

    def failures_at(self, scale: float, shots: int, *seed: int) -> tuple[int, int]:
        """(failures, kept shots) among so many shots at `scale` times the noise.

        Without the preparations of `monte_carlo.louder`: for a few shots.
        """
        rng = np.random.default_rng([*seed, 0x10D])
        counts = rng.poisson(scale * self.total_rate, shots)
        rows = self._render(
            self.draw(rng, int(counts.sum())),
            counts.astype(np.uint32),
            rng.integers(0, 2**64, shots, np.uint64) if self.seeded else None,
        )
        failed, kept = self._verdicts(rows, may_guess=True)
        return int(failed.sum()), int(kept.sum())

    @property
    def event(self) -> str:
        """What the logical error rate is the probability of, of the shots that are kept."""
        some = range(self.model.num_observables)
        if self._checks is not None:  # these discard a shot
            some = np.flatnonzero(~unpack(self._checks[None], len(some))[0]).tolist()
        return event(some, self.lines, silent=self.decoder.can_fail)

    @property
    def keeps_quiet(self) -> bool:
        """Whether the conditions of the post-selection let a shot pass in which no fault happens."""
        row = self._render(np.zeros(0, np.uint32), np.zeros(1, np.uint32), np.zeros(1, np.uint64))
        return not any(discards(self._split(row)[0])[0] for discards in self._conditions)

    @cached_property
    def _quiet(self) -> tuple[bool, bool, tuple[str, ...]]:
        """The verdict if nothing happened, and what is the matter with the answer of the decoder then:
        some of the `MARKS`.

        There are no such shots if an error is certain, and the decoder may refuse to explain one.
        """
        decoder = self.decoder
        before = decoder.counts.copy()
        failed, kept = self._verdicts(np.zeros((1, self.words), np.uint64))
        marks = tuple(mark for mark in MARKS if decoder.counts[mark] > before[mark])
        decoder.counts.clear()
        decoder.counts.update(before)  # it is no shot
        return bool(failed[0]), bool(kept[0]), marks

    def _counted(self, before: Counter[str]) -> tuple[Counter[str], str]:
        """What the decoder has counted since then, and of what."""
        counts = self.decoder.counts - before
        return counts, f"of the {counts['shots']:,} shots that it had to decode"

    @property
    def chunk_shots(self) -> int:
        """How many shots the sampler draws from one random stream: jobs are multiples of it."""
        return self._ordinary.chunk_shots

    @property
    def _ordinary(self) -> _engine.Sampler:
        if self._sampler is None:
            self._sampler = _engine.Sampler(self.table)
        return self._sampler

    def _nonzero_rows(self, shots: int, seed: int, first: int, threads: int) -> np.ndarray:
        return self._ordinary.nonzero_rows(shots, seed, first, threads)

    def _split(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Bit-packed detectors and observables."""
        layout = self._events.layout
        data = np.ascontiguousarray(rows).view(np.uint8).reshape(len(rows), 8 * layout.words)
        return data[:, : layout.det_bytes], data[
            :, layout.det_bytes : layout.det_bytes + layout.obs_bytes
        ]

    def _verdicts(self, rows: np.ndarray, may_guess: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Whether each shot is kept and fails, and whether it is kept.

        Those that a detector discards are not decoded.
        """
        det, obs = self._split(rows)
        kept = self._passes(det)
        some = slice(None) if kept.all() else kept.copy()
        wrong, failed = (
            self.decoder.mistakes(self._for_decoder(det[some]), obs[some], may_guess=may_guess),
            np.zeros(len(rows), bool),
        )
        if self._checks is not None:
            stays = ~(wrong & self._checks).any(axis=1)
            kept[some], wrong = stays, wrong * stays[:, None]
        failed[some] = wrong.any(axis=1)
        return failed, kept

    def _passes(self, det: np.ndarray) -> np.ndarray:
        """Whether neither a detector nor a condition discards each shot."""
        kept = ~(det & self._discard).any(axis=1)
        for discards in self._conditions:
            kept[kept] = ~discards(det[kept])
        return kept

    def _for_decoder(self, det: np.ndarray) -> np.ndarray:
        """Without the detectors that only conditions look at: a decoder may refuse what it cannot
        explain. (Other detectors that it does not know have discarded the shot.)
        """
        return det & np.packbits(self.decoder.sees, bitorder="little") if self._conditions else det

    def _kept(self, rows: np.ndarray) -> np.ndarray:
        return (
            self._passes(self._split(rows)[0]) if self._checks is None else self._verdicts(rows)[1]
        )

    def _judge(self, rows: np.ndarray, may_guess: bool = False) -> np.ndarray:
        return self._verdicts(rows, may_guess)[0]

    def _judge_all(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        det, obs = self._split(rows)
        alarms = sum(
            (discards(det) for discards in self._conditions),
            np.bitwise_count(det & self._discard).sum(axis=1, dtype=np.int64),
        )
        out = alarms > 0
        wrong = np.zeros_like(obs)
        wrong[~out] = self.decoder.mistakes(self._for_decoder(det[~out]), obs[~out])
        if out.any():
            wrong[out] = _mistakes(
                self.decoder, det[out] & np.packbits(self.decoder.sees, bitorder="little"), obs[out]
            )
        if self._checks is not None:
            alarms += np.bitwise_count(wrong & self._checks).sum(axis=1, dtype=np.int64)
            wrong &= ~self._checks
        return wrong.any(axis=1), alarms

    # Jobs in other processes. A job is a tuple of arguments for function(experiment, *job).

    def __reduce__(self):
        return _rebuild, (type(self), self.text, self.decoder, self.postselect)

    def map(
        self, function: Callable, jobs: Iterable[tuple], deadline: float = np.inf, least: int = 1
    ) -> Iterator:
        """``function(experiment, *job)`` for every job, in order.

        At most 2 * workers jobs are started ahead, so `jobs` may be endless; stop iterating when
        you have enough. After the first `least` jobs, one is started only if half of it can be done
        before the `deadline` (a time of time.perf_counter), to judge by those that are done.
        """
        jobs, running = iter(jobs), deque()
        # jobs, the seconds that they took, and those of a job in which most of this time was spent
        done, took, typical = 0, 0.0, 0.0

        def late() -> bool:
            """A process begins the next job when it has done those before it.

            Of what they are doing now, about half is done.
            """
            before = max(0.0, len(running) / self.workers - 0.5)
            return (
                len(running) + done >= least
                and time.perf_counter() + (before + 0.5) * typical > deadline
            )

        def count(seconds: float) -> None:
            nonlocal done, took, typical
            done, took = done + 1, took + seconds
            typical += (seconds - typical) * seconds / max(took, 1e-9)

        if self.workers <= 1:
            while not late() and (job := next(jobs, None)) is not None:
                start = time.perf_counter()
                result = function(self, *job)
                count(time.perf_counter() - start)
                yield result
            return
        try:
            pool = self._workers()
            while True:
                while (
                    len(running) < 2 * self.workers
                    and not late()
                    and (job := next(jobs, None)) is not None
                ):
                    running.append(pool.submit(processes.run, _run, function, job))
                if not running:
                    return
                result, seconds, counts = running.popleft().result()
                count(seconds)
                self.decoder.counts.update(counts)
                yield result
        except (BrokenProcessPool, BrokenPipeError):  # a pipe breaks if one ends while it starts
            self.close()
            raise processes.broken(self) from None
        finally:
            for future in running:
                future.cancel()

    def _workers(self) -> ProcessPoolExecutor:
        """The worker processes: new ones if the old ones have ended since the last call, as after
        Ctrl+C while they started.
        """
        try:
            if self._pool is not None:
                self._pool.submit(int)
        except BrokenProcessPool:
            self._pool = None
        if self._pool is None:
            self._pool = processes.start(self.workers, _set_up, self)
        return self._pool

    def close(self) -> None:
        """End the worker processes, and give back the memory of what the methods keep with the
        experiment.
        """
        if self._pool is not None:
            self._pool.shutdown(cancel_futures=True)
            self._pool = None
        for name in KEPT:
            self.__dict__.pop(name, None)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def _mistakes(decoder: Decoder, det: np.ndarray, obs: np.ndarray) -> np.ndarray:
    """What the decoder predicts wrongly.

    It was made for shots that are kept, and may refuse others: all their observables count as
    wrong.
    """
    try:
        return decoder.mistakes(det, obs)
    except ValueError:
        if len(det) == 1:
            return np.full_like(obs, 255)
        half = len(det) // 2
        return np.concatenate(
            [_mistakes(decoder, det[:half], obs[:half]), _mistakes(decoder, det[half:], obs[half:])]
        )


def _restrict(table: _engine.FaultTable, keep: np.ndarray) -> _engine.FaultTable:
    """The table without the detectors that nobody looks at.

    Faults that now flip the same bits are merged.

    A fault that flips nothing is dropped, except in a group of exclusive faults, where it can keep
    others out.
    """
    if keep.all():
        return table
    keep = np.append(keep, np.ones(table.observables, bool))

    def cut(start: np.ndarray, bits: np.ndarray) -> list[bytes]:
        kept = keep[bits]
        ends = np.append(0, np.cumsum(kept))[start.astype(np.int64)].tolist()
        bits = bits[kept]
        return [bits[a:b].tobytes() for a, b in itertools.pairwise(ends)]

    def join(sets: Iterable[bytes]) -> tuple[np.ndarray, np.ndarray]:
        sets = list(sets)
        return np.cumsum([0] + [len(s) // 4 for s in sets]).astype(np.uint64), np.frombuffer(
            b"".join(sets), np.uint32
        )

    rates: dict[tuple[bytes, int], float] = {}
    for column, rate, group in zip(
        cut(table.start, table.bits), table.rate.tolist(), table.group.tolist()
    ):
        if column or group:
            rates[column, group] = rates.get((column, group), 0.0) + rate
    coins = join(coin for coin in cut(table.coin_start, table.coin_bits) if coin)
    return _engine.FaultTable(
        table.detectors,
        table.observables,
        *join(column for column, _ in rates),
        np.array(list(rates.values()), float),
        np.array([group for _, group in rates], np.uint32),
        *coins,
        table.constant[keep[table.constant]],
    )


def _rebuild(kind: type, text: str, decoder: Decoder, postselect: tuple) -> Experiment:
    return kind(text, decoder, postselect=postselect)


_experiment: Experiment | None = None  # in a worker process


def _set_up(experiment: Experiment) -> None:
    global _experiment
    _experiment = experiment


def _run(function: Callable, job: tuple) -> tuple[Any, float, Counter[str]]:
    """A result, the seconds that it took, and the counts of the decoder for these shots."""
    decoder, start = _experiment.decoder, time.perf_counter()
    before = decoder.counts.copy()
    result = function(_experiment, *job)
    return result, time.perf_counter() - start, decoder.counts - before


Method = TypeVar("Method", bound=Callable[..., Estimate])


def tells_doubts(method: Method) -> Method:
    """A method that also says for how many shots the decoder had no answer or broke a promise."""

    @wraps(method)
    def told(experiment: Experiment, *args: Any, **options: Any) -> Estimate:
        decoder = experiment.decoder
        before = decoder.counts.copy()
        result = method(experiment, *args, **options)
        if said := doubts(decoder, *experiment._counted(before)):
            for e in {id(e): e for e in (result, *result.curve)}.values():
                e.warnings = (*(w for w in e.warnings if not isinstance(w, Doubt)), *said)
        return result

    return cast(Method, told)


def random_words(seeds: np.ndarray, j: int) -> np.ndarray:
    """The j-th 64 random bits of every seed (SplitMix64)."""
    x = np.asarray(seeds, np.uint64) + np.uint64((j + 1) * 0x9E3779B97F4A7C15 % 2**64)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))
