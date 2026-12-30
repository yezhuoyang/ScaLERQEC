"""Programs for the methods that make rare failures frequent.

These methods choose the faults of a shot themselves: a list of columns c, each with its rate, and
then a shot is a function of this list and of a seed. In a program nobody knows beforehand which
faults a shot can have, because it depends on the path. So here a column is a *place*: number j among
the faults with the rate r that the shot meets on its path, whatever they are there. If the numbers of
faults are drawn from Poisson's law and the columns in proportion to their rates, the shots follow
the law of the program. docs/dynamic.md has the proof.

A path can be very long, so for each rate only as many places have columns as there are on nearly all
paths. What comes after them happens by chance, as the seed says. At the noise of the program this
changes nothing; at `scale` times the noise these few faults keep their rate.
"""

from __future__ import annotations

import time
from collections import Counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar

import numpy as np

from .. import _engine
from ..event import event
from ..postselection import Discard
from ..rare.estimate import Estimate, Share, binomial_interval, doubts, student
from ..rare.experiment import Draws, Experiment
from ..rare.strata import TooLittleTime
from .exact import PathSum
from .fast import DISCARDED, FAILED, LIMIT, MOST_KEPT, WRONG, Counting
from .program import Decodes, Dynamic

if TYPE_CHECKING:
    from ..auto import Answer
    from ..decoding import Decoder
    from .diagnosis import ProgramDiagnosis

NONE = np.zeros(0, np.uint32)
USUAL, LOUD = 1 << 16, 1 << 14  # shots that tell how many places paths have
FAULTS = 3  # on average in each loud one
LONGER = 1e-4  # so many of the faults may have no column before the answer says it
COINS = 6  # if there are no more in a shot, the methods can try all their outcomes
SOME = 256  # shots at first: most of them wait until the usual ways are known
PIECES = 2000  # if the program has more, fewer shots must do
PLAYED = 3_000_000  # the same if the shots have more faults than this
GROUPS = 32  # of ordinary shots: they tell how precise a mean is


class Control:
    """The decoder, as the methods see it: in a program it is a part of every shot.

    So all shots count as decoded, and the time that they take is that of the decoder.
    """

    warnings: tuple[str, ...] = ()
    num_detectors = 0
    _decoder = None  # there is no decoding graph

    def __init__(self, counting: Counting):
        self.counting, self.counts = counting, counting.counts
        self.decoded, self.seconds, self.quickest = 0, 0.0, np.inf
        self.batch = 20_000  # shots after which a method looks at the clock

    def count(self, shots: int, start: float) -> None:
        """These shots were played since `start`."""
        took = max(time.perf_counter() - start, 1e-9)
        self.decoded, self.seconds = self.decoded + shots, self.seconds + took
        self.quickest = min(self.quickest, took)

    @property
    def all(self) -> list[Decoder]:
        """The decoders of all paths."""
        c = self.counting
        judges = [v.judge for v in c.inside.found.values()] if c.inside else c.judges.values()
        return [j.decoder for j in judges if j.decoder]

    @property
    def name(self) -> str:
        """Of the decoders of all paths."""
        names = Counter(decoder.name for decoder in self.all)
        return " and ".join(name for name, _ in names.most_common()) or "none"

    @property
    def promised(self) -> str:
        """What they promise."""
        return " and ".join(sorted({decoder.promised for decoder in self.all} - {""}))

    @property
    def doubt(self) -> str:
        """That some of them are not proved, or ""."""
        return ". ".join(sorted({decoder.doubt for decoder in self.all} - {""}))

    @property
    def can_fail(self) -> bool:
        """Whether one of them can be without an answer for a shot."""
        return any(decoder.can_fail for decoder in self.all)

    @property
    def why_silent(self) -> str:
        """Why decoders may have no answer for a shot."""
        return ", or ".join(sorted({decoder.why_silent for decoder in self.all}))

    @property
    def reason(self) -> str:
        """What was decoded."""
        return self.counting.decoding.removeprefix("no decoder: ")

    def forget(self) -> None:
        """From now on, plain Monte Carlo can use decoders that guess."""
        self.counting.remember = False
        self.counting.judges.clear()


class ProgramExperiment(Experiment):
    """Shots of a program with decisions.

    A shot fails if it says so itself, if a loop wants to go on for too long, or if an observable is
    wrong at the end. `postselect` is not an option: a program says itself which shots do not count.
    """

    cancels = False  # there is no table that tells what a fault flips
    sets = False
    seeded: ClassVar[bool] = True
    chunk_shots: ClassVar[int] = 1

    def __init__(
        self, program: Dynamic, noise: Any = None, decoder: Any = None, *, threads: int = 1
    ):
        self.counting, self.threads = Counting(program, noise, decoder), threads
        self.decoder: Any = Control(self.counting)
        self.workers, self._pool = 1, None  # threads do the work
        self.text, self.words = "", 1
        self.found: Counter[str] = Counter()  # ends of the shots at the noise of the program
        self.counts: Counter[str] = Counter()  # the sums of what the program counts in them
        self.failed: Counter[bool] = Counter()  # failing shots; True: by a loop without end
        self.used = 0  # the shots of the last `means`
        self._measure()
        self._draws = Draws(self.rates)

    @property
    def event(self) -> str:
        """What the logical error rate is the probability of, of the shots that are not discarded."""
        c = self.counting
        return event(
            None if c.right is None else sorted(c.right),
            decides=True,
            decoder=c.decodes or c.inside is not None,
            silent=self.decoder.can_fail,
        )

    # The places

    def _measure(self) -> None:
        """Finds out how many places there are for each kind of faults."""
        self.kinds: list[tuple[float, bool]] = []
        self.starts = np.zeros(1, np.uint64)
        self._discards, self.coins = False, 0
        usual, clean = self._explored(USUAL, 0, 1.0)
        mean = float(self._rates @ usual.mean(axis=0)) if len(self.kinds) else 0.0
        most = usual.max(axis=0)
        if mean:
            # with a few faults, as in shots that fail
            scale = max(1.0, FAULTS / mean)
            loud, _ = self._explored(LOUD, 1, scale)
            most = np.maximum(np.pad(most, (0, loud.shape[1] - len(most))), loud.max(axis=0))
            # if the path is random even without faults, longer ones than all these are not so rare
            calm = usual[clean]
            if len(calm) and np.ptp(calm, axis=0).any():
                most[: calm.shape[1]] = np.maximum(most[: calm.shape[1]], 2 * calm.max(axis=0))
        self.unscaled = ""
        if mean:  # how many faults have no column?
            again, _ = self._explored(LOUD, 2, scale)
            again = np.pad(again, ((0, 0), (0, len(self.kinds) - again.shape[1])))
            limits = np.pad(most, (0, len(self.kinds) - len(most)))
            beyond = np.maximum(again.astype(np.int64) - limits, 0).mean(axis=0) @ self._rates
            if (share := float(beyond / (again.mean(axis=0) @ self._rates))) > LONGER:
                self.unscaled = (
                    f"on paths that are longer than usual some faults, about {share:.1g} of all, are as "
                    "likely as at scale 1"
                )
            self.kinds = self.kinds[: len(most)]
        self.starts = np.append(0, np.cumsum(most, dtype=np.uint64)).astype(np.uint64)
        self.rates = np.repeat(self._rates, most)
        self.total_rate = float(self.rates.sum())
        self.table = SimpleNamespace(group=np.zeros(len(self.rates), np.uint32))
        # of faults of which only the first one counts, a set does not say enough
        self.sets = self.coins <= COINS and not any(grouped for _, grouped in self.kinds)
        counting, detectors = self.counting, 0
        if counting.decodes:  # those on the usual path
            shots = self.counting.sampler.play(_engine.PathRun(0, 0, SOME)).paths
            if shots:
                usual_path = max(shots, key=lambda path: len(path[2]))[0]
                detectors = len(counting.judge(usual_path).detectors)
        self.sees = np.ones(detectors, bool)
        self._discard = np.zeros((detectors + 7) // 8, np.uint8)
        self.slow_to_keep = counting.decodes or counting.inside is not None
        right = counting.right or {}
        self.model: Any = SimpleNamespace(
            num_detectors=detectors, num_observables=max(len(right), 1)
        )
        # for the methods: whether there is anything of the kind, and its name for the answer
        self.postselect = (Discard(_never, name="c.discard()"),) if self._discards else ()

    @property
    def _rates(self) -> np.ndarray:
        """The rate of each kind."""
        return np.array([rate for rate, _ in self.kinds], float)

    def _explored(self, shots: int, seed: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
        """The same as `_passed`, but with fewer shots if they come to very many places or have very
        many faults.
        """
        some = SOME
        while True:
            passed, clean = self._passed(some, seed, scale)
            faults = scale * float(self._rates @ passed.mean(axis=0))
            many = len(self.counting.sampler.pieces) >= PIECES or 4 * some * faults > PLAYED
            if some >= shots or many:
                return passed, clean
            some *= 4

    def _passed(self, shots: int, seed: int, scale: float) -> tuple[np.ndarray, np.ndarray]:
        """How many faults of each kind there are on the paths of some shots, and which of these had
        none. All faults happen by chance.
        """
        seeds = random_seeds(shots, seed)
        counts = np.zeros(shots, np.uint32)
        run, _ = self._play(NONE, counts, seeds, scale, passed=True, judged=False)
        self.kinds = self.counting.sampler.engine.kinds
        self._discards |= any(how.startswith("discard") for how, *_ in run.outcomes)
        self.coins = max(self.coins, int(run.extent[0].max()))
        return run.passed, run.each[1]

    def _play(
        self,
        events: np.ndarray,
        counts: np.ndarray,
        seeds: np.ndarray,
        scale: float = 1.0,
        *,
        passed: bool = False,
        route: bool = False,
        judged: bool = True,
    ) -> tuple[_engine.PathRun, np.ndarray]:
        """Plays shots with these faults. Returns the run, and how they end, if they shall be
        `judged`.
        """
        run = _engine.PathRun.given(seeds, counts, events, self.starts, scale, passed, route)
        try:
            if judged:
                return run, self.counting.ends(run, self.threads)
            return self.counting.sampler.play(run, self.threads), NONE
        except Decodes:  # on a rare path
            self.counting._put_inside()
            for rate, grouped in self.kinds:  # the places keep their numbers
                self.counting.sampler.engine.kind(rate, grouped)
        return self._play(events, counts, seeds, scale, passed=passed, route=route, judged=judged)

    # What the methods ask for

    def worlds(self, limit: int) -> tuple[np.ndarray, np.ndarray] | None:
        """As in `Experiment` if there are few coins: they are the lowest bits of a seed. With many,
        one seed if all shots without faults end in the same way, else None.
        """
        if self.sets:
            size = 1 << self.coins
            return (self._all_seeds, np.full(size, 1 / size)) if size <= limit else None
        seeds = np.random.default_rng(0).integers(0, 2**64, SOME, np.uint64)
        codes = self._render(NONE, np.zeros(SOME, np.uint32), seeds)
        return (seeds[:1], np.ones(1)) if (codes == codes[0]).all() else None

    @property
    def _all_seeds(self) -> np.ndarray:
        return np.arange(1 << self.coins, dtype=np.uint64)

    def _render(
        self, events: np.ndarray, counts: np.ndarray, seeds: np.ndarray | None
    ) -> np.ndarray:
        """How every shot ends."""
        if seeds is None:
            raise ValueError("the results of a program are random: pass one seed per shot")
        start, counts = time.perf_counter(), np.asarray(counts, np.uint32)
        ends = np.append(0, np.cumsum(counts, dtype=np.int64))
        codes = [np.zeros(0, np.uint8)]
        for i in range(0, len(counts), MOST_KEPT):
            some = slice(i, i + MOST_KEPT)
            these = events[ends[i] : ends[min(i + MOST_KEPT, len(counts))]]
            run, code = self._play(these, counts[some], seeds[some])
            codes.append(code)
            if self.sets:  # are the seeds in `worlds` really all outcomes?
                coins, late = run.extent
                listed = seeds[some] < len(self._all_seeds)
                self.sets = not (listed & (late | (coins > self.coins))).any()
        all_codes = np.concatenate(codes)
        self.decoder.count(len(counts), start)
        self.failed.update((all_codes[self._verdicts(all_codes)[0]] >= LIMIT).tolist())
        return all_codes

    def _verdicts(self, rows: np.ndarray, may_guess: bool = False) -> tuple[np.ndarray, np.ndarray]:
        how = rows % LIMIT
        return (how == WRONG) | (how == FAILED), how != DISCARDED

    def _judge_all(self, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """A shot that is discarded is counted as a logical error, because nobody knows how it would go on."""
        failed, kept = self._verdicts(rows)
        return failed | ~kept, (~kept).astype(np.int64)

    def _kept(self, rows: np.ndarray) -> np.ndarray:
        return self._verdicts(rows)[1]

    def _counted(self, before: Counter[str]) -> tuple[Counter[str], str]:
        """A decoder inside of the program is asked once for each syndrome, for some of them before the
        first shot.
        """
        if not self.counting.inside:
            return super()._counted(before)
        counts = self.decoder.counts
        return counts, f"of the {counts['shots']:,} syndromes that it was asked for"

    @property
    def keeps_quiet(self) -> bool:
        """Yes: a program that discards such a shot does so on purpose."""
        return True

    def wake(self) -> None:
        """Nothing: some shots were played already."""

    def exact(self, seconds: float, wanted: bool) -> tuple[Estimate, str] | None:
        """The sum over all paths, results and faults, if the program is small."""
        start = time.perf_counter()
        counting = self.counting
        try:
            found = PathSum(counting.reading, None, counting.decoder, seconds=seconds)
        except (TooLittleTime, ValueError, MemoryError):
            if wanted:
                raise
            return None
        verdicts = found.judges.found.values() if found.judges else ()
        if not wanted and not all(v.judge.steady for v in verdicts):
            return None  # nobody knows whether this decoder guesses
        if np.isnan(found.ler):
            raise ValueError("every shot is discarded, so there is no logical error rate")
        kept, ler = 1 - found.discarded, found.ler
        ends = {"fail": found.failed, "wrong": found.wrong, "discard": found.discarded}
        details = {
            "kept": Share(kept, kept, kept),
            "program": {
                "ends": {**ends, "limit": found.limit},
                "counts": found.counts,
                "lost": found.lost,
            },
        }
        spent = time.perf_counter() - start
        counts = found.judges.counts if found.judges else self.decoder.counts
        said = doubts(self.decoder, counts, f"of the {counts['shots']:,} syndromes at the end")
        result = Estimate(
            ler, ler, ler, "exact", 0.0, seconds=spent, warnings=said, details=details
        )
        reason = (
            "The probabilities of all paths, results and faults were added up: there is no statistical "
            "error."
        )
        return result, reason

    def failures(self, shots: int, seed: int, first: int = 0, threads: int = 1) -> tuple[int, int]:
        """As in `Experiment`."""
        found = self._ordinary_shots(shots, seed, first, 1.0)
        ends = {"fail": found.failed, "wrong": found.wrong, "discard": found.discarded}
        self.found.update({**ends, "limit": found.limit, "shots": shots})
        self.counts.update({name: round(mean * shots) for name, mean in found.counts.items()})
        return found.failed + found.wrong, shots - found.discarded

    def failures_at(self, scale: float, shots: int, *seed: int) -> tuple[int, int]:
        """As in `Experiment`, but here also the faults without a column have `scale` times their
        rates.
        """
        found = self._ordinary_shots(shots, seed[0], sum(seed[1:]), scale)
        return found.failed + found.wrong, shots - found.discarded

    def means(self, seconds: float, seed: int) -> dict[str, Share]:
        """The shares of shots that are kept and in which a loop gives up, and the means of what the program
        counts, with 95 % intervals. From ordinary shots of their own. A standard error of the last ones comes
        from GROUPS numbers.
        """
        size, took = 16, 0.0  # how long do they take?
        self._ordinary_shots(size, seed)  # the first ones also wait for what is prepared only once
        while took < seconds / 10 and size < MOST_KEPT:
            start, size = time.perf_counter(), 4 * size
            self._ordinary_shots(size, seed)
            took = time.perf_counter() - start
        size = int(np.clip(size * seconds / GROUPS / took, 1, 16 * MOST_KEPT))
        self.used = GROUPS * size
        parts = [self._ordinary_shots(size, seed, i * size) for i in range(1, GROUPS + 1)]
        shots, found = GROUPS * size, {}
        for name, number in (
            ("ℙ[kept]", shots - sum(x.discarded for x in parts)),
            ("ℙ[given up]", sum(x.limit for x in parts)),
        ):
            found[name] = Share(number / shots, *binomial_interval(number, shots))
        for name in sorted({name for x in parts for name in x.counts}):
            each = np.array([x.counts.get(name, 0.0) for x in parts])
            mean = float(each.mean())
            # one more shot can have another number, also if all had the same
            half = student(GROUPS - 1) * float(each.std(ddof=1)) / GROUPS**0.5
            half += binomial_interval(0, shots)[1]
            found[f"𝔼[{name}]"] = Share(mean, mean - half, mean + half)
        return found

    def _ordinary_shots(self, shots: int, seed: int, first: int = 0, scale: float = 1.0) -> Any:
        start = time.perf_counter()
        found = self.counting.run(shots, seed, first, self.threads, scale)
        self.decoder.count(shots, start)
        self.failed.update({True: found.limit, False: found.failed + found.wrong - found.limit})
        return found

    def examine(self, answer: Answer, seconds: float, seed: int) -> ProgramDiagnosis:
        """Why it fails, for `scalerqec.diagnose`."""
        from .diagnosis import examine

        return examine(self, answer, seconds, seed)

    @property
    def remarks(self) -> tuple[str, ...]:
        """What the answer has to say about the loops."""
        endless, all_ = self.failed[True], self.failed.total()
        if endless <= 0.1 * all_:
            return ()
        return (
            f"{endless} of the {all_} failing shots that were looked at ended because a loop wanted to "
            "go on for too long: they count as failures, whatever the qubits were. A larger limit is "
            "@dynamic(most=...)",
        )

    @property
    def details(self) -> dict[str, Any]:
        """What happened in the ordinary shots, for the answer."""
        if not (shots := self.found["shots"]):
            return {}
        ends, counts = (
            {name: n / shots for name, n in some.items() if name != "shots"}
            for some in (self.found, self.counts)
        )
        return {"program": {"ends": ends, "counts": counts, "shots": shots}}

    def __reduce__(self) -> Any:
        raise TypeError("a program stays in its process, where it has threads")


def random_seeds(shots: int, *stream: int) -> np.ndarray:
    """Seeds for ordinary shots. They have to be random numbers, not 0, 1, 2, ...: the bits of a seed are
    the first random results of its shot.
    """
    return np.random.default_rng(stream).integers(0, 2**64, shots, np.uint64)


def _never(events: np.ndarray) -> np.ndarray:
    raise ValueError("a program says itself which shots do not count")
