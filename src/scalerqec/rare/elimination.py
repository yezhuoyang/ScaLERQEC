"""The exact logical error rate of a circuit of any length whose detectors discard shots.

`Exact` keeps the probabilities of all patterns of all detectors, so it ends at about 22 of them. A
detector that discards a shot is different: only the shots in which it does not fire go on. So as
soon as the last fault that can flip it has been added, the patterns in which it is 1 are dropped,
and with them the detector itself. What remains to be stored are the patterns of the detectors that
are open: some faults that flip them have been added, others have not. In a circuit of many rounds
these are about the detectors of one round, whatever the number of rounds. A color code of distance
5, whose memory experiment has 90 detectors and 2,117 different faults in five rounds, never has
more than 20 of them open.

Nothing is sampled and nothing is left out. All terms are positive, so the result is right to about
1e-12 of its value, however small it is.

The order of closing, and a basis of the sums of these detectors that keeps few of them open, are
found by `orders`.

Detectors that do not discard a shot are for the decoder. They stay to the end, and then every
pattern of them is decoded once. So the method is for circuits in which (nearly) all detectors
discard shots: magic state cultivation, distillation, codes that only detect errors, and flags.
"""

from __future__ import annotations

import time
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import cached_property

import numpy as np

from .. import _engine
from .estimate import doubts
from .experiment import Experiment
from .orders import plan
from .sectors import suits
from .strata import TooLittleTime

# at most so many detectors for the decoder and observables: all their patterns are stored at the
# end, and decoded
STAY = 21
PACE = 4e-10  # seconds for one fault and one pattern, about
# After this part of its time an exact method knows how long it takes. It may be late by this part,
# which is better than to give up shortly before the end
EARLY, LATE = 0.1, 0.1
SEARCH = 0.5  # at most this part of the time is for the search for a good order


class Clock:
    """Ends an exact method early if it cannot be ready after so many `seconds`."""

    def __init__(self, seconds: float = np.inf):
        self.seconds, self.start = seconds, time.perf_counter()

    def check(self, began: float, part: float) -> None:
        """Raises a TooLittleTime if a step is not ready in time, of which this `part` was done
        since the time at which it `began`.
        """
        now = time.perf_counter()
        spent, worked = now - began, now - self.start
        needed = worked + spent / part - spent
        if spent > EARLY * self.seconds and needed > (1 + LATE) * max(self.seconds, worked):
            raise TooLittleTime("the exact method", needed, "`monte_carlo`")

    def blocks(self, numbers: np.ndarray, most: int) -> Iterator[np.ndarray]:
        """The numbers of the patterns that must be decoded, in blocks of at most `most`.

        The first blocks are small, and the order is random: so they tell how long the others will
        take. In the usual order the patterns with few detectors come first, and most decoders are
        faster with these.
        """
        numbers = np.random.default_rng(0).permutation(numbers)
        began, done, size = time.perf_counter(), 0, 1
        while done < len(numbers):
            yield numbers[done : done + size]
            done = min(done + size, len(numbers))
            self.check(began, done / len(numbers))
            speed = done / max(time.perf_counter() - began, 1e-9)
            size = int(min(4 * size, most, max(1, EARLY * self.seconds * speed)))


def only_sums(experiment: Experiment) -> None:
    """Refuse circuits in which faults do more than to flip some detectors and observables."""
    if suits(experiment):
        raise ValueError(
            'the method "exact" is for Clifford circuits. If there are T gates and every detector '
            'discards the shot, as here, use "sectors": it adds up most faults exactly'
        )
    if not experiment.cancels:
        raise ValueError(
            "the exact method needs outputs that are a sum (XOR) of the contributions of "
            "independent faults"
        )


class Elimination:
    """`ler(scale)` and `acceptance(scale)`, the share of the shots that post-selection keeps.

    Args:
        max_bits: At most so many detectors and observables may be open at the same time. The memory
            is 8 bytes times 2 to this power.
        doubt: So many seconds an unknown decoder is asked again whether it always predicts the
            same.
        seconds: If it cannot be ready so many seconds after its start, it raises a `TooLittleTime`
            as soon as it knows.

    Attributes:
        width: How many bits are open at the same time, at most.
        work: Faults times patterns, summed over all steps: `seconds` is about proportional to it.
        patterns: So many patterns are decoded.
    """

    def __init__(
        self,
        experiment: Experiment,
        max_bits: int = 30,
        doubt: float = 0.02,
        *,
        seconds: float = np.inf,
    ):
        self._clock = Clock(seconds)
        only_sums(experiment)
        table = experiment.table
        detectors, observables = table.detectors, table.observables
        discards = np.unpackbits(experiment._discard, count=detectors, bitorder="little").astype(
            bool
        )
        self._decoded = np.flatnonzero(experiment.sees & ~discards)
        self._experiment, self._doubt, self.patterns = experiment, doubt, 2 ** len(self._decoded)
        self._constant = np.zeros(detectors + observables, bool)
        self._constant[table.constant] = True
        checks = np.array(
            [detectors + int(x[1:]) for x in experiment.postselect if isinstance(x, str)], np.int64
        )
        # If all detectors discard, the decoder sees nothing but zeros. Then an observable that
        # discards a shot is like a detector.
        self._closing = np.zeros(detectors + observables, bool)
        self._closing[:detectors] = discards
        # the bits that the faults have to flip if a shot is to be kept
        self._wanted = self._constant.copy()
        if not len(self._decoded):
            self._closing[checks] = True
            shown, answer = self._ask(np.zeros((1, detectors), np.uint8))
            experiment.decoder.confirm(shown, answer)
            self._wanted[checks] ^= self._flips(answer)[0][checks - detectors]
        if (staying := int((~self._closing[detectors:]).sum()) + len(self._decoded)) > STAY:
            raise ValueError(
                f"{staying} detectors and observables do not discard a shot: these are too many "
                f"for the exact method (limit {STAY})"
            )
        faults = self._collect()
        closing = np.flatnonzero(self._closing).tolist()
        self._staying = [
            *self._decoded.tolist(),
            *(bit for bit in range(detectors, detectors + observables) if not self._closing[bit]),
        ]
        order = plan(
            [[bits for bits, _ in members] for _, members in faults],
            closing,
            self._staying,
            max_bits,
            end=self._clock.start + SEARCH * seconds,
        )
        self.width, self.work, self._steps = order.width, order.work, order.steps
        if self.width > max_bits:
            if not order.searched:
                raise TooLittleTime("the exact method", 2 * seconds, "`monte_carlo`")
            raise ValueError(
                f"{self.width} detectors and observables are open at the same time: these are too "
                f"many for the exact method (limit {max_bits})"
            )
        # From here on, a fault flips the rows of the plan: sums of bits.
        self._faults = [
            (exclusive, [(order.flips(bits), rate) for bits, rate in members])
            for exclusive, members in faults
        ]
        ones = sum(1 << bit for bit in closing if self._wanted[bit])
        # of a row that is closed; or what the detectors in a row that stays add to it
        self._value = [bool((row & ones).bit_count() & 1) for row in order.rows]
        self._results: dict[float, tuple[float, float]] = {}

    def _collect(self) -> list[tuple[bool, list[tuple[int, float]]]]:
        """(exclusive, [(bits, rate), ...]) for every fault: an independent one, or a group whose
        members exclude each other. A coin is a fault with an infinite rate.

        A group can have a single member, if the others flip the same. It still is a group: two
        events do not cancel, because only the first one counts.
        """

        def sets(bits: np.ndarray, start: np.ndarray) -> list[int]:  # as binary numbers
            return [
                sum(1 << bit for bit in bits[a:b].tolist())
                for a, b in zip(start.tolist(), start[1:].tolist())
            ]

        table, groups, found = self._experiment.table, defaultdict(list), []
        columns = sets(table.bits, table.start)
        for bits, rate, group in zip(
            columns, self._experiment.rates.tolist(), table.group.tolist()
        ):
            if group:
                groups[group].append((bits, rate))
            else:
                found.append((False, [(bits, rate)]))
        return [
            *found,
            *((True, members) for members in groups.values()),
            *((False, [(bits, np.inf)]) for bits in sets(table.coin_bits, table.coin_start)),
        ]

    @property
    def seconds(self) -> float:
        """About the time for one noise scale, if the computer has nothing else to do."""
        return PACE * self.work + 1e-4 * len(self._steps)

    @property
    def memory(self) -> float:
        """The bytes that it needs."""
        return 8 * 2.0**self.width

    def start_again(self, seconds: float) -> None:
        """From now on it has this time."""
        self._clock = Clock(seconds)

    # The calculation

    def _patterns(self, scale: float) -> np.ndarray:
        """The probability of every pattern of the bits that stay (first the detectors for the
        decoder, then the observables) in a shot that no detector discards.
        """
        # place: which bit of the mixer a row has that is open
        mixer, place = _engine.Mixer(self.width), {}

        def open_all(rows: int) -> None:
            new = [row for row in range(rows.bit_length()) if rows >> row & 1 and row not in place]
            mixer.grow(len(new))
            place.update({row: len(place) + i for i, row in enumerate(new)})

        began, done = time.perf_counter(), 0.0
        for closed, faults in self._steps:
            opened = 0 if closed is None else 1 << closed
            for i in faults:
                for rows, _ in self._faults[i][1]:
                    opened |= rows
            open_all(opened)
            masks, odds = [], []
            for exclusive, members in (self._faults[i] for i in faults):
                flips = [
                    sum(1 << bit for row, bit in place.items() if rows >> row & 1)
                    for rows, _ in members
                ]
                if not exclusive:
                    masks += flips
                    odds.append(
                        -np.expm1(-2 * scale * members[0][1]) / 2
                        if scale
                        else 0.5 * (members[0][1] == np.inf)
                    )
                elif total := sum(rate for _, rate in members):
                    mixer.choose(
                        np.array(flips, np.uint64),
                        -np.expm1(-scale * total) * np.array([rate / total for _, rate in members]),
                    )
            mixer.mix(np.array(masks, np.uint64), np.array(odds, float), self._experiment.workers)
            if faults:
                done += len(faults) * 2.0 ** len(place)
                self._clock.check(began, done / self.work)
            if closed is not None:
                mixer.close(gone := place.pop(closed), self._value[closed])
                place = {row: bit - (bit > gone) for row, bit in place.items()}
        first = len(self._value) - len(self._staying)
        open_all(sum(1 << row for row in range(first, len(self._value))))
        # axis 0 is the highest bit
        values = (
            mixer.values()
            .reshape((2,) * len(place))
            .transpose(
                [len(place) - 1 - place[row] for row in reversed(range(first, len(self._value)))]
            )
        )
        for axis, turn in enumerate(reversed(self._value[first:])):
            values = np.flip(values, axis) if turn else values
        return values.reshape(-1)

    def _ask(self, bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """What the decoder is shown for every row of detectors, and its answer, bit-packed."""
        shown = self._experiment._for_decoder(np.packbits(bits, axis=1, bitorder="little"))
        return shown, self._experiment.decoder(shown)

    def _flips(self, answer: np.ndarray) -> np.ndarray:
        """Whether every observable is predicted to be flipped."""
        observables = self._experiment.table.observables
        return np.unpackbits(answer, axis=1, count=observables, bitorder="little").astype(bool)

    @cached_property
    def _verdicts(self) -> tuple[np.ndarray, np.ndarray]:
        """Which patterns of `_patterns` are failures, and which are kept."""
        experiment, d = self._experiment, len(self._decoded)
        detectors, observables = experiment.table.detectors, experiment.table.observables
        checks = [int(x[1:]) for x in experiment.postselect if isinstance(x, str)]
        # a matching decoder refuses some of the others
        possible = np.flatnonzero(self._patterns(1.0).reshape(-1, 2**d).any(axis=0))
        predicted, passes = np.zeros((2**d, observables), bool), np.zeros(2**d, bool)
        silent = np.zeros(2**d, bool)  # where the decoder has no answer
        asked, self._marks = [], Counter[str]()
        for block in self._clock.blocks(possible, 2**14):
            bits = np.zeros((len(block), detectors), np.uint8)
            bits[:, self._decoded] = (
                block[:, None] >> np.arange(d) & 1 ^ self._constant[self._decoded]
            )
            passes[block] = passing = experiment._passes(
                np.packbits(bits, axis=1, bitorder="little")
            )
            asked.append(self._ask(bits[passing]))
            predicted[block[passing]] = self._flips(asked[-1][1])
            silent[block[passing]] = experiment.decoder.silent(asked[-1][0])
            self._marks.update(experiment.decoder.marks(asked[-1][0]))
        if asked:  # a detector that always fires can discard every shot
            # for a few patterns, a few questions are enough
            doubt = self._doubt * min(1, self.patterns / 1000)
            experiment.decoder.confirm(*max(asked, key=lambda pair: len(pair[0])), doubt)
        stay = np.flatnonzero(~self._closing[detectors:])
        # of the flips by faults
        patterns = np.arange(2 ** len(stay))[:, None, None] >> np.arange(len(stay)) & 1
        wrong = (
            patterns.astype(bool) ^ self._constant[detectors + stay] ^ predicted[None][:, :, stay]
        )
        checked = np.isin(stay, checks)
        kept = passes & ~wrong[:, :, checked].any(axis=2)
        lost = wrong[:, :, ~checked].any(axis=2) | silent
        self._silent, self._possible = silent, len(possible)
        return (kept & lost).reshape(-1), kept.reshape(-1)

    def warnings(self) -> tuple[str, ...]:
        """For how many syndromes the decoder has no answer or breaks a promise, if there are any."""
        _, kept = self._verdicts
        p = 0.0
        if self._silent.any():
            none = kept & np.tile(self._silent, len(kept) // len(self._silent))
            p = float(self._patterns(1.0)[none].sum()) / self.acceptance()
        which = f"of the {self._possible:,} syndromes that can occur"
        return doubts(
            self._experiment.decoder, self._marks, which, f"probability {p:.2g} at noise scale 1"
        )

    def _both(self, scale: float) -> tuple[float, float]:
        if scale not in self._results:
            p, (failing, kept) = self._patterns(scale), self._verdicts
            self._results[scale] = float(p[failing].sum()), float(p[kept].sum())
        return self._results[scale]

    def acceptance(self, scale: float = 1.0) -> float:
        """Probability that a shot survives post-selection."""
        return self._both(scale)[1]

    def ler(self, scale: float = 1.0) -> float:
        """The logical error rate of the kept shots when all rates are multiplied by `scale`.

        It is nan if no shot can be kept.
        """
        failing, kept = self._both(scale)
        return failing / kept if kept else np.nan
