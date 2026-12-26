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

from collections import defaultdict
from functools import cached_property

import numpy as np

from .. import _engine
from .experiment import Experiment
from .orders import plan

# at most so many detectors for the decoder and observables: all their patterns are stored at the
# end, and decoded
STAY = 21
PACE = 4e-10  # seconds for one fault and one pattern, about


class Elimination:
    """`ler(scale)` and `acceptance(scale)`, the share of the shots that post-selection keeps.

    Args:
        max_bits: At most so many detectors and observables may be open at the same time. The memory
            is 8 bytes times 2 to this power.
        doubt: So many seconds an unknown decoder is asked again whether it always predicts the
            same.

    Attributes:
        width: How many bits are open at the same time, at most.
        work: Faults times patterns, summed over all steps: `seconds` is about proportional to it.
        patterns: So many patterns are decoded.
    """

    def __init__(self, experiment: Experiment, max_bits: int = 25, doubt: float = 0.02):
        if not experiment.cancels:
            raise ValueError(
                "the exact method needs outputs that are a sum (XOR) of the contributions of "
                "independent faults"
            )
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
            self._wanted[checks] ^= self._predict(np.zeros((1, detectors), np.uint8))[0][
                checks - detectors
            ]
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
        )
        self.width, self.work, self._steps = order.width, order.work, order.steps
        if self.width > max_bits:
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
        """About the time for one noise scale."""
        return PACE * self.work + 1e-4 * len(self._steps)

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

    def _predict(self, bits: np.ndarray) -> np.ndarray:
        """What the decoder predicts for all observables, for every row of detectors."""
        experiment = self._experiment
        det = experiment._for_decoder(np.packbits(bits, axis=1, bitorder="little"))
        answer = experiment.decoder(det)
        # for a few patterns, a few questions are enough
        experiment.decoder.confirm(det, answer, self._doubt * len(bits) / max(self.patterns, 1000))
        return np.unpackbits(
            answer, axis=1, count=experiment.table.observables, bitorder="little"
        ).astype(bool)

    @cached_property
    def _verdicts(self) -> tuple[np.ndarray, np.ndarray]:
        """Which patterns of `_patterns` are failures, and which are kept."""
        experiment, d = self._experiment, len(self._decoded)
        detectors, observables = experiment.table.detectors, experiment.table.observables
        checks = [int(x[1:]) for x in experiment.postselect if isinstance(x, str)]
        # a matching decoder refuses some of the others
        possible = np.flatnonzero(self._patterns(1.0).reshape(-1, 2**d).any(axis=0))
        predicted, passes = np.zeros((2**d, observables), bool), np.zeros(2**d, bool)
        for block in np.array_split(possible, len(possible) // 2**14 + 1):
            bits = np.zeros((len(block), detectors), np.uint8)
            bits[:, self._decoded] = (
                block[:, None] >> np.arange(d) & 1 ^ self._constant[self._decoded]
            )
            passes[block] = passing = experiment._passes(
                np.packbits(bits, axis=1, bitorder="little")
            )
            predicted[block[passing]] = self._predict(bits[passing])
        stay = np.flatnonzero(~self._closing[detectors:])
        # of the flips by faults
        patterns = np.arange(2 ** len(stay))[:, None, None] >> np.arange(len(stay)) & 1
        wrong = (
            patterns.astype(bool) ^ self._constant[detectors + stay] ^ predicted[None][:, :, stay]
        )
        checked = np.isin(stay, checks)
        kept = passes & ~wrong[:, :, checked].any(axis=2)
        return (kept & wrong[:, :, ~checked].any(axis=2)).reshape(-1), kept.reshape(-1)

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
