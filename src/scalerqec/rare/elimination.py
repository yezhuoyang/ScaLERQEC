"""The exact logical error rate of a circuit of any length whose detectors discard shots.

`Exact` keeps the probabilities of all patterns of all detectors, so it ends at about 22 of them. A detector that discards a shot is different: only the shots
in which it does not fire go on. So as soon as the last fault that can flip it has been added, the patterns in which it is 1 are dropped, and with
them the detector itself. What remains to be stored are the patterns of the detectors that are open: some faults that flip them have been added, others have not.
In a circuit of many rounds these are about the detectors of one round, whatever the number of rounds. A color code of distance 5, whose
memory experiment has 90 detectors and 2,117 different faults in five rounds, never has more than 20 of them open.

Nothing is sampled and nothing is left out. All terms are positive, so the result is right to about 1e-12 of its value, however small it is.

In the shots that are kept all these detectors are 0, and so are all their sums (XOR). So any other basis of the same sums does the same job, and the one in
which every sum is touched by as few faults as possible, one after the other, has fewer of them open: 17 instead of 37 for a circuit that repeats
one check three times. The basis and the order are improved in turns.

Detectors that do not discard a shot are for the decoder. They stay to the end, and then every pattern of them is decoded once. So the method is for
circuits in which (nearly) all detectors discard shots: magic state cultivation, distillation, codes that only detect errors, and flags.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterator
from functools import cached_property

import numpy as np

from .. import _engine
from .experiment import Experiment

STAY = 21  # at most so many detectors for the decoder and observables: all their patterns are stored at the end, and decoded
PACE = 4e-10  # seconds for one fault and one pattern, about
QUICK = 1e8  # faults times patterns: below this no better basis is looked for


class Elimination:
    """`ler(scale)` and `acceptance(scale)`, the share of the shots that post-selection keeps.

    Args:
        max_bits: At most so many detectors and observables may be open at the same time. The memory is 8 bytes times 2 to this power.
        doubt: So many seconds an unknown decoder is asked again whether it always predicts the same.

    Attributes:
        width: How many bits are open at the same time, at most.
        work: Faults times patterns, summed over all steps: `seconds` is about proportional to it.
        patterns: So many patterns are decoded.
    """

    def __init__(self, experiment: Experiment, max_bits: int = 25, doubt: float = 0.02):
        if not experiment.cancels:
            raise ValueError("the exact method needs outputs that are a sum (XOR) of the contributions of independent faults")
        table = experiment.table
        detectors, observables = table.detectors, table.observables
        discards = np.unpackbits(experiment._discard, count=detectors, bitorder="little").astype(bool)
        self._decoded = np.flatnonzero(experiment.sees & ~discards)
        self._experiment, self._doubt, self.patterns = experiment, doubt, 2 ** len(self._decoded)
        self._constant = np.zeros(detectors + observables, bool)
        self._constant[table.constant] = True
        checks = np.array([detectors + int(x[1:]) for x in experiment.postselect if isinstance(x, str)], np.int64)
        # If all detectors discard, the decoder sees nothing but zeros. Then an observable that discards a shot is like a detector.
        self._closing = np.zeros(detectors + observables, bool)
        self._closing[: detectors] = discards
        self._wanted = self._constant.copy()  # the bits that the faults have to flip if a shot is to be kept
        if not len(self._decoded):
            self._closing[checks] = True
            self._wanted[checks] ^= self._predict(np.zeros((1, detectors), np.uint8))[0][checks - detectors]
        if (staying := int((~self._closing[detectors:]).sum()) + len(self._decoded)) > STAY:
            raise ValueError(f"{staying} detectors and observables do not discard a shot: these are too many for the exact method (limit {STAY})")
        self._turn = np.zeros(detectors + observables, bool)  # of the bits that stay: replaced by sums with detectors that are 1 in every kept shot
        self._faults = self._collect()
        self._steps, self.width, self.work = self._plan()
        self._shorten(max_bits)
        if self.width > max_bits:
            raise ValueError(f"{self.width} detectors and observables are open at the same time: these are too many for the exact method (limit {max_bits})")
        self._results: dict[float, tuple[float, float]] = {}

    def _collect(self) -> list[tuple[frozenset[int], list[tuple[tuple[int, ...], float]]]]:
        """(all bits, [(bits, rate), ...]) for every fault: one member, or several that exclude each other. A coin is a fault with an infinite rate."""
        table, groups, found = self._experiment.table, defaultdict(list), []
        columns = [tuple(map(int, table.bits[a:b])) for a, b in zip(table.start.astype(int), table.start[1:].astype(int))]
        for bits, rate, group in zip(columns, self._experiment.rates.tolist(), table.group.tolist()):
            if group:
                groups[group].append((bits, rate))
            else:
                found.append((frozenset(bits), [(bits, rate)]))
        found += [(frozenset().union(*(bits for bits, _ in members)), members) for members in groups.values()]
        coins = [tuple(map(int, table.coin_bits[a:b])) for a, b in zip(table.coin_start.astype(int), table.coin_start[1:].astype(int))]
        return found + [(frozenset(bits), [(bits, np.inf)]) for bits in coins]

    # The order

    def _plan(self) -> tuple[list[tuple[int | None, list[int]]], int, float]:
        """The detectors in the order in which they are closed, each with the faults that are added before. After the last one (None) come the other faults."""
        closing = np.flatnonzero(self._closing).tolist()
        place = {bit: i for i, bit in enumerate(closing)}
        near = [0] * len(closing)  # which others a fault flips together with this one
        for bits in {frozenset(x & place.keys()) for x, _ in self._faults}:
            mask = sum(1 << place[bit] for bit in bits)
            for bit in bits:
                near[place[bit]] |= mask
        order = good_order(near)
        if order is None:
            return [], 99, np.inf
        touching = [[] for _ in closing]
        for i, (bits, _) in enumerate(self._faults):
            for bit in bits & place.keys():
                touching[place[bit]].append(i)
        steps, added, opened, width, total = [], set(), set(), 0, 0.0
        for step in [*order, None]:
            new = [i for i in (range(len(self._faults)) if step is None else touching[step]) if i not in added]
            added.update(new)
            opened.update(*(self._faults[i][0] for i in new))
            width = max(width, len(opened))
            total += len(new) * 2.0 ** len(opened)
            steps.append((None if step is None else closing[step], new))
            if step is not None:
                opened.discard(closing[step])
        return steps, width, total

    def _shorten(self, max_bits: int, rounds: int = 4) -> None:
        """Look for a better basis of the sums of the detectors that discard shots, and take it."""
        given = [(bits, members) for bits, members in self._faults]
        size = len(self._closing)
        closing = np.flatnonzero(self._closing).tolist()
        others = np.flatnonzero(~self._closing).tolist()
        columns = [sum(1 << bit for bit in bits) for _, members in given for bits, _ in members]  # one for every member of a fault
        first = np.cumsum([0, *(len(members) for _, members in given)]).tolist()
        best, wanted = (self.work, self._faults, self._steps, self.width, self._wanted, self._turn), self._wanted.copy()
        for start in ("the plan", "the circuit"):
            if self.work < QUICK and self.width <= max_bits:
                return
            self._faults, self._steps, last = given, best[2], np.inf
            for _ in range(rounds):
                added = [i for _, new in self._steps for i in new] if start == "the plan" and self._steps else range(len(given))
                order = [k for i in added for k in range(first[i], first[i + 1])]
                start = "the plan"
                rows = short_lived([columns[k] for k in order], [1 << bit for bit in closing], [1 << bit for bit in others])
                assert len(rows) == size
                names = dict(zip([*closing, *others], rows))
                self._faults = []
                for i, (_, members) in enumerate(given):
                    changed = [(tuple(bit for bit, row in names.items() if (columns[first[i] + j] & row).bit_count() & 1), rate) for j, (_, rate) in enumerate(members)]
                    self._faults.append((frozenset().union(*(bits for bits, _ in changed)), changed))
                self._wanted, self._turn = wanted.copy(), np.zeros(size, bool)
                ones = sum(1 << bit for bit in closing if wanted[bit])
                for bit, row in names.items():
                    (self._wanted if self._closing[bit] else self._turn)[bit] = (row & ones).bit_count() & 1
                self._steps, self.width, self.work = self._plan()
                if self.work < best[0]:
                    best = self.work, self._faults, self._steps, self.width, self._wanted, self._turn
                if self.work >= last:
                    break
                last = self.work
            self.work, self._faults, self._steps, self.width, self._wanted, self._turn = best

    @property
    def seconds(self) -> float:
        """About the time for one noise scale."""
        return PACE * self.work + 1e-4 * len(self._steps)

    # The calculation

    def _patterns(self, scale: float) -> np.ndarray:
        """The probability of every pattern of the bits that stay (first the detectors for the decoder, then the observables) in a shot that no detector discards."""
        mixer, places = _engine.Mixer(self.width), []  # places: the bits that are open, in the order in which the mixer has them

        def open_all(bits: frozenset[int]) -> None:
            if new := sorted(bits - set(places)):
                mixer.grow(len(new))
                places.extend(new)

        for bit, faults in self._steps:
            open_all(frozenset().union(*(self._faults[i][0] for i in faults), () if bit is None else (bit,)))
            place = {x: i for i, x in enumerate(places)}
            masks, odds = [], []
            for members in (self._faults[i][1] for i in faults):
                flips = [sum(1 << place[x] for x in bits) for bits, _ in members]
                if len(members) == 1:
                    masks += flips
                    odds.append(-np.expm1(-2 * scale * members[0][1]) / 2 if scale else 0.5 * (members[0][1] == np.inf))
                elif total := sum(rate for _, rate in members):
                    mixer.choose(np.array(flips, np.uint64), -np.expm1(-scale * total) * np.array([rate / total for _, rate in members]))
            mixer.mix(np.array(masks, np.uint64), np.array(odds, float), self._experiment.workers)
            if bit is not None:
                mixer.close(place[bit], bool(self._wanted[bit]))
                places.remove(bit)
        stay = [*self._decoded.tolist(), *(np.flatnonzero(~self._closing[self._experiment.table.detectors :]) + self._experiment.table.detectors).tolist()]
        open_all(frozenset(stay))
        values = mixer.values()
        axes = [len(places) - 1 - places.index(x) for x in reversed(stay)]  # axis 0 is the highest bit
        values = values.reshape((2,) * len(places)).transpose(axes).reshape(-1)
        turn = sum(1 << i for i, bit in enumerate(stay) if self._turn[bit])
        return values[np.arange(len(values)) ^ turn] if turn else values

    def _predict(self, bits: np.ndarray) -> np.ndarray:
        """What the decoder predicts for all observables, for every row of detectors."""
        experiment = self._experiment
        det = np.packbits(bits, axis=1, bitorder="little")
        answer = experiment.decoder(det)
        experiment.decoder.confirm(det, answer, self._doubt * len(bits) / max(self.patterns, 1000))  # for a few patterns, a few questions are enough
        return np.unpackbits(answer, axis=1, count=experiment.table.observables, bitorder="little").astype(bool)

    @cached_property
    def _verdicts(self) -> tuple[np.ndarray, np.ndarray]:
        """Which patterns of `_patterns` are failures, and which are kept."""
        experiment, d = self._experiment, len(self._decoded)
        detectors, observables = experiment.table.detectors, experiment.table.observables
        checks = [int(x[1:]) for x in experiment.postselect if isinstance(x, str)]
        possible = np.flatnonzero(self._patterns(1.0).reshape(-1, 2**d).any(axis=0))  # a matching decoder refuses some of the others
        predicted = np.zeros((2**d, observables), bool)
        for block in np.array_split(possible, len(possible) // 2**14 + 1):
            bits = np.zeros((len(block), detectors), np.uint8)
            bits[:, self._decoded] = block[:, None] >> np.arange(d) & 1 ^ self._constant[self._decoded]
            predicted[block] = self._predict(bits)
        stay = np.flatnonzero(~self._closing[detectors:])
        patterns = np.arange(2 ** len(stay))[:, None, None] >> np.arange(len(stay)) & 1  # of the flips by faults
        wrong = patterns.astype(bool) ^ self._constant[detectors + stay] ^ predicted[None][:, :, stay]
        checked = np.isin(stay, checks)
        kept = ~wrong[:, :, checked].any(axis=2)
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
        """The logical error rate of the kept shots when all rates are multiplied by `scale`. It is nan if no shot can be kept."""
        failing, kept = self._both(scale)
        return failing / kept if kept else np.nan


def good_order(near: list[int], most: int = 64, beam: int = 16) -> list[int] | None:
    """An order in which the detectors can be closed. near[i] is the set of all detectors that share a fault with number i, as a binary number.

    The best order is hard to find. This one is good: it goes on with `beam` beginnings, those with the least work so far and the fewest open detectors, and
    always closes one of the open detectors next. It starts at either end of the circuit, and what it finds can be used backwards. None: it has met no order with
    at most `most` open detectors.
    """
    everything, found = (1 << len(near)) - 1, []
    for start in {0, len(near) - 1} if near else ():
        states, steps = {0: (0.0, 1 << start)}, []  # closed detectors: the work so far, open detectors
        for _ in near:
            after: dict[int, tuple[float, int]] = {}
            before: dict[int, tuple[int, int]] = {}
            for closed, (done, opened) in states.items():
                left = everything & ~closed
                for q in _members(opened or left & -left):  # nothing is open: go on with a part that has nothing to do with the others
                    wide = opened | near[q] & left | 1 << q
                    if wide.bit_count() > most:
                        continue
                    total, now = done + 2.0 ** wide.bit_count(), closed | 1 << q
                    if now not in after or total < after[now][0]:
                        after[now], before[now] = (total, wide & ~(1 << q)), (closed, q)
            states = dict(sorted(after.items(), key=lambda x: x[1][0] + 4.0 * 2.0 ** x[1][1].bit_count())[:beam])
            steps.append(before)
            if not states:
                break
        else:
            order, closed = [], everything
            for step in reversed(steps):
                closed, q = step[closed]
                order.append(q)
            found += [order, order[::-1]]
    return min(found, key=lambda order: _work(near, order), default=None) if near else []


def short_lived(faults: list[int], closing: list[int], others: list[int]) -> list[int]:
    """Another basis of the sums of `closing`: every sum has its own first and its own last fault. Then `others`, each plus the sum that makes it begin latest.

    All sets are binary numbers. faults: the bits that each fault flips, in the order in which the faults are added.
    """

    def life(row: int) -> int:  # the faults that flip it
        return sum(1 << i for i, fault in enumerate(faults) if (fault & row).bit_count() & 1)

    def reduced(life: int, row: int, by: dict[int, tuple[int, int]]) -> tuple[int, int]:
        while life and (begin := life & -life) in by:
            life, row = life ^ by[begin][0], row ^ by[begin][1]
        return life, row

    begins: dict[int, tuple[int, int]] = {}
    never = []  # no fault flips these sums
    for row in closing:
        lived, row = reduced(life(row), row, begins)
        if lived:
            begins[lived & -lived] = lived, row
        else:
            never.append(row)
    later = [reduced(life(row), row, begins)[1] for row in others]
    ends: dict[int, tuple[int, int]] = {}
    for lived, row in sorted(begins.values(), key=lambda x: -(x[0] & -x[0])):  # the latest beginning first, so that adding one of those before it leaves the beginning as it is
        while (end := lived.bit_length()) in ends:
            lived, row = lived ^ ends[end][0], row ^ ends[end][1]
        ends[end] = lived, row
    return [*(row for _, row in ends.values()), *never, *later]


def _work(near: list[int], order: list[int]) -> float:
    """The sum of the numbers of patterns over all steps."""
    closed = opened = 0
    total = 0.0
    for q in order:
        opened |= near[q] & ~closed | 1 << q
        total += 2.0 ** opened.bit_count()
        closed |= 1 << q
        opened &= ~(1 << q)
    return total


def _members(mask: int) -> Iterator[int]:
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low
