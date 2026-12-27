"""The exact logical error rate of a circuit with few detectors: the referee for all other methods.

(`elimination` does it for circuits with many detectors, if they discard shots.)

The output x of a shot (detectors and observables, m bits) is the XOR of independent contributions,
so its characters E[(-1)^(s.x)] multiply. A column c with rate r contributes exp(r ((-1)^(s.c) -
1)), and a group of exclusive faults 1 - (1 - exp(-r)) (1 - h(s)), where h averages (-1)^(s.c) over
the group. With the Walsh transform F of the failure indicator, LER = 2^-m sum_s F(s) E[(-1)^(s.x)].
No sampling, no truncation.

The terms of this sum cancel, with rounding errors of about 1e-16. So for a small LER the faults are
added one after the other to the probabilities of all outputs. This takes longer, but all its terms
are positive, and so the result is right to about 1e-13 of its value, however small it is.
"""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterator

import numpy as np

from .elimination import Clock, Elimination, only_sums
from .estimate import Estimate, doubts, sensible
from .experiment import Experiment

BLOCK = 1 << 15  # characters that `f` treats at a time


class Exact:
    """`ler(scale)`, `acceptance(scale)` and the failure spectrum `f(top)`.

    Memory grows like 2^m, where m counts the observables and the detectors that matter
    (`Experiment.sees`). Every syndrome is decoded once. So a decoder that nobody knows is asked
    again for `doubt` seconds whether it always predicts the same.

    If it cannot be ready `seconds` after its start, it raises a `TooLittleTime` as soon as it knows.
    """

    def __init__(
        self,
        experiment: Experiment,
        max_bits: int = 22,
        doubt: float = 0.02,
        *,
        seconds: float = np.inf,
    ):
        self._clock = Clock(seconds)
        only_sums(experiment)
        table = experiment.table
        seen = np.flatnonzero(experiment.sees)
        detectors, m = len(seen), len(seen) + table.observables
        if m > max_bits:
            raise ValueError(
                f"{m} detectors and observables are too many for the exact method (limit "
                f"{max_bits})"
            )
        # of each output bit in the compact number x
        place = np.zeros(table.detectors + table.observables, np.int64)
        place[seen] = np.arange(detectors)
        place[table.detectors :] = np.arange(detectors, m)

        def number(bits: np.ndarray) -> int:
            return int(np.bitwise_xor.reduce(1 << place[bits], initial=0))

        self._experiment, self.total_rate = experiment, experiment.total_rate
        self._x = np.arange(1 << m, dtype=np.uint64)
        rate = np.zeros(1 << m)
        groups: dict[int, list[tuple[int, float]]] = {}
        for a, b, r, g in zip(
            table.start.astype(int), table.start[1:].astype(int), experiment.rates, table.group
        ):
            if g:
                groups.setdefault(int(g), []).append((number(table.bits[a:b]), float(r)))
            else:
                rate[number(table.bits[a:b])] += r
        self._rates, self._alone = rate, float(rate.sum())
        self._free = _walsh(rate)  # sum of r (-1)^(s.c) over the columns c without a group
        self._groups = list(groups.values())
        self._start = number(table.constant)
        self._coins = [
            number(table.coin_bits[a:b])
            for a, b in zip(table.coin_start.astype(int), table.coin_start[1:].astype(int))
        ]
        fixed = _sign(self._x, self._start)
        for coin in self._coins:
            fixed = np.where(_sign(self._x, coin) < 0, 0.0, fixed)

        # Decode every syndrome that can occur (a matching decoder refuses some of the others).
        syndromes = self._x[: 1 << detectors]
        possible = syndromes == number(table.constant) & (1 << detectors) - 1
        basis: list[int] = []
        columns = [
            number(bits[a:b]) & (1 << detectors) - 1
            for start, bits in ((table.start, table.bits), (table.coin_start, table.coin_bits))
            for a, b in zip(start.astype(int), start[1:].astype(int))
        ]
        for column in columns:
            for vector in basis:
                column = min(column, column ^ vector)
            if column:
                basis.append(column)
                possible |= possible[syndromes ^ np.uint64(column)]
        predicted, kept = np.zeros(1 << detectors, np.uint64), np.zeros(1 << detectors, bool)
        silent = np.zeros(1 << detectors, bool)  # where the decoder has no answer
        possible = np.flatnonzero(possible)
        asked, self._marks = [], Counter[str]()
        for block in self._clock.blocks(possible, 1 << 16):
            bits = np.zeros((len(block), table.detectors), np.uint8)
            bits[:, seen] = block[:, None] >> np.arange(detectors) & 1
            det = np.packbits(bits, axis=1, bitorder="little")
            shown = experiment._for_decoder(det)
            answer = experiment.decoder(shown)
            asked.append((shown, answer))
            answer = np.unpackbits(answer, axis=1, count=table.observables, bitorder="little")
            predicted[block] = answer @ (
                np.uint64(1) << np.arange(table.observables, dtype=np.uint64)
            )
            kept[block] = experiment._passes(det)
            silent[block] = experiment.decoder.silent(shown)
            self._marks.update(experiment.decoder.marks(shown))
        experiment.decoder.confirm(*max(asked, key=lambda pair: len(pair[0])), doubt)
        syndrome = self._x & np.uint64((1 << detectors) - 1)
        wrong, checks = (
            predicted[syndrome] ^ self._x >> np.uint64(detectors),
            np.uint64(sum(1 << int(x[1:]) for x in experiment.postselect if isinstance(x, str))),
        )
        accepted, wrong = kept[syndrome] & (wrong & checks == 0), wrong & ~checks != 0
        self._lost = (wrong | silent[syndrome]) & accepted
        self._unanswered, self._possible = silent[syndrome] & accepted, len(possible)
        self._failing = _walsh(self._lost.astype(float)) * fixed / len(fixed)
        self._accepted = (
            _walsh(accepted.astype(float)) * fixed / len(fixed) if experiment.postselect else None
        )

    def _means(self, x: np.ndarray) -> Iterator[tuple[float, np.ndarray]]:
        """(rate, average of (-1)^(s.c)) for every group of exclusive faults."""
        for members in self._groups:
            total = sum(r for _, r in members)
            if total > 0:
                yield total, sum(r * _sign(x, mask) for mask, r in members) / total

    def _characters(self, scale: float) -> np.ndarray:
        value = np.exp(scale * (self._free - self._alone))
        for total, mean in self._means(self._x):
            value *= 1 + np.expm1(-scale * total) * (1 - mean)
        return value

    def acceptance(self, scale: float = 1.0) -> float:
        """Probability that a shot survives post-selection."""
        return 1.0 if self._accepted is None else float(self._accepted @ self._characters(scale))

    def warnings(self) -> tuple[str, ...]:
        """For how many syndromes the decoder has no answer or breaks a promise, if there are any."""
        p = 0.0
        if self._unanswered.any():
            p = float(self._chances(1.0)[self._unanswered].sum()) / self.acceptance()
        which = f"of the {self._possible:,} syndromes that can occur"
        return doubts(
            self._experiment.decoder, self._marks, which, f"probability {p:.2g} at noise scale 1"
        )

    def ler(self, scale: float = 1.0) -> float:
        """The logical error rate of the kept shots when all rates are multiplied by `scale`."""
        accepted = self.acceptance(scale)
        if accepted < 1e-15:
            return np.nan
        failing = float(self._failing @ self._characters(scale))
        if failing < 1e-5:
            failing = float(self._chances(scale)[self._lost].sum())
        return failing / accepted

    def _chances(self, scale: float) -> np.ndarray:
        """The probabilities of all outputs, from one fault after the other: a sum of positive terms
        only.
        """
        p = np.zeros(len(self._x))
        p[self._start] = 1.0
        began, columns = time.perf_counter(), np.flatnonzero(self._rates)
        # a member of a group costs as much as a fault without one
        steps = len(columns) + sum(len(members) for members in self._groups) + len(self._coins)
        for i, column in enumerate(columns, 1):
            odd = -np.expm1(-2 * scale * self._rates[column]) / 2
            p = (1 - odd) * p + odd * p[self._x ^ np.uint64(column)]
            self._clock.check(began, i / steps)
        for members in self._groups:
            total = sum(r for _, r in members)
            if total > 0:
                p = np.exp(-scale * total) * p - np.expm1(-scale * total) * sum(
                    r / total * p[self._x ^ np.uint64(mask)] for mask, r in members
                )
        for coin in self._coins:
            p = (p + p[self._x ^ np.uint64(coin)]) / 2
        return p

    def f(self, top: int) -> np.ndarray:
        """P(failure and kept | n fault events) for n = 0 ... top."""
        # The groups join the other faults one after the other. Of n events so far, j do not belong
        # to the new group with the binomial probability others[n, j]. If j < n, the first event of
        # the group decides, so its other events change nothing.
        n = np.arange(top + 1)
        out = np.zeros(top + 1)
        for first in range(0, len(self._x), BLOCK):
            part, rate = slice(first, first + BLOCK), self._alone
            series = (self._free[part] / max(rate, 1e-300)) ** n[:, None]
            for total, mean in self._means(self._x[part]):
                rate += total
                others = np.eye(top + 1)
                for i in range(top):
                    others[i + 1] = others[i] * (total / rate)
                    others[i + 1, 1:] += others[i, :-1] * (1 - total / rate)
                series = mean * (others @ series) + (1 - mean) * others.diagonal()[:, None] * series
            out += series @ self._failing[part]
        return out

    def seconds(self, top: int) -> float:
        """About the time that `f(top)` takes: every group of exclusive faults costs a product of
        matrices.
        """
        return len(self._groups) * top * (5e-6 + 3e-10 * top * len(self._x))


def exact(experiment: Experiment, *, seconds: float | None = None) -> Estimate:
    """The exact logical error rate as an Estimate.

    If this takes longer than `seconds`, it raises a `TooLittleTime` as soon as it knows.
    """
    sensible((1.0,), seconds=seconds)
    start, before = time.perf_counter(), experiment.decoder.decoded
    few = experiment.sees.sum() + experiment.model.num_observables <= 22
    limit = np.inf if seconds is None else seconds
    referee = (Exact if few else Elimination)(experiment, seconds=limit)
    ler, details = referee.ler(), {"kept": referee.acceptance()} if experiment.postselect else {}
    return Estimate(
        ler,
        ler,
        ler,
        "exact",
        0.0,
        decodes=experiment.decoder.decoded - before,
        seconds=time.perf_counter() - start,
        warnings=referee.warnings(),
        details=details,
    )


def _sign(x: np.ndarray, mask: int) -> np.ndarray:
    return 1.0 - 2.0 * (np.bitwise_count(x & np.uint64(mask)) & 1)


def _walsh(a: np.ndarray) -> np.ndarray:
    a, h = a.copy(), 1
    while h < len(a):
        a = a.reshape(-1, 2, h)
        a = np.stack([a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]], 1).reshape(-1)
        h *= 2
    return a
