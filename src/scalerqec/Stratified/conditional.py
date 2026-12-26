"""Exact samples of the histories that have at least a given number of faults and, if wanted, a
given Pauli weight.

Let Z(j, w, k) be the probability that the locations j, j + 1, ... together have weight w and at
least k faults. Given what happened before location j, no location between j and i fires with
probability

    S(i) = P(j, ..., i - 1 do nothing) * Z(i, w, k) / Z(j, w, k),

which falls with i, so one random number and a binary search find the next fault. Its outcome a is
drawn in proportion to P(a) * Z(i + 1, w - weight(a), k - 1). No Markov chain and no rejection is
involved. All probabilities are kept as logarithms, so that also strata of probability 1e-400 can be
sampled.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .general_noise import LinearNoiseModel


MOST_CELLS = 100_000_000


class ConditionalTable:
    """`logs[j, a, w, k]` is log Z(j, w, k) at p number a, for w = 0 ... limit.

    Without a limit the weight is ignored.
    """

    def __init__(
        self,
        model: LinearNoiseModel,
        ps: float | np.ndarray,
        need: int = 0,
        limit: int | None = None,
    ):
        ps, kinds, n = np.atleast_1d(ps), model._kinds, len(model._factors)
        cells = (n + 1) * len(ps) * ((limit or 0) + 1) * (need + 1)
        if cells > MOST_CELLS:
            raise ValueError(
                f"A table of {cells:.1e} probabilities would need {8 * cells / 2**30:.1f} GB; use "
                "a smaller max_weight or fewer p."
            )
        self.first, self.need, self.kind = model._first, need, model._kind
        # Weights and probabilities of the outcomes, for every kind of location
        self.weights = np.zeros(
            (len(kinds), max((len(f.weights) for f in kinds), default=1)), np.int64
        )
        self.outcomes = np.full((len(ps), *self.weights.shape), -np.inf)
        shares = []
        for i, (factor, logs) in enumerate(zip(kinds, model._outcome_logs(ps))):
            self.outcomes[:, i, : len(factor.weights)] = logs
            if limit is not None:
                self.weights[i, : len(factor.weights)] = factor.weights
            faults, weights = self.outcomes[:, i, 1:], self.weights[i, 1:]
            shares.append(
                [
                    (v, np.logaddexp.reduce(faults[:, weights == v], axis=1)[:, None, None])
                    for v in np.unique(weights).tolist()
                    if v <= (limit or 0)
                ]
            )
        rows = (limit or 0) + 1
        self.logs = np.full((n + 1, len(ps), rows, need + 1), -np.inf)
        self.logs[n, :, 0, 0] = 0
        for j in range(n - 1, -1, -1):
            after, here, kind = self.logs[j + 1], self.logs[j], self.kind[j]
            here[:] = after + self.outcomes[:, kind, 0, None, None]
            fired = np.empty_like(after)  # one of the k faults is found
            fired[..., 0], fired[..., 1:] = after[..., 0], after[..., :-1]
            for v, share in shares[kind]:
                np.logaddexp(here[:, v:], fired[:, : rows - v] + share, out=here[:, v:])
        quiet, none = self.outcomes[:, self.kind, 0].T, np.zeros((1, len(ps)), np.int64)
        self.quiet = np.concatenate(
            [none, np.cumsum(np.where(np.isfinite(quiet), quiet, 0.0), axis=0)]
        )
        # locations that cannot do nothing
        self.certain = np.concatenate([none, np.cumsum(~np.isfinite(quiet), axis=0)])
        light = (
            (np.isfinite(self.outcomes[..., 1:]) & (self.weights[:, 1:] == 0))
            .any(axis=2)[:, self.kind]
            .T
        )
        # later locations with faults of weight 0
        self.light = np.concatenate([np.cumsum(light[::-1], axis=0)[::-1], none])

    def sample(
        self, shots: int | np.ndarray, rng: np.random.Generator, weight: int = 0
    ) -> np.ndarray:
        """int64[shots, k]: the numbers of the faults of every history, in the order of the circuit,
        then zeros. `shots` is how many, all at the first p, or an array that has the number of its
        p for every history.
        """
        table = (
            np.zeros(shots, np.int64) if isinstance(shots, (int, np.integer)) else np.asarray(shots)
        )
        if not np.isfinite(self.logs[0, table, weight, self.need]).all():
            raise ValueError("Cannot sample an impossible Pauli-weight stratum.")
        n = len(self.kind)
        histories, found = np.zeros((len(table), 8), np.int64), 0
        rows, at = np.arange(len(table)), np.zeros(len(table), np.int64)
        # weight and faults still to come
        left, need = np.full(len(table), weight), np.full(len(table), self.need)
        while len(rows):
            threshold = np.log1p(-rng.random(len(rows)))
            base = self.logs[at, table, left, need] + self.quiet[at, table]
            low, high = at.copy(), np.full(len(rows), n + 1)
            # nothing can follow; rounding must not say otherwise
            low[(left == 0) & (need == 0) & (self.light[at, table] == 0)] = n
            while (high - low > 1).any():
                mid = (low + high) // 2
                inside = np.minimum(mid, n)
                log_survival = (
                    self.quiet[inside, table] + self.logs[inside, table, left, need] - base
                )
                log_survival[self.certain[inside, table] != self.certain[at, table]] = -np.inf
                before = (mid <= n) & (log_survival >= threshold)
                low, high = np.where(before, mid, low), np.where(before, high, mid)
            live = low < n
            if (left[~live] > 0).any() or (need[~live] > 0).any():
                raise FloatingPointError("Conditional survival search lost a required fault.")
            rows, table, at, left, need = (
                rows[live],
                table[live],
                low[live],
                left[live],
                np.maximum(need[live] - 1, 0),
            )
            if not len(rows):
                break
            kind = self.kind[at]
            rest = left[:, None] - self.weights[kind, 1:]
            masses = (
                self.outcomes[table, kind, 1:]
                + self.logs[at[:, None] + 1, table[:, None], np.maximum(rest, 0), need[:, None]]
            )
            masses[rest < 0] = -np.inf
            peak = masses.max(axis=1, keepdims=True)
            if not np.isfinite(peak).all():
                raise FloatingPointError("Conditional activation has no supported outcome.")
            shares = np.exp(masses - peak).cumsum(axis=1)
            chosen = (rng.random((len(rows), 1)) * shares[:, -1:] >= shares).sum(axis=1)
            if found == histories.shape[1]:
                histories = np.pad(histories, ((0, 0), (0, found)))
            histories[rows, found] = self.first[at] + chosen
            left = left - self.weights[kind, chosen + 1]
            at, found = at + 1, found + 1
        return histories[:, :found]
