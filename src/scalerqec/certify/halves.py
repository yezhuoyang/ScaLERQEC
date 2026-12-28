"""Small logical error rates of decoders with minimum weight, estimated from few decoder calls.

**Failures contain half of a logical operator.** Let a decoder keep the minimum-weight contract with
the tolerance ``k``, and let it fail. The faults and the edges of its answer together violate no
detector and flip an observable, so they contain an irreducible logical operator ``L``. The edges of
``L`` are either faults or in the answer. The decoder could exchange them, so its part of ``L``
weighs at most ``k`` more than the faults in ``L``. We say that the faults contain *half* of ``L``.

**The estimate.** Draw an operator from a list, with a probability proportional to the chance that
half of it occurs. Draw the faults in it under the condition that they are half of it, and all other
faults independently. A failure counts as the sum of all chances divided by the number of operators
on the list of which the faults contain half. This is Karp and Luby's estimator for the probability
of a union. Its expected value is exactly the probability of the failures that contain half of an
operator on the list, and its relative error does not grow when the error rate falls.

**What it does not see.** The list ends at some weight ``W``. A failure without half of an operator
on the list is not seen, so the estimate is one of a lower bound for the rate. For a decoder within
the contract such a failure contains half of an operator heavier than ``W``, and at small error
rates this hardly ever happens. A decoder that breaks the contract can fail on any pattern; for
these failures only direct sampling helps.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np
from numba import njit

from .lightest import Hypergraph

_MISS = 0.05  # how often an interval may miss the rate


@njit(cache=True)
def _chances(p: np.ndarray, weight: np.ndarray, need: int) -> np.ndarray:
    """Entry ``[i, s]``: the probability that the faults among the edges ``i, i + 1, ...`` weigh at
    least ``s``.
    """
    out = np.zeros((len(p) + 1, need + 1))
    out[:, 0] = 1.0
    for i in range(len(p) - 1, -1, -1):
        for s in range(1, need + 1):
            out[i, s] = (1 - p[i]) * out[i + 1, s] + p[i] * out[i + 1, max(0, s - weight[i])]
    return out


@njit(cache=True)
def _totals(
    first: np.ndarray, edges: np.ndarray, p: np.ndarray, weight: np.ndarray, need: np.ndarray
) -> np.ndarray:
    """For each operator the probability that the faults contain half of it."""
    out = np.zeros(len(need))
    for k in range(len(need)):
        mine = edges[first[k] : first[k + 1]]
        out[k] = _chances(p[mine], weight[mine], need[k])[0, need[k]]
    return out


@njit(cache=True)
def _force(
    first: np.ndarray,
    edges: np.ndarray,
    p: np.ndarray,
    weight: np.ndarray,
    need: np.ndarray,
    chosen: np.ndarray,
    random: np.ndarray,
    patterns: np.ndarray,
) -> None:
    """Draw the faults in the chosen operator of each shot again, now under the condition that they
    are half of it.
    """
    for shot in range(len(chosen)):
        mine = edges[first[chosen[shot]] : first[chosen[shot] + 1]]
        s = need[chosen[shot]]
        chance = _chances(p[mine], weight[mine], s)
        for i in range(len(mine)):
            rest = max(0, s - weight[mine[i]])
            fault = random[shot, i] * chance[i, s] < p[mine[i]] * chance[i + 1, rest]
            patterns[shot, mine[i]] = fault
            if fault:
                s = rest


@njit(cache=True)
def _numbers(
    begin: np.ndarray, near: np.ndarray, weight: np.ndarray, need: np.ndarray, patterns: np.ndarray
) -> np.ndarray:
    """For each shot the number of operators of which the faults contain half. Edge ``q`` belongs to
    the operators ``near[begin[q]:begin[q + 1]]``.
    """
    out, have = np.zeros(len(patterns), np.int64), np.zeros(len(need), np.int64)
    for shot in range(len(patterns)):
        faults = np.nonzero(patterns[shot])[0]
        for q in faults:
            for k in near[begin[q] : begin[q + 1]]:
                have[k] += weight[q]
                out[shot] += have[k] >= need[k] > have[k] - weight[q]
        for q in faults:
            have[near[begin[q] : begin[q + 1]]] = 0
    return out


@dataclass(frozen=True)
class Rate:
    """An estimate of a logical error rate."""

    value: float
    error: float
    """The standard error of ``value``."""
    low: float
    high: float
    """An interval that contains the rate with 95 % confidence, whatever the distribution of the
    samples is.
    """
    shots: int
    failures: int

    def __str__(self) -> str:
        return f"{self.value:.3g} (95 % confidence: {self.low:.3g} to {self.high:.3g}) from {self.shots} decoder calls"


class Halves:
    """Random sets of faults that contain half of a logical operator from a list.

    ``logicals`` are sets of edges, for example ``graph.logicals(W)``. ``total`` is the sum of the
    chances that half of each of them occurs, an upper bound for the probability of all failures
    that the estimate can see.
    """

    def __init__(self, graph: Hypergraph, logicals: Sequence[Sequence[int]], tolerance: int = 0):
        if graph.probability is None:
            raise ValueError("this needs a hypergraph with the probabilities of its edges")
        if not len(logicals):
            raise ValueError("this needs at least one logical operator")
        self.graph, self.tolerance = graph, tolerance
        self._weight = np.array([w for w, _, _ in graph.edges], dtype=np.int64)
        self._first = np.cumsum([0, *map(len, logicals)])
        self._edges = np.array([q for x in logicals for q in x], dtype=np.int64)
        whole = np.array([self._weight[list(x)].sum() for x in logicals], dtype=np.int64)
        self._need = -((tolerance - whole) // 2)  # the least weight of a half
        if np.min(self._need) < 1 or np.max(self._need) > 100_000:
            raise ValueError(
                "this needs logical operators heavier than the tolerance, and weights that are not too large"
            )
        order = np.argsort(self._edges, kind="stable")
        self._near = np.repeat(np.arange(len(logicals)), np.diff(self._first))[order]
        self._begin = np.searchsorted(self._edges[order], np.arange(len(graph.edges) + 1))
        self.chances = _totals(
            self._first, self._edges, graph.probability, self._weight, self._need
        )
        self.total = float(self.chances.sum())

    def patterns(self, rng: np.random.Generator, shots: int) -> tuple[np.ndarray, np.ndarray]:
        """Rows of faults, and for each row what a failure counts."""
        assert self.graph.probability is not None
        sums = np.cumsum(self.chances)
        chosen = np.searchsorted(sums, rng.random(shots) * sums[-1], side="right").clip(
            max=len(sums) - 1
        )
        out = self.graph.sample(rng, shots).toarray()
        random = rng.random((shots, int(np.diff(self._first).max())))
        _force(
            self._first,
            self._edges,
            self.graph.probability,
            self._weight,
            self._need,
            chosen,
            random,
            out,
        )
        return out, self.total / _numbers(self._begin, self._near, self._weight, self._need, out)

    def contain(self, patterns: np.ndarray) -> np.ndarray:
        """Which rows of faults contain half of an operator on the list."""
        numbers: np.ndarray = _numbers(
            self._begin, self._near, self._weight, self._need, np.asarray(patterns, dtype=np.uint8)
        )
        return numbers > 0

    def rate(
        self,
        decoder: Callable[[np.ndarray], np.ndarray],
        shots: int = 10_000,
        seed: int | None = None,
    ) -> Rate:
        """The probability of the failures of a decoder that contain half of an operator on the
        list. The decoder maps rows of detection events to rows of flips of the observables.
        """
        rng, samples, failures = np.random.default_rng(seed), np.zeros(shots), 0
        for k in range(0, shots, 1000):
            patterns, counts = self.patterns(rng, min(1000, shots - k))
            syndromes, flips = self.graph.outcomes(patterns)
            failed = (np.asarray(decoder(syndromes)) != flips).any(1)
            samples[k : k + 1000] = np.where(failed, counts, 0.0)
            failures += int(failed.sum())
        return summary(samples, self.total, failures)


def summary(x: np.ndarray, top: float, failures: int) -> Rate:
    """The mean of independent samples between 0 and ``top``, with Maurer and Pontil's empirical
    Bernstein bound for both sides, as in :mod:`scalerqec.certify.estimates`.
    """
    n = len(x)
    if n < 2:
        raise ValueError("at least two shots are needed")
    value, spread, log = float(x.mean()), float(x.var(ddof=1)), math.log(4 / _MISS)
    far = math.sqrt(2 * spread * log / n) + 7 * top * log / (3 * (n - 1))
    return Rate(
        value, math.sqrt(spread / n), max(0.0, value - far), min(top, value + far), n, failures
    )
