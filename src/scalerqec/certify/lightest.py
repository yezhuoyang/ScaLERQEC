"""Decoding with minimum weight when faults flip more than two detectors, as in quantum LDPC codes.

An *explanation* of a syndrome is a set of edges that flips exactly the violated detectors. The
theorems hold for every decoder that keeps the *minimum-weight contract* with a tolerance ``k``: its
answer belongs to an explanation that weighs at most ``k`` more than the lightest one. On graphs a
matching decoder does this. Belief propagation only does it most of the time. This module makes any
decoder keep the contract, and it counts how often a decoder misses the minimum weight.

**The bound.** Let a violated detector pay the least value of ``w / n`` over its edges, where ``w``
is the weight of the edge and ``n`` the number of its violated detectors. Then the detectors of an
edge together pay at most its weight. After that the detectors raise their payments, one after the
other, as far as this rule allows. An explanation has an edge at each violated detector, so it
weighs at least the sum of all payments. In Lean this is ``packing_le``, with a cut around each
violated detector. Payments are integers here, in units of ``1 / scale``.

**The search.** An explanation has an edge at each violated detector. So take the violated detector
with the fewest edges and try them one after the other; an edge that has been tried is excluded from
the later branches. A branch ends when its weight and the bound for the remaining syndrome exceed
the weight of the best explanation known so far. An explanation that contains no smaller one is
found exactly once in this way.

**The guard.** A decoder proposes an explanation. If its weight is at most the bound plus ``k``, it
keeps the contract. Otherwise the search looks for a lighter one. In Lean this is
``guarded_minWeight``; nothing is assumed about the decoder.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from typing import Any, NamedTuple

import numpy as np
import stim
from numba import njit
from scipy.sparse import csr_array, csr_matrix, issparse, vstack

from ..bp_osd import BpOsd

Proposer = Callable[[np.ndarray], np.ndarray]
"""Maps detection events, one row per shot, to sets of edges, one row of zeros and ones per shot."""

LIMIT = 10_000_000
"""Nodes after which a search gives up, unless the caller wants another number. They take less than
a minute.
"""


class Undecided(RuntimeError):
    """A search was stopped before it could tell whether an answer keeps the contract."""


# ---------------------------------------------------------------- the search, compiled


class _Arrays(NamedTuple):
    """A hypergraph for compiled code. Edge ``q`` has the detectors ``ends[first[q]:first[q + 1]]``,
    and detector ``c`` has the edges ``near[begin[c]:begin[c + 1]]``. An edge offers
    ``weight * part[n]`` to each of its ``n`` violated detectors.
    """

    weight: np.ndarray
    first: np.ndarray
    ends: np.ndarray
    begin: np.ndarray
    near: np.ndarray
    part: np.ndarray
    masks: np.ndarray  # observables of each edge, 64 in each word
    scale: int


class _State(NamedTuple):
    """Where a search stands. It has chosen the edges ``path[:depth]``, one on each level."""

    used: np.ndarray  # for each edge: it is chosen or excluded
    hits: np.ndarray  # for each edge: how many of its detectors are violated
    violated: np.ndarray  # the detectors that are still violated, in any order
    place: np.ndarray  # for each detector: its position in this list, or -1
    path: np.ndarray
    turn: np.ndarray  # for each level: edges that were chosen plus edges that were taken back
    high: np.ndarray  # the edges to try on level `i` are choice[high[i]:high[i + 1]]
    choice: np.ndarray
    offer: np.ndarray  # what each of them offered
    pay: np.ndarray  # for each detector: its payment; zero except while a bound is computed
    now: np.ndarray  # the numbers with the following names


# `_FRESH`: the bound for the current choice was not computed yet
_VIOLATED, _DEPTH, _WEIGHT, _NODES, _FRESH = range(5)
_FOUND, _DONE, _STOPPED = range(3)
_FAR = 1 << 62


@njit(cache=True)
def _state(g: _Arrays) -> _State:
    """Room for a search. The edges of a lightest explanation are linearly independent, so there are
    at most as many as detectors, and more levels are not needed.
    """
    edges, detectors, degree = len(g.weight), len(g.begin) - 1, 0
    for c in range(detectors):
        degree = max(degree, g.begin[c + 1] - g.begin[c])
    return _State(
        np.zeros(edges, np.bool_),
        np.zeros(edges, np.int64),
        np.zeros(detectors, np.int64),
        np.zeros(detectors, np.int64),
        np.zeros(detectors, np.int64),
        np.zeros(detectors, np.int64),
        np.zeros(detectors + 1, np.int64),
        np.zeros(detectors * degree, np.int64),
        np.zeros(detectors * degree, np.int64),
        np.zeros(detectors, np.int64),
        np.zeros(5, np.int64),
    )


@njit(cache=True)
def _raise(g: _Arrays, violated: np.ndarray, used: np.ndarray, pay: np.ndarray, room: int) -> int:
    """Raise the payments of these detectors, one after the other, as far as the edges that are not
    used allow. The other detectors must pay nothing. Returns ``room`` without what was added, and
    stops when this is negative.
    """
    weight, first, ends, begin, near, scale = g.weight, g.first, g.ends, g.begin, g.near, g.scale
    for c in violated:
        more = _FAR
        for k in range(begin[c], begin[c + 1]):
            q = near[k]
            if not used[q]:
                spare = weight[q] * scale
                for j in range(first[q], first[q + 1]):
                    spare -= pay[ends[j]]
                more = min(more, spare)
        pay[c] += more
        room -= more
        if room < 0:
            break
    return room


@njit(cache=True)
def _load(g: _Arrays, s: _State, syndrome: np.ndarray) -> None:
    """Start a search: no edge is chosen or excluded."""
    s.used[:] = False
    s.hits[:] = 0
    s.place[:] = -1
    n = 0
    for c in np.nonzero(syndrome)[0]:
        s.violated[n], s.place[c] = c, n
        n += 1
        for q in g.near[g.begin[c] : g.begin[c + 1]]:
            s.hits[q] += 1
    s.now[:] = 0
    s.now[_VIOLATED], s.now[_FRESH] = n, 1


@njit(cache=True)
def _advance(g: _Arrays, s: _State, top: int, limit: int) -> int:
    """Go on to the next explanation that weighs at most ``top``. Its edges are the current path.

    The answer is `_FOUND`, or `_DONE` if there are no more, or `_STOPPED` after ``limit`` nodes.
    After `_DONE` the search can start again with another ``top``. This is a single function, since
    calls with so many arrays take longer than the work.
    """
    weight, first, ends, begin, near, part = g.weight, g.first, g.ends, g.begin, g.near, g.part
    used, hits, violated, place = s.used, s.hits, s.violated, s.place
    path, turn, high, choice, offer, pay = s.path, s.turn, s.high, s.choice, s.offer, s.pay
    left, depth, total, nodes, fresh = s.now
    while True:
        if fresh:
            if left == 0:
                fresh, answer = 0, _FOUND
                break
            if nodes >= limit:
                answer = _STOPPED
                break
            fresh = 0
            nodes += 1
            # The payments, and the violated detector with the fewest edges. A detector without
            # edges pays `_FAR`.
            room, fewest, pick = (top - total) * g.scale, _FAR, -1
            for i in range(left):
                c, mine, free = violated[i], _FAR, 0
                for k in range(begin[c], begin[c + 1]):
                    q = near[k]
                    if not used[q]:
                        free += 1
                        mine = min(mine, weight[q] * part[hits[q]])
                room -= mine
                if room < 0:
                    break
                pay[c] = mine
                if free < fewest:
                    fewest, pick = free, c
            if room >= 0:
                room = _raise(g, violated[:left], used, pay, room)
            for i in range(left):
                pay[violated[i]] = 0
            # open a level with these edges, those with the smallest offers first
            if room >= 0 and depth < len(path):
                end = high[depth]
                for k in range(begin[pick], begin[pick + 1]):
                    q, i = near[k], end
                    if not used[q]:
                        mine = weight[q] * part[hits[q]]
                        while i > high[depth] and offer[i - 1] > mine:
                            choice[i], offer[i] = choice[i - 1], offer[i - 1]
                            i -= 1
                        choice[i], offer[i] = q, mine
                        end += 1
                turn[depth] = 0
                depth += 1
                high[depth] = end
        if depth == 0:
            answer = _DONE
            break
        # On the last level: choose the next edge, or take back the edge that was chosen, or close
        # the level.
        level = depth - 1
        i = high[level] + turn[level] // 2
        if i == high[depth]:
            for k in range(high[level], high[depth]):
                used[choice[k]] = False
            depth = level
            continue
        q = choice[i]
        if turn[level] % 2:
            turn[level] += 1
            total -= weight[q]
        else:
            used[q] = True  # from now on, also after it is taken back
            if total + weight[q] > top:
                turn[level] += 2
                continue
            turn[level] += 1
            total += weight[q]
            path[level] = q
            fresh = 1
        # its detectors change between violated and not violated
        for j in range(first[q], first[q + 1]):
            c = ends[j]
            i = place[c]
            if i < 0:
                violated[left], place[c] = c, left
                left += 1
                by = 1
            else:
                left -= 1
                last = violated[left]
                violated[i], place[last], place[c] = last, i, -1
                by = -1
            for k in range(begin[c], begin[c + 1]):
                hits[near[k]] += by
    s.now[:] = np.array([left, depth, total, nodes, fresh])
    return answer


@njit(cache=True)
def _payments(g: _Arrays, syndrome: np.ndarray, hits: np.ndarray, pay: np.ndarray) -> int:
    """What each detector pays, and the sum. A detector without edges pays nothing. ``hits`` is only
    working space.
    """
    hits[:] = 0
    pay[:] = 0
    violated = np.array(
        [c for c in np.nonzero(syndrome)[0] if g.begin[c] < g.begin[c + 1]], np.int64
    )
    for c in violated:
        for q in g.near[g.begin[c] : g.begin[c + 1]]:
            hits[q] += 1
    for c in violated:
        pay[c] = min([g.weight[q] * g.part[hits[q]] for q in g.near[g.begin[c] : g.begin[c + 1]]])
    _raise(g, violated, np.zeros(len(hits), np.bool_), pay, _FAR)
    return int(pay.sum())


@njit(cache=True)
def _judge(
    g: _Arrays,
    syndromes: np.ndarray,
    corrections: np.ndarray,
    weight: np.ndarray,
    least: np.ndarray,
) -> None:
    """For each shot the weight of the proposed edges, or -1 if they do not explain the syndrome,
    and the lower bound.
    """
    hits, pay = np.zeros(len(g.weight), np.int64), np.zeros(len(g.begin) - 1, np.int64)
    for shot in range(len(syndromes)):
        least[shot] = -(-_payments(g, syndromes[shot], hits, pay) // g.scale)
        rest = syndromes[shot] != 0
        for q in np.nonzero(corrections[shot])[0]:
            weight[shot] += g.weight[q]
            for k in range(g.first[q], g.first[q + 1]):
                rest[g.ends[k]] ^= True
        if rest.any():
            weight[shot] = -1


@njit(cache=True)
def _search(
    g: _Arrays,
    syndromes: np.ndarray,
    at_most: np.ndarray,
    step: int,
    limit: int,
    ties: bool,
    wanted: np.ndarray,
    corrections: np.ndarray,
    weight: np.ndarray,
    tied: np.ndarray,
    nodes: np.ndarray,
    finished: np.ndarray,
) -> None:
    """A lightest explanation for each row. The last five arguments are filled in; they start with
    zeros. If ``wanted`` has rows, only explanations that flip these observables count.

    Without a good explanation at hand the search would spend its time on heavy ones. So the first
    round only allows for the weight that the payments promise, and each further one for ``step``
    more. ``least`` is the lowest weight not yet excluded.
    """
    s = _state(g)
    hits, pay = np.zeros(len(g.weight), np.int64), np.zeros(len(g.begin) - 1, np.int64)
    mine, best = np.zeros(g.masks.shape[1], np.uint64), np.zeros(g.masks.shape[1], np.uint64)
    for shot in range(len(syndromes)):
        weight[shot], answer = -1, _DONE
        least = -(-_payments(g, syndromes[shot], hits, pay) // g.scale)
        top = min(at_most[shot], least)
        _load(g, s, syndromes[shot])
        while least <= top:
            answer = _advance(g, s, top, limit)
            if answer == _STOPPED or (answer == _DONE and weight[shot] >= 0):
                break
            if answer == _DONE:
                least, top = top + 1, min(at_most[shot], top + step)
                s.now[_FRESH] = 1
                continue
            edges, total = s.path[: s.now[_DEPTH]], s.now[_WEIGHT]
            mine[:] = 0
            for q in edges:
                mine ^= g.masks[q]
            if len(wanted) and (mine != wanted[shot]).any():
                continue
            if weight[shot] < 0 or total < weight[shot]:
                corrections[shot] = 0
                for q in edges:
                    corrections[shot, q] = 1
                best[:] = mine
                weight[shot], tied[shot] = total, False
                top = total if ties else total - 1
            elif (mine != best).any():
                # more explanations of the same weight would tell nothing new
                tied[shot] = True
                top = total - 1
        nodes[shot], finished[shot] = s.now[_NODES], answer != _STOPPED


@njit(cache=True)
def _irreducible(g: _Arrays, edges: np.ndarray) -> bool:
    """Whether a set of at most 64 edges that violates no detector contains no smaller one. Then
    each edge depends on all the others, and the rank is one less than the size.
    """
    basis, rank = np.zeros(64, np.uint64), 0
    for i in range(len(edges)):
        for c in g.ends[g.first[edges[i]] : g.first[edges[i] + 1]]:
            row = np.uint64(0)  # which of the edges have the detector `c`
            for j in range(len(edges)):
                if (g.ends[g.first[edges[j]] : g.first[edges[j] + 1]] == c).any():
                    row |= np.uint64(1) << np.uint64(j)
            for j in range(len(edges)):
                if row >> np.uint64(j) & np.uint64(1):
                    if basis[j] == 0:
                        basis[j] = row
                        rank += 1
                    row ^= basis[j]
    return rank == len(edges) - 1


@njit(cache=True)
def _operators(g: _Arrays, top: int, limit: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """All irreducible logical operators of weight at most ``top``, one after the other, where each
    of them ends, and whether the search was finished.
    """
    s = _state(g)
    found: np.ndarray = np.zeros(1 << 10, np.int64)
    ends: np.ndarray = np.zeros(1 << 8, np.int64)
    size, many, nodes = 0, 0, 0
    syndrome, mine = np.zeros(len(g.begin) - 1, np.bool_), np.zeros(g.masks.shape[1], np.uint64)
    for start in range(len(g.weight)):  # the operators with this edge and without the earlier ones
        syndrome[:] = False
        syndrome[g.ends[g.first[start] : g.first[start + 1]]] = True
        _load(g, s, syndrome)
        s.used[: start + 1] = True
        while top >= g.weight[start]:
            answer = _advance(g, s, top - g.weight[start], limit - nodes)
            if answer == _STOPPED:
                return found[:size], ends[:many], False
            if answer == _DONE:
                break
            edges = np.append(s.path[: s.now[_DEPTH]], start)
            mine[:] = 0
            for q in edges:
                mine ^= g.masks[q]
            if not mine.any() or not _irreducible(g, edges):
                continue
            if size + len(edges) > len(found):
                found = np.append(found, np.zeros(len(found) + len(edges), np.int64))
            if many == len(ends):
                ends = np.append(ends, np.zeros(many, np.int64))
            found[size : size + len(edges)] = np.sort(edges)
            size += len(edges)
            ends[many] = size
            many += 1
        nodes += s.now[_NODES]
    return found[:size], ends[:many], True


# ---------------------------------------------------------------- hypergraphs


@dataclass(frozen=True)
class Bound:
    """A lower bound for the weight of every explanation of a syndrome, with its proof.

    A cut is an amount and a set of detectors. For each edge, the cuts with an odd number of its
    detectors have a total amount of at most ``scale`` times its weight. So if all weights are
    multiplied by ``scale``, ``packing_le`` in Lean says that each explanation weighs at least the
    total amount of the cuts with an odd number of violated detectors. ``weight`` is this number
    divided by ``scale`` and rounded up. An explanation of weight at most ``weight + k`` therefore
    passes ``accepts`` for the multiplied weights with the tolerance ``scale * k + scale - 1``,
    which for them is the same contract as ``k`` for the original ones.
    """

    weight: int
    scale: int
    cuts: list[tuple[int, tuple[int, ...]]]


@dataclass(frozen=True)
class Explanation:
    """What a search for a lightest explanation found."""

    edges: tuple[int, ...] | None
    """The lightest explanation, or None if there is none (within the given weight)."""
    weight: int | None
    tied: bool
    """There is an explanation of the same weight that flips other observables."""
    nodes: int
    """The size of the search."""
    finished: bool
    """If not, the search was stopped at its limit: there may be a lighter explanation, and ``tied``
    is not reliable.
    """


@dataclass(frozen=True)
class Explanations:
    """The same for many syndromes, one entry or row for each of them."""

    corrections: np.ndarray
    """Rows of zeros and ones, one column for each edge."""
    weight: np.ndarray
    """-1 where no explanation was found."""
    tied: np.ndarray
    nodes: np.ndarray
    finished: np.ndarray


def _odd(numbers: Iterable[int]) -> tuple[int, ...]:
    """The numbers that occur an odd number of times."""
    out: set[int] = set()
    for x in numbers:
        out ^= {int(x)}
    return tuple(sorted(out))


def _number(columns: list[tuple[int, ...]], given: int | None, name: str) -> int:
    """How many detectors or observables there are, if the edges have these."""
    used = [x for column in columns for x in column]
    if min(used, default=0) < 0 or (given is not None and max(used, default=-1) >= given):
        raise ValueError(f"an edge has {name} that do not exist")
    return max(used, default=-1) + 1 if given is None else given


def _matrix(columns: list[tuple[int, ...]], rows: int) -> csr_array:
    """The matrix that has ones in these rows of each column."""
    pairs = np.array(
        [(x, q) for q, column in enumerate(columns) for x in column], dtype=np.int64
    ).reshape(-1, 2)
    out = csr_array(
        (np.ones(len(pairs), dtype=np.uint8), (pairs[:, 0], pairs[:, 1])),
        shape=(rows, len(columns)),
    )
    out.sort_indices()
    return out


def _bits(given: np.ndarray, columns: int, name: str) -> np.ndarray:
    """The same rows as bytes. They must consist of this number of zeros and ones."""
    rows = np.asarray(given)
    if rows.ndim != 2 or rows.shape[1] != columns:
        raise ValueError(f"{name} of the shape {rows.shape} instead of rows of {columns} bits")
    out = np.ascontiguousarray(rows, dtype=np.uint8)
    if bool((out != rows).any()) or bool((out > 1).any()):
        raise ValueError(f"{name} with something else than the bits 0 and 1")
    return out


def _words(bits: np.ndarray) -> np.ndarray:
    """Rows of bits as rows of words of 64 bits."""
    out = np.zeros((len(bits), 8 * (bits.shape[1] // 64 + 1)), dtype=np.uint8)
    packed = np.packbits(bits, axis=1, bitorder="little")
    out[:, : packed.shape[1]] = packed
    return out.view(np.uint64)


class Hypergraph:
    """The edges that explanations consist of.

    An edge is ``(weight, detectors, observables)`` as in :func:`scalerqec.certify.matching_graph`,
    but it can have any number of detectors. Weights are positive integers. ``probability`` says how
    likely each edge is, for sampling and for decoders that need it.
    """

    def __init__(
        self,
        edges: Iterable[tuple[int, Iterable[int], Iterable[int]]],
        detectors: int | None = None,
        observables: int | None = None,
        probability: Sequence[float] | np.ndarray | None = None,
    ):
        self.edges = [(int(w), _odd(d), _odd(o)) for w, d, o in edges]
        weights, near, flipped = (
            [w for w, _, _ in self.edges],
            [d for _, d, _ in self.edges],
            [o for _, _, o in self.edges],
        )
        self.detectors = _number(near, detectors, "detectors")
        self.observables = _number(flipped, observables, "observables")
        if min(weights, default=1) < 1:
            raise ValueError("the weights of the edges must be positive integers")
        self.probability = None if probability is None else np.array(probability, dtype=float)
        if self.probability is not None and self.probability.shape != (len(self.edges),):
            raise ValueError("one probability is needed for each edge")
        self.checks = _matrix(near, self.detectors)
        """The detectors of each edge: rows are detectors, columns are edges."""
        self.effects = _matrix(flipped, self.observables)
        """The observables of each edge in the same form."""
        most = max(map(len, near), default=0)
        # for larger edges the payments are rounded down
        scale = math.lcm(*range(1, min(most, 10) + 1))
        if scale * sum(weights) >= 1 << 62:
            raise ValueError("the weights of the edges are too large")
        columns, rows = self.checks.tocsc(), self.checks
        self._arrays = _Arrays(
            np.array(weights, dtype=np.int64),
            columns.indptr.astype(np.int64),
            columns.indices.astype(np.int64),
            rows.indptr.astype(np.int64),
            rows.indices.astype(np.int64),
            np.array([0] + [scale // n for n in range(1, most + 1)], dtype=np.int64),
            _words(self.effects.toarray().T),
            scale,
        )

    @classmethod
    def from_model(cls, model: stim.DetectorErrorModel, steps: float | None = None) -> Hypergraph:
        """One edge for each symptom, which is a set of detectors and observables that some fault
        flips.

        Its probability is that an odd number of the faults with this symptom occurs. All edges have
        the weight 1 if ``steps`` is not given, and the lightest explanation has the fewest
        symptoms. Otherwise the weight is ``steps`` times ``log((1 - p) / p)``, rounded, and the
        lightest explanation is a most likely one up to the rounding.
        """
        symptoms: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
        for ins in model.flattened():
            if ins.type == "error":
                targets = ins.targets_copy()
                key = (
                    _odd(t.val for t in targets if t.is_relative_detector_id()),
                    _odd(t.val for t in targets if t.is_logical_observable_id()),
                )
                p, q = ins.args_copy()[0], symptoms.get(key, 0.0)
                symptoms[key] = p * (1 - q) + q * (1 - p)
        found = sorted((key, p) for key, p in symptoms.items() if p > 0 and any(key))
        if any(p >= 0.5 for _, p in found) and steps is not None:
            raise ValueError("a fault with probability one half or more has no positive weight")
        weights = [
            1 if steps is None else max(1, round(steps * math.log((1 - p) / p))) for _, p in found
        ]
        edges = [(w, d, o) for w, ((d, o), _) in zip(weights, found)]
        return cls(edges, model.num_detectors, model.num_observables, [p for _, p in found])

    def outcomes(self, patterns: np.ndarray | csr_array) -> tuple[np.ndarray, np.ndarray]:
        """The syndrome and the flips of the observables for sets of edges, which are rows of zeros
        and ones.
        """
        x = patterns.astype(np.uint8)  # sums can wrap around at 256 without changing their parity
        out = [x @ part.T for part in (self.checks, self.effects)]
        syndromes, flips = [
            (y.toarray() if issparse(y) else np.asarray(y)).astype(np.uint8) & 1 for y in out
        ]
        return syndromes, flips

    def sample(self, rng: np.random.Generator, shots: int) -> csr_array:
        """Random sets of edges. Each edge occurs with its probability, independently of the
        others.
        """
        p, n = self._probabilities(), len(self.edges)
        top, cells = float(p.max(initial=0.0)), shots * n
        at: np.ndarray = np.zeros(0, dtype=np.int64)
        # the distances between the ones in the table of all shots and edges, if all edges were as
        # likely as `top`
        if top > 0:
            last, parts = -1, []
            while last < cells:
                gaps = rng.geometric(top, int(1.1 * top * (cells - last)) + 100)
                parts.append(last + np.cumsum(np.minimum(gaps, cells + 1)))
                last = int(parts[-1][-1])
            at = np.concatenate(parts)
            at = at[at < cells]
            at = at[rng.random(len(at)) * top < p[at % n]]
        row = np.searchsorted(at, np.arange(shots + 1) * n)
        return csr_array((np.ones(len(at), dtype=np.uint8), at % max(n, 1), row), shape=(shots, n))

    def sample_some(self, rng: np.random.Generator, shots: int) -> csr_array:
        """The same, given that there is at least one edge in each set."""
        some, parts, have = float(-np.expm1(np.log1p(-self._probabilities()).sum())), [], 0
        while have < shots:
            rows = self.sample(rng, min(1_000_000, int(1.1 * (shots - have) / some) + 100))
            rows = rows[np.diff(rows.indptr) > 0]
            parts.append(rows)
            have += rows.shape[0]
        return csr_array(vstack(parts))[:shots]

    def _probabilities(self) -> np.ndarray:
        if self.probability is None:
            raise ValueError("this needs a hypergraph with the probabilities of its edges")
        return self.probability

    @cached_property
    def _relations(self) -> np.ndarray:
        """Rows of detectors of which each edge has an even number. Together they decide which
        syndromes have an explanation.
        """
        n = len(self.edges)
        rows = self.checks
        basis: dict[int, int] = {}
        found = []
        for c in range(self.detectors):
            # the edges of a sum of detectors, and above them which detectors it contains
            x = 1 << (n + c)
            for q in rows.indices[rows.indptr[c] : rows.indptr[c + 1]].tolist():
                x |= 1 << q
            while (low := (x & -x).bit_length() - 1) < n:
                if low not in basis:
                    basis[low] = x
                    break
                x ^= basis[low]
            else:
                found.append([x >> (n + d) & 1 for d in range(self.detectors)])
        return np.array(found, dtype=np.uint8).reshape(-1, self.detectors)

    def possible(self, syndromes: np.ndarray) -> np.ndarray:
        """For which rows there is an explanation at all."""
        broken: np.ndarray = (
            (_bits(syndromes, self.detectors, "syndromes") @ self._relations.T) & 1
        ).any(1)
        return ~broken

    def lower_bound(self, syndrome: np.ndarray) -> Bound:
        """The cheap lower bound for the weight of every explanation, and the cuts that prove it."""
        row = _bits(np.asarray(syndrome)[None], self.detectors, "syndromes")[0]
        scale = self._arrays.scale
        hits, pay = (
            np.zeros(len(self.edges), dtype=np.int64),
            np.zeros(self.detectors, dtype=np.int64),
        )
        _payments(self._arrays, row, hits, pay)
        cuts: list[tuple[int, tuple[int, ...]]] = [
            (int(pay[c]), (c,)) for c in np.nonzero(row)[0].tolist()
        ]
        return Bound(-(-sum(amount for amount, _ in cuts) // scale), scale, cuts)

    def lightest(
        self, syndrome: np.ndarray, at_most: int | None = None, limit: int = LIMIT
    ) -> Explanation:
        """An explanation of minimum weight, and whether others of this weight flip other
        observables.

        With ``at_most`` only explanations of at most this weight count. The search is stopped after
        ``limit`` nodes, and then the result is not ``finished``.
        """
        out = self.lightest_batch(
            np.asarray(syndrome)[None], None if at_most is None else [at_most], limit
        )
        weight = int(out.weight[0])
        edges = tuple(np.nonzero(out.corrections[0])[0].tolist()) if weight >= 0 else None
        return Explanation(
            edges,
            weight if weight >= 0 else None,
            bool(out.tied[0]),
            int(out.nodes[0]),
            bool(out.finished[0]),
        )

    def lightest_batch(
        self,
        syndromes: np.ndarray,
        at_most: Sequence[int] | np.ndarray | None = None,
        limit: int = LIMIT,
        ties: bool = True,
        flips: np.ndarray | None = None,
    ) -> Explanations:
        """The same for rows of syndromes. Without ``ties`` the search is shorter, and ``tied``
        stays false.

        If rows of ``flips`` are given, only explanations count that flip exactly these observables
        and contain no smaller explanation. This is for a small ``at_most``, because the search goes
        through all others up to this weight.
        """
        rows = _bits(syndromes, self.detectors, "syndromes")
        shots, top = len(rows), int(self._arrays.weight.sum())
        most = (
            np.full(shots, top)
            if at_most is None
            else np.minimum(np.array(at_most, dtype=np.int64), top)
        )
        out = Explanations(
            np.zeros((shots, len(self.edges)), dtype=np.uint8),
            np.zeros(shots, dtype=np.int64),
            np.zeros(shots, dtype=bool),
            np.zeros(shots, dtype=np.int64),
            np.zeros(shots, dtype=bool),
        )
        # the search would take forever to find out that there is none
        most = np.where(self.possible(rows), most, -1)
        step = min((w for w, _, _ in self.edges), default=1)
        wanted = _words(
            _bits(
                np.zeros((0, self.observables)) if flips is None else flips,
                self.observables,
                "flips",
            )
        )
        if flips is not None and len(wanted) != shots:
            raise ValueError(f"{len(wanted)} rows of flips for {shots} syndromes")
        found = out.corrections, out.weight, out.tied, out.nodes, out.finished
        _search(self._arrays, rows, most, step, limit, ties, wanted, *found)
        return out

    def judge(
        self, syndromes: np.ndarray, corrections: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """The weights of proposed explanations, -1 for those that do not explain their syndrome,
        and the cheap lower bound for each syndrome.
        """
        rows, x = (
            _bits(syndromes, self.detectors, "syndromes"),
            _bits(corrections, len(self.edges), "corrections"),
        )
        if len(x) != len(rows):
            raise ValueError(f"{len(x)} corrections for {len(rows)} syndromes")
        weight, least = np.zeros(len(rows), dtype=np.int64), np.zeros(len(rows), dtype=np.int64)
        _judge(self._arrays, rows, x, weight, least)
        return weight, least

    def logicals(self, at_most: int, limit: int = 100 * LIMIT) -> list[tuple[int, ...]]:
        """All irreducible logical operators of weight at most ``at_most``: sets of edges that
        violate no detector, flip an observable, and contain no smaller set that violates no
        detector.
        """
        if min(at_most // min((w for w, _, _ in self.edges), default=1), self.detectors + 1) > 64:
            raise ValueError("this search is for logical operators with at most 64 edges")
        found, ends, finished = _operators(self._arrays, at_most, limit)
        if not finished:
            raise Undecided(f"the search for logical operators was stopped after {limit} nodes")
        return [tuple(x.tolist()) for x in np.split(found, ends[:-1])] if len(ends) else []


# ---------------------------------------------------------------- decoders


BP_OSD: dict[str, object] = dict(
    bp_method="minimum_sum",
    ms_scaling_factor=0.625,
    schedule="parallel",
    max_iter=100,
    osd_method="osd_cs",
    osd_order=10,
)
"""Arguments of ``ldpc.BpOsdDecoder``: min-sum with the factor of :class:`scalerqec.certify.BpOsdProgram`,
then OSD-CS of order 10.
"""

RELAY_BP: dict[str, object] = dict(
    gamma0=0.125,
    pre_iter=80,
    num_sets=601,
    set_max_iter=60,
    gamma_dist_interval=(-0.24, 0.66),
    stop_nconv=5,
    stopping_criterion="nconv",
    seed=0,
)
"""Arguments of ``relay_bp.RelayDecoderF64``: Relay-BP-5 with up to 601 legs. Each shot starts from
the same seed.
"""


def bposd(graph: Hypergraph, **settings: Any) -> Proposer:
    """The decoder :class:`scalerqec.BpOsd`, with its ``settings``.

    It is asked for the edges of its solution: each edge is an observable of its own here.
    """
    model = stim.DetectorErrorModel()
    for k, ((_, detectors, _), p) in enumerate(zip(graph.edges, graph._probabilities())):
        if detectors:
            targets = [stim.target_relative_detector_id(d) for d in detectors]
            model.append("error", float(p), [*targets, stim.target_logical_observable_id(k)])
    # the sizes stay the same if the last ones do not occur
    if graph.detectors:
        model.append("detector", [], [stim.target_relative_detector_id(graph.detectors - 1)])
    last = stim.target_logical_observable_id(max(len(graph.edges) - 1, 0))
    model.append("logical_observable", [], [last])
    return BpOsd(model, **settings).decode_batch


def bp_osd(graph: Hypergraph, **settings: object) -> Proposer:
    """The same kind of decoder from the package ``ldpc``, for comparison. ``settings`` replace some
    of ``BP_OSD``.
    """
    from ldpc.bposd_decoder import BpOsdDecoder

    # not imported by name: mypy stops at the syntax of this module's stub file
    rank = import_module("ldpc.mod2").rank

    keys: dict[str, Any] = BP_OSD | settings
    checks = csr_matrix(graph.checks)
    detectors, edges = checks.shape
    if edges - detectors < keys["osd_order"]:
        # a small code: with an order above the number of free columns, the package writes outside
        # of its memory
        keys["osd_order"] = min(keys["osd_order"], edges - rank(checks))
    decoder = BpOsdDecoder(checks, error_channel=graph._probabilities().tolist(), **keys)

    def propose(x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), len(graph.edges)), dtype=np.uint8)
        for k in np.nonzero(x.any(1))[0]:
            out[k] = decoder.decode(np.ascontiguousarray(x[k], dtype=np.uint8))
        return out

    return propose


def relay(graph: Hypergraph, **settings: object) -> Proposer:
    """Relay belief propagation from the package ``relay-bp``. ``settings`` replace some of
    ``RELAY_BP``.
    """
    import relay_bp

    keys = RELAY_BP | settings
    decoder = relay_bp.RelayDecoderF64(
        csr_matrix(graph.checks), error_priors=graph._probabilities(), **keys
    )

    def propose(x: np.ndarray) -> np.ndarray:
        out = np.zeros((len(x), len(graph.edges)), dtype=np.uint8)
        some = np.nonzero(x.any(1))[0]
        if len(some):
            out[some] = decoder.decode_batch(np.ascontiguousarray(x[some], dtype=np.uint8))
        return out

    return propose


def lightest(graph: Hypergraph) -> Proposer:
    """No proposal at all, so that the guard searches for the lightest explanation of each syndrome.
    At low error rates this takes less time than belief propagation.
    """
    return lambda x: np.zeros((len(x), len(graph.edges)), dtype=np.uint8)


PROPOSERS: dict[str, Callable[..., Proposer]] = {
    "bposd": bposd,
    "relay-bp": relay,
    "lightest": lightest,
}


class Guard:
    """A decoder that keeps the minimum-weight contract, whatever ``propose`` answers.

    Called with rows of detection events, it returns rows of flips of the observables. The counters
    tell what happened so far.
    """

    def __init__(
        self, propose: Proposer, graph: Hypergraph, tolerance: int = 0, limit: int | None = None
    ):
        if tolerance < 0:
            raise ValueError("the tolerance must not be negative")
        self.propose, self.graph, self.tolerance = propose, graph, tolerance
        self.limit = _FAR if limit is None else limit
        self.shots = 0
        self.accepted = 0
        """Shots on which the cheap bound was enough."""
        self.replaced = 0
        """Shots on which the search found that the proposal is too heavy, or that it is no
        explanation.
        """

    def corrections(self, syndromes: np.ndarray) -> np.ndarray:
        """Explanations that weigh at most the tolerance more than the lightest one. If a syndrome
        has no explanation, the contract asks for nothing, and the proposal is returned.
        """
        out, finished = self.attempt(syndromes)
        self._insist(finished)
        return out

    def _insist(self, finished: np.ndarray) -> None:
        if not finished.all():
            raise Undecided(
                f"the search was stopped after {self.limit} nodes for {(~finished).sum()} syndromes"
            )

    def attempt(self, syndromes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The same corrections, and for which syndromes the search has finished. The other
        corrections mean nothing.
        """
        proposed = np.asarray(self.propose(np.array(syndromes, dtype=np.uint8)))
        weight, least = self.graph.judge(syndromes, proposed)
        out = np.array(proposed, dtype=np.uint8)
        finished = np.ones(len(out), dtype=bool)
        self.shots += len(out)
        doubtful = np.nonzero((weight < 0) | (weight > least + self.tolerance))[0]
        self.accepted += len(out) - len(doubtful)
        if len(doubtful):
            rest, mine = np.asarray(syndromes)[doubtful], weight[doubtful]
            most = np.where(mine < 0, _FAR, mine - self.tolerance - 1)
            found = self.graph.lightest_batch(rest, most, self.limit, ties=False)
            finished[doubtful] = found.finished
            better = found.weight >= 0
            out[doubtful[better]] = found.corrections[better]
            self.replaced += int(better.sum())
        return out, finished

    def answers(self, syndromes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The flips of the observables, and for which syndromes the search has finished."""
        syndromes = np.asarray(syndromes)
        flips = np.zeros((len(syndromes), self.graph.observables), dtype=np.uint8)
        finished = np.ones(len(syndromes), dtype=bool)
        step = _chunk(self.graph)
        for k in range(0, len(syndromes), step):
            corrections, finished[k : k + step] = self.attempt(syndromes[k : k + step])
            flips[k : k + step] = self.graph.outcomes(corrections)[1]
        return flips, finished

    def __call__(self, syndromes: np.ndarray) -> np.ndarray:
        """The flips of the observables. Raises :class:`Undecided` if a search was stopped."""
        flips, finished = self.answers(syndromes)
        self._insist(finished)
        return flips


def _chunk(graph: Hypergraph) -> int:
    """Shots that are handled together, such that their corrections need at most 16 MB."""
    return max(1, (1 << 24) // max(1, len(graph.edges)))


def guarded(
    decoder: str | Proposer, graph: Hypergraph, tolerance: int = 0, limit: int | None = None
) -> Guard:
    """Make a decoder keep the minimum-weight contract on ``graph`` with the given tolerance.

    ``decoder`` is ``"bposd"``, ``"relay-bp"``, ``"lightest"`` for the exact search alone, or a
    function that maps rows of detection events to rows of edges. A proposal within the tolerance is
    kept, any other is replaced by a lightest explanation. With a ``limit`` for the nodes of a
    search the result raises :class:`Undecided` instead of searching on.
    """
    if isinstance(decoder, str):
        if decoder not in PROPOSERS:
            raise ValueError(
                f"unknown decoder {decoder!r}: pass {' or '.join(map(repr, PROPOSERS))}, or a function"
            )
        decoder = PROPOSERS[decoder](graph)
    return Guard(decoder, graph, tolerance, limit)


# ---------------------------------------------------------------- tests of decoders


@dataclass
class Conformance:
    """How the corrections of a decoder compare with the minimum weight."""

    shots: int
    violations: int
    worst: int  # largest excess over the minimum weight
    tolerance: int
    invalid: int = 0  # corrections that do not explain their syndrome; they are violations, too
    undecided: int = 0  # syndromes whose search was stopped

    @property
    def kept(self) -> bool:
        """Whether no correction was too heavy and every search was finished."""
        return self.violations == 0 and self.undecided == 0

    def __str__(self) -> str:
        if self.kept:
            return f"kept the contract on all {self.shots} syndromes (largest excess {self.worst})"
        notes = [f"excess up to {self.worst}", f"tolerance {self.tolerance}"]
        notes += [f"{self.invalid} answers do not explain the syndrome"] * (self.invalid > 0)
        notes += [f"{self.undecided} undecided"] * (self.undecided > 0)
        return f"broke the contract on {self.violations} of {self.shots} syndromes ({', '.join(notes)})"


def excess(
    graph: Hypergraph, syndromes: np.ndarray, corrections: np.ndarray, limit: int = LIMIT
) -> tuple[np.ndarray, np.ndarray]:
    """How much each correction weighs more than the lightest explanation, and whether the search
    was finished. The excess is -1 for a correction that does not explain its syndrome, and 0 for a
    syndrome that has no explanation.
    """
    weight, least = graph.judge(syndromes, corrections)
    more = np.where(weight < 0, -1, 0)
    more[~graph.possible(syndromes)] = 0
    known = np.ones(len(weight), dtype=bool)
    rest = np.nonzero(weight > least)[0]
    if len(rest):
        found = graph.lightest_batch(
            np.asarray(syndromes)[rest], weight[rest] - 1, limit, ties=False
        )
        more[rest] = np.where(found.weight >= 0, weight[rest] - found.weight, 0)
        known[rest] = found.finished
    return more, known


def conformance(
    graph: Hypergraph,
    syndromes: np.ndarray,
    corrections: np.ndarray,
    tolerance: int = 0,
    limit: int = LIMIT,
) -> Conformance:
    """Compare a decoder's corrections, one row of edges for each syndrome, with the minimum
    weights.
    """
    more, known = excess(graph, syndromes, corrections, limit)
    broken = (more < 0) | (more > tolerance)
    undecided = int((~known & ~broken).sum())
    return Conformance(
        len(more),
        int(broken.sum()),
        int(more.max(initial=0)),
        tolerance,
        int((more < 0).sum()),
        undecided,
    )


def keeps_contract(
    graph: Hypergraph,
    syndromes: np.ndarray,
    flips: np.ndarray,
    tolerance: int = 0,
    limit: int = LIMIT,
) -> np.ndarray:
    """Whether a decoder that answers with these flips of the observables keeps the contract, for
    each syndrome.

    This is the contract itself. It asks for less than :func:`conformance`: a correction can be too
    heavy although a lighter explanation flips the same observables. The tolerance must be smaller
    than the weight of each logical operator. Otherwise the only explanation within the tolerance
    may be a smaller one plus a logical operator, and the search does not find that.
    """
    if tolerance and graph.logicals(tolerance, limit):
        raise ValueError(
            f"there are logical operators that do not weigh more than the tolerance {tolerance}"
        )
    best = graph.lightest_batch(syndromes, None, limit, ties=False)
    found = graph.lightest_batch(syndromes, best.weight + tolerance, limit, ties=False, flips=flips)
    unknown = ~best.finished | (~found.finished & (found.weight < 0))
    if unknown.any():
        raise Undecided(f"the search was stopped after {limit} nodes for {unknown.sum()} syndromes")
    return (found.weight >= 0) | (best.weight < 0)


def near_failure(
    graph: Hypergraph, logicals: Sequence[Sequence[int]], rng: np.random.Generator, shots: int
) -> tuple[np.ndarray, np.ndarray]:
    """Syndromes close to a failure, and the flips of the observables for them.

    Each shot has a random half of a random logical operator from the list, that is, random edges of
    it until the rest weighs no more than they do. All other edges occur with their probabilities.
    """
    if not len(logicals):
        raise ValueError("this needs at least one logical operator")
    patterns = graph.sample(rng, shots).toarray()
    weight = graph._arrays.weight
    for k, i in enumerate(rng.integers(len(logicals), size=shots)):
        edges = rng.permutation(np.asarray(logicals[i]))
        before = np.cumsum(weight[edges]) - weight[edges]
        patterns[k, edges[2 * before < weight[edges].sum()]] = 1
    return graph.outcomes(patterns)
