"""The lightest correction when faults flip more than two detectors, as in quantum LDPC codes.

An *explanation* of a syndrome is a set of edges that flips exactly the violated detectors. On graphs
a matching decoder finds the lightest one. Here an edge can have any number of detectors, and
:class:`Hypergraph` searches for it.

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
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from functools import cached_property
from importlib import import_module
from importlib.util import find_spec
from typing import Any, NamedTuple

import numpy as np
import stim
from scipy.sparse import csr_array, issparse

from .bp_osd import BpOsd


def needs_numba(what: str) -> None:
    """Only the search needs numba. Without this package an error says what to install."""
    if find_spec("numba") is None:
        raise ValueError(f'{what} needs the package numba: pip install "scalerqec[search]"')


def _not_compiled(**_: Any) -> Callable[[Callable], Callable]:
    """What stands in for a compiled function."""
    return lambda _: lambda *_: needs_numba("the search for the lightest errors")


njit: Any = import_module("numba").njit if find_spec("numba") else _not_compiled


Proposer = Callable[[np.ndarray], np.ndarray]
"""Maps detection events, one row per shot, to sets of edges, one row of zeros and ones per shot."""

LIMIT = 10_000_000
"""Nodes after which a search gives up, unless the caller wants another number. They take less than
a minute.
"""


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
    asked: np.ndarray  # for each level: the violated detector whose edges are tried
    script: np.ndarray  # room for the questions and payments, or empty if they are not wanted


# `_FRESH`: the bound for the current choice was not computed yet
_VIOLATED, _DEPTH, _WEIGHT, _NODES, _FRESH, _WORDS = range(6)
_FOUND, _DONE, _STOPPED = range(3)
_FAR = 1 << 62


@njit(cache=True)
def _state(g: _Arrays, room: int = 0) -> _State:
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
        np.zeros(6, np.int64),
        np.zeros(detectors, np.int64),
        np.zeros(room, np.uint32),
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

    If there is room for a script, it gets what ``Searched.program`` in Lean reads: the number of an
    edge plus one if the search goes on with this edge, and at the end of each branch a zero, how
    many detectors pay, and pairs of a detector and its payment. Together these are all branches, so
    after `_DONE` they prove that no explanation weighs ``top`` or less.
    """
    weight, first, ends, begin, near, part = g.weight, g.first, g.ends, g.begin, g.near, g.part
    used, hits, violated, place = s.used, s.hits, s.violated, s.place
    path, turn, high, choice, offer, pay = s.path, s.turn, s.high, s.choice, s.offer, s.pay
    asked, script = s.asked, s.script
    left, depth, total, nodes, fresh, words = s.now
    while True:
        if len(script) and words + 2 * left + 5 > len(script):
            answer = _STOPPED
            break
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
                pay[c] = mine
                room -= mine
                if room < 0:
                    break
                if free < fewest:
                    fewest, pick = free, c
            if room >= 0:
                room = _raise(g, violated[:left], used, pay, room)
            if len(script) and room < 0:
                first_word = words
                words += 2
                for i in range(left):
                    c = violated[i]
                    if pay[c]:
                        script[words] = c
                        script[words + 1] = min(pay[c], (top - total) * g.scale + 1)
                        words += 2
                script[first_word], script[first_word + 1] = 0, (words - first_word) // 2 - 1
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
                turn[depth], asked[depth] = 0, pick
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
            if len(script):  # no edge is left at this detector, so it can pay everything
                script[words], script[words + 1], script[words + 2] = 0, 1, asked[level]
                script[words + 3] = (top - total) * g.scale + 1
                words += 4
            continue
        q = choice[i]
        if turn[level] % 2:
            turn[level] += 1
            total -= weight[q]
        else:
            used[q] = True  # from now on, also after it is taken back
            if len(script):
                script[words] = q + 1
                words += 1
            if total + weight[q] > top:
                turn[level] += 2
                if len(script):  # nobody has to pay
                    script[words], script[words + 1] = 0, 0
                    words += 2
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
    s.now[:] = np.array([left, depth, total, nodes, fresh, words])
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
def _script(g: _Arrays, syndrome: np.ndarray, top: int, room: int) -> np.ndarray:
    """The questions and payments which prove that no explanation weighs ``top`` or less. The result
    is empty if there is one, or if there is no room for so many words.
    """
    size = min(room, 1024)
    while True:
        s = _state(g, max(size, 1))
        _load(g, s, syndrome)
        answer = _advance(g, s, top, _FAR)
        if answer != _STOPPED or size >= room:
            return s.script[: s.now[_WORDS] if answer == _DONE else 0].copy()
        size = min(room, 16 * size)


# ---------------------------------------------------------------- hypergraphs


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

    An edge is ``(weight, detectors, observables)``, with any number of detectors. Weights are
    positive integers. ``probability`` says how likely each edge is, for decoders that need it.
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

    @property
    def scale(self) -> int:
        """Into how many parts the payments divide a unit of weight."""
        return self._arrays.scale

    def proof(self, syndrome: np.ndarray, correction: np.ndarray, room: int) -> np.ndarray:
        """A proposal of at most ``room`` words for ``Searched.program`` in Lean: a proof that no
        explanation is lighter than this correction, and the correction.

        The program works with ``scale`` times the weights. The first word is the bound that the
        proof shows, one part more than ``scale`` times what a lighter explanation could weigh. The
        result is empty if the correction does not explain the syndrome, if there is a lighter
        explanation, or if there is no room.
        """
        row = _bits(np.asarray(syndrome)[None], self.detectors, "syndromes")[0]
        edges = np.flatnonzero(correction)
        lighter = int(self.judge(row[None], np.asarray(correction)[None])[0][0]) - 1
        if lighter < 0:  # -2: this is no explanation; -1: there is nothing to show, and no edges
            return np.zeros(4 if lighter == -1 else 0, dtype=np.uint32)
        script = _script(self._arrays, row, lighter, room - len(edges) - 2)
        if not len(script):
            return script
        least = np.array([self.scale * lighter + 1], dtype=np.uint32)
        return np.concatenate(
            [least, script, [len(edges)], edges], dtype=np.uint32, casting="unsafe"
        )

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


# ---------------------------------------------------------------- decoders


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


def _chunk(graph: Hypergraph) -> int:
    """Shots that are handled together, such that their corrections need at most 16 MB."""
    return max(1, (1 << 24) // max(1, len(graph.edges)))
