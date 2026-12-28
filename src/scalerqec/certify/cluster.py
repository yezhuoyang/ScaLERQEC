"""Certificates for quantum LDPC codes and other circuits whose faults flip up to seven detectors.

The *symptoms* of a circuit are the different effects of its faults. Here they are the edges of a
graph, and all of them get the same weight. A decoder that explains each syndrome with the fewest
edges fails only if at least half of the edges of some irreducible logical operator have occurred.
So the numbers of logical operators of each size bound the logical error rate, and they do not
depend on the error rate. A certificate shows how to find all of them:

* a search from a start edge grows cycles edge by edge up to ``W`` edges. It always goes on at a
  detector that is still violated, and it stops when the free edges cannot repair all of them within
  ``W`` edges. The certificate names the detector for each state, all edges that are tried there,
  and the reasons for the stops (:func:`search`);
* symmetries take the start edges to all other edges (:func:`symmetries`). Only a few searches
  remain, one for each kind;
* larger logical operators go through a state where the search stopped. There are few of these
  states, and so a crude bound on what follows them is enough (:meth:`Forest.count`). Lists of all
  small cycles make this bound better (:func:`small_cycles`).

Nothing here is trusted. The Lean command ``cluster_certificate`` reads the circuit and the
certificate, and the kernel checks every claim.
"""

from __future__ import annotations

import math
import time
from collections import Counter
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from fractions import Fraction
from itertools import combinations
from typing import NamedTuple, cast

import numpy as np
import stim
from numba import njit

from .model import Unsupported, effects, read_circuit

MOST_ENDS = 7
"""The largest number of detectors of an edge."""

MOST_EDGES = 65534
"""The largest number of edges, because the checker counts them with 16 bits."""

MOST_STEPS = 80
"""The largest size of a search."""

MOST_HEAVY = 5
"""The largest number of edges that are named one by one as a reason for a stop."""

MOST_FIRST = 16
"""The largest number of edges that a state tries before it settles for one detector. This halves
the work if some edges have many detectors. If all of them have at most three, it saves only a
tenth. Then it is not done, because the bounds would be worse: the search stops earlier, and more
has to be assumed about what follows.
"""

CYCLE, STOP, GO, STUCK, CLOSE = 1, 2, 3, 4, 5
"""What can happen after an edge was tried, with the numbers from the certificate: there is a cycle;
the free edges cannot repair all violated detectors; the search goes on; the free edges at one of
these detectors cannot lead to a cycle; a second edge completes a cycle, and without it the search
stops.
"""

STATE, TURN, REST = 1.0, 0.3, 0.8
"""What a state costs the checker: the state itself, each change of the detector, and the free edges
that are rejected together. The unit is an edge that is tried, has no other violated detector, and
leads to a stop without heavy edges.
"""

OTHER, HEAVY, MORE = 0.35, 0.6, (0.0, 0.0, 0.0, 0.5, 0.5, 1.2)
"""What makes such an edge more expensive: each other violated detector, each heavy edge, and what
happens after it.
"""


@dataclass(frozen=True)
class ClusterGraph:
    """The symptoms of a circuit in the order of the certificate: sorted by their detectors."""

    detectors: int
    observables: int
    edges: list[tuple[int, ...]]
    """The detectors of each edge, in ascending order."""
    flips: list[int]
    """The observables that each edge flips, as a mask."""
    prices: list[Fraction]
    """The sum of the probabilities of all faults behind each edge."""
    places: list[tuple[float, ...]]
    """The coordinates of each detector."""

    @property
    def largest(self) -> Fraction:
        """The largest price."""
        return max(self.prices)

    @property
    def total(self) -> Fraction:
        """The sum of all prices."""
        return sum(self.prices, Fraction(0))


def _bits(mask: int) -> list[int]:
    """The numbers of the bits that are set, in ascending order."""
    out = []
    while mask:
        low = mask & -mask
        out.append(low.bit_length() - 1)
        mask ^= low
    return out


def cluster_graph(circuit: stim.Circuit) -> ClusterGraph:
    """The symptoms of a circuit.

    Raises:
        Unsupported: if a fault flips more than seven detectors, or an observable but no detector.
    """
    program = read_circuit(circuit)
    m, k = len(program.detectors), len(program.observables)
    total: dict[int, Fraction] = {}
    for p, effect in effects(program, [1 << i for i in range(m + k)]):
        total[effect] = total.get(effect, Fraction(0)) + p
    total.pop(0, None)
    rows = sorted(
        (tuple(_bits(e & ((1 << m) - 1))), _bits(e >> m), e >> m, p) for e, p in total.items()
    )
    if not rows:
        raise Unsupported("a circuit without faults that flip a detector or an observable")
    if not rows[0][0]:
        raise Unsupported(f"a fault that flips no detector, but the observables {rows[0][1]}")
    most = max((ends for ends, *_ in rows), key=len)
    if len(most) > MOST_ENDS:
        raise Unsupported(
            f"a fault that flips the {len(most)} detectors {list(most)}, where at most {MOST_ENDS} are possible"
        )
    if max(len(rows), m) > MOST_EDGES:
        raise Unsupported(
            f"{len(rows)} symptoms and {m} detectors, where at most {MOST_EDGES} are possible"
        )
    places = circuit.get_detector_coordinates()
    return ClusterGraph(
        detectors=m,
        observables=k,
        edges=[row[0] for row in rows],
        flips=[row[2] for row in rows],
        prices=[row[3] for row in rows],
        places=[tuple(places.get(c, ())) for c in range(m)],
    )


# --------------------------------------------------------------------------------------------------
# Symmetries
# --------------------------------------------------------------------------------------------------


@dataclass
class Move:
    """A permutation of the edges that comes from a permutation of the detectors and a linear map of
    the observables.
    """

    edge: np.ndarray
    detector: np.ndarray
    more: list[int]
    """For each detector the observables that are flipped once more if this detector is flipped."""
    observable: list[int]
    """The image of each observable, as a mask."""


@dataclass
class Symmetries:
    """Symmetries of a graph that may have some extra edges, and start edges from which they reach
    all edges.
    """

    extra: list[tuple[int, ...]] = field(default_factory=list)
    """The detectors of the extra edges. Their numbers follow those of the graph."""
    flips: list[int] = field(default_factory=list)
    """The observables that each extra edge flips, as a mask."""
    moves: list[Move] = field(default_factory=list)
    starts: list[tuple[int, list[int]]] = field(default_factory=list)
    """Each start edge, and the number of stops along each symmetry, where the start of the walk
    counts as well.
    """
    reach: list[np.ndarray] = field(default_factory=list)
    """For each start edge, whether the walk comes to an edge."""


def no_symmetries(graph: ClusterGraph) -> Symmetries:
    """Each edge is its own start edge."""
    n = len(graph.edges)
    return Symmetries(starts=[(j, []) for j in range(n)], reach=list(np.eye(n, dtype=bool)))


class _Edges:
    """The edges of a graph and some extra edges behind them, and a fast way to find an edge by its
    detectors. ``extra`` has the detectors of the extra edges only, and ``flips`` has the
    observables of all edges.
    """

    def __init__(self, graph: ClusterGraph, extra: list[tuple[int, ...]], flips: list[int]) -> None:
        self.m = graph.detectors
        self.extra, self.flips = extra, graph.flips + flips
        edges = graph.edges + extra
        self.ends = np.array(
            [[*e, *[self.m] * (MOST_ENDS - len(e))] for e in edges], dtype=np.int64
        )
        self.code = self._codes(self.ends)
        self.order = np.argsort(self.code)
        self.sorted = self.code[self.order]
        self.k = graph.observables
        self._reduced: tuple[np.ndarray, np.ndarray, list[int]] | None = None

    def _codes(self, ends: np.ndarray) -> np.ndarray:
        """A number for each edge. Different edges almost never get the same one."""
        out = np.zeros(len(ends), dtype=np.uint64)
        for column in ends.T.astype(np.uint64):
            out = (out + column) * np.uint64(0x9E3779B97F4A7C15)
            out ^= out >> np.uint64(29)
        return out

    def moved(self, detector: np.ndarray) -> np.ndarray | None:
        """The image of each edge if the detectors are permuted, or nothing if some image is not an
        edge.
        """
        image = np.sort(np.append(detector, self.m)[self.ends], axis=1)
        at = np.minimum(np.searchsorted(self.sorted, self._codes(image)), len(image) - 1)
        return self.order[at] if (self.ends[self.order[at]] == image).all() else None

    def _rows(self) -> np.ndarray:
        """What each observable and each detector is flipped by."""
        out = np.zeros((self.k + self.m + 1, len(self.ends)), dtype=np.uint8)
        for i in range(self.k):
            out[i] = [f >> i & 1 for f in self.flips]
        out[self.k + self.ends, np.arange(len(self.ends))[:, None]] = 1
        return out[:-1]

    def move(self, detector: np.ndarray) -> Move | None:
        """The symmetry that belongs to a permutation of the detectors, if there is one.

        The images of the observables follow from a system of linear equations: what an edge flips
        is mapped to what its image flips. The left side is always the same, so it is reduced only
        once.
        """
        edge = self.moved(detector)
        if edge is None:
            return None
        rows = self._rows()
        if self._reduced is None:
            self._reduced = _reduce(rows)
        matrix, combine, lead = self._reduced
        rest = np.packbits(rows[: self.k][:, edge], axis=1)
        solution = np.zeros((self.k, combine.shape[1]), dtype=np.uint8)
        for r, c in enumerate(lead):
            hit = np.flatnonzero(rest[:, c >> 3] >> (7 - (c & 7)) & 1)
            rest[hit] ^= matrix[r]
            solution[hit] ^= combine[r]
        if rest.any():
            return None  # some trivial cycle would become a logical operator
        solution = np.unpackbits(solution, axis=1)[:, : self.k + self.m]
        masks = [sum(int(b) << i for i, b in enumerate(column)) for column in solution.T]
        return Move(edge, detector, masks[self.k :], masks[: self.k])


def _reduce(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """Reduce a matrix over GF(2). Returns the rows that are not zero, the rows of the matrix whose
    sum they are, and the columns of their leading ones. All rows are packed into bytes.
    """
    matrix = np.packbits(rows, axis=1)
    combine = np.packbits(np.eye(len(rows), dtype=np.uint8), axis=1)
    lead: list[int] = []
    for c in range(rows.shape[1]):
        r = len(lead)
        if r == len(rows):
            break
        column = matrix[:, c >> 3] >> (7 - (c & 7)) & 1
        below = np.flatnonzero(column[r:])
        if len(below) == 0:
            continue
        swap = [r, r + below[0]], [r + below[0], r]
        matrix[swap[0]], combine[swap[0]], column[swap[0]] = (
            matrix[swap[1]],
            combine[swap[1]],
            column[swap[1]],
        )
        hit = np.flatnonzero(column)
        hit = hit[hit != r]
        matrix[hit] ^= matrix[r]
        combine[hit] ^= combine[r]
        lead.append(c)
    return matrix[: len(lead)], combine[: len(lead)], lead


def _next_round(graph: ClusterGraph) -> tuple[np.ndarray, np.ndarray, np.ndarray, int] | None:
    """For each detector the one at the same place in the next round, where the first round follows
    the last one. The last coordinate of a detector is its round. Also returns the place and the
    round of each detector, and the number of rounds. There is no result if the rounds do not have
    the same places.
    """
    places = graph.places
    if not all(places) or len(set(places)) < len(places):
        return None
    times = sorted({p[-1] for p in places})
    where = {p: c for c, p in enumerate(places)}
    later = dict(zip(times, times[1:] + times[:1]))
    out = [where.get((*p[:-1], later[p[-1]])) for p in places]
    if len(times) < 2 or None in out:
        return None
    spots = {spot: i for i, spot in enumerate(dict.fromkeys(p[:-1] for p in places))}
    number = {t: i for i, t in enumerate(times)}
    spot, turn = [spots[p[:-1]] for p in places], [number[p[-1]] for p in places]
    return np.array(out), np.array(spot), np.array(turn), len(times)


def _closed(
    graph: ClusterGraph, step: np.ndarray, times: int
) -> tuple[list[tuple[int, ...]], list[int]]:
    """The edges that are missing for a permutation of the detectors to be a symmetry, if it has the
    order ``times``. Each of them flips the same observables as the edge of the graph that is moved
    there.
    """
    known = set(graph.edges)
    extra, flips = [], []
    for e, flip in zip(graph.edges, graph.flips):
        for _ in range(times - 1):
            e = tuple(sorted(int(step[c]) for c in e))
            if e not in known:
                known.add(e)
                extra.append(e)
                flips.append(flip)
    return extra, flips


@njit(cache=True)
def _mix(x: np.uint64) -> np.uint64:
    """Scramble 64 bits (the finalizer of SplitMix64)."""
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


@njit(cache=True)
def _refine(
    edge: np.ndarray,
    point: np.ndarray,
    label: np.ndarray,
    edges: np.ndarray,
    points: np.ndarray,
    steps: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Refine the colours of edges and points: two of them keep the same colour only if their
    neighbours have the same colours. Stops after the given number of steps, or if this is zero,
    when the number of colours no longer grows.
    """
    count, done = 0, 0
    while True:
        for a, b, here, there in ((edge, point, edges, points), (point, edge, points, edges)):
            new = np.empty_like(here)
            for i in range(len(here)):
                new[i] = _mix(here[i] + np.uint64(1))
            for i in range(len(a)):
                new[a[i]] += _mix(there[b[i]] ^ _mix(label[i]))
            here[:] = new
        done += 1
        if steps:
            if done == steps:
                break
        else:
            colours = len(np.unique(points)) + len(np.unique(edges))
            if colours == count:
                break
            count = colours
    return edges, points, done


class _Search:
    """Looks for permutations of the points that take edges to edges.

    The points are the detectors, or if there are rounds, the places of the detectors in one round.
    An edge then stands for the edges of the same form in all rounds, and labels tell how many
    rounds lie between its detectors.
    """

    def __init__(
        self, all_edges: _Edges, spot: np.ndarray, turn: np.ndarray, times: int, seconds: float
    ) -> None:
        self.all = all_edges
        self.where = {(int(s), int(t)): c for c, (s, t) in enumerate(zip(spot, turn))}
        self.spot, self.turn = spot, turn
        self.points = int(spot.max()) + 1
        m = all_edges.m
        forms: dict[tuple, int] = {}
        self.example: list[int] = []  # an edge of each form
        edge, point, label = [], [], []
        for j, ends in enumerate(all_edges.ends.tolist()):
            ends = [(int(spot[c]), int(turn[c])) for c in ends if c < m]
            shifts = [tuple(sorted((s, (t - t0) % times) for s, t in ends)) for _, t0 in ends]
            form = min(shifts)
            if form not in forms:
                forms[form] = len(forms)
                self.example.append(j)
                for s, t0 in ends:
                    gaps = sorted((t - t0) % times for _, t in ends)
                    edge.append(forms[form])
                    point.append(s)
                    label.append(hash(tuple(gaps)) & (2**63 - 1))
        self.incidence = np.array(edge), np.array(point), np.array(label, dtype=np.uint64)
        self.colours, *_ = self.refine(
            np.zeros(len(self.example), np.uint64), np.zeros(self.points, np.uint64)
        )
        # the first call above may have needed time for its compilation
        self.deadline = time.monotonic() + seconds

    @property
    def late(self) -> bool:
        """Whether the time is up."""
        return time.monotonic() > self.deadline

    def refine(
        self, edges: np.ndarray, points: np.ndarray, steps: int = 0
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """Refine colours of the edges and the points, see :func:`_refine`."""
        out: tuple[np.ndarray, np.ndarray, int] = _refine(
            *self.incidence, edges.copy(), points.copy(), steps
        )
        return out

    def match(self, a: int, b: int) -> Move | None:
        """A symmetry that takes the form ``a`` to the form ``b``."""
        edges, points = np.zeros(len(self.example), np.uint64), np.zeros(self.points, np.uint64)
        other = edges.copy()
        edges[a] = other[b] = 1
        return self._extend((edges, points), (other, points.copy()))

    def _extend(
        self, left: tuple[np.ndarray, np.ndarray], right: tuple[np.ndarray, np.ndarray]
    ) -> Move | None:
        """A symmetry that respects the colours, where the left side is mapped to the right one."""
        e, p, steps = self.refine(*left)
        f, q, _ = self.refine(*right, steps)
        by, to = np.argsort(p), np.argsort(q)
        if (p[by] != q[to]).any() or (np.sort(e) != np.sort(f)).any():
            return None
        colours, sizes = np.unique(p, return_counts=True)
        if (sizes == 1).all():
            image = np.empty(self.points, dtype=np.int64)
            image[by] = to
            return self._move(image)
        colour = colours[np.argmin(np.where(sizes > 1, sizes, len(p) + 1))]
        x = int(np.flatnonzero(p == colour)[0])
        for y in np.flatnonzero(q == colour):
            if self.late:
                return None
            p1, q1 = p.copy(), q.copy()
            p1[x] = q1[y] = 1
            found = self._extend((e, p1), (f, q1))
            if found is not None:
                return found
        return None

    def _move(self, image: np.ndarray) -> Move | None:
        """The symmetry that permutes the points like this and keeps the rounds, if there is one."""
        detector = [
            self.where.get((int(image[s]), int(t)), -1) for s, t in zip(self.spot, self.turn)
        ]
        return None if -1 in detector else self.all.move(np.array(detector))


def _orbits(moves: list[np.ndarray], n: int) -> np.ndarray:
    """For each of ``n`` things the smallest one that the permutations connect with it."""
    label = np.arange(n)
    while True:
        new = label
        for move in moves:
            new = np.minimum(new, new[move])
            back = np.full(n, n)
            back[move] = new
            new = np.minimum(new, back)
        if (new == label).all():
            return label
        label = new


@njit(cache=True)
def _spread(step: np.ndarray, reach: np.ndarray) -> tuple[int, np.ndarray]:
    """Apply a permutation to a set again and again, as long as there is something new. Returns the
    number of sets, and all of them together.
    """
    out, layer = reach.copy(), np.flatnonzero(reach)
    times = 1
    while True:
        new = False
        for i in range(len(layer)):
            layer[i] = step[layer[i]]
            if not out[layer[i]]:
                new = True
        if not new:
            return times, out
        for x in layer:
            out[x] = True
        times += 1


def symmetries(graph: ClusterGraph, seconds: float = 5.0) -> Symmetries:
    """Look for symmetries, and choose a few of them that together take a few start edges to all
    edges.

    If the rounds of the experiment look alike, the last round is connected with the first one by
    extra edges, and then the step from each round to the next one is a symmetry. The others are
    found by search: if an edge goes to a certain other edge, usually everything else follows. The
    search ends after the given time, and what it has found by then is used.
    """
    if len(set(graph.edges)) < len(graph.edges):
        # two symptoms with the same detectors: a logical operator with two edges
        return no_symmetries(graph)
    rounds = _next_round(graph)
    everything = _Edges(graph, [], [])
    if rounds is not None:
        extra, flips = _closed(graph, rounds[0], rounds[3])
        if len(extra) > min(len(graph.edges) // 2, MOST_EDGES - len(graph.edges)):
            rounds = None  # the rounds do not look alike
        else:
            everything = _Edges(graph, extra, flips)
    found: list[Move] = []
    if rounds is not None:
        step = everything.move(rounds[0])
        if step is None:
            everything, rounds = _Edges(graph, [], []), None
        else:
            found.append(step)
    m = graph.detectors
    spot, turn, times = rounds[1:] if rounds else (np.arange(m), np.zeros(m, dtype=np.int64), 1)
    look = _Search(everything, spot, turn, times, seconds)
    leaders: list[int] = []
    n = len(everything.ends)
    orbit = _orbits([move.edge for move in found], n)
    for a, j in enumerate(look.example):
        same = [b for b in leaders if look.colours[b] == look.colours[a]]
        if any(orbit[look.example[b]] == orbit[j] for b in same):
            continue
        for b in same:
            move = None if look.late else look.match(b, a)
            if move is not None:
                found.append(move)
                orbit = _orbits([move.edge for move in found], n)
                break
        else:
            leaders.append(a)
    return _choose_moves(graph, everything, found)


def _products(found: list[np.ndarray], shift: bool) -> list[np.ndarray]:
    """Some permutations from the group that the given ones generate, as lists of images. If the
    first one is the step to the next round, the others are also combined with it, because this
    gives larger orbits.
    """
    rng = np.random.default_rng(1)
    first, others = (found[0], found[1:]) if shift else (None, found)
    pool = list(others)
    for _ in range(100 if others else 0):
        word = others[rng.integers(len(others))]
        for _ in range(rng.integers(1, 7)):
            word = others[rng.integers(len(others))][word]
        pool.append(word)
    if first is not None:
        pool += [first[word] for word in pool] + [first]
    return pool


def _choose_moves(graph: ClusterGraph, everything: _Edges, found: list[Move]) -> Symmetries:
    """Choose symmetries one after the other, always the one that reaches the most new edges."""
    n = len(everything.ends)
    orbit = _orbits([move.edge for move in found], n)
    starts = np.unique(orbit).tolist()
    goal = np.array([np.count_nonzero(orbit == x) for x in starts])
    reach = [np.arange(n) == x for x in starts]
    stops: list[list[int]] = [[] for _ in starts]
    moves: list[Move] = []
    pool = _products([move.detector for move in found], bool(everything.extra)) if found else []
    images = [cast(np.ndarray, everything.moved(p)) for p in pool]  # products of symmetries
    while any(np.count_nonzero(r) < g for r, g in zip(reach, goal)):
        value = [
            sum(math.log(np.count_nonzero(_spread(image, r)[1])) for r in reach) for image in images
        ]
        best = int(np.argmax(value))
        move = everything.move(pool[best])
        assert move is not None  # a product of symmetries
        moves.append(move)
        for i, r in enumerate(reach):
            times, reach[i] = _spread(move.edge, r)
            stops[i].append(times)
    return Symmetries(
        everything.extra,
        everything.flips[len(graph.edges) :],
        moves,
        list(zip(starts, stops)),
        reach,
    )


# --------------------------------------------------------------------------------------------------
# The search
# --------------------------------------------------------------------------------------------------


class _State(NamedTuple):
    """The graph, the state of the search, and its results."""

    ends: np.ndarray
    """The detectors of each edge, followed by -1."""
    size: np.ndarray
    """The number of these detectors."""
    at: np.ndarray
    """The edges at each detector, followed by -1."""
    flips: np.ndarray
    """The observables of each edge, in words of 64 bits."""
    wrong: np.ndarray
    """Whether a detector is violated."""
    hits: np.ndarray
    """The number of violated detectors of each edge."""
    free: np.ndarray
    """Whether an edge may still be used."""
    many: np.ndarray
    """The numbers of free edges with 0, 1, 2, ... violated detectors."""
    mask: np.ndarray
    """The observables that the used edges flip together."""
    table: np.ndarray
    """For each number of edges: cycles that flip an observable, other cycles, and states where the
    search stopped.
    """
    work: np.ndarray
    """What the states so far cost the checker: a sum and the number of states, in a row for each
    number of edges that may follow, and in a column for each number of edges to spare.
    """
    first: int
    """The largest number of edges that a state tries before it settles for one detector."""


@njit(cache=True)
def _flip(s: _State, e: int) -> int:
    """Flip the detectors of an edge. Returns how many more detectors are violated."""
    more = 0
    for c in s.ends[e]:
        if c < 0:
            break
        by = -1 if s.wrong[c] else 1
        s.wrong[c] ^= 1
        more += by
        for j in s.at[c]:
            if j < 0:
                break
            if s.free[j]:
                s.many[s.hits[j]] -= 1
                s.many[s.hits[j] + by] += 1
            s.hits[j] += by
    return more


@njit(cache=True)
def _lock(s: _State, e: int) -> None:
    """The edge may no longer be used."""
    s.free[e] = 0
    s.many[s.hits[e]] -= 1


@njit(cache=True)
def _unlock(s: _State, edges: np.ndarray) -> None:
    """These edges may be used again."""
    for e in edges:
        s.free[e] = 1
        s.many[s.hits[e]] += 1


@njit(cache=True)
def _largest(s: _State) -> int:
    """The largest number of violated detectors that a free edge has."""
    for k in range(MOST_ENDS, 0, -1):
        if s.many[k]:
            return k
    return 0


@njit(cache=True)
def _threshold(s: _State, violated: int, left: int) -> int:
    """Whether the search may stop, because ``left`` more edges cannot repair all violated
    detectors.

    Each edge repairs at most as many of them as it has now. If the free edges have at most ``t``,
    except for a few *heavy* ones that have ``extra`` more taken together, then ``left`` edges
    repair at most ``t * left + extra``. Returns the largest ``t`` for which this is not enough, or
    -1.
    """
    heavy = extra = 0
    for t in range(_largest(s), -1, -1):
        if heavy > MOST_HEAVY:
            break
        if violated > t * left + extra:
            return t
        heavy += s.many[t]
        extra += heavy
    return -1


@njit(cache=True)
def _spare(s: _State, violated: int, left: int) -> int:
    """How many of the ``left`` further edges are not needed, if the others repair as many violated
    detectors as they can.
    """
    for k in range(MOST_ENDS, 0, -1):
        if s.many[k] and violated > 0:
            some = min(s.many[k], (violated + k - 1) // k)
            violated -= some * k
            left -= some
    return max(left, 0) if violated <= 0 else 0


@njit(cache=True)
def _after(s: _State, violated: np.ndarray, e: int, now: int) -> np.ndarray:
    """The ``now`` detectors that are violated after the edge ``e`` was used: those that still are,
    and then the new ones.
    """
    out = np.empty(now, np.int64)
    k = 0
    for c in violated:
        if s.wrong[c]:
            out[k] = c
            k += 1
    for c in s.ends[e]:
        if c >= 0 and s.wrong[c] and not (out[:k] == c).any():
            out[k] = c
            k += 1
    return out


@njit(cache=True)
def _here(s: _State, c: int, violated: int, left: int, order: np.ndarray) -> tuple[int, int]:
    """The free edges at the violated detector ``c``, those with the most violated detectors first.
    Returns how many of them have to be tried, if ``left`` more edges may follow, and how many there
    are. The others can be rejected together afterwards: if one of them is used, all other free
    edges cannot repair the rest.
    """
    n = 0
    for e in s.at[c]:
        if e < 0:
            break
        if s.free[e]:
            i = n
            while i > 0 and s.hits[order[i - 1]] < s.hits[e]:
                order[i] = order[i - 1]
                i -= 1
            order[i] = e
            n += 1
    k = 0
    while k < n and violated <= _largest(s) * (left - 1) + s.hits[order[k]]:
        _lock(s, order[k])
        k += 1
    _unlock(s, order[:k])
    return k, n


@njit(cache=True)
def _closing(s: _State, violated: np.ndarray, now: int, left: int) -> tuple[int, int]:
    """Look for a free edge with exactly the ``now`` violated detectors, such that the search stops
    without it. Returns the edge, or -1, and the largest number of violated detectors that the other
    free edges have.
    """
    for c in violated:
        if c >= 0 and s.wrong[c]:
            for f in s.at[c]:
                if f < 0:
                    break
                if s.free[f] and s.hits[f] == now == s.size[f]:
                    _lock(s, f)
                    t = _largest(s)
                    s.free[f] = 1
                    s.many[now] += 1
                    return (f, t) if now > t * left else (-1, t)
            break
    return -1, 0


@njit(cache=True)
def _verdict(
    s: _State, e: int, before: np.ndarray, now: int, left: int
) -> tuple[int, int, int, float]:
    """What happens after the edge ``e``, if ``left`` more edges may follow. The detectors
    ``before`` were violated without it, and ``now`` detectors are violated. Returns the kind and
    the two numbers for the certificate, and what it costs the checker besides the edge itself.
    """
    if now == 0:
        return CYCLE, 0, 0, MORE[CYCLE]
    t = _largest(s)
    if now > t * left:
        return STOP, t, 0, MORE[STOP]
    # is there a violated detector where the free edges have few of them?
    for detectors in (before, s.ends[e]):
        for c in detectors:
            if c < 0 or not s.wrong[c]:
                continue
            k = 0
            for f in s.at[c]:
                if f < 0:
                    break
                if s.free[f] and s.hits[f] > k:
                    k = s.hits[f]
            if now > t * left - (t - k):
                return STUCK, c, 8 * t + t - k, MORE[STUCK]
    # are there only a few heavy edges, or does one edge complete a cycle?
    least = _threshold(s, now, left)
    if least >= 0:
        heavy = s.many[least + 1 :].sum()
        return STOP, least, heavy, MORE[STOP] + HEAVY * heavy
    if left > 0 and t == now:
        f, t = _closing(s, before, now, left)
        if f < 0:
            f, t = _closing(s, s.ends[e], now, left)
        if f >= 0:
            return CLOSE, f, t, MORE[CLOSE]
    sums = s.work[:, left, _spare(s, now, left)]
    return GO, 0, 0, MORE[GO] + sums[0] / sums[1]


@njit(cache=True)
def _sort_out(s: _State, edges: np.ndarray, violated: np.ndarray, left: int, limit: float) -> float:
    """Put edges into the order in which they are tried, if ``left`` edges may follow. Returns the
    work that is expected, or infinity if it exceeds the limit.

    The edges after which the search does not go on come first, because an edge that was tried is no
    longer free. Of the others, those with the least work come first.
    """
    work, first, last = 0.0, 0, 0
    later, guess = np.empty(len(edges), np.int64), np.empty(len(edges))
    for turn in range(2):
        for e in edges.copy() if turn == 0 else later[:last]:
            _lock(s, e)
            cost = 1 + OTHER * (s.hits[e] - 1)
            kind, _, _, more = _verdict(s, e, violated, len(violated) + _flip(s, e), left - 1)
            cost += more
            _flip(s, e)
            if kind == GO and turn == 0:
                s.free[e] = 1
                s.many[s.hits[e]] += 1
                i = last
                while i > 0 and guess[i - 1] > cost:
                    later[i], guess[i] = later[i - 1], guess[i - 1]
                    i -= 1
                later[i], guess[i] = e, cost
                last += 1
            else:
                edges[first] = e
                first += 1
                work += cost
        if work >= limit:
            break
    _unlock(s, edges[:first])
    return work if first == len(edges) else np.inf


@njit(cache=True)
def _choose(
    s: _State, violated: np.ndarray, left: int, order: np.ndarray
) -> tuple[int, int, int, int]:
    """Choose the edges that are tried after a state, such that this will probably cause the least
    work. ``left`` more edges may follow. Sooner or later the search has to settle for one violated
    detector, but before that it may try the edges with the most violated detectors everywhere.
    Without them more of the edges at the detector can be rejected together.

    Returns the detector, the number of edges that are tried before, how many of the free edges at
    the detector are tried after them, and how many there are. All these edges are listed in
    ``order``.
    """
    best, least = (violated[0], 0, 0, 0), np.inf
    now, n, base = len(violated), 0, 0.0
    edges, first = np.empty(s.at.shape[1], np.int64), np.empty(MOST_FIRST, np.int64)
    while True:
        for c in violated:
            tried, free = _here(s, c, now, left, edges)
            rest = base + REST * (tried < free)
            if rest + tried < least:
                work = rest + _sort_out(s, edges[:tried], violated, left, least - rest)
                if work < least:
                    best, least = (c, n, tried, free), work
                    order[:n], order[n : n + free] = first[:n], edges[:free]
        t, more = _largest(s), n
        if left == 1 or t == 1 or n + s.many[t] > s.first:
            break
        for e in range(len(s.free)):
            if s.free[e] and s.hits[e] == t:
                first[more] = e
                more += 1
        base += TURN * (more - n) + _sort_out(s, first[n:more], violated, left, np.inf)
        for e in first[n:more]:
            _lock(s, e)
        n = more
        if base >= least:
            break
    _unlock(s, first[:n])
    return best


@njit(cache=True)
def _sites(s: _State, edges: np.ndarray, last: int, site: np.ndarray) -> None:
    """Choose for each edge one of its violated detectors, such that they change as rarely as
    possible if the edges are tried one after the other, and ``last`` is the detector after them.
    """
    same = np.full(MOST_ENDS, -1)
    same[0] = last
    after = len(edges)
    for i in range(len(edges) - 1, -1, -1):
        both = np.full(MOST_ENDS, -1)
        k = 0
        for c in s.ends[edges[i]]:
            if c >= 0 and s.wrong[c] and (same == c).any():
                both[k] = c
                k += 1
        if k == 0:
            site[i + 1 : after] = same[0]
            after = i + 1
            for c in s.ends[edges[i]]:
                if c >= 0 and s.wrong[c]:
                    both[k] = c
                    k += 1
        same = both
    site[:after] = same[0]


@njit(cache=True)
def _add(row: np.ndarray, at: int, x: int) -> np.ndarray:
    """Write a number at the end of a list, and make more room if necessary."""
    if at == len(row):
        more = np.empty(2 * len(row), row.dtype)
        more[:at] = row
        row = more
    row[at] = x
    return row


@njit(cache=True)
def _grow(s: _State, start: int, limit: int, keep: bool) -> tuple[int, int, np.ndarray, np.ndarray]:
    """Search all cycles through the edge ``start``. Returns the number of states, or -1 if there
    are more than ``limit``, the number of edges that were tried, and the plan. If ``keep`` is set,
    the edges of all cycles that flip an observable follow, each time with -1 behind them.

    The search visits a state for each number of used edges, and goes back when all edges at its
    detector have been tried.
    """
    W = s.table.shape[1] - 1
    most = MOST_FIRST + s.at.shape[1]
    plan, found, length, kept = np.empty(1024, np.int32), np.empty(1024, np.int32), 0, 0
    # for each number of used edges: the edge that is used next, and the violated detectors
    used = np.zeros(W + 1, np.int64)
    violated, count = np.empty((W + 1, MOST_ENDS * (W + 1)), np.int64), np.zeros(W + 1, np.int64)
    # the edges that are tried and the others at the last detector, and at which detector each edge
    # is tried
    order, site = np.empty((W + 1, most), np.int64), np.empty((W + 1, most), np.int64)
    # how many edges are tried, how many there are with the others, how many are done, and the
    # detector of the next one
    tried, free, done = (
        np.zeros(W + 1, np.int64),
        np.zeros(W + 1, np.int64),
        np.zeros(W + 1, np.int64),
    )
    here = np.zeros(W + 1, np.int64)
    # the work so far, and how many edges were to spare
    work, spare = np.zeros(W + 1), np.zeros(W + 1, np.int64)
    states = tries = 0
    u, e = 0, start
    _lock(s, e)
    now = _flip(s, e)
    s.mask[:] ^= s.flips[e]
    while True:
        # the edge e has been added to u others, and the search goes on
        if states == limit:
            return -1, tries, plan[:length], found[:kept]
        used[u] = e
        violated[u + 1, :now] = _after(s, violated[u, : count[u]], e, now)
        u += 1
        states += 1
        c, first, some, others = _choose(s, violated[u, :now], W - u, order[u])
        tried[u], free[u] = first + some, first + others
        _sites(s, order[u, :first], c, site[u])
        site[u, first : tried[u] + 1] = c
        here[u] = site[u, 0]
        count[u], done[u], work[u], spare[u] = now, 0, STATE, _spare(s, now, W - u)
        plan, length = _add(plan, length, here[u]), length + 1
        tries += tried[u]
        on = False
        while not on:
            if site[u, done[u]] != here[u]:
                here[u] = site[u, done[u]]
                plan, length = _add(plan, length, 8 * (64 + here[u])), length + 1
                work[u] += TURN
            if done[u] == tried[u]:
                # all others are rejected together
                more = free[u] - tried[u]
                end = 0
                if more:
                    t = _largest(s)
                    end = 8 * (8 * t + t - s.hits[order[u, tried[u]]])
                    s.table[2, u + 1] += more
                    work[u] += REST
                plan, length = _add(plan, length, end), length + 1
                _unlock(s, order[u, : tried[u]])
                s.work[0, W - u, spare[u]] += work[u]
                s.work[1, W - u, spare[u]] += 1
                u -= 1
                if u == 0:
                    return states, tries, plan[:length], found[:kept]
                work[u] += work[u + 1]
                e = used[u]
            else:
                e = order[u, done[u]]
                done[u] += 1
                work[u] += 1 + OTHER * (s.hits[e] - 1)
                _lock(s, e)
                now = count[u] + _flip(s, e)
                s.mask[:] ^= s.flips[e]
                kind, a, b, more = _verdict(s, e, violated[u, : count[u]], now, W - u - 1)
                plan, length = _add(plan, length, 8 * e + kind), length + 1
                if kind == GO:
                    work[u] += MORE[GO]
                    on = True
                    continue
                work[u] += more
                if kind == STOP:
                    plan, length = _add(plan, length, 8 * a + b), length + 1
                    for f in range(len(s.free) if b else 0):
                        if s.free[f] and s.hits[f] > a:
                            plan, length = _add(plan, length, f), length + 1
                elif kind != CYCLE:
                    plan, length = _add(plan, length, a), length + 1
                    plan, length = _add(plan, length, b), length + 1
                if kind != CYCLE:
                    s.table[2, u + 1] += 1
                if kind in (CYCLE, CLOSE):
                    second = kind == CLOSE
                    if second:
                        s.mask[:] ^= s.flips[a]
                    other = not s.mask.any()
                    if second:
                        s.mask[:] ^= s.flips[a]
                    s.table[int(other), u + 1 + second] += 1
                    if keep and not other:
                        for x in used[:u]:
                            found, kept = _add(found, kept, x), kept + 1
                        found, kept = _add(found, kept, e), kept + 1
                        if second:
                            found, kept = _add(found, kept, a), kept + 1
                        found, kept = _add(found, kept, -1), kept + 1
            # take the edge back
            _flip(s, e)
            s.mask[:] ^= s.flips[e]


@dataclass
class Forest:
    """The searches from all start edges, and what they have found."""

    size: int
    """Cycles with at most so many edges have been searched."""
    weights: list[int]
    """For each start edge the number of edges of the graph that it stands for."""
    degree: int
    """The largest number of edges at a detector, also counting the extra edges."""
    plans: list[np.ndarray] = field(default_factory=list)
    """For each start edge what the certificate says about the search, see ``LoadCluster.lean``."""
    tables: list[np.ndarray] = field(default_factory=list)
    """For each start edge and each number of edges: the numbers of cycles that flip an observable,
    of other cycles, and of states where the search stopped.
    """
    states: list[int] = field(default_factory=list)
    """For each start edge the number of states where the search goes on."""
    tries: list[int] = field(default_factory=list)
    """For each start edge how often another edge was tried."""
    work: np.ndarray | None = None
    """What the states cost the checker, see ``_State``. This helps to choose the edges in another
    search of the same graph.
    """
    small: SmallCycles | None = None
    """Lists of all small cycles, if they give better bounds for the numbers of large logical
    operators.
    """

    @property
    def nodes(self) -> int:
        """The number of states where the searches go on."""
        return sum(self.states)

    @property
    def girth(self) -> int:
        """No cycle has fewer edges."""
        sizes = [np.flatnonzero(t[0] + t[1]) for t in self.tables]
        return min([int(s[0]) for s in sizes if len(s)], default=self.size + 1)

    @property
    def ways(self) -> list[int]:
        """At most ``ways[r]`` irreducible cycles contain a given set of edges and have exactly
        ``r`` more. If ``2 r`` is less than the size of the smallest cycles, there is only one.
        """
        return self.small.ways if self.small else [1] * ((self.girth - 1) // 2 + 1)

    def count(self, w: int) -> int:
        """A bound on the number of irreducible logical operators with ``w`` edges.

        All with at most ``size`` edges have been found. The larger ones go through a state where
        the search stopped. If ``r`` more edges follow, there are at most ``ways[r]`` ways to go on.
        If ``r`` is larger, the first edges are added one after the other, with at most ``z`` ways
        for each of them, where each detector has at most ``z + 1`` edges. Each operator is counted
        for each of its edges.
        """
        if w == 0:
            return 0
        z, ways = self.degree - 1, self.ways
        rest = [z ** max(0, r - len(ways) + 1) * ways[min(r, len(ways) - 1)] for r in range(w + 1)]
        total = 0
        for table, weight in zip(self.tables, self.weights):
            if w <= self.size:
                total += weight * int(table[0, w])
            else:
                total += weight * sum(int(n) * rest[w - u] for u, n in enumerate(table[2]) if n)
        return total // w

    @property
    def distance(self) -> int:
        """Each logical operator has at least so many edges. This is at most ``size + 1``, because
        the search does not find larger ones.
        """
        return next((w for w in range(self.size + 1) if self.count(w)), self.size + 1)


def _begin(
    graph: ClusterGraph, moves: Symmetries, size: int, work: np.ndarray | None = None
) -> _State:
    """The state before a search. ``work`` comes from an earlier search whose size was not
    smaller.
    """
    edges = graph.edges + moves.extra
    n, m = len(edges), graph.detectors
    near: list[list[int]] = [[] for _ in range(m)]
    for j, e in enumerate(edges):
        for c in e:
            near[c].append(j)
    degree = max(map(len, near))
    words = graph.observables // 64 + 1
    # the type is given: numbers from 2^63 on would otherwise become floating-point numbers and lose
    # bits
    masks = [[f >> 64 * i & (1 << 64) - 1 for i in range(words)] for f in graph.flips + moves.flips]
    flips = np.array(masks, dtype=np.uint64)
    if work is None:
        work = np.ones((2, size + 1, size + 1))
        work[0] = 3.0 * 8.0 ** np.arange(size + 1)  # a guess for the first states
    return _State(
        ends=np.array([[*e, *[-1] * (MOST_ENDS - len(e))] for e in edges], dtype=np.int64),
        size=np.array([len(e) for e in edges]),
        at=np.array([[*js, *[-1] * (degree - len(js))] for js in near], dtype=np.int64),
        flips=flips.astype(np.uint64),
        wrong=np.zeros(m, np.int8),
        hits=np.zeros(n, np.int64),
        free=np.ones(n, np.int8),
        many=np.array([n] + [0] * MOST_ENDS, np.int64),
        mask=np.zeros(words, np.uint64),
        table=np.zeros((3, size + 1), np.int64),
        work=work[:, : size + 1, : size + 1].copy(),
        first=MOST_FIRST if max(map(len, edges)) > 3 else 0,
    )


def search(
    graph: ClusterGraph,
    moves: Symmetries,
    size: int,
    limit: int = 10**6,
    known: dict[int, SmallCycles | None] | None = None,
) -> Forest | None:
    """Search all cycles with at most ``size`` edges that contain a start edge. Gives up after
    ``limit`` states. The dictionary ``known`` keeps the lists of small cycles for other searches in
    the same graph.
    """
    if not 2 <= size <= MOST_STEPS:
        raise ValueError(
            f"a search for cycles with up to {size} edges, and between 2 and {MOST_STEPS} are possible"
        )
    weights = [int(np.count_nonzero(r[: len(graph.edges)])) for r in moves.reach]
    forest = Forest(size, weights, _begin(graph, moves, size).at.shape[1])
    for start, _ in moves.starts:
        state = _begin(graph, moves, size, forest.work)
        states, tries, plan, _ = _grow(state, start, limit - forest.nodes, False)
        if states < 0:
            return None
        forest.plans.append(plan.copy())
        forest.tables.append(state.table)
        forest.states.append(states)
        forest.tries.append(tries)
        forest.work = state.work
    forest.small = small_cycles(graph, moves, forest, {} if known is None else known)
    return forest


def logical_operators(
    graph: ClusterGraph, moves: Symmetries, forest: Forest, size: int
) -> list[tuple[int, ...]]:
    """All irreducible logical operators with at most ``size`` edges, where ``size`` is at most the
    one of the forest.

    The search from a start edge finds those that contain this edge, and the symmetries take them to
    all others.
    """
    n, rows = len(graph.edges), []
    for start, stops in moves.starts:
        _, _, _, found = _grow(_begin(graph, moves, size, forest.work), start, -1, True)
        ends = np.flatnonzero(found < 0)
        table = np.full((len(ends), size), -1, dtype=np.int64)
        for row, x in zip(table, np.split(found, ends + 1)):
            row[: len(x) - 1] = x[:-1]
        images: list[np.ndarray] = [table]
        for move, times in zip(moves.moves, stops):
            step, layer = np.append(move.edge, -1), images  # the last entry keeps the number -1
            for _ in range(times - 1):
                layer = [step[x] for x in layer]
                images = images + layer
        rows.append(np.concatenate(images))
    every = np.concatenate(rows)
    # without those that contain an extra edge
    every = np.unique(np.sort(every[(every < n).all(1)], axis=1), axis=0)
    return [tuple(x[x >= 0].tolist()) for x in every]


# --------------------------------------------------------------------------------------------------
# Few ways to close a cycle
# --------------------------------------------------------------------------------------------------

MOST_CYCLES = 250
"""The largest number of cycles of one size through a start edge that a certificate lists."""

MOST_LISTED = 3000
"""The largest number of cycles in all lists."""


@dataclass(frozen=True)
class SmallCycles:
    """All small cycles through the start edges, and what they say about larger ones.

    If two cycles contain the same edges and have ``r`` more, then they differ by a cycle with at
    most ``2 r`` edges. So there are few of them if few small cycles have some edges in common. The
    theorem is in ``Closings.lean``. It is for ``r`` up to the size ``g`` of the smallest cycles,
    and it needs all cycles with at most ``2 r`` edges, but none with ``2 g``.
    """

    ways: list[int]
    """At most ``ways[r]`` irreducible cycles contain a given set of edges and have exactly ``r``
    more.
    """
    caps: list[list[int]]
    """For each size from the smallest cycles on: at most so many cycles of this size contain the
    same 1, 2, ... edges, if no cycle has more than half of its edges among them.
    """
    cycles: list[list[list[tuple[int, ...]]]]
    """For each start edge and each of these sizes all cycles through this edge."""


def _fit(cap: Sequence[int], k: int, i: int, rest: int) -> int:
    """At most so many cycles contain ``i`` given edges and exactly ``k`` of ``rest`` others, where
    ``cap[i]`` is the largest number of cycles that contain the same ``i`` edges. This is ``fit`` in
    ``Closings.lean``.
    """
    if k == 0:
        return cap[i]
    most = rest * _fit(cap, k - 1, i + 1, rest - 1) // k
    return min(cap[i], most) if i else most


def _repairs(caps: dict[int, list[int]], r: int, h: int) -> list[int]:
    """How many sets of ``r`` edges flip the same detectors as a smallest set of ``h`` edges, at
    most. The numbers are for those that differ from it by a cycle with 1, 2, ... of its edges. Here
    ``caps[s][j]`` is for cycles with ``s`` edges that contain the same ``j`` edges.
    """
    none = [0] * (r + 1)
    return [_fit(caps.get(r - h + 2 * j, none), j, 0, h) for j in range(1, h + 1)]


def _least(caps: dict[int, list[int]], r: int) -> int:
    """How many sets of ``r`` edges flip the same detectors, at most, if fewer edges cannot. The
    number of ordered pairs that differ by a cycle of a given size is even. This is ``least`` in
    ``Closings.lean``.
    """
    others = _repairs(caps, r, r)
    n = 1 + sum(others)
    while n > 1 and n * (n - 1) > sum(2 * (n * x // 2) for x in others):
        n -= 1
    return n


def _ways(caps: dict[int, list[int]], z: int, g: int, r: int) -> int:
    """How many cycles contain a given set of edges and have ``r`` more, at most, if the smallest
    cycles have ``g`` edges and each detector has at most ``z + 1``. This is the bound of
    ``Closes.of_caps`` in ``Closings.lean``.
    """
    least = _least(caps, r) if r < g else z * _least(caps, r - 1)
    return max([least] + [sum(_repairs(caps, r, h)) for h in range(r)])


def _cycles_through(
    graph: ClusterGraph, moves: Symmetries, forest: Forest, i: int, size: int
) -> list[tuple[int, ...]]:
    """All cycles with at most ``size`` edges through the start edge number ``i``. The edge gets an
    observable of its own, because a search remembers only those cycles that flip an observable.
    """
    start, _ = moves.starts[i]
    flips = list(graph.flips) + [0] * len(moves.extra)
    flips[start] |= 1 << graph.observables
    marked = replace(
        graph, observables=graph.observables + 1, edges=graph.edges + moves.extra, flips=flips
    )
    _, _, _, found = _grow(_begin(marked, Symmetries(), size), start, -1, True)
    rows = np.split(found, np.flatnonzero(found < 0) + 1)[:-1]
    return [tuple(sorted(row[:-1].tolist())) for row in rows]


def _shared(
    cycles: list[tuple[int, ...]], others: np.ndarray, smallest: list[tuple[int, ...]], k: int
) -> int:
    """The largest number of cycles that contain the same ``k`` edges besides the start edge. Only
    edges in the mask ``others`` count, and only sets that do not have more than half of the edges
    of one of the smallest cycles through the start edge.
    """
    count = Counter(part for c in cycles for part in combinations([e for e in c if others[e]], k))
    for part, number in count.most_common():
        if not any(2 * len(set(part) & set(c)) + 2 > len(c) for c in smallest):
            return number
    return 0


def small_cycles(
    graph: ClusterGraph, moves: Symmetries, forest: Forest, known: dict[int, SmallCycles | None]
) -> SmallCycles | None:
    """Lists of all small cycles through the start edges, or nothing if they give no better bounds
    for the numbers of large logical operators. The dictionary ``known`` keeps the results for other
    searches in the same graph.
    """
    g, tables = forest.girth, [table[:2].sum(0) for table in forest.tables]

    def possible(r: int) -> bool:
        size = min(2 * r, 2 * g - 1)
        if size > min(forest.size, 14):  # the checker counts up to 14 common edges
            return False
        listed = [t[g : size + 1] for t in tables]
        return (
            all(int(row.max()) <= MOST_CYCLES for row in listed)
            and sum(int(row.sum()) for row in listed) <= MOST_LISTED
        )

    last = max((r for r in range((g + 1) // 2, g + 1) if possible(r)), default=0)
    if last and last not in known:
        known[last] = _small_cycles(graph, moves, forest, last)
    return known.get(last)


def _small_cycles(
    graph: ClusterGraph, moves: Symmetries, forest: Forest, last: int
) -> SmallCycles | None:
    """The lists for the best number ``r`` of further edges, which is at most ``last``."""
    g, z, low = forest.girth, forest.degree - 1, (forest.girth - 1) // 2
    sizes = range(g, min(2 * last, 2 * g - 1) + 1)
    lists: list[list[list[tuple[int, ...]]]] = []
    exact = {s: [0] * (last + 1) for s in sizes}
    others = np.ones(len(graph.edges) + len(moves.extra), dtype=bool)
    for i, (start, _) in enumerate(moves.starts):
        found = sorted(
            _cycles_through(graph, moves, forest, i, sizes[-1]),
            key=lambda c: sum(1 << e for e in c),
        )
        lists.append([[c for c in found if len(c) == s] for s in sizes])
        # sets with an edge that an earlier start edge reaches have been counted there
        others[start] = False
        for s, cycles in zip(sizes, lists[i]):
            for j in range(1, min(last, s // 2) + 1):
                exact[s][j] = max(
                    exact[s][j],
                    _shared(cycles, others, lists[i][0], j - 1) if j > 1 else len(cycles),
                )
        others[moves.reach[i]] = False
    # the checker has to count again only if a number is smaller than the one before it
    used = {(s, j) for s in sizes for j in range(2, min(last, s // 2) + 1)}

    def caps() -> dict[int, list[int]]:
        out = {}
        for s, row in exact.items():
            out[s] = row[:2]
            for j in range(2, last + 1):
                out[s].append(min(row[j], out[s][-1]) if (s, j) in used else out[s][-1])
        return out

    ways = [_ways(caps(), z, g, r) for r in range(last + 1)]
    best = min(range(low, last + 1), key=lambda r: ways[r] * z ** (last - r))
    if best == low:
        return None
    sizes = range(g, min(2 * best, 2 * g - 1) + 1)
    used = {(s, j) for s, j in used if s in sizes and j <= best}
    for pair in sorted(used, reverse=True):
        used.remove(pair)
        if any(_ways(caps(), z, g, r) > ways[r] for r in range(best + 1)):
            used.add(pair)
    numbers = caps()
    return SmallCycles(
        ways[: best + 1],
        [numbers[s][1 : best + 1] for s in sizes],
        [rows[: len(sizes)] for rows in lists],
    )


# --------------------------------------------------------------------------------------------------
# Bounds
# --------------------------------------------------------------------------------------------------


def union_bound(count: Callable[[int], int], q: Fraction, T: Fraction, top: int) -> Fraction:
    """A bound on the logical error rate of a decoder that explains each syndrome with the fewest
    edges.

    If it fails, half of the edges of a logical operator have occurred. At most ``count(w)`` logical
    operators have ``w`` edges, and each edge has a price of at most ``q``. This is used up to the
    size ``top``. A failure that needs a larger logical operator needs ``k = (top + 2) // 2`` edges,
    whichever they are, and this has a probability of at most ``T^k / k!``, where ``T`` is the sum
    of all prices.
    """
    k = (top + 2) // 2
    small = sum(
        (count(w) * math.comb(w, (w + 1) // 2) * q ** ((w + 1) // 2) for w in range(top + 1)),
        Fraction(0),
    )
    return small + T**k / math.factorial(k)


def best_top(count: Callable[[int], int], q: Fraction, T: Fraction, most: int = 300) -> int:
    """The size up to which logical operators should be counted one by one. Any other one would
    improve the bound by less than one part in a million.
    """

    def logarithm(x: int | Fraction) -> float:
        return math.log(x.numerator) - math.log(x.denominator) if x else -math.inf

    small, bounds = 0.0, []
    for w in range(most + 1):
        k = (w + 1) // 2
        size = logarithm(count(w) * math.comb(w, k)) + k * logarithm(q)
        small += math.exp(min(size, 700.0))
        k = (w + 2) // 2
        bounds.append(small + math.exp(min(k * logarithm(T) - math.lgamma(k + 1), 700.0)))
    goal = min(bounds) * (1 + 1e-6)
    return next(w for w, bound in enumerate(bounds) if bound <= goal)


def _round_up(x: Fraction) -> tuple[int, int]:
    """The least number with five digits that is not below ``x``, as a fraction with a power of
    ten.
    """
    ten = 1
    while x * ten < 10000 and ten < 10**60:
        ten *= 10
    return math.ceil(x * ten), ten


def best_bound(count: Callable[[int], int], q: Fraction, T: Fraction) -> Fraction:
    """The union bound with the best choice of ``top``."""
    return union_bound(count, q, T, best_top(count, q, T))


@dataclass(frozen=True)
class Bound:
    """The logical error rate is at most ``value`` if no fault is more than ``factor`` times as
    likely as in the circuit.
    """

    factor: Fraction
    top: int
    numerator: int
    denominator: int

    @property
    def value(self) -> float:
        """The bound as a floating-point number, for messages."""
        return self.numerator / self.denominator


def bounds(graph: ClusterGraph, forest: Forest, factors: Sequence[Fraction] = ()) -> list[Bound]:
    """The bound for the circuit itself, and for each factor between zero and one."""
    known: dict[int, int] = {}

    def count(w: int) -> int:
        if w not in known:
            known[w] = forest.count(w)
        return known[w]

    out = []
    for r in (Fraction(1), *factors):
        if not 0 < r <= 1:
            raise ValueError(f"the factor {r} is not between zero and one")
        q, T = r * graph.largest, r * graph.total
        top = best_top(count, q, T)
        out.append(Bound(r, top, *_round_up(union_bound(count, q, T, top))))
    return out


def choose_size(
    graph: ClusterGraph,
    moves: Symmetries,
    factors: Sequence[Fraction] = (),
    *,
    limit: int = 20000,
    gain: float = 0.03,
) -> Forest:
    """Search larger and larger cycles. This ends when the next search would probably have more than
    ``limit`` states, or when two larger sizes together have improved no bound by more than the
    fraction ``gain``. Of these searches, the result is the smallest one whose bounds are almost as
    good as those of the last one.
    """
    done: list[tuple[Forest, list[Bound]]] = []
    known: dict[int, SmallCycles | None] = {}

    def useless(old: list[Bound], new: list[Bound]) -> bool:
        return all(b.value >= (1 - gain) * a.value for a, b in zip(old, new))

    for size in range(2, MOST_STEPS + 1):
        forest = search(graph, moves, size, limit, known)
        if forest is None:
            break
        done.append((forest, bounds(graph, forest, factors)))
        if len(done) > 2 and size > forest.girth and useless(done[-3][1], done[-1][1]):
            break
        if len(done) > 1 and forest.nodes**2 > limit * done[-2][0].nodes:
            break
    if not done:
        raise Unsupported(f"a search with more than {limit} states")
    return next(forest for forest, old in done if useless(old, done[-1][1]))


# --------------------------------------------------------------------------------------------------
# The file
# --------------------------------------------------------------------------------------------------


def certificate_text(
    graph: ClusterGraph, moves: Symmetries, forest: Forest, claims: Sequence[Bound]
) -> str:
    """The certificate for the command ``cluster_certificate``. The format is described in
    ``LoadCluster.lean``.
    """

    def row(numbers: Iterable[int]) -> str:
        return " ".join(f"{int(x):x}" for x in numbers)

    n, W = len(graph.edges), forest.size
    head = [
        graph.detectors,
        graph.observables,
        W,
        n,
        len(moves.extra),
        len(moves.moves),
        len(moves.starts),
        len(claims),
    ]
    lines = [row(head)]
    lines += [row([f, *e]) for f, e in zip(graph.flips + moves.flips, graph.edges + moves.extra)]
    for move in moves.moves:
        lines += [row(move.edge), row(move.detector), row(move.more), row(move.observable)]
    for (start, stops), plan, table in zip(moves.starts, forest.plans, forest.tables):
        value = sum(
            int(x) << 32 * (place * (W + 1) + u)
            for place, i in enumerate((0, 2, 1))
            for u, x in enumerate(table[i])
        )
        lines += [row([start, value, *stops]), row(plan)]
    lines += [
        row([c.factor.numerator, c.factor.denominator, c.top, c.numerator, c.denominator])
        for c in claims
    ]
    if forest.small:
        small = forest.small
        lines += [row([len(small.ways) - 1, *small.ways]), *map(row, small.caps)]
        lines += [
            row([len(cycles), *(e for c in cycles for e in c)])
            for sizes in small.cycles
            for cycles in sizes
        ]
    return "\n".join(lines) + "\n"
