"""A test of a decoder on few syndromes, and an estimate of its logical error rate.

The proof adds up the prices of all *ways* on which the search of a certificate can cross the
lattice, since every failure that the decoder's contract cannot exclude contains the faults of such
a way. The same tables can be used the other way round: draw a way, let its faults occur together
with random other ones, decode, and give a failure the right weight. This is Karp and Luby's
estimator for unions. Its relative error does not grow when the error rate falls, but only with the
ratio between the bound and the rate.

**Drawing.** A way is a sequence of states ``z_0, ..., z_m`` with the runs between them. In a state
the search is after a run or before one, at a node, with some slack. Let ``V(z)`` be the entry of
the tables for the state ``z``, and ``S(z)`` the sum that the rules of the search form there. It has
one term for each step that can follow: ``V(z')`` for the next state ``z'``, times the probabilities
of the edges of the run, if it is a run that leads there. A random way takes each step with the
probability ``term / S(z)``, and it ends where ``V`` is one. Most of the ``V`` cancel in the product
of these numbers, and the way ``w`` is drawn with the probability

    P(w) * R(w) / V(z_0),   where R(w) is the product of V(z_i) / S(z_i) for i < m,

and ``P(w)`` is the product of the probabilities of its edges. Then a pattern ``e`` of faults is
drawn from the error model. An edge *occurs* in ``e`` if ``e`` has an odd number of the faults that
flip this edge, and ``w`` *lies* in ``e`` if it uses no edge twice and all its edges occur. The
edges are independent, so this has the probability ``P(w)`` again, and ``e`` is drawn under the
condition that it is true. Thus ``w`` and ``e`` are drawn together with the probability
``Pr[e] * R(w) / V(z_0)`` if ``w`` lies in ``e``, and never otherwise. A way that uses an edge
twice, or that cannot go on, is a shot that counts zero.

**Weights.**  For each pattern ``e`` let ``C(e)`` be a set of ways that lie in ``e``. A shot counts

    V(z_0) / (sum of R over C(e))   if the decoder fails on e, and w belongs to C(e),

and zero otherwise. The expected value is the sum of this number times ``Pr[e] * R(w) / V(z_0)``
over all patterns ``e`` with a failure and all ``w`` in ``C(e)``. For each ``e`` the sum over ``w``
cancels, and ``Pr[e]`` remains, unless ``C(e)`` is empty. So the expected value is the probability
of the failures ``e`` for which ``C(e)`` is not empty. With all ways that lie in ``e`` these weights
are known as the balance heuristic. But there can be millions of them. Therefore they are counted in
an order that depends on ``e`` only, and ``C(e)`` has those that were found when the count had
enough. In a few patterns this order finds nothing for a long time. Then a quick search looks for
the faults of a single way, and ``C(e)`` has the ways that use only these. It depends on ``e`` only,
too. So all this costs a little accuracy and causes no bias.

**The contract** of the decoder is needed in one place. A decoder that keeps it fails only on
patterns in which a way lies (``Rules.cover`` in Lean), so ``C(e)`` is never empty for a failure,
and the estimate has no bias. For another decoder the failures without a way are missing, and the
estimate is too low. The syndromes that are drawn here are all close to a failure. A decoder can
also go wrong on ordinary ones, so the contract is tested on both, and the estimate is only used if
no answer leaves the contract.

**The tables** need not be exact. The argument holds for any numbers ``V`` that are positive
wherever ``S`` is: rounding, a coarse mesh and an early end of the iteration only make the weights
scatter more. If ``V >= S`` everywhere, as in a certificate, then ``R(w)`` is at least one for all
ways, and no shot counts more than ``V(z_0)``, which is the bound itself.

The faults are drawn from Stim's detector error model. For depolarizing noise and flips it has
exactly the distribution of the circuit. Other mutually exclusive faults, as in ``PAULI_CHANNEL_1``,
are treated as independent, which changes the rate in the second order of the fault probabilities
only.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import NamedTuple

import numba
import numpy as np
import stim
from scipy.sparse import csc_array, csr_array, eye_array
from scipy.sparse.linalg import splu
from scipy.stats import beta

from .chain import Certificate
from .decoders import Conformance, OtherWeights, Predictor, conformance
from .faults import Faults
from .model import Unsupported

_MISS = 0.05  # how often the interval may miss the rate
_ENOUGH = 20.0  # the count of the ways in a pattern ends when their R add up to this
_PATIENCE = 100_000_000  # or after so many steps, less than a second
_EFFORT = 100_000_000  # steps that all counts together may take, for each shot
_BITS = 64  # a count tells so many faults apart
_RUNS = 2000  # and so many runs
_WIDTHS = 100, 1000  # so many states are kept in the search for a single way
_NEVER = 1 << 40  # a lane that is out of reach


class _TooMany(Exception):
    """The patterns have too many faults to count the ways in them."""


@dataclass
class Estimate:
    """What the samples say about a decoder."""

    value: float
    """The logical error rate."""
    error: float
    """The standard error of ``value``."""
    low: float
    high: float
    """An interval that contains the rate with 95 % confidence."""
    shots: int
    """How often the decoder ran."""
    failures: int
    near: Conformance
    """How the decoder did on syndromes close to a failure."""
    ordinary: Conformance
    """How it did on syndromes from the error model, without the empty one."""
    direct: bool = False
    """The value comes from the failures on ordinary syndromes only."""

    @property
    def kept(self) -> bool:
        """Whether no answer left the contract."""
        return self.near.kept and self.ordinary.kept

    def __str__(self) -> str:
        return f"{self.value:.3g} (95 % confidence: {self.low:.3g} to {self.high:.3g}) from {self.shots} decoder calls"


class Moves(NamedTuple):
    """The gaps, or the runs, that can begin at each node ``h``: the entries ``start[h]`` to
    ``start[h + 1] - 1``.
    """

    start: np.ndarray
    other: np.ndarray  # where the move ends
    units: np.ndarray  # how many lanes the slack rises; not positive for a gap
    # whether it can also be cut there, so that another one of the same kind follows
    rim: np.ndarray
    # one for a gap; for a run the product of the probabilities of its faults, summed over all walks
    price: np.ndarray


class Lanes(NamedTuple):
    """The lanes that matter at each node."""

    low: np.ndarray  # the slack may not fall below this lane
    top: np.ndarray  # and higher slack counts as this lane
    stop: np.ndarray  # after a run, a way is complete from this lane on
    free: np.ndarray  # and from this lane on, gaps alone can complete it


class Runs(NamedTuple):
    """The runs inside a pattern."""

    begin: np.ndarray
    end: np.ndarray
    units: np.ndarray
    rim: np.ndarray
    faults: np.ndarray  # the faults of the run as the bits of a number
    group: np.ndarray  # runs with the same beginning belong to the same group
    # between[t, u]: least loss from the end of run t to the beginning of run u, if they are
    # disjoint
    between: np.ndarray


@numba.njit(cache=True)
def _sums(moves: Moves, lanes: Lanes, turn: np.ndarray, stay: np.ndarray) -> np.ndarray:
    """``S`` for all states before a move. ``turn`` has the values ``V`` after it, and ``stay``
    those after a cut.
    """
    out = np.zeros_like(turn)
    for h in range(len(lanes.low)):
        for j in range(moves.start[h], moves.start[h + 1]):
            a = moves.other[j]
            for s in range(max(lanes.low[h], lanes.low[a] - moves.units[j]), lanes.top[h] + 1):
                lane = min(s + moves.units[j], lanes.top[a])
                out[h, s] += moves.price[j] * (turn[a, lane] + moves.rim[j] * stay[a, lane])
    return out


@numba.njit(cache=True)
def _losses(a: int, back: Moves) -> np.ndarray:
    """The least number of lanes that a gap from each node to ``a`` costs, with any cuts. ``back``
    has the gaps in the order of their ends, and ``other`` is where they begin.
    """
    nodes = len(back.start) - 1
    out, waiting = np.full(nodes, _NEVER), np.zeros(nodes, np.bool_)
    queue, first = [a], True
    while queue:
        after = []
        for m in queue:
            waiting[m] = False
            for j in range(back.start[m], back.start[m + 1]):
                h = back.other[j]
                loss = -back.units[j] + (0 if first else out[m])
                if (first or back.rim[j]) and loss < out[h]:
                    out[h] = loss
                    if not waiting[h]:
                        waiting[h] = True
                        after.append(h)
        queue, first = after, False
    return out


@numba.njit(cache=True)
def _needs(left: np.ndarray, runs: Runs, lanes: Lanes, most: int) -> tuple[np.ndarray, int]:
    """For each run that is ``left`` the least lane before it with which the far side might be
    reached, and the steps it took.

    These are lower limits: the search may use a run again here, though not twice in a row, but at
    most ``most`` runs.
    """
    need, those, steps = np.full(len(left), _NEVER), np.nonzero(left)[0], 0
    for _ in range(most):
        better = need.copy()
        for t in those:
            a, b = runs.begin[t], runs.end[t]
            lane = lanes.free[b]
            for u in those:
                lane = min(lane, runs.between[t, u] + need[u])
            if lane <= lanes.top[b]:
                lane = max(max(lane, lanes.low[b]) - runs.units[t], lanes.low[a])
                if lane <= lanes.top[a]:
                    better[t] = min(better[t], lane)
        steps += len(those) ** 2
        if (better == need).all():
            break
        need = better
    return need, steps


@numba.njit(cache=True)
def _reaches(first: np.ndarray, runs: Runs, lanes: Lanes, most: int) -> np.ndarray:
    """For each run the highest lane before it that a way with at most ``most`` runs can have.
    ``first`` has the lanes for a way that begins with this run.
    """
    reach = first
    for _ in range(most):
        better = reach.copy()
        for t in range(len(reach)):
            lane = min(reach[t] + runs.units[t], lanes.top[runs.end[t]])
            if reach[t] >= lanes.low[runs.begin[t]] and lane >= lanes.low[runs.end[t]]:
                for u in range(len(reach)):
                    better[u] = max(
                        better[u], min(lane - runs.between[t, u], lanes.top[runs.begin[u]])
                    )
        if (better == reach).all():
            break
        reach = better
    return reach


class Board(NamedTuple):
    """The weights of all states with the same set of used faults."""

    # after[h, s]: after a run that ended at h, or in a gap that was cut there, with the slack in
    # lane s
    after: np.ndarray
    before: np.ndarray  # before[g, s]: before a run of group g
    head: np.ndarray  # for each lane the first node with a weight in ``after``, or -1
    follow: np.ndarray  # follow[h, s]: the next such node


@numba.njit(cache=True)
def _put(board: Board, a: int, s: int, x: float) -> None:
    """Add the weight ``x`` to a state after a run."""
    if x > 0 and board.after[a, s] == 0:
        board.follow[a, s], board.head[s] = board.head[s], a
    board.after[a, s] += x


@numba.njit(cache=True)
def _cross_gaps(
    gaps: Moves,
    lanes: Lanes,
    ratio: np.ndarray,
    group: np.ndarray,
    floor: np.ndarray,
    ground: np.ndarray,
    board: Board,
) -> tuple[float, int]:
    """Let gaps follow on all states after a run. Returns the weight of the ways that are complete,
    and the steps it took.

    A gap that is cut leads to a lower lane, so the lanes are dealt with from the highest one down.
    States below ``floor`` (for a group of runs) and ``ground`` (for a node) are left out, since the
    far side cannot be reached from there.
    """
    total, steps = 0.0, 0
    for s in range(len(board.head) - 1, -1, -1):
        while board.head[s] >= 0:
            h = board.head[s]
            x, board.after[h, s], board.head[s] = board.after[h, s], 0.0, board.follow[h, s]
            if s >= lanes.stop[h]:
                total += x
                continue
            x *= ratio[h, s]
            steps += gaps.start[h + 1] - gaps.start[h]
            for j in range(gaps.start[h], gaps.start[h + 1]):
                a = gaps.other[j]
                lane = min(s + gaps.units[j], lanes.top[a])
                if group[a] >= 0 and lane >= floor[group[a]]:
                    board.before[group[a], lane] += x
                if gaps.rim[j] and lane >= ground[a]:
                    _put(board, a, lane, x)
    return total, steps


@numba.njit(cache=True)
def _add_up(
    gaps: Moves,
    lanes: Lanes,
    ratios: tuple[np.ndarray, np.ndarray],
    runs: Runs,
    losses: np.ndarray,
    begin: tuple[int, int],
    enough: float,
    patience: int,
) -> tuple[float, np.uint64, int]:
    """Add up ``R`` over the ways in a pattern, until the sum is ``enough`` or more than
    ``patience`` steps were made. Returns the sum, the last set of faults that was reached, and the
    steps. The sum is -1 if no way was found in time.

    The ways are followed together. All that have used the same set of faults are dealt with at
    once: first their gaps, then their next runs. A set is a number with one bit for each fault, and
    a larger set is a larger number. So if the sets are taken in the order of these numbers, nothing
    arrives late. And when the count ends early, it has found exactly those ways whose faults are a
    number up to the last one.

    ``ratios`` are the quotients ``V / S`` for the states after and before a run, ``losses[g]`` the
    losses of the gaps from all nodes to the beginning of the runs in the group ``g``, and ``begin``
    is the node and the lane where the ways begin.
    """
    (nodes, width), groups = ratios[0].shape, len(losses)
    group = np.full(nodes, -1)
    all_faults = np.uint64(0)
    for t in range(len(runs.begin)):
        group[runs.begin[t]] = runs.group[t]
        all_faults |= runs.faults[t]
    board = Board(
        np.zeros((nodes, width)),
        np.zeros((groups, width)),
        np.full(width, -1),
        np.zeros((nodes, width), np.int64),
    )
    # What waits: a node, whether a run follows there, and the weights for the lanes from the given
    # one on.
    rows = [(begin[0], False, begin[1], np.ones(1))]
    heap = [(np.uint64(0), 0)]  # the set of used faults for each of them
    total, steps = 0.0, 0
    while heap:
        used = heap[0][0]
        most, rest = 0, all_faults & ~used
        while rest:
            rest &= rest - np.uint64(1)
            most += 1
        need, work = _needs((runs.faults & used) == 0, runs, lanes, most)
        floor, ground = np.full(groups, _NEVER), lanes.free.copy()
        for t in range(len(need)):
            floor[runs.group[t]] = min(floor[runs.group[t]], need[t])
        for g in range(groups):
            if floor[g] < _NEVER:
                ground = np.minimum(ground, losses[g] + floor[g])
        ground = np.maximum(ground, lanes.low)
        while heap and heap[0][0] == used:
            r = heapq.heappop(heap)[1]
            a, begun, first, row = rows[r]
            rows[r] = (a, begun, first, np.zeros(0))
            for k in range(len(row)):
                if begun:
                    board.before[group[a], first + k] += row[k]
                elif first + k >= ground[a]:
                    _put(board, a, first + k, row[k])
        complete, crossed = _cross_gaps(gaps, lanes, ratios[0], group, floor, ground, board)
        total += complete
        steps += work + crossed + groups * nodes // 4
        if total >= enough or steps > patience:
            return total if total > 0 else -1.0, used, steps
        for t in range(len(need)):
            a, b, weights = runs.begin[t], runs.end[t], board.before[runs.group[t]]
            low, high = need[t], lanes.top[a]
            while low <= high and weights[low] == 0:
                low += 1
            if low > high:
                continue
            first, last = (
                min(low + runs.units[t], lanes.top[b]),
                min(high + runs.units[t], lanes.top[b]),
            )
            row = np.zeros(last - first + 1)
            for s in range(low, high + 1):
                row[min(s + runs.units[t], lanes.top[b]) - first] += weights[s] * ratios[1][a, s]
            for begun in (False, True):
                if not begun or (runs.rim[t] and group[b] >= 0):
                    heapq.heappush(heap, (used | runs.faults[t], len(rows)))
                    rows.append((b, begun, first, row))
        board.before[:] = 0
    return total, ~np.uint64(0), steps


class Search:
    """The search of a certificate as a probability distribution on its ways."""

    def __init__(self, c: Certificate, chance: Sequence[float] | None = None):
        """``chance`` has the probability that each edge of the strip occurs. If it is not given,
        the prices are taken.
        """
        self.c = c
        strip = c.strip
        n, far, near = strip.n, strip.far, strip.near
        self.chance = np.array(
            [float(q) for q in c.price] if chance is None else chance, dtype=float
        )
        one = c.X[far, c.zero]  # the potentials may be scaled
        self.after, self.before = c.X / one, c.Y / one
        self.total = float(self.after[near, c.zero])
        """The bound."""
        self.effort = _EFFORT

        ends, other, units, rim = (
            np.array(x) for x in (c.gaps.start, c.gaps.other, -c.gap_units, c.gaps.rim)
        )
        # the first run can begin at the near side itself, after a gap that costs nothing
        if near not in other[ends[near] :]:
            ends[-1] += 1
            other, units, rim = np.r_[other, near], np.r_[units, 0], np.r_[rim, False]
        if units[rim].max(initial=-1) >= 0:
            raise ValueError("the mesh is too coarse: a gap can be cut again and again at no cost")
        self.gaps = Moves(ends, other, units, rim, np.ones(len(other)))
        owner, order = np.repeat(np.arange(n + 2), np.diff(ends)), np.argsort(other, kind="stable")
        self._back = Moves(
            np.searchsorted(other[order], np.arange(n + 3)),
            owner[order],
            *(x[order] for x in self.gaps[2:]),
        )
        self._losses: dict[int, np.ndarray] = {}

        low, top, lane = c.zero - c.dip, c.zero + c.cap, np.arange(c.lanes)[None, :]
        full = (lane >= low[:, None]) & (lane <= top[:, None]) & (self.after >= 1)
        stop = np.where(full.any(1), full.argmax(1), _NEVER)
        if (full.sum(1) != np.maximum(top + 1 - stop, 0)).any():
            raise ValueError("a potential falls when the slack rises")
        free = stop
        while True:
            after_gap = np.full(n + 2, _NEVER)
            np.minimum.at(after_gap, owner[rim], (np.maximum(free, low)[other] - units)[rim])
            better = np.minimum(
                free, np.where(after_gap <= top, np.maximum(after_gap, low), _NEVER)
            )
            if (better == free).all():
                break
            free = better
        self.lanes = Lanes(low, top, stop, free)

        # edges and ends of single steps
        self._steps: list[tuple[list[int], list[int]]] = [([], []) for _ in range(n + 2)]
        for i, (u, v, _) in enumerate(strip.links):
            for a, b in ((u, v), (v, u)):
                if a != far and b != near:
                    self._steps[a][0].append(i)
                    self._steps[a][1].append(b)
        self._ahead: dict[int, np.ndarray] = {}
        table = (c.runs.start, c.runs.other, c.gain_units, c.runs.rim)
        self.runs = Moves._make([*map(np.array, table), self._prices()])
        self._ratios = (
            _ratio(self.after, _sums(self.gaps, self.lanes, self.before, self.after)),
            _ratio(self.before, _sums(self.runs, self.lanes, self.after, self.before)),
        )
        # Faults near the far side get the low bits in a count. This order finds the first way soon.
        self._rank = np.argsort(
            np.argsort([min(c.to_far[u], c.to_far[v]) for u, v, _ in strip.links], kind="stable")
        )

    def _prices(self) -> np.ndarray:
        """For each entry of the runs the product of the probabilities of the faults, summed over
        all walks from its node to the other one.
        """
        size, runs = self.c.strip.n + 2, self.c.runs
        rows = np.repeat(np.arange(size), [len(edges) for edges, _ in self._steps])
        edges, columns = (
            np.array([x for step in self._steps for x in step[k]], dtype=np.int64) for k in (0, 1)
        )
        single = csc_array((self.chance[edges], (rows, columns)), (size, size))
        self._factors = splu((eye_array(size) - single).tocsc())
        if self._factors.solve(np.ones(size)).min() < 0:
            raise Unsupported(
                "the noise is too strong: the prices of the runs do not add up to a finite number"
            )
        owner, out = np.repeat(np.arange(size), np.diff(runs.start)), np.zeros(len(runs.other))
        for first in range(0, size, 256):
            last = min(size, first + 256)
            ahead = self._factors.solve(np.eye(size, last - first, -first), trans="T")
            part = slice(runs.start[first], runs.start[last])
            out[part] = ahead[runs.other[part], owner[part] - first]
        return np.maximum(out, 0.0)

    def draw(self, rng: np.random.Generator) -> list[int]:
        """The edges of a random way in their order, or none if it has come to a state after which
        nothing can follow.
        """
        h, s, begun = self.c.strip.near, self.c.zero, False
        out: list[int] = []
        while begun or s < self.lanes.stop[h]:
            moves, turn, stay = (
                (self.runs, self.after, self.before)
                if begun
                else (self.gaps, self.before, self.after)
            )
            entries = np.arange(moves.start[h], moves.start[h + 1])
            entries = entries[s + moves.units[entries] >= self.lanes.low[moves.other[entries]]]
            a, price = moves.other[entries], moves.price[entries]
            lane = np.minimum(s + moves.units[entries], self.lanes.top[a])
            k = _pick(np.r_[price * turn[a, lane], price * moves.rim[entries] * stay[a, lane]], rng)
            if k is None:
                return []
            i, cut = k % len(a), k >= len(a)
            if begun:
                out += self._walk(h, int(a[i]), rng)
            h, s, begun = int(a[i]), int(lane[i]), begun == cut
        return out

    def _walk(self, a: int, b: int, rng: np.random.Generator) -> list[int]:
        """The edges of a random walk from ``a`` to ``b``. Its probability is proportional to the
        product of theirs.
        """
        if b not in self._ahead:  # what all walks from each node to b add up to, with the empty one
            self._ahead[b] = np.maximum(self._factors.solve(np.eye(1, len(self._steps), b)[0]), 0.0)
        ahead, at, out = self._ahead[b], a, []
        while True:
            edges, ends = self._steps[at]
            k = _pick(self.chance[edges] * ahead[ends], rng)
            assert k is not None
            out.append(edges[k])
            at = ends[k]
            if at == b and rng.random() * ahead[b] < 1:
                return out

    def _walks_inside(self, on: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """All walks inside a pattern that are runs and use no edge twice. Returns where they begin
        and end, the entries of ``runs``, and a table that says for each walk and each edge of the
        pattern whether it is used.
        """
        position = {i: k for k, i in enumerate(on)}

        def walks(at: int, used: tuple[int, ...]) -> Iterator[tuple[int, tuple[int, ...]]]:
            for i, b in zip(*self._steps[at]):
                if i in position and i not in used:
                    self._spend(1000)
                    yield b, (*used, i)
                    yield from walks(b, (*used, i))

        found: list[tuple[int, int, int, tuple[int, ...]]] = []
        for a in sorted({x for i in on for x in self.c.strip.links[i][:2]}):
            first, last = self.runs.start[a], self.runs.start[a + 1]
            for b, faults in walks(a, ()):
                j = first + int(np.searchsorted(self.runs.other[first:last], b))
                if j < last and self.runs.other[j] == b:
                    found.append((a, b, j, faults))
                    if len(found) > 100 * _RUNS:
                        raise _TooMany
        begin, end, entry = (
            np.array([walk[k] for walk in found], dtype=np.int64) for k in range(3)
        )
        uses = np.zeros((len(found), len(on)), dtype=np.int64)
        for t, (*_, faults) in enumerate(found):
            uses[t, [position[i] for i in faults]] = 1
        return begin, end, entry, uses

    def _prepare(self, on: list[int]) -> tuple[Runs, np.ndarray, dict[int, int]]:
        """The runs inside a pattern that can be part of a way, the losses of the gaps to their
        beginnings, and the bit of each fault. Faults without a bit are not looked at. This depends
        on the pattern only.
        """
        on = sorted(on, key=self._rank.__getitem__)
        begin, end, entry, uses = self._walks_inside(on)
        while len(uses) > _RUNS:  # leave out the fault that most of them use
            keep = uses[:, int(np.argmax(np.sum(uses, axis=0)))] == 0
            begin, end, entry, uses = begin[keep], end[keep], entry[keep], uses[keep]
        starts, group = np.unique(begin, return_inverse=True)
        for a in starts.tolist():
            if a not in self._losses:
                self._losses[a] = _losses(a, self._back)
        losses = np.array([self._losses[a] for a in starts.tolist()]).reshape(
            len(starts), len(self._steps)
        )
        units, rim = self.runs.units[entry], self.runs.rim[entry]
        between = np.where(rim[:, None] & (end[:, None] == begin), 0, losses[group][:, end].T)
        between[uses @ uses.T > 0] = _NEVER
        runs = Runs(begin, end, units, rim, np.zeros(len(uses), dtype=np.uint64), group, between)
        # Leave out what no way can use. Then there are fewer runs, and the limits become better.
        while len(uses):
            most = int(uses.any(0).sum())
            first = np.minimum(
                self.c.zero - losses[runs.group, self.c.strip.near], self.lanes.top[runs.begin]
            )
            need, steps = _needs(np.ones(len(uses), dtype=np.bool_), runs, self.lanes, most)
            room = _reaches(first, runs, self.lanes, most) - need
            self._spend(2 * steps)
            keep = room >= 0
            if keep.all() and most > _BITS:  # leave out the faults for which there is least room
                best = np.array([room[used > 0].max(initial=-_NEVER) for used in uses.T])
                keep = ~uses[:, np.argsort(-best, kind="stable")[_BITS:]].any(1)
            if keep.all():
                break
            uses, runs = uses[keep], _only(runs, keep)
        kept = np.flatnonzero(uses.any(0))
        bits = np.uint64(1) << np.arange(len(kept), dtype=np.uint64)
        return (
            runs._replace(faults=uses[:, kept].astype(np.uint64) @ bits),
            losses,
            {on[k]: int(b) for k, b in zip(kept, bits)},
        )

    def _spend(self, steps: int) -> None:
        self.effort -= steps
        if self.effort < 0:
            raise _TooMany

    def _one_way(self, runs: Runs, losses: np.ndarray) -> Iterator[np.uint64]:
        """Sets of faults that are likely to have a way, the small ones first.

        Among the states with equally many used faults, only the best ones are followed: those for
        which the tables expect that most ways go on. The losses in the gaps are only lower limits,
        so what is found has to be checked.
        """
        low, top, begin, end = self.lanes.low, self.lanes.top, runs.begin, runs.end
        size = np.unpackbits(runs.faults.view(np.uint8).reshape(-1, 8), axis=1).sum(1)
        # The last entries are for the beginning of a way.
        at, loss = (
            np.r_[end, self.c.strip.near],
            np.vstack((runs.between, losses[runs.group, self.c.strip.near])),
        )
        for width in _WIDTHS:
            waiting: list[list[tuple[np.ndarray, ...]]] = [[] for _ in range(_BITS + 1)]
            waiting[0].append(
                (np.zeros(1, dtype=np.uint64), np.array([-1]), np.array([self.c.zero]))
            )
            for k, states in enumerate(waiting):
                if not states:
                    continue
                used, last, lane = (np.concatenate(x) for x in zip(*states))  # last: the last run
                # with the same faults and node, more slack is better
                order = np.lexsort((-lane, at[last], used))
                node, same = at[last[order]], used[order]
                order = order[np.r_[True, (node[1:] != node[:-1]) | (same[1:] != same[:-1])]]
                order = order[np.argsort(-self.after[at[last[order]], lane[order]], kind="stable")][
                    :width
                ]
                used, last, lane = used[order], last[order], lane[order]
                yield from used[lane >= self.lanes.free[at[last]]]
                before = np.minimum(lane[:, None] - loss[last], top[begin])
                after = np.minimum(before + runs.units, top[end])
                self._spend(10 * after.size)
                i, u = (
                    (used[:, None] & runs.faults == 0)
                    & (before >= low[begin])
                    & (after >= low[end])
                ).nonzero()
                for more in np.unique(size[u]).tolist():
                    j = size[u] == more
                    waiting[k + more].append(
                        (used[i[j]] | runs.faults[u[j]], u[j], after[i[j], u[j]])
                    )

    def _sum_over(
        self, runs: Runs, losses: np.ndarray, enough: float, patience: float
    ) -> tuple[float, int]:
        """The sum of ``R`` over the first ways that consist of the given runs, and the number of
        the last set of faults.
        """
        begin, limit = (self.c.strip.near, self.c.zero), int(min(patience, max(self.effort, 0)))
        total, last, steps = _add_up(
            self.gaps, self.lanes, self._ratios, runs, losses, begin, enough, limit
        )
        self._spend(int(steps))
        return total, int(last)

    def _found(
        self, on: list[int], enough: float, patience: float
    ) -> tuple[float, int, dict[int, int]]:
        """The sum of ``R`` over the ways ``C(e)`` in a pattern, the number of the last set of
        faults, and the bits.
        """
        runs, losses, bit = self._prepare(on)
        if not bit:
            return 0.0, 0, bit
        total, last = self._sum_over(runs, losses, enough, patience)
        if total >= 0:
            return total, last, bit
        for some in self._one_way(runs, losses):
            total, last = self._sum_over(
                _only(runs, runs.faults & ~some == 0), losses, enough, math.inf
            )
            if total > 0:
                return total, last, {i: b for i, b in bit.items() if b & int(some)}
        raise _TooMany

    def count(self, on: list[int], enough: float = math.inf) -> float:
        """The number of ways that lie in a pattern with the edges ``on``. A way ``w`` counts
        ``R(w)``, which is hardly more than one for most of them. If the count may end when it has
        reached ``enough``, it can also end earlier, but not without a way if there is one.
        """
        return self._found(on, enough, _PATIENCE if enough < math.inf else math.inf)[0]

    def weight(self, on: list[int], way: list[int]) -> float:
        """What a failure counts if ``way`` was drawn, and then a pattern with the edges ``on``."""
        total, last, bit = self._found(on, _ENOUGH, _PATIENCE)
        if total == 0:  # all ways need faults that were left out
            raise _TooMany
        counted = bit.keys() >= set(way) and sum(bit[i] for i in way) <= last
        return self.total / total if counted else 0.0


def _only(runs: Runs, keep: np.ndarray) -> Runs:
    """The runs that are kept."""
    return Runs._make([*(x[keep] for x in runs[:-1]), runs.between[np.ix_(keep, keep)]])


def _ratio(v: np.ndarray, s: np.ndarray) -> np.ndarray:
    """``V / S``, and zero where nothing can follow."""
    if ((s > 0) & (v <= 0)).any():
        raise ValueError("a potential is zero where a way can go on")
    ratio: np.ndarray = np.divide(v, s, out=np.zeros_like(v), where=s > 0)
    return ratio


def _pick(weights: np.ndarray, rng: np.random.Generator) -> int | None:
    """A random index, with probabilities proportional to the weights."""
    ends = np.cumsum(weights)
    if not len(ends) or ends[-1] <= 0:
        return None
    return min(int(np.searchsorted(ends, rng.random() * ends[-1], side="right")), len(ends) - 1)


def bernstein(x: np.ndarray, top: float) -> float:
    """How far the mean of ``x`` may be from its expected value, if all entries lie between 0 and
    ``top`` (Maurer and Pontil's empirical Bernstein bound, for both sides).
    """
    n = len(x)
    if n < 2:
        return top
    log = math.log(4 / _MISS)
    return math.sqrt(2 * float(x.var(ddof=1)) * log / n) + 7 * top * log / (3 * (n - 1))


def direct_estimate(
    lost: np.ndarray, some: float, near: Conformance, ordinary: Conformance
) -> Estimate:
    """Count the failures on ordinary syndromes, which works for any decoder. ``lost`` tells for
    each shot whether the decoder failed, and ``some`` is the probability that a shot has a fault at
    all; the others were not decoded.
    """
    shots, n = len(lost), int(lost.sum())
    rate = n / shots
    low = float(beta.ppf(_MISS / 2, n, shots - n + 1)) if n else 0.0
    high = float(beta.ppf(1 - _MISS / 2, n + 1, shots - n)) if n < shots else 1.0
    error = math.sqrt(max(rate * (1 - rate), 1 / shots) / shots)
    return Estimate(
        rate * some, error * some, low * some, high * some, 2 * shots, n, near, ordinary, True
    )


def _guided(
    search: Search, faults: Faults, shots: int, rng: np.random.Generator
) -> tuple[csr_array, list[list[int]]]:
    """Random patterns that contain a way, and the edges of these ways. An empty list stands for a
    shot that counts zero.
    """
    patterns, ways = [], []
    for _ in range(shots):
        way = search.draw(rng)
        if len(set(way)) < len(way):
            way = []
        ways.append(way)
        patterns.append(faults.draw(way, rng).nonzero()[0] if way else np.zeros(0, dtype=np.int64))
    return faults.sets(patterns), ways


def estimate(
    c: Certificate,
    model: stim.DetectorErrorModel,
    predict: Predictor,
    shots: int = 1000,
    seed: int | None = None,
) -> Estimate:
    """Test the decoder's contract on ``shots`` syndromes close to a failure and on as many ordinary
    ones, and estimate the logical error rate.
    """
    if shots < 1:
        raise ValueError("at least one shot is needed")
    rng = np.random.default_rng(seed)
    faults = Faults(model, c.strip)
    search = Search(c, faults.odd)
    search.effort = shots * _EFFORT
    weigh = OtherWeights(c.strip)

    def test(patterns: csr_array) -> tuple[np.ndarray, Conformance]:
        syndromes, flipped = faults.outcomes(patterns)
        answers = np.asarray(predict(np.array(syndromes))).reshape(len(syndromes))
        return answers != flipped, conformance(weigh(syndromes), answers, c.tolerance)

    patterns, ways = _guided(search, faults, shots, rng)
    wrong, near = test(patterns)
    failed = [k for k in np.nonzero(wrong)[0].tolist() if ways[k]]
    lost, ordinary = test(faults.ordinary(shots, rng))
    if near.kept and ordinary.kept:
        x = np.zeros(shots)
        try:
            for k in failed:
                pattern = patterns.indices[patterns.indptr[k] : patterns.indptr[k + 1]]
                x[k] = search.weight(faults.edges(pattern), ways[k])
        except _TooMany:
            pass
        else:
            top = max(search.total, float(np.max(x)))
            value, far = float(x.mean()), bernstein(x, top)
            error = float(x.std(ddof=1)) / math.sqrt(shots) if shots > 1 else top
            low, high = max(0.0, value - far), min(top, value + far)
            return Estimate(value, error, low, high, 2 * shots, len(failed), near, ordinary)
    return direct_estimate(lost, faults.something, near, ordinary)
