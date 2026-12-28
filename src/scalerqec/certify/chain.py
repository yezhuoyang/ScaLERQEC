"""Bounds for minimum-weight matching.

If a matching decoder fails, the faults contain the pieces of a chain that crosses the graph from
one boundary to the other, and the gaps between the pieces cost no more than the pieces save. The
proof adds up the prices of all such chains by means of two potential functions. This module
computes them. Lean checks the result, so an error in this file cannot lead to a wrong theorem, only
to a rejected one.

The search is local. A node sees only the nodes within a radius of a few edges. A piece of a chain,
called a *run*, or a gap that leads further is cut at a node on the *rim* of this neighbourhood, and
it goes on from there. So the work grows with the number of nodes and not with the number of pairs,
which is what makes large codes possible.

Nodes are numbered from 0; the boundary behind the observable is called *near*, the other one *far*.
"""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from numba import njit, prange
from scipy.sparse import csc_array, csr_array, eye_array
from scipy.sparse.csgraph import dijkstra
from scipy.sparse.linalg import splu

from .model import Edge, Program, TooStrong, Unsupported, effects

RADIUS = 3.0  # a node sees the nodes within so many times the weight of the heaviest edge
_DIGITS = 16  # bits of a potential in the file; the rest is rounded up
# rounding the prices, and rounding the potentials, may each add 2^-_ROOM times the bound
_ROOM = 11
# the search begins with a mesh that divides the largest distance to a boundary into so many steps
_COARSEST = 10
_GAIN = 0.002  # a mesh is refined again if the bound has become smaller by this part


@dataclass
class Strip:
    """The component of a matching graph that the observable crosses."""

    detectors: list[int]  # node i is detector detectors[i]
    edges: list[Edge]
    rest: list[Edge]  # the edges of the other components
    links: list[tuple[int, int, int]]  # the edges again, as (node, node, weight)
    side: list[int]  # gauge: which side of the observable's cut the node lies on
    forest: list[int]  # for each edge the detector plus one that it adds to a spanning forest, or 0

    @property
    def n(self) -> int:
        """The number of detectors in the strip."""
        return len(self.detectors)

    @property
    def far(self) -> int:
        """The node of the far boundary."""
        return self.n

    @property
    def near(self) -> int:
        """The node of the near boundary, which is behind the observable."""
        return self.n + 1

    @property
    def starts(self) -> list[int]:
        """Where a run can begin."""
        return [*range(self.n), self.near]

    def ends(self) -> list[list[int]]:
        """The edges at each node."""
        at: list[list[int]] = [[] for _ in range(self.n + 2)]
        for i, (u, v, _) in enumerate(self.links):
            at[u].append(i)
            at[v].append(i)
        return at


def _in_order(edges: list[Edge]) -> tuple[list[Edge], list[int]]:
    """Sort the edges by their detectors, such that some of them form a forest that grows from the
    boundary.

    Also returns the detector plus one that each edge adds to the forest, or 0. Detectors are
    numbered in the order of time, so the edges that the faults in one part of a circuit flip get
    numbers close to each other.
    """
    at: dict[int, list[int]] = {}
    for i, e in enumerate(edges):
        for a in e.detectors:
            at.setdefault(a, []).append(i)
    heap = [(e.detectors[0], i) for i, e in enumerate(edges) if len(e.detectors) == 1]
    heapq.heapify(heap)
    seen: set[int] = set()
    adds = [0] * len(edges)
    place = [(max(e.detectors), len(edges)) for e in edges]
    last = 0
    while heap:
        top, i = heapq.heappop(heap)
        for a in edges[i].detectors:
            if a not in seen:
                last = max(last, top)
                adds[i], place[i] = a + 1, (last, len(seen))
                seen.add(a)
                for j in at[a]:
                    if not seen.issuperset(edges[j].detectors):
                        heapq.heappush(heap, (max(edges[j].detectors), j))
    if len(seen) < len(at):
        lost = min(set(at) - seen)
        raise Unsupported(
            f"no boundary can be reached from detector {lost}, so some syndromes have no matching"
        )
    order = sorted(range(len(edges)), key=place.__getitem__)
    return [edges[i] for i in order], [adds[i] for i in order]


def find_strip(graph: list[Edge]) -> Strip:
    """Cut the graph along the observable. Raises :class:`Unsupported` if the observable is not such
    a cut.
    """
    observables = {o for e in graph for o in e.observables}
    if not observables:
        raise Unsupported("no edge of the matching graph flips an observable")
    if len(observables) > 1:
        raise Unsupported("more than one observable")
    parent: dict[int, int] = {a: a for e in graph for a in e.detectors}

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for e in graph:
        if len(e.detectors) == 2:
            parent[root(e.detectors[0])] = root(e.detectors[1])
    roots = {root(e.detectors[0]) for e in graph if e.observables}
    if len(roots) > 1:
        raise Unsupported("the observable crosses more than one component of the matching graph")
    (r,) = roots
    detectors = [a for a in sorted(parent) if root(a) == r]
    number = {a: i for i, a in enumerate(detectors)}
    edges, fresh = _in_order([e for e in graph if e.detectors[0] in number])
    rest, fresh_rest = _in_order([e for e in graph if e.detectors[0] not in number])

    neighbours: list[list[tuple[int, int]]] = [[] for _ in detectors]
    for e in edges:
        if len(e.detectors) == 2:
            a, b = (number[x] for x in e.detectors)
            neighbours[a].append((b, len(e.observables)))
            neighbours[b].append((a, len(e.observables)))
    side = [-1] * len(detectors)
    side[0] = 0
    stack = [0]
    while stack:
        a = stack.pop()
        for b, flips in neighbours[a]:
            if side[b] < 0:
                side[b] = side[a] ^ flips
                stack.append(b)
            elif side[b] != side[a] ^ flips:
                raise Unsupported(
                    "the observable is not a cut between two boundaries of the matching graph"
                )
    n = len(detectors)
    links = []
    for e in edges:
        ends = [number[x] for x in e.detectors]
        if len(ends) == 1:
            ends.append(n + 1 if len(e.observables) ^ side[ends[0]] else n)
        links.append((ends[0], ends[1], e.weight))
    if not {n, n + 1} <= {v for _, v, _ in links}:
        raise Unsupported(
            "the observable does not separate two boundaries: it is a function of the syndrome"
        )
    forest = fresh + fresh_rest
    return Strip(detectors, edges, rest, links, side, forest)


def edge_prices(strip: Strip, program: Program) -> list[Fraction]:
    """Add up the probabilities of all faults behind each edge."""
    detectors, sets = set(strip.detectors), len(program.detectors)
    names = [1 << d if d in detectors else 0 for d in range(sets)] + [1 << sets] * len(
        program.observables
    )
    index = {
        sum(1 << d for d in e.detectors) | (len(e.observables) << sets): i
        for i, e in enumerate(strip.edges)
    }
    total = [Fraction(0)] * len(strip.edges)
    for p, effect in effects(program, names):
        if effect:
            if effect == 1 << sets:
                raise Unsupported("a fault that flips the observable without any detector")
            if effect not in index:
                raise Unsupported("a fault that does not flip a single edge of the matching graph")
            total[index[effect]] += p
    return total


@dataclass
class Pairs:
    """For each node ``h`` the nodes of its neighbourhood that a gap or a run from ``h`` can lead
    to.

    They are the entries ``start[h]`` to ``start[h + 1] - 1`` of the other lists.
    """

    start: np.ndarray
    other: np.ndarray
    dist: np.ndarray  # distance from h
    rim: np.ndarray  # whether a way that goes on from here may leave the neighbourhood

    def of(self, h: int) -> slice:
        """The entries of the node ``h``."""
        return slice(self.start[h], self.start[h + 1])

    @property
    def owner(self) -> np.ndarray:
        """The node ``h`` of each entry."""
        return np.repeat(np.arange(len(self.start) - 1), np.diff(self.start))


@dataclass
class Certificate:
    """The search for chains on a grid of slacks with the mesh ``step``, and the potentials.

    ``X[h, b]`` is the total price of everything that can follow after a run that ended at ``h``, or
    a gap that was cut there, with the slack in lane ``b``. ``Y[a, b]`` is the same before a run
    from ``a``.
    """

    strip: Strip
    price: list[Fraction]
    tolerance: int
    radius: int  # neighbours are closer than this
    heaviest: int  # weight of the heaviest edge
    height: np.ndarray  # distance to the closest boundary
    to_far: np.ndarray  # distance to the far side
    gaps: Pairs
    runs: Pairs  # also with the far side as an end
    # for each entry of runs, the price of all ways to go there
    walks: np.ndarray = field(default_factory=lambda: np.zeros(0))
    price_bits: int = 0  # prices are stored as multiples of 2^-price_bits, rounded up
    potential_bits: int = 0
    step: int = 0
    # steps lost on each gap, rounded down
    gap_units: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # steps saved by each run, rounded up
    gain_units: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # how far the slack may drop below zero
    dip: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # how much slack is worth keeping
    cap: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # from this lane on the far side can be reached
    close: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # from this lane on X is one
    stop: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    lanes: int = 0
    X: np.ndarray = field(default_factory=lambda: np.zeros(0))
    Y: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def zero(self) -> int:
        """The lane for slack 0."""
        return int(self.dip.max())

    @property
    def bound(self) -> float:
        """The upper bound of the logical error rate, as a floating-point number."""
        return float(self.X[self.strip.near, self.zero])


def _ways(strip: Strip, price: list[Fraction]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The single steps of a run as lists of beginnings, ends and prices. Runs do not leave far and
    do not enter near.
    """
    steps = [
        (a, b, float(q))
        for (u, v, _), q in zip(strip.links, price)
        for a, b in ((u, v), (v, u))
        if a != strip.far and b != strip.near
    ]
    a, b, q = zip(*steps)
    return np.array(a), np.array(b), np.array(q)


def _neighbourhoods(
    strip: Strip, price: list[Fraction], radius: float, tolerance: int
) -> Certificate:
    n, far, near = strip.n, strip.far, strip.near
    heaviest = max(w for _, _, w in strip.links)
    reach = int(radius * heaviest) + 1
    u, v, w = (np.array(x) for x in zip(*strip.links))
    inner = v < n
    ends = np.r_[u[inner], v[inner]], np.r_[v[inner], u[inner]]
    within = csr_array((np.r_[w[inner], w[inner]].astype(float), ends), (n, n))

    def from_side(side: int) -> tuple[np.ndarray, np.ndarray]:
        """The lightest edge from one side of the boundary to each node, and the distances from
        there.
        """
        first = np.full(n, np.inf)
        np.minimum.at(first, u[v == side], w[v == side])
        at = np.isfinite(first).nonzero()[0]
        rows = np.r_[np.repeat(np.arange(n), np.diff(within.indptr)), np.full(len(at), n)]
        graph = csr_array(
            (np.r_[within.data, first[at]], (rows, np.r_[within.indices, at])), (n + 1, n + 1)
        )
        return first, dijkstra(graph, indices=n)[:n]

    last, to_far = from_side(far)
    _, to_near = from_side(near)
    if not (np.isfinite(to_far).all() and np.isfinite(to_near).all()):
        raise Unsupported("the observable does not separate two boundaries")
    across = int((to_near + last).min())
    height, all_the_way = np.zeros(n + 2, np.int64), np.zeros(n + 2, np.int64)
    height[:n] = np.minimum(to_far, to_near)
    all_the_way[:n], all_the_way[near] = to_far, across

    found = []
    for lo in range(0, n, 512):
        block = np.arange(lo, min(n, lo + 512))
        D = dijkstra(within, indices=block, limit=reach - 1)
        h, a = np.isfinite(D).nonzero()
        other = block[h] != a
        found.append((block[h][other], a[other], D[h[other], a[other]]))
    seen = (to_near < reach).nonzero()[0]
    found.append((np.full(len(seen), near), seen, to_near[seen]))

    def pairs(h: np.ndarray, a: np.ndarray, d: np.ndarray) -> Pairs:
        """The entries that were found and some more."""
        h, a, d = (np.concatenate(x) for x in zip(*found, (h, a, d)))
        order = np.lexsort((a, h))
        h, a, d = h[order], a[order], d[order].astype(np.int64)
        return Pairs(
            np.searchsorted(h, np.arange(n + 3)), a, d, (a != far) & (reach - d <= heaviest)
        )

    # the first run can begin at the near side
    gaps = pairs(np.array([near]), np.array([near]), np.array([0.0]))
    seen = (all_the_way < reach).nonzero()[0]
    seen = seen[seen != far]
    runs = pairs(seen, np.full(len(seen), far), all_the_way[seen].astype(float))
    return Certificate(strip, price, tolerance, reach, heaviest, height, all_the_way, gaps, runs)


def _price_runs(c: Certificate, bits: int) -> np.ndarray:
    """The price of all ways that a run can take between two nodes, through any nodes at all.

    Lean stores the prices as multiples of an *ulp*, ``2^-bits``, and rounds up at each node. This
    adds at most one ulp there, and it goes on from there like a run. Returns what each ulp adds to
    the price of a run, for each entry of ``c.runs``.
    """
    n = c.strip.n
    c.price_bits, ulp = bits, 2.0**-bits
    a, b, q = _ways(c.strip, c.price)
    single = csc_array((np.ceil(q / ulp) * ulp, (a, b)), (n + 2, n + 2))
    factors = splu((eye_array(n + 2) - single).tocsc())
    added = factors.solve(np.ones(n + 2), trans="T")
    if added.min() < 0:
        raise TooStrong(
            "the noise is too strong: the prices of the runs do not add up to a finite number"
        )
    owner, runs = c.runs.owner, c.runs
    c.walks = np.zeros(len(owner))
    for lo in range(0, n + 2, 256):
        hi = min(n + 2, lo + 256)
        ahead = factors.solve(np.eye(n + 2, hi - lo, -lo), trans="T")
        part = slice(runs.start[lo], runs.start[hi])
        c.walks[part] = ahead[runs.other[part], owner[part] - lo]
    each: np.ndarray = added[runs.other]
    c.walks = (c.walks + ulp * each) * (1 + 1e-9)  # more than the error of the solver
    return each


def _mesh(c: Certificate, step: int) -> None:
    """The rules of the search with another mesh."""
    c.step = step
    c.dip = (c.height + c.tolerance) // step
    c.cap = -(-c.height // step)
    c.lanes = c.zero + int(c.cap.max()) + 1
    c.close = c.zero - c.dip[c.strip.far] + c.to_far // step
    c.gap_units = c.gaps.dist // step
    c.gain_units = -(
        -np.minimum(c.runs.dist, c.height[c.runs.owner] + c.height[c.runs.other]) // step
    )


@njit(parallel=True, cache=True)
def _add_up(start, other, shift, price, rim, top, low, plain, either, one, out) -> None:
    """Add ``price * row[lane + shift]`` over the neighbours of each node. At a rim node the row is
    ``either``, elsewhere ``plain``. Beyond the lane ``top`` of the neighbour a row goes on with its
    value there. The sums are rounded up to multiples of ``1 / one`` with few digits, unless ``one``
    is zero.
    """
    lanes = out.shape[1]
    for h in prange(len(start) - 1):
        for j in range(start[h], start[h + 1]):
            a, s, q = other[j], shift[j], price[j]
            row = either[a] if rim[j] else plain[a]
            first = max(low[h], -s)
            last = min(lanes, top[a] - s + 1)
            for b in range(first, last):
                out[h, b] += q * row[b + s]
            for b in range(max(first, last), lanes):
                out[h, b] += q * row[top[a]]
        if one:
            for b in range(low[h], lanes):
                x = np.ceil(out[h, b] * (1 + 1e-12) * one)  # more than the errors of the additions
                if x >= 2**_DIGITS:
                    part, power = math.frexp(x)
                    x = math.ldexp(np.ceil(math.ldexp(part, _DIGITS)), power - _DIGITS)
                out[h, b] = x / one


def runs_ahead(c: Certificate, X: np.ndarray, Y: np.ndarray, one: float = 0.0) -> np.ndarray:
    """What the rules give for ``Y``: a run follows, and it ends in the neighbourhood or is cut
    there and goes on.
    """
    out, runs, low = np.zeros_like(X), c.runs, c.zero - c.dip
    _add_up(
        runs.start,
        runs.other,
        c.gain_units,
        c.walks,
        runs.rim,
        c.zero + c.cap,
        low,
        X,
        X + Y,
        one,
        out,
    )
    return out


def gaps_ahead(c: Certificate, X: np.ndarray, Y: np.ndarray, one: float = 0.0) -> np.ndarray:
    """What the rules give for ``X``: a gap follows, and the next run begins in the neighbourhood,
    or the gap is cut there.
    """
    out, gaps, low = np.zeros_like(X), c.gaps, c.zero - c.dip
    _add_up(
        gaps.start,
        gaps.other,
        -c.gap_units,
        np.ones(len(gaps.other)),
        gaps.rim,
        c.zero + c.cap,
        low,
        Y,
        X + Y,
        one,
        out,
    )
    return out


def _iterate(c: Certificate, accuracy: float) -> None:
    """Apply the rules until the bound changes by less than ``accuracy``, or with 0 until nothing
    changes at all.

    From potentials that are too large this leads down, and all potentials on the way satisfy the
    inequalities.
    """
    far, one = c.strip.far, 2.0**c.potential_bits if c.potential_bits else 0.0
    lane = np.arange(c.lanes)[None, :]
    done, low = lane >= c.close[:, None], lane < (c.zero - c.dip)[:, None]
    value = c.bound
    for sweep in range(1000):
        Y = runs_ahead(c, c.X, c.Y, one)
        Y[low], Y[far] = 0, 0
        X = gaps_ahead(c, c.X, Y, one)
        X = np.where(done | (X > 1), 1.0, X)
        X[low], X[far] = 0, 1
        same = not accuracy and np.array_equal(X, c.X) and np.array_equal(Y, c.Y)
        c.X, c.Y, before, value = X, Y, value, float(X[c.strip.near, c.zero])
        if value >= 1:
            raise TooStrong(
                "the noise is too strong, or the resolution too low: the bound would not be below one"
            )
        # a change needs some sweeps to travel from the far side to the near one
        if same or sweep >= 5 and abs(value - before) < accuracy * value:
            break


def _refine(c: Certificate, step: int) -> None:
    """Go on with half the mesh. Slack b on the fine mesh counts as ceil(b / 2) on the coarse one,
    so the potentials keep satisfying the inequalities: a finer mesh rounds less in favour of the
    chain.
    """
    zero, lanes, X, Y = c.zero, c.lanes, c.X, c.Y
    _mesh(c, step)
    lane = np.clip(-(-(np.arange(c.lanes) - c.zero) // 2) + zero, 0, lanes - 1)
    low = np.arange(c.lanes)[None, :] < (c.zero - c.dip)[:, None]
    c.X, c.Y = np.where(low, 0, X[:, lane]), np.where(low, 0, Y[:, lane])


def _growth(c: Certificate, first: np.ndarray | float, second: np.ndarray | float) -> float:
    """How much the bound grows if ``first`` is added to X and ``second`` to Y whenever they are
    computed.
    """
    lane = np.arange(c.lanes)[None, :]
    done, low = lane >= c.close[:, None], lane < (c.zero - c.dip)[:, None]
    X, Y, value = np.zeros_like(c.X), np.zeros_like(c.X), 0.0
    for sweep in range(1000):
        Y = np.where(low, 0, runs_ahead(c, X, Y) + second)
        X = np.where(low | done, 0, gaps_ahead(c, X, Y) + first)
        before, value = value, float(X[c.strip.near, c.zero])
        if sweep >= 5 and value < 1.01 * before:
            break
    return value


def _descend(c: Certificate, steps: list[int], accurate: bool) -> None:
    """Find the potentials, on the coarsest mesh from below, and from there on finer and finer ones
    from above.

    So most of the work is done where a sweep is cheap. Without ``accurate`` this ends as soon as
    the size of the bound is clear.
    """
    steps = list(steps)
    while True:
        _mesh(c, steps.pop())
        c.X = (np.arange(c.lanes)[None, :] >= c.close[:, None]).astype(float)
        c.Y = np.zeros_like(c.X)
        try:
            _iterate(c, 0 if accurate else 1e-2)
            break
        except Unsupported:  # a finer mesh may still give a bound below one
            if not steps:
                raise
    while steps:
        value, coarse = c.bound, (c.step, c.X, c.Y)
        _refine(c, steps.pop())
        _iterate(c, (1e-3 if steps else 2e-4) if accurate else 1e-2)
        # if the coarse mesh fits the weights, a finer one is no better
        if accurate and c.bound > (1 - _GAIN) * value:
            _mesh(c, coarse[0])
            c.X, c.Y = coarse[1:]
            break
        if not accurate and c.bound > value / 1.5:
            break


def _settle(c: Certificate) -> None:
    """Find out from which lane on each potential is one, and check all inequalities once more."""
    one, zero, far = 2.0**c.potential_bits, c.zero, c.strip.far
    lane = np.arange(c.lanes)[None, :]
    top = (zero + c.cap)[:, None]
    low = lane < (zero - c.dip)[:, None]
    counts = ~low & (lane <= top) & (np.arange(len(c.X)) != far)[:, None]
    for _ in range(20):
        full = (c.X >= 1) & ~low & (lane <= top)
        c.stop = np.minimum(c.close, np.where(full.any(1), full.argmax(1), c.lanes + c.close.max()))
        c.X = np.where(lane >= np.minimum(c.stop, zero + c.cap + 1)[:, None], 1.0, c.X)
        if c.Y.max() > 1:
            raise TooStrong("the noise is too strong: a potential exceeds one")
        X, Y = gaps_ahead(c, c.X, c.Y, one), runs_ahead(c, c.X, c.Y, one)
        small, short = counts & (X > c.X) & (lane < c.stop[:, None]), counts & (Y > c.Y)
        if not small.any() and not short.any():
            return
        c.X, c.Y = np.where(small, X, c.X), np.where(short, Y, c.Y)
    raise Unsupported("the potentials do not settle when they are rounded")


def default_resolution(c: Certificate) -> float:
    """How many steps the heaviest edge is worth. A finer mesh gives a better bound. The time for
    the check grows like the number of pairs, and for fine meshes also like the resolution.
    """
    return min(800.0, 9000 / len(c.runs.other) ** (1 / 3))


def search(
    strip: Strip,
    price: list[Fraction],
    resolution: float | None = None,
    tolerance: int = 0,
    radius: float = RADIUS,
) -> Certificate:
    """Compute the potentials. ``radius`` and ``resolution`` are in units of the weight of the
    heaviest edge.
    """
    if radius <= 1:
        raise ValueError("a neighbourhood must be larger than the heaviest edge")
    c = _neighbourhoods(strip, price, radius, tolerance)
    step = max(1, round(c.heaviest / (resolution or default_resolution(c))))
    steps = [
        step * 2**i for i in range(10) if i == 0 or step * 2**i * _COARSEST <= int(c.height.max())
    ]
    added = _price_runs(c, 60)
    _descend(c, steps, False)
    # Rounding adds up to one unit to each potential, and to the price of a run up to one unit at
    # each node on the way.
    c.potential_bits = math.ceil(math.log2(_growth(c, 1, 1) / c.bound)) + _ROOM
    exact, c.walks = c.walks, added
    more = runs_ahead(c, c.X, c.Y)
    c.walks = exact
    _price_runs(c, max(_DIGITS, math.ceil(math.log2(_growth(c, 0, more) / c.bound)) + _ROOM))
    _descend(c, steps, True)
    _settle(c)
    return c


@dataclass
class Thresholds:
    """How much slack a chain needs if only a few more faults are allowed. Lanes are shifted by
    ``shift``.
    """

    shift: int
    after: list[np.ndarray]  # after[k][h]: after a run that ended at h, if at most k faults follow
    before: list[np.ndarray]  # before[k][a]: before a run from a
    # the same for as many faults as are enough to reach the far side
    across: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def faults(self) -> int:
        """No chain has fewer."""
        return len(self.after)


def _fewest(c: Certificate, limit: int) -> np.ndarray:
    """The least number of faults on a run, for each entry of ``c.runs``, or ``limit + 1`` if it is
    larger than ``limit``.
    """
    n, runs, owner = c.strip.n, c.runs, c.runs.owner
    a, b, _ = _ways(c.strip, c.price)
    graph = csr_array((np.ones(len(a)), (a, b)), (n + 2, n + 2))
    out = np.zeros(len(owner), np.int64)
    for lo in range(0, n + 2, 512):
        hi = min(n + 2, lo + 512)
        D = dijkstra(graph, indices=np.arange(lo, hi), unweighted=True, limit=limit)
        part = slice(runs.start[lo], runs.start[hi])
        out[part] = np.minimum(D[owner[part] - lo, runs.other[part]], limit + 1)
    return out


def thresholds(c: Certificate, limit: int = 60, strict: bool = False) -> Thresholds:
    """Count the faults that a chain needs.

    The recursion runs over the number ``k`` of faults that are still allowed. It ends when ``k``
    faults are enough to cross from the near side to the far side. Lean allows a cut at each node,
    because this makes the check cheaper. ``strict`` allows it only on the rim, where the search for
    chains needs it.
    """
    n, near = c.strip.n, c.strip.near
    shift = int(c.gain_units.max())
    zero = c.zero + shift
    most = c.lanes + 2 * shift
    cap = zero + c.cap
    gaps, runs, owner = c.gaps, c.runs, c.runs.owner
    steps = _fewest(c, limit)
    out = Thresholds(shift, [], [])
    after_: np.ndarray = np.zeros((0, n + 2), np.int64)
    before_: np.ndarray = np.zeros((0, n + 2), np.int64)

    def kept(x: np.ndarray) -> np.ndarray:
        """No slack above the cap is kept, so a higher threshold cannot be reached."""
        return np.where(x > cap, most, x)

    for k in range(limit):
        before = np.full(n + 2, c.lanes + shift)
        few = (steps <= k).nonzero()[0]
        if len(few):
            left, end = k - steps[few], runs.other[few]
            may_cut = runs.rim[few] if strict else end != c.strip.far
            need = np.where(
                may_cut, np.minimum(after_[left, end], before_[left, end]), after_[left, end]
            )
            np.minimum.at(before, owner[few], need - c.gain_units[few])
        after = np.minimum(c.stop + shift, most)
        run = kept(before)
        while True:
            new = after.copy()
            cut = np.where(gaps.rim | (not strict), kept(after)[gaps.other], most)
            np.minimum.at(new, gaps.owner, c.gap_units + np.minimum(run[gaps.other], cut))
            if (new == after).all():
                break
            after = new
        if after[near] <= zero or min(before.min(), after.min()) < 0:
            out.across = after, before
            break
        out.after.append(after)
        out.before.append(before)
        after_ = np.vstack([after_, kept(after)])
        before_ = np.vstack([before_, run])
    return out


def _digits(x: np.ndarray) -> str:
    """A row of numbers with a few digits each, as one hexadecimal number. A number takes 24 bits:
    16 digits and a power of two.
    """
    part, power = np.frexp(x)
    small = x < 2**_DIGITS
    part = np.where(small, x, np.ldexp(part, _DIGITS)).astype(np.int64)
    power = np.where(small, 0, power - _DIGITS).astype(np.int64)
    return "".join(f"{v:06x}" for v in ((power << _DIGITS) | part)[::-1].tolist()) or "0"


def tables_megabytes(text: str) -> float:
    """The size of the tables that Lean makes from a certificate file: for each node, numbers with a
    lane for every node.
    """
    lines = text.split("\n", 400000)
    i = 3
    for _ in range(2):
        i += 1 + int(lines[i], 16)
    n, _, _, _, _, _, _, distance_bits, run_bits, _, width, _, lanes, shift = (
        int(x, 16) for x in lines[i + 3].split()
    )
    return (n + 2) * ((n + 2) * (4 * distance_bits + run_bits) + 3 * (lanes + shift) * width) / 8e6


def certificate_text(c: Certificate) -> str:
    """The certificate as a file for ``circuit_certificate``. All numbers are hexadecimal."""
    strip, n, zero = c.strip, c.strip.n, c.zero
    lines: list[str] = ["chain 4"]

    def put(*values) -> None:
        lines.append(" ".join(f"{int(x):x}" for x in values))

    # denominator and number of mechanisms of a detector error model: here the circuit replaces them
    put(1)
    put(0)
    for edges in (strip.edges, strip.rest):
        put(len(edges))
        for e in edges:
            put(e.weight, sum(1 << o for o in e.observables), *e.detectors)
    put(sum(1 << d for d in strip.detectors), sum(s << i for i, s in enumerate(strip.side)))
    put()
    put(*strip.forest)
    # the widths of the lanes: they must not overflow
    limits = thresholds(c)
    most = int(max(np.diff(c.gaps.start).max(), np.diff(c.runs.start).max())) + 2
    degree = max(len(a) for a in strip.ends())
    distance_bits = ((2 * c.lanes + limits.shift) * c.step + 2 * c.radius).bit_length() + 1
    run_bits = ((degree + 1) << (2 * c.price_bits + 2)).bit_length() + 1
    width = (most << (c.potential_bits + c.price_bits + 3)).bit_length() + 1
    put(
        n,
        len(strip.links),
        c.step,
        c.tolerance,
        c.price_bits,
        c.heaviest,
        c.radius,
        distance_bits,
        run_bits,
    )
    last = (c.potential_bits, width, zero, c.lanes, limits.shift)
    lines[-1] += "".join(f" {x:x}" for x in last)
    for (u, v, w), q in zip(strip.links, c.price):
        put(u, v, w, math.ceil(q * 2**c.price_bits))
    for a in range(n + 2):
        put(strip.detectors[a] if a < n else 0, c.height[a], c.to_far[a], c.stop[a])
    one = 2.0**c.potential_bits
    for a in range(n + 2):
        row = slice(zero - int(c.dip[a]), zero + int(c.cap[a]) + 1)
        lines.append(_digits(c.X[a, row] * one) + " " + _digits(c.Y[a, row] * one))
    if limits.faults:
        put(limits.faults)
        for after, before in zip(limits.after, limits.before):
            put(*after)
            put(*before)
    return "\n".join(lines) + "\n"
