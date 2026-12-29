"""The table of chains behind the upper end for ``matching``.

If a matching decoder answers something else than the errors did, the errors contain the pieces of a chain that crosses the
graph from one boundary to the other, and the gaps between the pieces cost no more than the pieces save. Often they contain
many such chains, and it is enough to count one of them: this module counts the chain with the fewest
faults, and among those the one with the shortest gaps. No part of this chain can be improved: without one of its faults, or with one of them turned round, it would be
longer. So the search may pass over all chains of which a part can be improved, and few are left.

To notice this the search needs a little memory. After a run it is in one of a few *classes*, and a
class says to which nodes no gap leads. Before a run it is in one of a few *groups*, which say where
the gap came from, and which single faults may follow. Runs of more than one fault carry no memory.

The search is local: a node sees only the nodes within a radius of a few edges, and a gap that leads further is cut at a node
on the *rim* of this neighbourhood. So the work grows with the number of nodes and not with the number of pairs.

This module chooses the classes and the groups and computes the potentials. Lean checks the result,
so an error in this file cannot lead to a wrong theorem, only to a rejected one.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from numba import njit, prange
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from ._model import TooStrong, Unsupported
from ._strip import Strip

_DIGITS = 16  # bits of a potential in the file; the rest is rounded up
# rounding the prices, and rounding the potentials, may each add 2^-_ROOM times the bound
_ROOM = 11
_SPARE = 12  # bits of a potential before the point: more would mean that the search diverges
_PLAIN = 40  # steps for the heaviest edge in the search without memory, which finds the classes
_FAR = 1 << 40  # stands for a distance that is not in the tables


RADIUS = 3.0  # a node sees the nodes within so many times the weight of the heaviest edge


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
class _Near:
    """What the nodes see within a radius."""

    radius: int  # neighbours are closer than this
    heaviest: int  # weight of the heaviest edge
    height: np.ndarray  # distance to the closest boundary
    to_far: np.ndarray  # distance to the far side
    gaps: Pairs


def _neighbourhoods(strip: Strip, radius: float) -> _Near:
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
    return _Near(reach, heaviest, height, all_the_way, gaps)


@dataclass
class Links:
    """The single faults that a run can take, in the order of the nodes where they begin.

    Those from node ``a`` are ``start[a]`` to ``start[a + 1] - 1``.
    """

    start: np.ndarray
    begin: np.ndarray
    end: np.ndarray
    link: np.ndarray  # number of the link
    price: np.ndarray
    forward: np.ndarray  # whether the fault begins at the first node of its link


@dataclass
class Walks:
    """The walks of two faults or more, up to the largest number in one piece, by their ends."""

    start: np.ndarray
    begin: np.ndarray
    end: np.ndarray
    price: np.ndarray
    last: np.ndarray  # price of those with the largest number of faults


@dataclass
class Fewest:
    """The graph as the search sees it, its memory, and the potentials.

    ``x[at[h] * classes + j * size[h] + b]`` is the total price of everything that can follow after
    a run that ended at ``h`` in class ``j``, with ``b`` units of slack, and ``y`` is the same before
    a run, with a group in place of the class. Here ``size`` is the number of slacks at a node.
    """

    strip: Strip
    price: list[Fraction]
    tolerance: int
    faults: int  # a run is taken in pieces of at most so many faults
    heaviest: int
    radius: int  # distances below this are known
    height: np.ndarray  # distance to the closest boundary
    to_far: np.ndarray  # distance to the far side
    gaps: Pairs  # the gaps; ``rim`` says where a gap may be cut
    distances: Pairs
    links: Links
    walks: Walks
    classes: int = 0
    groups: int = 0
    # how many of them a node has
    classes_at: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    groups_at: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # for each gap, the group in which it arrives
    group: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    # hidden[i, j]: after a run in class j this gap is left out
    hidden: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), bool))
    # follow[r, g]: the class after the fault r from group g, or -1 if it is left out
    follow: np.ndarray = field(default_factory=lambda: np.zeros((0, 0), np.int64))
    step: int = 0
    top: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    close: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    cost: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # of each gap
    save: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))  # of each link
    save_walk: np.ndarray = field(default_factory=lambda: np.zeros(0, np.int64))
    price_bits: int = 0
    potential_bits: int = 0
    load: int = 0  # the largest sum of all prices at one node, in units of the last price bit
    x: np.ndarray = field(default_factory=lambda: np.zeros(0))
    y: np.ndarray = field(default_factory=lambda: np.zeros(0))

    @property
    def at(self) -> np.ndarray:
        """The first slack of each node, if the slacks of all nodes are in one row."""
        return np.concatenate([[0], np.cumsum(self.top + 1)])

    @property
    def bound(self) -> float:
        """The upper bound of the logical error rate, as a floating-point number."""
        near = self.strip.near
        return float(self.x[self.at[near] * self.classes + self.top[near]])

    def after(self, h: int, j: int) -> np.ndarray:
        """The potential after a run that ended at ``h`` in class ``j``."""
        size = int(self.top[h]) + 1
        first = int(self.at[h]) * self.classes + j * size
        return self.x[first : first + size]

    def before(self, a: int, g: int) -> np.ndarray:
        """The potential before a run from ``a`` in group ``g``."""
        size = int(self.top[a]) + 1
        first = int(self.at[a]) * self.groups + g * size
        return self.y[first : first + size]

    def distance(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Distances from the nodes ``a`` to the nodes ``b``, if they are below the radius."""
        n, far, near = self.strip.n, self.strip.far, self.strip.near
        a, b = np.broadcast_arrays(np.asarray(a, np.int64), np.asarray(b, np.int64))
        first, second = np.where(b == near, b, a), np.where(b == near, a, b)
        key, keys = first * (n + 2) + second, self.distances.owner * (n + 2) + self.distances.other
        at = np.minimum(np.searchsorted(keys, key), len(keys) - 1)
        out = np.where(keys[at] == key, self.distances.dist[at], _FAR)
        out = np.where(a == b, 0, out)
        reach = self.to_far[a]
        return np.where((b == far) & (a != far), np.where(reach < self.radius, reach, _FAR), out)


def _up(x: np.ndarray, step: int) -> np.ndarray:
    return -np.floor_divide(-x, step)


# --- the graph -------------------------------------------------------------------------------------


def _links(strip: Strip, price: list[Fraction]) -> Links:
    u, v = (np.array(x, np.int64) for x in list(zip(*strip.links))[:2])
    begin, end = np.stack([u, v], 1).ravel(), np.stack([v, u], 1).ravel()
    here = np.flatnonzero((begin != strip.far) & (end != strip.near))
    here = here[np.argsort(begin[here], kind="stable")]
    q = np.array([float(x) for x in price])
    start = np.searchsorted(begin[here], np.arange(strip.n + 3))
    return Links(start, begin[here], end[here], here >> 1, q[here >> 1], here % 2 == 0)


def _walks(links: Links, n: int, faults: int) -> Walks:
    """A walk that comes back to its beginning counts on the way, but it does not end there."""
    one = csr_array((links.price, (links.begin, links.end)), (n + 2, n + 2))
    level, total = one, csr_array((n + 2, n + 2))
    for _ in range(faults - 1):
        level = level @ one
        total = total + level
    order = total.tolil()
    order.setdiag(0)
    order = order.tocoo()
    sort = np.lexsort((order.col, order.row))
    a, b, price = (
        order.row[sort].astype(np.int64),
        order.col[sort].astype(np.int64),
        order.data[sort],
    )
    last = np.asarray(level.tocsr()[a, b]).ravel()
    return Walks(np.searchsorted(a, np.arange(n + 3)), a, b, price, last)


def _cuts(f: Fewest) -> np.ndarray:
    """A few nodes where a longer gap may be cut: a shortest way to any node outside the
    neighbourhood passes one of them.
    """
    n, gaps, links = f.strip.n, f.gaps, f.links
    out = np.zeros(len(gaps.other), bool)
    for h in range(n + 2):
        here = gaps.of(h)
        xs, away = gaps.other[here], gaps.dist[here]
        if h == n or not len(xs):
            continue
        inside = np.r_[xs, h]
        around = [links.end[links.start[a] : links.start[a + 1]] for a in inside.tolist()]
        ys = np.setdiff1d(np.concatenate(around), np.r_[inside, n])
        if not len(ys):
            continue
        inner = xs < n
        whole = f.distance(np.full(len(ys), h), ys)
        via = f.distance(xs[:, None], ys[None, :]) + away[:, None] <= whole[None, :]
        # not close to the beginning: `levels` relies on it
        via[~inner | (4 * away < f.radius)] = False
        # far away the search has the least slack left, so it is cheaper to cut there
        worth = np.exp(5.0 * away / f.heaviest)
        left = np.ones(len(ys), bool)
        while left.any():
            k = int((via[:, left].sum(1) * worth).argmax())
            assert via[k, left].any()
            out[here.start + k] = True
            left &= ~via[k]
    return out


def _graph(
    strip: Strip, price: list[Fraction], radius: float, tolerance: int, faults: int
) -> Fewest:
    small = _neighbourhoods(strip, radius)
    large = _neighbourhoods(strip, max(radius + 1, faults) + 0.01)
    links = _links(strip, price)
    walks = _walks(links, strip.n, faults)
    f = Fewest(
        strip,
        price,
        tolerance,
        faults,
        small.heaviest,
        large.radius,
        small.height.astype(np.int64),
        small.to_far.astype(np.int64),
        small.gaps,
        large.gaps,
        links,
        walks,
    )
    # the gap from the near side to itself is the beginning of the chain
    f.gaps.rim = _cuts(f)
    return f


def _way(f: Fewest, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """What it costs to join two nodes, directly or through the boundary."""
    return np.minimum(f.distance(a, b), f.height[a] + f.height[b])


def _mesh(f: Fewest, step: int) -> None:
    """The rules of the search if a unit of slack has the weight ``step``."""
    H, gaps, links, walks = f.height, f.gaps, f.links, f.walks
    f.step = step
    f.top = _up(2 * H + f.tolerance, step)
    f.close = _up(f.to_far + H, step)
    f.close[f.strip.far] = 0
    f.cost = np.maximum(gaps.dist + H[gaps.owner] - H[gaps.other], 0) // step
    for end, begin in ((links.end, links.begin), (walks.end, walks.begin)):
        save = _up(_way(f, begin, end) + H[end] - H[begin], step)
        if end is links.end:
            f.save = save
        else:
            f.save_walk = save


# --- the search without memory, which shows where most of the price is -------------------------------


@njit(cache=True)
def _plain_up(
    X, Y, gaps, gap_to, cost, cut, start, end, q, save, wstart, wend, wq, wl, wsave, top, close, far
):
    """One round: X after a run, Y before a run."""
    for a in range(len(top)):
        if a == far:
            continue
        size = top[a] + 1
        row = np.zeros(size)
        for i in range(start[a], start[a + 1]):
            c = end[i]
            for b in range(size):
                row[b] += q[i] * X[c, min(b + save[i], top[c])]
        for i in range(wstart[a], wstart[a + 1]):
            c = wend[i]
            for b in range(size):
                s = min(b + wsave[i], top[c])
                row[b] += wq[i] * X[c, s] + wl[i] * Y[c, s]
        Y[a, :size] = row
        row = np.zeros(size)
        for i in range(gaps[a], gaps[a + 1]):
            x = gap_to[i]
            for b in range(cost[i], size):
                s = min(b - cost[i], top[x])
                row[b] += Y[x, s] + (X[x, s] if cut[i] else 0.0)
        row[close[a] :] = 1
        X[a, :size] = row


@njit(cache=True)
def _plain_down(
    F,
    X,
    Y,
    gaps,
    gap_to,
    cost,
    cut,
    start,
    end,
    q,
    save,
    wstart,
    wend,
    wq,
    wl,
    wsave,
    top,
    close,
    near,
    far,
):
    """One round of the price that arrives: ``F`` after a run, the result before a run, and the part that every gap carries."""
    G, F2, flow = np.zeros_like(F), np.zeros_like(F), np.zeros(len(gap_to))
    F2[near, top[near]] = 1
    for h in range(len(top)):
        if h == far:
            continue
        for i in range(gaps[h], gaps[h + 1]):
            x = gap_to[i]
            for b in range(cost[i], min(top[h] + 1, close[h])):
                if F[h, b]:
                    s = min(b - cost[i], top[x])
                    G[x, s] += F[h, b]
                    flow[i] += F[h, b] * Y[x, s]
                    if cut[i]:
                        F2[x, s] += F[h, b]
    for a in range(len(top)):
        for i in range(start[a], start[a + 1]):
            c = end[i]
            for b in range(top[a] + 1):
                if G[a, b]:
                    F2[c, min(b + save[i], top[c])] += q[i] * G[a, b]
        for i in range(wstart[a], wstart[a + 1]):
            c = wend[i]
            for b in range(top[a] + 1):
                if G[a, b]:
                    s = min(b + wsave[i], top[c])
                    F2[c, s] += wq[i] * G[a, b]
                    G[c, s] += wl[i] * G[a, b]
    return F2, G, flow


@njit(cache=True)
def _plain_pairs(F, X, gaps, gap_to, cost, start, end, q, save, top, close, far, width):
    """For each gap, the price of the chains that take it and then each of the single faults that follow."""
    out = np.zeros((len(gap_to), width))
    for h in range(len(top)):
        if h == far:
            continue
        for i in range(gaps[h], gaps[h + 1]):
            x = gap_to[i]
            for r in range(start[x], start[x + 1]):
                c = end[r]
                for b in range(cost[i], min(top[h] + 1, close[h])):
                    if F[h, b]:
                        s = min(b - cost[i], top[x])
                        out[i, r - start[x]] += F[h, b] * q[r] * X[c, min(s + save[r], top[c])]
    return out


@njit(cache=True)
def _plain_rise(G, X, Y, start, end, save, wstart, wend, wl, wsave, top):
    """What the bound grows by if the prices of all faults and walks grow by one."""
    total = 0.0
    for a in range(len(top)):
        for b in range(top[a] + 1):
            if G[a, b]:
                for i in range(start[a], start[a + 1]):
                    total += G[a, b] * X[end[i], min(b + save[i], top[end[i]])]
                for i in range(wstart[a], wstart[a + 1]):
                    s = min(b + wsave[i], top[wend[i]])
                    total += G[a, b] * (X[wend[i], s] + (Y[wend[i], s] if wl[i] else 0.0))
    return total


@dataclass
class Plain:
    """The search without memory."""

    value: float
    gap: np.ndarray  # price of the chains with each gap
    pair: np.ndarray  # and of those with each single fault after it
    visits: float  # how often a chain is at a node, on average
    prices: float  # what the bound grows by if all prices grow by one


def _plain(f: Fewest) -> Plain:
    far, near, n = f.strip.far, f.strip.near, f.strip.n
    X = np.zeros((n + 2, int(f.top.max()) + 1))
    X[far] = 1
    Y = np.zeros_like(X)
    gaps = f.gaps.start, f.gaps.other, f.cost, f.gaps.rim
    links = f.links.start, f.links.end, f.links.price, f.save
    walks = f.walks.start, f.walks.end, f.walks.price, f.walks.last, f.save_walk
    value = 0.0
    for sweep in range(500):
        _plain_up(X, Y, *gaps, *links, *walks, f.top, f.close, far)
        before, value = value, float(X[near, f.top[near]])
        if value > 1 or np.max(X) > 2**_SPARE:
            raise TooStrong(
                "the noise is too strong, or the resolution too low: the bound would not be below one"
            )
        if sweep > 5 and abs(value - before) < 1e-3 * value:
            break
    F, total = np.zeros_like(X), 0.0
    for sweep in range(500):
        F, G, flow = _plain_down(F, X, Y, *gaps, *links, *walks, f.top, f.close, near, far)
        before, total = total, float(flow.sum())
        if sweep > 5 and abs(total - before) < 1e-3 * total:
            break
    width = int(np.diff(f.links.start).max())
    pair = _plain_pairs(F, X, *gaps[:3], *links, f.top, f.close, far, width)
    others = f.walks.start, f.walks.end, f.walks.last, f.save_walk
    rise = _plain_rise(G, X, Y, f.links.start, f.links.end, f.save, *others, f.top)
    return Plain(value, flow, pair, float(F.sum() + G.sum()), rise)


# --- memory ------------------------------------------------------------------------------------------


@njit(cache=True)
def _merge(E, A, weight, cost, most, group):
    """Join the rows of ``E`` and ``A`` to at most ``most`` groups with little loss.

    ``E[i, r]`` says that the fault ``r`` can be left out after gap ``i``, and ``A[i, r]`` that it
    may be followed by the larger class; a group can do only what all its members can do. The price
    of the chains with fault ``r`` in these cases, and in the third case, is ``cost[r]``.
    """
    n, faults = E.shape
    alive = np.ones(n, np.bool_)
    e, a, w = E.copy(), A.copy(), weight.copy()
    for i in range(n):
        group[i] = i

    def value(e_, a_):
        v = 0.0
        for r in range(faults):
            v += cost[r, 0] if e_[r] else cost[r, 1] if a_[r] else cost[r, 2]
        return v

    worth = np.array([value(e[i], a[i]) for i in range(n)])

    def loss(i, j):
        return (
            (w[i] + w[j]) * value(e[i] & e[j], (e[i] | a[i]) & (e[j] | a[j]))
            - w[i] * worth[i]
            - w[j] * worth[j]
        )

    pair = np.full((n, n), np.inf)
    for i in range(n):
        for j in range(i):
            pair[i, j] = loss(i, j)
    for _ in range(n - most):
        best, k, l = np.inf, -1, -1
        for i in range(n):
            if alive[i]:
                for j in range(i):
                    if alive[j] and pair[i, j] < best:
                        best, k, l = pair[i, j], i, j
        a[l] = (e[k] | a[k]) & (e[l] | a[l])
        e[l] &= e[k]
        w[l] += w[k]
        worth[l] = value(e[l], a[l])
        alive[k] = False
        for i in range(n):
            if group[i] == k:
                group[i] = l
            if alive[i] and i != l:
                pair[max(i, l), min(i, l)] = loss(i, l)


def _remember(f: Fewest, plain: Plain, classes: int, groups: int) -> None:
    """Choose the classes and the groups. Class 0 hides nothing, and group 0 knows nothing."""
    gaps, links, H, n = f.gaps, f.links, f.height, f.strip.n
    far, near = f.strip.far, f.strip.near
    f.classes, f.groups = classes, groups
    f.classes_at, f.groups_at = np.ones(n + 2, np.int64), np.ones(n + 2, np.int64)
    f.group = np.zeros(len(gaps.other), np.int64)
    f.hidden = np.zeros((len(gaps.other), classes), bool)
    f.follow = np.zeros((len(links.end), groups), np.int64)
    way = _way(f, links.begin, links.end)
    owner, arrive = gaps.owner, np.argsort(gaps.other, kind="stable")
    first = np.searchsorted(gaps.other[arrive], np.arange(n + 3))
    into = np.argsort(links.end, kind="stable")
    enter = np.searchsorted(links.end[into], np.arange(n + 3))

    # For each fault from a to c: which gaps to a allow to leave it out, and which allow to turn it round.
    drop: list[np.ndarray] = []
    turn: list[np.ndarray] = []
    total = np.zeros((len(links.end), 3))
    for r, (a, c) in enumerate(zip(links.begin.tolist(), links.end.tolist())):
        here = arrive[first[a] : first[a + 1]]
        h, old = owner[here], gaps.dist[here]
        new = f.distance(h, np.full(len(h), c))
        E = new + way[r] <= old
        A = (new < _FAR) & (new + H[a] <= old + H[c])
        if a == near or c == far:
            A[:] = False
        if a == near:
            E[:] = False
        A |= E
        drop.append(E)
        turn.append(A)
        x = plain.pair[here, r - links.start[a]]
        total[r] = x[E].sum(), x[A & ~E].sum(), x[~A].sum()

    # What each class after a fault may hide: nodes that are closer without it, or also when it is turned round.
    lost = np.ones((len(links.end), 2))
    both = np.zeros((len(links.end), 2), np.int64)
    for c in range(n):
        rs = into[enter[c] : enter[c + 1]]
        row = gaps.of(c)
        v, old = gaps.other[row], gaps.dist[row]
        if not len(rs):
            continue
        weight = plain.gap[row] + 1e-300
        weight = weight / weight.sum()
        sets = []
        for r in rs.tolist():
            a = int(links.begin[r])
            new = f.distance(np.full(len(v), a), v)
            alone = new + way[r] <= old
            if a == near:
                sets += [alone, alone]
                continue
            back = new + H[c] + (1 if links.forward[r] else 0) <= old + H[a]
            sets += [alone | (back & (new < _FAR)), alone]
        table = np.array(sets)
        worth = total[rs][:, 1:].ravel() + 1e-300
        meets = [table] + [table[i][None] & table[i + 1 :] for i in range(len(table))]
        choice = np.unique(np.concatenate(meets), axis=0)
        inside = (choice.astype(np.float32) @ (~table).T.astype(np.float32)) == 0
        gain = (choice @ weight)[:, None] * inside * worth[None, :]
        best, chosen = np.zeros(len(table)), [np.zeros(len(v), bool)]
        for _ in range(classes - 1):
            value = np.maximum(gain, best).sum(1)
            k = int(value.argmax())
            if value[k] <= best.sum() * (1 + 1e-12):
                break
            chosen.append(choice[k])
            best = np.maximum(best, gain[k])
        hidden = np.array(chosen)
        f.hidden[row, : len(hidden)] = hidden.T
        f.classes_at[c] = len(hidden)
        size = hidden @ weight
        fits = ~(hidden[:, None, :] & ~table[None, :, :]).any(2)
        pick = np.where(fits, size[:, None], -1.0).argmax(0)
        both[rs] = pick.reshape(-1, 2)
        lost[rs] = 1 - size[pick].reshape(-1, 2)

    # Gaps that allow the same are in one group; groups are joined until they are few.
    f.follow[:] = both[:, 1:2]
    for a in range(n):
        rs = np.arange(links.start[a], links.start[a + 1])
        here = arrive[first[a] : first[a + 1]]
        if groups == 1 or not len(rs) or not len(here):
            continue
        code = np.concatenate([np.array([drop[r] for r in rs]), np.array([turn[r] for r in rs])]).T
        rows, which = np.unique(code, axis=0, return_inverse=True)
        which = which.ravel()
        weight = np.bincount(which, plain.gap[here], len(rows)) + 1e-300
        share = total[rs].sum(1)
        share = share / (share.sum() or 1)
        cost = np.stack([np.zeros(len(rs)), lost[rs, 0], lost[rs, 1]], 1) * share[:, None]
        cost += 1e-9 * np.arange(3)
        group = np.zeros(len(rows), np.int64)
        k = len(rs)
        _merge(rows[:, :k].copy(), rows[:, k:].copy(), weight, cost, groups - 1, group)
        for g, name in enumerate(np.unique(group), 1):
            mine = group == name
            e, t = rows[mine][:, :k].all(0), rows[mine][:, k:].all(0)
            f.follow[rs, g] = np.where(e, -1, np.where(t, both[rs, 0], both[rs, 1]))
            f.group[here[mine[which]]] = g
            f.groups_at[a] = g + 1


# --- potentials --------------------------------------------------------------------------------------


@njit(parallel=True, cache=True)
def _sweep(
    x,
    y,
    at,
    J,
    S,
    gaps,
    gap_to,
    cost,
    cut,
    group,
    hidden,
    start,
    end,
    q,
    follow,
    save,
    wstart,
    wend,
    wq,
    wl,
    wsave,
    top,
    close,
    far,
    one,
):
    """Apply the rules once at all nodes. The sums are rounded up to multiples of ``1 / one`` with few digits. Returns the number
    of nodes where something has changed.
    """
    changed = np.zeros(len(top), np.int64)

    def few(v):
        v = np.ceil(v * (1 + 1e-12) * one)  # more than the errors of the additions
        if v >= 2.0**_DIGITS:
            part, power = math.frexp(v)
            v = math.ldexp(np.ceil(math.ldexp(part, _DIGITS)), power - _DIGITS)
        return v / one

    for a in prange(len(top)):
        if a == far:
            continue
        size = top[a] + 1
        long = np.zeros(size)
        for i in range(wstart[a], wstart[a + 1]):
            c, u = wend[i], wsave[i]
            X, Y, last = at[c] * J, at[c] * S, top[c]
            for b in range(size):
                s = min(b + u, last)
                long[b] += wq[i] * x[X + s] + wl[i] * y[Y + s]
        for g in range(S):
            row = long.copy()
            for i in range(start[a], start[a + 1]):
                j = follow[i, g]
                if j < 0:
                    continue
                c, u = end[i], save[i]
                last = top[c]
                X = at[c] * J + j * (last + 1)
                for b in range(size):
                    row[b] += q[i] * x[X + min(b + u, last)]
            Y = at[a] * S + g * size
            for b in range(size):
                v = few(row[b])
                if v != y[Y + b]:
                    y[Y + b] = v
                    changed[a] = 1
        for j in range(J):
            row = np.zeros(size)
            for i in range(gaps[a], gaps[a + 1]):
                if hidden[i, j]:
                    continue
                c, u = gap_to[i], cost[i]
                last = top[c]
                X, Y = at[c] * J, at[c] * S + group[i] * (last + 1)
                for b in range(u, size):
                    s = min(b - u, last)
                    row[b] += y[Y + s] + (x[X + s] if cut[i] else 0.0)
            X = at[a] * J + j * size
            for b in range(size):
                v = 1.0 if b >= close[a] else few(row[b])
                if v != x[X + b]:
                    x[X + b] = v
                    changed[a] = 1
    return changed.sum()


def _rounded(f: Fewest) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The prices of the single faults and of the walks, as whole numbers of ``2**-price_bits``.

    Lean computes the prices of the walks from those of the single faults, and rounds up after each
    fault. Here it is done in the same way. A margin for the rounding would have to grow with the
    boundary: the prices of all faults that begin there can add up to more than one.
    """
    links, walks, one = f.links, f.walks, 2.0**f.price_bits
    size = f.strip.n + 2, f.strip.n + 2
    q = np.array([float(math.ceil(x * 2**f.price_bits)) for x in f.price])[links.link]
    first = csr_array((q, (links.begin, links.end)), size)
    level, total = first, csr_array(size)
    for _ in range(f.faults - 1):
        level = first @ level
        level.data = np.ceil(level.data / one * (1 + 1e-12))  # more than the errors of the sums
        total = total + level
    many, last = (np.asarray(x[walks.begin, walks.end]).ravel() for x in (total, level))
    return q, many, last


def _solve(f: Fewest, plain: Plain) -> None:
    """The least potentials that satisfy the rounded rules."""
    far, near = f.strip.far, f.strip.near
    f.potential_bits = math.ceil(math.log2(plain.visits / plain.value)) + _ROOM
    f.price_bits = max(_DIGITS, math.ceil(math.log2(plain.prices / plain.value)) + _ROOM)
    q, wq, wl = _rounded(f)
    nodes = f.strip.n + 2
    loads = np.bincount(f.links.begin, q, nodes) + np.bincount(f.walks.begin, wq + wl, nodes)
    # no chain leaves the far side, but Lean adds up its links as well
    loads[far] = q[f.links.end == far].sum()
    f.load = math.ceil(np.max(loads))
    q, wq, wl = (x * 2.0**-f.price_bits for x in (q, wq, wl))
    at = f.at
    f.x, f.y = np.zeros(at[-1] * f.classes), np.zeros(at[-1] * f.groups)
    f.x[at[far] * f.classes : at[far + 1] * f.classes] = 1
    for _ in range(2000):
        changed = _sweep(
            f.x,
            f.y,
            at,
            f.classes,
            f.groups,
            f.gaps.start,
            f.gaps.other,
            f.cost,
            f.gaps.rim,
            f.group,
            f.hidden,
            f.links.start,
            f.links.end,
            q,
            f.follow,
            f.save,
            f.walks.start,
            f.walks.end,
            wq,
            wl,
            f.save_walk,
            f.top,
            f.close,
            far,
            2.0**f.potential_bits,
        )
        if f.x[at[near] * f.classes + f.top[near]] > 1 or f.x.max() > 2**_SPARE:
            raise TooStrong(
                "the noise is too strong, or the resolution too low: the bound would not be below one"
            )
        if not changed:
            return
    raise TooStrong("the potentials do not settle when they are rounded")


def search(
    strip: Strip,
    price: list[Fraction],
    resolution: float | None = None,
    tolerance: int = 0,
    classes: int | None = None,
    groups: int | None = None,
    faults: int = 4,
    radius: float = RADIUS,
) -> Fewest:
    """Compute the potentials. ``radius`` and ``resolution`` are in units of the weight of the
    heaviest edge. A finer mesh, and more classes and groups (up to 16), give a better bound; the
    time for the check grows with all of them and with the number of gaps. Without a ``resolution``
    the mesh is as fine as :func:`levels` needs to find how many faults a failure takes, if this is
    at most twice as fine as it would be otherwise.
    """
    f = _graph(strip, price, radius, tolerance, faults)
    many = len(f.gaps.other)
    if resolution is None:
        usual = min(600.0, 10000 / many ** (1 / 3))
        enough = _count(f, 20000)
        tries = (usual * x for x in (1, 1.25, 1.5, 2))
        resolution = next((x for x in tries if _count(f, x) >= enough), usual)
    memory = 16 if many < 10_000 else 12 if many < 60_000 else 8
    classes, groups = classes or memory, groups or memory
    _mesh(f, max(1, round(f.heaviest / _PLAIN)))
    plain = _plain(f)
    _remember(f, plain, classes, groups)
    _mesh(f, max(1, round(f.heaviest / resolution)))
    _solve(f, plain)
    return f


# --- how many faults a failure needs -----------------------------------------------------------------


def _count(f: Fewest, resolution: float) -> int:
    """How many faults a failure needs, as far as a mesh of this resolution shows it."""
    _mesh(f, max(1, round(f.heaviest / resolution)))
    return len(levels(f)[1])


def levels(f: Fewest, limit: int = 60) -> tuple[int, np.ndarray]:
    """Entry ``[k, a]`` is the least cost of a chain from ``a`` to the far side with at most ``k``
    faults, for so many ``k`` that the chains from the near side cannot fail. An edge without a fault
    costs its weight and a fault saves its weight. Lean checks these numbers link by link.

    They are multiplied by the first result, ``c``. For an edge without a fault the factor is
    ``c - 1``, which leaves room for the rounding in the search.
    """
    n, far, near = f.strip.n, f.strip.far, f.strip.near
    links, c = f.links, f.radius // (4 * f.step)
    weight = np.array([w for *_, w in f.strip.links], np.int64)[links.link]
    out: list[np.ndarray] = []
    most = np.iinfo(np.int64).max // 4
    begin = np.full(n + 2, most)
    begin[far] = 0
    while c and len(out) < limit:
        # one more node, which is joined to all others by what the chains have cost there
        known, low = np.flatnonzero(begin < most), int(begin.min())
        rows = np.r_[links.end, np.full(len(known), n + 2)]
        graph = csr_array(
            (np.r_[(c - 1) * weight, begin[known] - low + 1], (rows, np.r_[links.begin, known])),
            (n + 3, n + 3),
        )
        level = dijkstra(graph, indices=n + 2)[: n + 2]
        if not np.isfinite(level).all():
            break
        level = np.rint(level).astype(np.int64) + low - 1
        if level[near] < c * (f.tolerance + (2 * len(out) + 1) * f.step):
            break
        out.append(level)
        begin = np.full(n + 2, most)
        np.minimum.at(begin, links.begin, level[links.end] - c * weight)
        begin[far] = min(int(begin[far]), 0)
    return c, np.array(out).reshape(len(out), n + 2)


# --- the certificate ---------------------------------------------------------------------------------


def _lanes(f: Fewest) -> np.ndarray:
    """How many lanes the potentials of each node need, if they are shifted and not cut off."""
    out = f.top + 1
    for begin, end, save in (
        (f.links.begin, f.links.end, f.save),
        (f.walks.begin, f.walks.end, f.save_walk),
        (f.gaps.owner, f.gaps.other, -f.cost),
    ):
        np.maximum.at(out, end, f.top[begin] + save + 1)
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


def tables_megabytes(f: Fewest) -> float:
    """The size of the tables that Lean makes from a certificate: for each node, numbers with a lane
    for every node, and the potentials.
    """
    n, lanes = f.strip.n, _lanes(f)
    distance_bits, price_bits, width = _widths(f)
    potentials = int(((f.classes_at + f.groups_at) * lanes).sum()) * width
    return ((n + 2) ** 2 * (3 * distance_bits + f.faults * price_bits) + potentials) / 8e6


def _cap(f: Fewest) -> int:
    """No potential in the file is above two to this power. A sum over many gaps can be above one."""
    return f.potential_bits + max(0, math.ceil(math.log2(max(f.x.max(), f.y.max()))))


def _widths(f: Fewest) -> tuple[int, int, int]:
    """The bits of a lane for a distance, a price and a potential: they must not overflow. ``sizesOk``
    in Lean asks for 16 bits or more for a distance, which small weights would not need.
    """
    farthest, degree = int(f.height.max()), max(len(a) for a in f.strip.ends())
    return (
        max(16, (2 * (f.radius + farthest) + f.heaviest + 1).bit_length() + 1),
        ((degree + 1) << (2 * f.price_bits + 2)).bit_length() + 1,
        _cap(f)
        + max(
            f.price_bits + 2,
            f.load.bit_length() + 1,
            (2 * int(np.diff(f.gaps.start).max()) + 1).bit_length() + 1,
        ),
    )


_WORDS = """\
# The upper end of a logical error rate for matching. All numbers are hexadecimal.
# In this file: the graph of the decoder; the links between the nodes of a strip from side to side, with their prices; the gaps
# from each node; and what a chain has to remember: the classes, with the gaps that they hide, and the groups.
"""
_LEAST = """\
# Not in this file, because it follows: the distances, the prices of walks, and the potentials, which are the least numbers that
# satisfy the inequalities.
"""


def certificate_text(f: Fewest, listed: bool = False) -> str:
    """The certificate as a file for ``circuit_certificate``. All numbers are hexadecimal.

    Lean computes the potentials, unless they are ``listed``: then the file is about a hundred times larger, and Lean reads only
    those that it needs.
    """
    strip, n, near = f.strip, f.strip.n, f.strip.near
    lines: list[str] = ["chain 6", *_WORDS.splitlines(), *([] if listed else _LEAST.splitlines())]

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
    s, t, lanes, farthest = f.potential_bits, f.price_bits, _lanes(f), int(f.height.max())
    put(
        n,
        len(strip.links),
        f.step,
        f.tolerance,
        t,
        f.heaviest,
        farthest,
        f.radius,
        f.faults,
        *_widths(f),
        s,
        _cap(f),
        lanes.max(),
    )
    for (u, v, w), q in zip(strip.links, f.price):
        put(u, v, w, math.ceil(q * 2**t))
    for a in range(n + 2):
        put(strip.detectors[a] if a < n else 0, f.height[a], f.to_far[a], lanes[a])
    # the gaps from each node: the other end, and twice the group, plus one where the gap may be cut
    keep = [
        [i for i in range(f.gaps.start[a], f.gaps.start[a + 1]) if f.gaps.other[i] != near]
        for a in range(n + 2)
    ]
    for here in keep:
        put(*(x for i in here for x in (f.gaps.other[i], 2 * f.group[i] + f.gaps.rim[i])))
    # for each class the gaps that it hides, and for each group the class after each link
    for a, here in enumerate(keep):
        put(
            *(
                sum(1 << i for i, j in enumerate(here) if f.hidden[j, c])
                for c in range(f.classes_at[a])
            )
        )
    place = {(int(a), int(i)): r for r, (a, i) in enumerate(zip(f.links.begin, f.links.link))}
    for a, ends in enumerate(strip.ends()):
        code = [
            [int(f.follow[place[a, i], g]) + 1 if (a, i) in place else 0 for i in ends]
            for g in range(f.groups_at[a])
        ]
        put(*(sum(c << (6 * k) for k, c in enumerate(row)) for row in code))
    lines.append("listed" if listed else "least")
    one = 2.0**s
    for a in range(n + 2) if listed else ():
        rows = [f.after(a, j) for j in range(f.classes_at[a])]
        if a != strip.far:
            rows += [f.before(a, g) for g in range(f.groups_at[a])]
        lines.append(" ".join(_digits(row * one) for row in rows))
    c, level = levels(f)
    if len(level):
        zero = -min(0, int(level.min()))
        most = int(level.max()) + zero
        wide = 1 + max(most + c * f.heaviest, zero + c * int(f.to_far.max())).bit_length()
        put(len(level), c, zero, most, wide)
        for row in (level + zero).T.tolist():
            put(sum(x << (wide * k) for k, x in enumerate(row)))
    return "\n".join(lines) + "\n"
