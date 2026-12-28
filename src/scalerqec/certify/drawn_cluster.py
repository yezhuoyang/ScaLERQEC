"""Limits from both sides for the logical error rate of a quantum LDPC code, from draws of the union
bound.

The cluster route (:mod:`scalerqec.certify.cluster`) bounds the rate of every decoder that explains
each syndrome with the fewest marks by ``U``: a failure contains half of an irreducible logical
operator, the operators with at most ``W`` marks are known one by one, and the larger ones are
counted crudely through the states where the search stopped. For large codes at realistic noise
``U`` is thousands to millions of times the rate. The same count can be used to *draw* patterns of
faults.

**The list.** ``F`` has all pairs ``(Z, P)``: ``Z`` an irreducible logical operator with at most
``top`` marks, ``P`` a half of it, that is ``ceil(|Z| / 2)`` of its marks. The weight of a pair is
the product of the prices of ``P`` if ``Z`` is listed (``|Z| <= W``), and ``q^|P|`` with the largest
price ``q`` otherwise; it is never less than the product of the prices. ``U`` is at least the sum of
all weights (see *the count* below). The search may also list a set that flips no detector and some
observable but falls into two such parts. It makes ``U`` larger, and the rule never selects it.

**The law of one draw.**

1. Choose a pair ``(Z, P)`` with the probability ``weight / U``. With the remaining probability the
   draw is void.
2. For each mark ``i`` of ``P`` choose a noisy operation and one of its faults that flips ``i``: a
   fault with the probability ``p`` is chosen with the probability
   ``p * (product of the prices of P) / (weight * price(i))`` in all, which is ``p / price(i)`` for
   a listed operator and ``p / q`` otherwise. With the remaining probability the draw is void, and
   it is void if two marks choose the same operation.
3. All other operations have one of their faults, or none, by their own law.
4. A *way* to find the pattern is a pair of the list together with different operations for the
   marks of its half that have flipped them. Accept the draw if its way is the one that a rule
   selects, where the rule looks at the pattern only.

Each way to a pattern ``e`` is drawn with the probability ``mu(e) / U``, where ``mu`` is the law of
the circuit. So ``Pr[accepted and e] = mu(e) / U`` for every pattern for which the rule selects a
way, and ``mu(A) = U * Pr[accepted and A]`` for every set ``A`` of such patterns. (Accepting with
the probability ``1 / M``, where ``M`` is the number of ways, is the same law; it is used in the
tests, where all ways can be listed.)

**The rule.** Let ``y`` be the marks that were flipped an odd number of times. Take the first
lightest explanation ``x`` of the syndrome whose observables are wrong, in the fixed order of the
search. If no explanation with the right observables is lighter, ``x + y`` contains an irreducible
logical operator, and for each such operator ``Z`` at least half of it lies in ``y``. The rule takes
the one that a fixed elimination finds, the first ``ceil(|Z| / 2)`` marks of ``Z`` in ``y``, and for
each of them the first operation that has flipped it. So the rule selects a way for every pattern on
which some decoder with the fewest marks fails, unless its operator has more than ``top`` marks;
then the pattern has more than ``top / 2`` faults, which has a probability of at most ``T^k / k!``
with ``k = (top + 2) // 2`` and the sum ``T`` of all prices.

**The verdict** needs no decoder. A pattern is a *sure* failure if every lightest explanation of its
syndrome has the wrong observables, and a *possible* one if some has. Every decoder with the fewest
marks fails on the first and only on the second. With the numbers ``a <= b`` of accepted draws of
the two kinds among ``n`` draws, ``U * a / n`` and ``U * b / n + T^k / k!`` estimate limits for all
these decoders at once, and the binomial law gives limits with a given confidence. For the
specification *ties by majority* (the answer has the most lightest explanations) the same holds with
its own two kinds. For a decoder without a specification ``U`` times the share of accepted draws on
which it fails is a lower limit of its rate: the failures on patterns where no decoder with the
fewest marks fails are not seen.

**Ties.** If the least number of marks of a logical operator is even, almost all failures are ties:
the pattern is itself a lightest explanation, and another one has other observables. These are
possible failures and not sure ones, so the two numbers above differ by a factor of about a hundred.
:class:`Judge` therefore counts two finer events, ``low`` and ``high``. They do not say that every
decoder fails on this draw (that is ``sure``), or that some decoder does. But a decoder gives one
answer for each syndrome, and so the probability of ``low`` is a lower limit and that of ``high`` an
upper limit for the rate of every decoder with the fewest marks. The limits of :meth:`Draws.limits`
are those of these events.

**The count, and how its slots are operators.** For ``w > W`` the certificate counts ``S(w) / w``
operators, where ``S(w)`` is the number of *slots* ``(y, t, k_1 ... k_{r-l}, c)``: a mark ``y`` of
the graph, which a symmetry ``tau_y`` reaches from a start mark; a state ``t`` with ``u`` marks
where the search from this start mark stopped, ``r = w - u``; numbers ``k_i < z`` (each detector has
at most ``z + 1`` marks); and ``c < b(min(r, l))``, where at most ``b(j)`` irreducible cycles
contain a given set and have ``j`` more marks. A slot is decoded like this. Begin with the marks
``V`` of ``t``. For each ``k_i`` add the mark number ``k_i`` among those at the first violated
detector that are not in ``V``. Then take cycle number ``c`` among the irreducible cycles that
contain ``V`` and have ``min(r, l)`` more marks, in the order of a fixed search. The result ``Z_0``
counts only if each ``k_i`` chose the *first* mark of ``Z_0`` at its detector that was not in ``V``,
if the search, following ``Z_0`` from the start mark and always taking the first mark of ``Z_0``
that it tries, stops at ``t``, and if ``tau_y Z_0`` lies in the graph and flips an observable. Then
every irreducible logical operator with ``w`` marks has exactly ``w`` slots, one for each of its
marks ``y``, and a slot that is chosen uniformly gives each of them with the probability
``w / S(w)``. All other slots are void.

**What is proved and what is not.** The limits are statements about the law above: if the draws
follow it and the verdicts are right, the limits fail with a probability of at most
``1 - confidence``. That this program follows the law is tested (by complete enumeration on small
graphs), not proved. Floating-point numbers hold the probabilities with relative errors around
``1e-12``; the limits are known only up to a part in a hundred, so this does not matter.

The operations in the law are computed from the circuit in Lean. :func:`limits_from_draws` lets Lean
print them and refuses to report limits if the sampler has used others (:func:`noise_differences`).
For this Lean evaluates the list as a program that is proved to compute the definition; the kernel
does not check the text. In the same way it compares the prices, the start edges, the numbers of
logical operators and the weight of each size of the list (:func:`list_differences`).
"""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import stim
from numba import njit
from scipy.stats import beta

from . import cluster, lightest
from .cluster import (
    CLOSE,
    CYCLE,
    GO,
    MOST_ENDS,
    MOST_FIRST,
    REST,
    STATE,
    TURN,
    ClusterGraph,
    Forest,
    Symmetries,
)
from .lightest import Hypergraph
from .model import Unsupported, effects, read_circuit

if TYPE_CHECKING:
    from decimal import Decimal

    from .certificate import Certificate

OTHERS = 6
"""The kind of an entry of the tree for a mark that the search rejected together with others."""

LIMIT = 2_000_000
"""Nodes after which the search for the lightest explanations of one pattern gives up."""

MOST_CLASSES = 64
"""The largest number of different observables among the lightest explanations of one syndrome."""


# --------------------------------------------------------------------------------------------------
# The search, once more, with all its states kept
# --------------------------------------------------------------------------------------------------


class _Tree(NamedTuple):
    """The states of the searches from all start marks. State ``a`` has tried the marks
    ``child_edge[i]`` for ``i`` from ``node_first[a]`` to ``node_end[a] - 1``, in this order.
    """

    root: np.ndarray  # the first state of each start mark
    node_parent: np.ndarray  # the state before, or -1
    node_edge: np.ndarray  # the mark that was added last
    node_first: np.ndarray
    node_end: np.ndarray
    child_edge: np.ndarray
    child_kind: np.ndarray  # what happened after the mark: a kind of `cluster`, or `OTHERS`
    child_target: np.ndarray  # the next state, or the number of the stop, or -1
    stop_node: np.ndarray  # a stop has the marks of this state
    stop_edge: np.ndarray  # and this one
    stop_wrong: np.ndarray  # how many detectors it violates
    # the stops of start mark `s` with `u` marks are `stop_begin[s, u]` to `stop_begin[s, u + 1] -
    # 1`
    stop_begin: np.ndarray


@njit(cache=True)
def _more(row: np.ndarray, size: int) -> np.ndarray:
    """The same list with room for at least ``size`` entries."""
    if size <= len(row):
        return row
    out = np.empty(max(size, 2 * len(row)), row.dtype)
    out[: len(row)] = row
    return out


@njit(cache=True)
def _grow_tree(s: cluster._State, start: int) -> tuple[np.ndarray, ...]:
    """The search of :func:`scalerqec.certify.cluster._grow` from one start mark, step by step the
    same, but instead of the plan for the checker it returns the tree: for each state its parent,
    its mark and where its entries begin; for each entry the mark, the kind and the target; for each
    stop its state, its mark, how many marks it has and how many detectors it violates; and at the
    end, for each state, where its entries end.
    """
    W = s.table.shape[1] - 1
    most = MOST_FIRST + s.at.shape[1]
    used = np.zeros(W + 1, np.int64)
    violated, count = np.empty((W + 1, MOST_ENDS * (W + 1)), np.int64), np.zeros(W + 1, np.int64)
    order, site = np.empty((W + 1, most), np.int64), np.empty((W + 1, most), np.int64)
    tried, free, done = (
        np.zeros(W + 1, np.int64),
        np.zeros(W + 1, np.int64),
        np.zeros(W + 1, np.int64),
    )
    here = np.zeros(W + 1, np.int64)
    work, spare = np.zeros(W + 1), np.zeros(W + 1, np.int64)
    # the tree
    node_parent, node_edge = np.empty(1024, np.int32), np.empty(1024, np.int32)
    node_first, node_end = np.empty(1024, np.int64), np.empty(1024, np.int64)
    child_edge, child_kind, child_target = (
        np.empty(1024, np.int32),
        np.empty(1024, np.int8),
        np.empty(1024, np.int32),
    )
    stop_node, stop_edge = np.empty(1024, np.int32), np.empty(1024, np.int32)
    stop_size, stop_wrong = np.empty(1024, np.int8), np.empty(1024, np.int16)
    entries = stops = 0
    # the entries of the states on the way, which are written when a state is left
    mine = np.zeros(W + 1, np.int64)
    kept_edge, kept_kind = np.empty((W + 1, most), np.int32), np.empty((W + 1, most), np.int8)
    kept_target, kept_wrong, many = (
        np.empty((W + 1, most), np.int32),
        np.empty((W + 1, most), np.int16),
        np.zeros(W + 1, np.int64),
    )
    states = 0
    u, e = 0, start
    cluster._lock(s, e)
    now = cluster._flip(s, e)
    s.mask[:] ^= s.flips[e]
    while True:
        used[u] = e
        violated[u + 1, :now] = cluster._after(s, violated[u, : count[u]], e, now)
        u += 1
        node_parent, node_edge = _more(node_parent, states + 1), _more(node_edge, states + 1)
        node_parent[states], node_edge[states] = (mine[u - 1] if u > 1 else -1), e
        mine[u], many[u] = states, 0
        states += 1
        c, first, some, others = cluster._choose(s, violated[u, :now], W - u, order[u])
        tried[u], free[u] = first + some, first + others
        cluster._sites(s, order[u, :first], c, site[u])
        site[u, first : tried[u] + 1] = c
        here[u] = site[u, 0]
        count[u], done[u], work[u], spare[u] = now, 0, STATE, cluster._spare(s, now, W - u)
        on = False
        while not on:
            if site[u, done[u]] != here[u]:
                here[u] = site[u, done[u]]
                work[u] += TURN
            if done[u] == tried[u]:
                more = free[u] - tried[u]
                if more:
                    s.table[2, u + 1] += more
                    work[u] += REST
                for f in order[u, tried[u] : free[u]]:
                    i = many[u]
                    kept_edge[u, i], kept_kind[u, i], kept_target[u, i] = f, OTHERS, -1
                    kept_wrong[u, i] = count[u] + s.size[f] - 2 * s.hits[f]
                    many[u] += 1
                # write the entries of this state
                n = many[u]
                node_first, node_end = _more(node_first, mine[u] + 1), _more(node_end, mine[u] + 1)
                node_first[mine[u]], node_end[mine[u]] = entries, entries + n
                child_edge, child_kind = (
                    _more(child_edge, entries + n),
                    _more(child_kind, entries + n),
                )
                child_target = _more(child_target, entries + n)
                stop_node, stop_edge = _more(stop_node, stops + n), _more(stop_edge, stops + n)
                stop_size, stop_wrong = _more(stop_size, stops + n), _more(stop_wrong, stops + n)
                for i in range(n):
                    kind = kept_kind[u, i]
                    child_edge[entries], child_kind[entries], child_target[entries] = (
                        kept_edge[u, i],
                        kind,
                        kept_target[u, i],
                    )
                    if kind != GO and kind != CYCLE:
                        child_target[entries] = stops
                        stop_node[stops], stop_edge[stops] = mine[u], kept_edge[u, i]
                        stop_size[stops], stop_wrong[stops] = u + 1, kept_wrong[u, i]
                        stops += 1
                    entries += 1
                cluster._unlock(s, order[u, : tried[u]])
                s.work[0, W - u, spare[u]] += work[u]
                s.work[1, W - u, spare[u]] += 1
                u -= 1
                if u == 0:
                    return (
                        node_parent[:states],
                        node_edge[:states],
                        node_first[:states],
                        child_edge[:entries],
                        child_kind[:entries],
                        child_target[:entries],
                        stop_node[:stops],
                        stop_edge[:stops],
                        stop_size[:stops],
                        stop_wrong[:stops],
                        node_end[:states],
                    )
                work[u] += work[u + 1]
                e = used[u]
            else:
                e = order[u, done[u]]
                done[u] += 1
                work[u] += 1 + cluster.OTHER * (s.hits[e] - 1)
                cluster._lock(s, e)
                now = count[u] + cluster._flip(s, e)
                s.mask[:] ^= s.flips[e]
                kind, a, _, more = cluster._verdict(s, e, violated[u, : count[u]], now, W - u - 1)
                i = many[u]
                kept_edge[u, i], kept_kind[u, i], kept_wrong[u, i] = e, kind, now
                kept_target[u, i] = states if kind == GO else -1
                many[u] += 1
                if kind == GO:
                    work[u] += cluster.MORE[GO]
                    on = True
                    continue
                work[u] += more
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
            cluster._flip(s, e)
            s.mask[:] ^= s.flips[e]


def tree(graph: ClusterGraph, moves: Symmetries, size: int) -> tuple[_Tree, list[np.ndarray]]:
    """The searches of :func:`scalerqec.certify.cluster.search` with all their states, and the
    tables of what they found.
    """
    parts, tables, work = [], [], None
    for start, _ in moves.starts:
        state = cluster._begin(graph, moves, size, work)
        parts.append(_grow_tree(state, start))
        tables.append(state.table)
        work = state.work
    nodes = np.cumsum([0] + [len(p[0]) for p in parts])
    entries = np.cumsum([0] + [len(p[3]) for p in parts])
    stops = np.cumsum([0] + [len(p[6]) for p in parts])
    if max(nodes[-1], entries[-1], stops[-1]) >= 1 << 31:
        raise Unsupported("a search with more than two thousand million states")
    node_parent = np.concatenate(
        [np.where(p[0] >= 0, p[0] + a, -1) for p, a in zip(parts, nodes)]
    ).astype(np.int32)
    node_edge = np.concatenate([p[1] for p in parts])
    node_first = np.concatenate([p[2] + a for p, a in zip(parts, entries)])
    node_end = np.concatenate([p[10] + a for p, a in zip(parts, entries)])
    child_edge = np.concatenate([p[3] for p in parts])
    child_kind = np.concatenate([p[4] for p in parts])
    target = []
    for p, a, b in zip(parts, nodes, stops):
        target.append(np.where(p[4] == GO, p[5] + a, np.where(p[4] == CYCLE, -1, p[5] + b)))
    stop_node = np.concatenate([p[6] + a for p, a in zip(parts, nodes)]).astype(np.int32)
    stop_edge = np.concatenate([p[7] for p in parts])
    stop_wrong = np.concatenate([p[9] for p in parts])
    # the stops in the order of their start marks and sizes
    key = np.concatenate([i * (size + 2) + p[8].astype(np.int64) for i, p in enumerate(parts)])
    order = np.argsort(key, kind="stable")
    place = np.empty(len(order), np.int32)
    place[order] = np.arange(len(order), dtype=np.int32)
    child_target = np.concatenate(target).astype(np.int32)
    is_stop = (child_kind != GO) & (child_kind != CYCLE)
    child_target[is_stop] = place[child_target[is_stop]]
    begin = np.searchsorted(key[order], np.arange(len(parts) * (size + 2) + 1)).reshape(-1)
    out = _Tree(
        nodes[:-1].copy(),
        node_parent,
        node_edge,
        node_first,
        node_end,
        child_edge,
        child_kind,
        child_target,
        stop_node[order],
        stop_edge[order],
        stop_wrong[order],
        begin,
    )
    return out, tables


# --------------------------------------------------------------------------------------------------
# Slots of the crude count, and the operators that they stand for
# --------------------------------------------------------------------------------------------------


class _Slots(NamedTuple):
    """The graph with its extra marks, the symmetries and the numbers of the count, for compiled
    code.
    """

    ends: np.ndarray  # the detectors of each mark, followed by -1
    at: np.ndarray  # the marks at each detector in ascending order, followed by -1
    flips: np.ndarray  # the observables of each mark, in words of 64 bits
    marks: int  # so many marks belong to the graph itself
    size: int  # the size of the search
    most: int  # the largest number of detectors of a mark
    z: int  # each detector has at most `z + 1` marks
    # at most `ways[j]` irreducible cycles contain a given set and have `j` more marks
    ways: np.ndarray
    # the marks of the graph that start mark `s` stands for are `orbit[s]` to `orbit[s + 1] - 1` of
    # the next
    orbit: np.ndarray
    powers: np.ndarray  # how often each symmetry is applied to get from the start mark to this mark
    move: np.ndarray  # the image of each mark under each symmetry


class _Room(NamedTuple):
    """Working space for one slot."""

    # the number of the slot; a mark or detector belongs to it if it carries this number
    stamp: np.ndarray
    in_set: np.ndarray  # for each mark: it is in the set that grows
    in_cycle: np.ndarray  # for each mark: it is in the cycle that was found
    # for each mark: 0 if it belongs to the stop, `i + 1` if it was added in step `i`, more for the
    # last ones
    step: np.ndarray
    ban: np.ndarray  # for each mark: on which level of the last search it was tried
    seen: np.ndarray  # for each detector: it was touched
    wrong: np.ndarray  # for each detector: it is violated
    touched: np.ndarray  # the detectors that were touched
    # how many marks the set has, how many detectors were touched, how many are violated
    now: np.ndarray
    set: np.ndarray  # the marks of the set
    best: np.ndarray  # the cycle
    detector: np.ndarray  # the detector of each step
    pick: np.ndarray  # the mark of each step
    # for each level of the last search: its detector, the next entry there, and the mark that was
    # chosen
    level: np.ndarray
    row: np.ndarray  # for each detector: its row in the next table
    bits: np.ndarray  # for each touched detector the marks of the set that have it, as bits
    basis: np.ndarray  # rows that were reduced, by their first bit
    counts: np.ndarray  # how often a set has more cycles than `ways` says; and room for more


_FAR_STEP = 1 << 30


@njit(cache=True)
def _room(t: _Slots, top: int) -> _Room:
    """Room for operators with at most ``top`` marks."""
    n, m = t.ends.shape[0], t.at.shape[0]
    words = top // 64 + 1
    return _Room(
        np.zeros(1, np.int64),
        np.zeros(n, np.int64),
        np.zeros(n, np.int64),
        np.zeros(n, np.int64),
        np.zeros(n, np.int64),
        np.zeros(m, np.int64),
        np.zeros(m, np.int8),
        np.zeros(m, np.int64),
        np.zeros(3, np.int64),
        np.zeros(top + 1, np.int64),
        np.zeros(top + 1, np.int64),
        np.zeros(top + 1, np.int64),
        np.zeros(top + 1, np.int64),
        np.zeros((len(t.ways) + 1, 3), np.int64),
        np.zeros(m, np.int64),
        np.zeros((t.most * (top + 1), words), np.uint64),
        np.zeros((top + 1, words), np.uint64),
        np.zeros(4, np.int64),
    )


@njit(cache=True)
def _toggle(t: _Slots, room: _Room, e: int) -> None:
    """Flip the detectors of a mark."""
    stamp = room.stamp[0]
    for c in t.ends[e]:
        if c < 0:
            break
        if room.seen[c] != stamp:
            room.seen[c], room.wrong[c] = stamp, 0
            room.touched[room.now[1]] = c
            room.now[1] += 1
        room.wrong[c] ^= 1
        room.now[2] += 1 if room.wrong[c] else -1


@njit(cache=True)
def _put(t: _Slots, room: _Room, e: int, step: int) -> None:
    """Add a mark to the set."""
    room.set[room.now[0]] = e
    room.now[0] += 1
    room.in_set[e], room.step[e] = room.stamp[0], step
    _toggle(t, room, e)


@njit(cache=True)
def _first_wrong(room: _Room) -> int:
    """The violated detector with the least number. It depends on the set only, not on the order of
    its marks.
    """
    best = -1
    for c in room.touched[: room.now[1]]:
        if room.wrong[c] and (best < 0 or c < best):
            best = c
    return best


@njit(cache=True)
def _irreducible(t: _Slots, room: _Room) -> bool:
    """Whether the set, which violates no detector, contains no smaller set of this kind: then the
    rank of its marks is one less than their number.
    """
    n = room.now[0]
    words = (n - 1) // 64 + 1
    rows = 0
    for c in room.touched[: room.now[1]]:
        room.row[c] = -1
    for j in range(n):
        for c in t.ends[room.set[j]]:
            if c < 0:
                break
            if room.row[c] < 0:
                room.row[c] = rows
                room.bits[rows, :words] = 0
                rows += 1
            room.bits[room.row[c], j >> 6] ^= np.uint64(1) << np.uint64(j & 63)
    used = np.zeros(n, np.bool_)  # whether the basis has a row that begins with this bit
    rank = 0
    for i in range(rows):
        row = room.bits[i, :words]
        for j in range(n):
            if row[j >> 6] >> np.uint64(j & 63) & np.uint64(1):
                if not used[j]:
                    used[j] = True
                    room.basis[j, :words] = row
                    rank += 1
                    break
                row ^= room.basis[j, :words]
    return bool(rank == n - 1)


@njit(cache=True)
def _close(t: _Slots, room: _Room, more: int, number: int) -> bool:
    """Look for the irreducible cycles that contain the set and have exactly ``more`` further marks,
    in a fixed order, and keep the one with the given number in ``room.best``. A mark that was tried
    is not used again on the same level, so each cycle is found once.
    """
    stamp, tried, found = room.stamp[0], 0, False
    if more == 0:
        if room.now[2] == 0 and number == 0 and _irreducible(t, room):
            room.best[: room.now[0]] = room.set[: room.now[0]]
            return True
        return False
    if room.now[2] == 0 or room.now[2] > t.most * more:
        return False
    level = room.level
    lev = 0
    level[0, 0], level[0, 1], level[0, 2] = _first_wrong(room), 0, -1
    while lev >= 0:
        c = level[lev, 0]
        if level[lev, 2] >= 0:  # take the last mark back
            f = level[lev, 2]
            _toggle(t, room, f)
            room.in_set[f] = 0
            room.now[0] -= 1
            room.ban[f] = stamp * 64 + lev + 1
            level[lev, 2] = -1
        f = -1
        last = lev == more - 1
        while level[lev, 1] < t.at.shape[1]:
            g = t.at[c, level[lev, 1]]
            level[lev, 1] += 1
            if g < 0:
                break
            if room.in_set[g] != stamp and room.ban[g] // 64 != stamp:
                # the last mark has to repair everything: look at its detectors before it is put in
                if last:
                    fits = 0
                    for d in t.ends[g]:
                        if d < 0:
                            break
                        if room.seen[d] != stamp or room.wrong[d] == 0:
                            fits = -1
                            break
                        fits += 1
                    if fits != room.now[2]:
                        continue
                f = g
                break
        if f < 0:
            for g in t.at[c]:
                if g < 0:
                    break
                if room.ban[g] == stamp * 64 + lev + 1:
                    room.ban[g] = 0
            lev -= 1
            continue
        level[lev, 2] = f
        _put(t, room, f, _FAR_STEP)
        left = more - lev - 1
        if left == 0:
            if room.now[2] == 0 and _irreducible(t, room):
                if tried == number:
                    room.best[: room.now[0]] = room.set[: room.now[0]]
                    found = True
                tried += 1
        elif room.now[2] != 0 and room.now[2] <= t.most * left:
            lev += 1
            level[lev, 0], level[lev, 1], level[lev, 2] = _first_wrong(room), 0, -1
    if tried > t.ways[more]:
        room.counts[0] += 1
    return found


@njit(cache=True)
def _follow(tr: _Tree, room: _Room, start: int) -> int:
    """The stop that the search reaches if it follows the cycle in ``room``: in each state it takes
    the first mark of the cycle among those that it tries. Returns -1 if there is none.
    """
    stamp, a = room.stamp[0], tr.root[start]
    while True:
        target = -2
        for i in range(tr.node_first[a], tr.node_end[a]):
            if room.in_cycle[tr.child_edge[i]] == stamp:
                kind = tr.child_kind[i]
                target = tr.child_target[i]
                if kind == CYCLE:
                    return -1
                if kind != GO:
                    return int(target)
                break
        if target < 0:
            return -1
        a = target


@njit(cache=True)
def _decode(
    t: _Slots,
    tr: _Tree,
    w: int,
    start: int,
    stop: int,
    digits: np.ndarray,
    number: int,
    room: _Room,
) -> int:
    """The cycle of a slot: the stop, the numbers of the marks that are added one by one, and the
    number of the cycle that closes the set. Returns ``w`` and leaves the cycle in ``room.best``, or
    returns 0 if the slot is void.
    """
    room.stamp[0] += 1
    stamp = room.stamp[0]
    room.now[:] = 0
    e, a = tr.stop_edge[stop], tr.stop_node[stop]
    _put(t, room, e, 0)
    while a >= 0:
        _put(t, room, tr.node_edge[a], 0)
        a = tr.node_parent[a]
    r = w - room.now[0]
    steps = max(0, r - (len(t.ways) - 1))
    for i in range(steps):
        if room.now[2] == 0 or room.now[2] > t.most * (r - i):
            return 0
        c = _first_wrong(room)
        k, pick = digits[i], -1
        for f in t.at[c]:
            if f < 0:
                break
            if room.in_set[f] != stamp:
                if k == 0:
                    pick = f
                    break
                k -= 1
        if pick < 0:
            return 0
        room.detector[i], room.pick[i] = c, pick
        _put(t, room, pick, i + 1)
    if not _close(t, room, r - steps, number):
        return 0
    for e in room.best[:w]:
        room.in_cycle[e] = stamp
    for e in room.best[w - (r - steps) : w]:
        room.step[e] = _FAR_STEP
    for i in range(steps):  # each step must have taken the first mark of the cycle at its detector
        for f in t.at[room.detector[i]]:
            if f < 0:
                break
            if room.in_cycle[f] == stamp and room.step[f] > i:
                if f != room.pick[i]:
                    return 0
                break
    if _follow(tr, room, start) != stop:
        return 0
    return w


@njit(cache=True)
def _moved(t: _Slots, room: _Room, w: int, place: int, out: np.ndarray) -> bool:
    """Move the cycle by the symmetry that takes the start mark to the mark at ``place`` of the
    orbits. Returns whether the result lies in the graph and flips an observable; then it is written
    to ``out`` in ascending order.
    """
    mask = np.zeros(t.flips.shape[1], np.uint64)
    for i in range(w):
        e = room.best[i]
        for k in range(t.move.shape[0]):
            for _ in range(t.powers[place, k]):
                e = t.move[k, e]
        if e >= t.marks:
            return False
        out[i] = e
        mask ^= t.flips[e]
    if not mask.any():
        return False
    out[:w].sort()
    return True


@njit(cache=True)
def _random(state: np.ndarray) -> float:
    """The next random number between zero and one (SplitMix64)."""
    state[0] += np.uint64(0x9E3779B97F4A7C15)
    x = state[0]
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    x ^= x >> np.uint64(31)
    return float(x >> np.uint64(11)) * (1.0 / 9007199254740992.0)


@njit(cache=True, nogil=True)
def _draw_slots(
    t: _Slots,
    tr: _Tree,
    w: int,
    draws: int,
    state: np.ndarray,
    pair_start: np.ndarray,
    pair_size: np.ndarray,
    pair_share: np.ndarray,
    out: np.ndarray,
    counts: np.ndarray,
) -> tuple[int, int]:
    """Choose slots for operators with ``w`` marks uniformly, and write the operators of those that
    are not void to ``out``, ``w`` marks each. A pair is a start mark and a number of marks of a
    stop, and ``pair_share`` says which share of all slots the pairs up to each one have. Returns
    how many slots were chosen, which is less than ``draws`` if ``out`` was full, and how many
    operators were found.
    """
    room = _room(t, w)
    longest = len(t.ways) - 1
    digits = np.zeros(w + 1, np.int64)
    hits = 0
    for d in range(draws):
        if (hits + 1) * w > len(out):
            counts[0] += room.counts[0]
            return d, hits
        i = int(np.searchsorted(pair_share, _random(state), side="right"))
        i = min(i, len(pair_share) - 1)
        s, u = pair_start[i], pair_size[i]
        first, last = tr.stop_begin[s * (t.size + 2) + u], tr.stop_begin[s * (t.size + 2) + u + 1]
        stop = first + int(_random(state) * (last - first))
        r = w - u
        if tr.stop_wrong[stop] > t.most * r:
            continue  # the other numbers of the slot do not matter
        steps = max(0, r - longest)
        for j in range(steps):
            digits[j] = int(_random(state) * t.z)
        number = int(_random(state) * t.ways[r - steps])
        if _decode(t, tr, w, s, stop, digits, number, room) == 0:
            continue
        counts[1] += 1
        place = t.orbit[s] + int(_random(state) * (t.orbit[s + 1] - t.orbit[s]))
        if _moved(t, room, w, place, out[hits * w : (hits + 1) * w]):
            hits += 1
    counts[0] += room.counts[0]
    return draws, hits


@njit(cache=True)
def _all_slots(t: _Slots, tr: _Tree, w: int, starts: int, out: np.ndarray) -> tuple[int, int, int]:
    """Go through all slots for operators with ``w`` marks, and write the operators of those that
    are not void to ``out``. Returns the number of slots, the number of operators, or -1 if ``out``
    is too small, and how often a set had more cycles than the count allows for. This is for tests.
    """
    room = _room(t, w)
    longest = len(t.ways) - 1
    digits = np.zeros(w + 1, np.int64)
    slots = hits = 0
    for s in range(starts):
        for u in range(min(w, t.size + 2)):
            r = w - u
            steps = max(0, r - longest)
            for stop in range(
                tr.stop_begin[s * (t.size + 2) + u], tr.stop_begin[s * (t.size + 2) + u + 1]
            ):
                digits[:] = 0
                while True:
                    for number in range(t.ways[r - steps]):
                        slots += t.orbit[s + 1] - t.orbit[s]
                        if _decode(t, tr, w, s, stop, digits, number, room) == 0:
                            continue
                        for place in range(t.orbit[s], t.orbit[s + 1]):
                            if (hits + 1) * w > len(out):
                                return slots, -1, room.counts[0]
                            if _moved(t, room, w, place, out[hits * w : (hits + 1) * w]):
                                hits += 1
                    j = 0  # the next numbers
                    while j < steps and digits[j] == t.z - 1:
                        digits[j] = 0
                        j += 1
                    if j == steps:
                        break
                    digits[j] += 1
    return slots, hits, room.counts[0]


# --------------------------------------------------------------------------------------------------
# The cover: the list behind the union bound
# --------------------------------------------------------------------------------------------------


def _orbits(graph: ClusterGraph, moves: Symmetries) -> tuple[np.ndarray, np.ndarray]:
    """For each start mark the marks of the graph that it stands for, each of them once, and how
    often each symmetry is applied to get there. Returns where the marks of each start mark begin in
    the table, and the table of these numbers with the mark itself in the last column.
    """
    n, many = len(graph.edges), len(moves.moves)
    taken = np.zeros(n, dtype=bool)
    rows: list[np.ndarray] = []
    begin = [0]
    for start, stops in moves.starts:
        images = np.array([[0] * many + [start]], dtype=np.int64)
        for k, (move, times) in enumerate(zip(moves.moves, stops)):
            layer, layers = images, [images]
            for _ in range(times - 1):
                layer = layer.copy()
                layer[:, k] += 1
                layer[:, -1] = move.edge[layer[:, -1]]
                layers.append(layer)
            images = np.concatenate(layers)
        _, first = np.unique(images[:, -1], return_index=True)
        images = images[np.sort(first)]
        images = images[images[:, -1] < n]
        images = images[~taken[images[:, -1]]]
        taken[images[:, -1]] = True
        rows.append(images)
        begin.append(begin[-1] + len(images))
    if not taken.all():
        raise ValueError("the start marks do not reach all marks")
    return np.array(begin, dtype=np.int64), np.concatenate(rows)


def odd_everywhere(graph: ClusterGraph) -> bool:
    """**The parity lemma.** Whether there is a set of detectors of which every mark flips an odd
    number. Then every set of marks that violates no detector has an even number of marks, so there
    are no logical operators of odd size.
    """
    n = len(graph.edges)
    # for each detector its marks as bits, and above them the detector itself
    columns = [0] * graph.detectors
    for j, ends in enumerate(graph.edges):
        for c in ends:
            columns[c] |= 1 << j
    basis: dict[int, int] = {}
    for x in columns:
        while x:
            low = (x & -x).bit_length() - 1
            if low not in basis:
                basis[low] = x
                break
            x ^= basis[low]
    goal = (1 << n) - 1  # is the row of all ones a sum of rows of detectors?
    while goal:
        low = (goal & -goal).bit_length() - 1
        if low not in basis:
            return False
        goal ^= basis[low]
    return True


def _symmetric(prices: Sequence[Fraction], k: int) -> list[Fraction]:
    """The sums of the products of ``0, 1, ..., k`` of these numbers."""
    out = [Fraction(1)] + [Fraction(0)] * k
    for p in prices:
        for j in range(k, 0, -1):
            out[j] += p * out[j - 1]
    return out


@dataclass
class Cover:
    """The list behind the union bound of a graph: all pairs of an irreducible logical operator with
    at most ``top`` marks and a half of it, with their weights, and the way to choose one of them
    with the probability ``weight / U``.
    """

    graph: ClusterGraph
    moves: Symmetries
    forest: Forest
    top: int
    even: bool
    """Whether only operators of even size are counted, because there are no others
    (:func:`odd_everywhere`).
    """
    own_prices: bool
    """Whether the halves of the operators that are known one by one are weighed with the prices of
    their marks.
    """
    operators: dict[int, np.ndarray]
    """For each size up to the size of the search all irreducible logical operators, one in each
    row. The search may add sets that fall into two parts; no draw with one of them is accepted.
    """
    listed: dict[int, Fraction]
    """For each of these sizes the sum of the weights of all pairs."""
    slots: dict[int, int]
    """For each larger size ``w`` up to ``top`` the number of slots, which is at least ``w`` times
    the number of operators.
    """
    crude: dict[int, Fraction]
    """For each of these sizes the sum of the weights of the pairs that the slots allow for."""
    tail: Fraction
    """A bound for the probability that more than ``top / 2`` marks are flipped."""
    tree: _Tree = field(repr=False)
    tables: _Slots = field(repr=False)
    seconds: float = 0.0

    @property
    def size(self) -> int:
        """Up to this size the operators are known one by one."""
        return self.forest.size

    @property
    def bound(self) -> Fraction:
        """``U``: the sum of the weights of the list, as it is counted."""
        return sum(self.listed.values(), Fraction(0)) + sum(self.crude.values(), Fraction(0))

    def priced(
        self,
        graph: ClusterGraph,
        top: int | None = None,
        *,
        parity: bool = True,
        own_prices: bool = True,
    ) -> Cover:
        """The same list for a graph with the same marks and other prices, for example for another
        strength of the noise. The arguments are those of :func:`cover`.
        """
        if (graph.edges, graph.flips) != (self.graph.edges, self.graph.flips):
            raise ValueError("the graph has other marks")
        size, begin, orbit = self.forest.size, self.tree.stop_begin, self.tables.orbit
        even = parity and odd_everywhere(graph)
        q = graph.largest
        listed: dict[int, Fraction] = {}
        for w, rows in self.operators.items():
            k = (w + 1) // 2
            if own_prices:
                value: dict[tuple[Fraction, ...], Fraction] = {}
                listed[w] = Fraction(0)
                for z in rows.tolist():
                    prices = tuple(graph.prices[i] for i in z)
                    if prices not in value:
                        value[prices] = _symmetric(prices, k)[k]
                    listed[w] += value[prices]
            else:
                listed[w] = len(rows) * math.comb(w, k) * q**k

        def slots(w: int) -> int:
            """The number of slots of the crude count for operators with ``w`` marks."""
            if even and w % 2:
                return 0
            rest = _rest(self.forest, w)
            total = 0
            for s in range(len(self.moves.starts)):
                stops = np.diff(begin[s * (size + 2) : (s + 1) * (size + 2) + 1])
                total += int(orbit[s + 1] - orbit[s]) * sum(
                    int(x) * rest[w - u] for u, x in enumerate(stops) if x and u < w
                )
            return total

        def term(w: int, total: int) -> Fraction:
            return Fraction(total, w) * math.comb(w, (w + 1) // 2) * q ** ((w + 1) // 2)

        least = min(listed.values(), default=Fraction(0))
        if top is None and not least and any(slots(w) for w in range(size + 1, size + 3)):
            # No operator is known one by one. The crude count can be far above the rate, so it does
            # not say which rest is negligible. One operator of the first sizes that the search has
            # not reached does, with the smallest price.
            low = min(x for x in graph.prices if x)
            least = min(
                math.comb(w, (w + 1) // 2) * low ** ((w + 1) // 2)
                for w in range(size + 1, size + 3)
            )
        if top is None:
            top = max(size, best_top(graph, least) if least else size)
        many: dict[int, int] = {}
        crude: dict[int, Fraction] = {}
        for w in range(size + 1, top + 1):
            total = slots(w)
            if total:
                many[w] = total
                crude[w] = term(w, total)
        k = (top + 2) // 2
        tail = graph.total**k / math.factorial(k)
        tree, tables = self.tree, self.tables
        return Cover(
            graph,
            self.moves,
            self.forest,
            top,
            even,
            own_prices,
            self.operators,
            listed,
            many,
            crude,
            tail,
            tree,
            tables,
        )

    def pairs(self, w: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The start marks and sizes of the stops from which operators with ``w`` marks are counted,
        and which share of all slots the pairs up to each one have.
        """
        t, starts = self.tables, len(self.moves.starts)
        rest = _rest(self.forest, w)
        begin = self.tree.stop_begin.reshape(-1)
        rows = []
        for s in range(starts):
            for u in range(min(w, t.size + 2)):
                stops = int(begin[s * (t.size + 2) + u + 1] - begin[s * (t.size + 2) + u])
                if stops:
                    rows.append((s, u, int(t.orbit[s + 1] - t.orbit[s]) * stops * rest[w - u]))
        total = sum(row[2] for row in rows)
        assert total == self.slots[w]
        share = np.cumsum([float(Fraction(row[2], total)) for row in rows])
        return (
            np.array([r[0] for r in rows], dtype=np.int64),
            np.array([r[1] for r in rows], dtype=np.int64),
            share,
        )


def _rest(forest: Forest, w: int) -> list[int]:
    """In at most so many ways ``0, 1, ..., w`` marks complete a set to an irreducible cycle, as in
    ``Forest.count``.
    """
    z, ways = forest.degree - 1, forest.ways
    return [z ** max(0, r - len(ways) + 1) * ways[min(r, len(ways) - 1)] for r in range(w + 1)]


def best_top(graph: ClusterGraph, least: Fraction, share: Fraction = Fraction(1, 10000)) -> int:
    """The least ``top`` for which more than ``top / 2`` faults have a probability of at most
    ``share * least``.
    """
    T, top = graph.total, 0
    while T ** ((top + 2) // 2) / math.factorial((top + 2) // 2) > share * least:
        top += 1
    return top


def cover(
    graph: ClusterGraph,
    moves: Symmetries,
    size: int,
    top: int | None = None,
    *,
    limit: int = 20_000_000,
    parity: bool = True,
    own_prices: bool = True,
    closings: bool = True,
) -> Cover:
    """Search the logical operators with at most ``size`` marks, and prepare the draws for those
    with at most ``top``.

    Args:
        top: by default the least size for which the part of the rate that the list does not cover
            is negligible.
        limit: the largest number of states of the search.
        parity: use the parity lemma if the graph allows it.
        own_prices: weigh the halves of the operators that are known one by one with the prices of
            their marks, and not with the largest price.
        closings: use the lists of small cycles for the numbers of ways to close a cycle, if the
            search has made them.
    """
    began = time.time()
    forest = cluster.search(graph, moves, size, limit)
    if forest is None:
        raise Unsupported(
            f"the search for logical operators with at most {size} marks has more than {limit} states"
        )
    if not closings:
        forest.small = None
    found, tables = tree(graph, moves, size)
    if any((a != b).any() for a, b in zip(tables, forest.tables)):
        raise AssertionError("the second search differs from the first one")
    n = len(graph.edges)
    state = cluster._begin(graph, moves, size)
    orbit, images = _orbits(graph, moves)
    move = np.array([m.edge for m in moves.moves], dtype=np.int64).reshape(
        len(moves.moves), len(state.ends)
    )
    slots = _Slots(
        state.ends,
        state.at,
        state.flips,
        n,
        size,
        int(state.size.max()),
        forest.degree - 1,
        np.array(forest.ways, dtype=np.int64),
        orbit,
        images[:, :-1].copy(),
        move,
    )
    every = cluster.logical_operators(graph, moves, forest, size)
    operators = {
        w: np.array([z for z in every if len(z) == w], dtype=np.int64)
        for w in sorted(set(map(len, every)))
    }
    out = Cover(
        graph,
        moves,
        forest,
        size,
        False,
        own_prices,
        operators,
        {},
        {},
        {},
        Fraction(0),
        found,
        slots,
    )
    out = out.priced(graph, top, parity=parity, own_prices=own_prices)
    out.seconds = time.time() - began
    return out


def all_slots(c: Cover, w: int, room: int = 1 << 22) -> tuple[int, np.ndarray]:
    """Decode every slot for operators with ``w`` marks. Returns the number of slots, and the
    operators of those that are not void, one in each row and as often as they occur. This is for
    tests of small graphs.
    """
    out = np.zeros(room * w, dtype=np.int64)
    slots, hits, broken = _all_slots(c.tables, c.tree, w, len(c.moves.starts), out)
    if hits < 0:
        raise ValueError("more operators than there is room for")
    if broken:
        raise AssertionError(f"{broken} sets have more cycles than the count allows for")
    return slots, out[: hits * w].reshape(hits, w)


# --------------------------------------------------------------------------------------------------
# The noise of the circuit
# --------------------------------------------------------------------------------------------------


@dataclass
class Noise:
    """The noisy operations of a circuit. Each has one of its faults, or none, independently of the
    others, and each fault flips one mark of the graph, or nothing.
    """

    ops: list[list[tuple[Fraction, int]]]
    """The operations as :func:`operations` lists them. Everything below is made from this list."""
    chance: np.ndarray
    """For each operation the probability that it has a fault."""
    first: np.ndarray
    """The faults of operation ``k`` are the entries ``first[k]`` to ``first[k + 1] - 1`` of the
    next two lists.
    """
    share: np.ndarray
    """Which share of the faults of the operation the faults up to this one have."""
    mark: np.ndarray
    """The mark that the fault flips, or -1."""
    sources: list[list[tuple[int, float]]]
    """For each mark the operations that can flip it, each with the probability that it does."""
    price: np.ndarray
    """The price of each mark: the sum of these probabilities."""
    odds: np.ndarray | None
    """If no operation can flip two different marks, the marks are flipped independently of each
    other. Then this is ``p / (1 - p)`` for each mark, where ``p`` is the probability that it is
    flipped an odd number of times.
    """

    def pattern(self, rng: np.random.Generator, forced: dict[int, int]) -> dict[int, int]:
        """A pattern of faults: for each operation that flips a mark this mark. The operations in
        ``forced`` flip the given marks, and the others follow the law of the circuit.
        """
        x = rng.random(len(self.chance))
        out = dict(forced)
        for k in np.flatnonzero(x < self.chance).tolist():
            if k not in forced:
                a, b = self.first[k], self.first[k + 1]
                i = int(
                    self.mark[
                        a
                        + min(
                            np.searchsorted(self.share[a:b], x[k] / self.chance[k], side="right"),
                            b - a - 1,
                        )
                    ]
                )
                if i >= 0:
                    out[k] = i
        return out


def operations(circuit: stim.Circuit, graph: ClusterGraph) -> list[list[tuple[Fraction, int]]]:
    """For each noisy operation of the circuit its faults: the probability, and the mark of the
    graph that the fault flips, or -1 if it flips nothing.
    """
    program = read_circuit(circuit)
    m, k = len(program.detectors), len(program.observables)
    index = {
        sum(1 << c for c in ends) | flips << m: i
        for i, (ends, flips) in enumerate(zip(graph.edges, graph.flips))
    }
    faults = effects(program, [1 << i for i in range(m + k)])
    ops: list[list[tuple[Fraction, int]]] = []
    for op in reversed(program.ops):
        if op[0] == "noise":
            own = list(itertools.islice(faults, len(op[1])))
            ops.append([(p, index[effect] if effect else -1) for p, effect in own])
    ops.reverse()
    return ops


def noise(circuit: stim.Circuit, graph: ClusterGraph) -> Noise:
    """The noisy operations of the circuit in the form that the draws need."""
    return arranged(operations(circuit, graph), graph)


def arranged(ops: list[list[tuple[Fraction, int]]], graph: ClusterGraph) -> Noise:
    """A list of operations in the form that the draws need."""
    price = [Fraction(0)] * len(graph.edges)
    sources: list[list[tuple[int, float]]] = [[] for _ in graph.edges]
    for n, op in enumerate(ops):
        if sum(p for p, _ in op) > 1:
            raise Unsupported("an operation whose faults have probabilities with a sum above one")
        for i in {i for _, i in op if i >= 0}:
            p = sum((p for p, j in op if j == i), Fraction(0))
            price[i] += p
            sources[i].append((n, float(p)))
    if price != graph.prices:
        raise AssertionError(
            "the prices of the marks are not the sums of the probabilities of their faults"
        )
    first = np.cumsum([0] + [len(op) for op in ops])
    chance = np.array([float(sum(p for p, _ in op)) for op in ops])
    share = np.concatenate(
        [np.cumsum([float(p) for p, _ in op]) / c for op, c in zip(ops, chance)] + [np.zeros(0)]
    )
    mark = np.array([i for op in ops for _, i in op], dtype=np.int64)
    odds = None
    if all(len({i for _, i in op if i >= 0}) <= 1 for op in ops):
        # (1 - 2 p) for the sum of independent flips
        even = [math.prod(1 - 2 * p for _, p in mine) for mine in sources]
        odds = np.array([(1 - x) / (1 + x) for x in even])
    return Noise(
        ops, chance, first, share, mark, sources, np.array([float(p) for p in price]), odds
    )


def noise_differences(text: Path, sampler: Sampler) -> list[str]:
    """Compare the list of operations in the theorems, which Lean has printed to a file, with what
    the sampler draws from: with its list of operations, and with all tables that are made from it.
    """
    from . import lean
    from .symptoms import _pairs

    out = lean.operation_differences(text, _pairs(sampler.graph), sampler.noise.ops)
    if not out:
        again = arranged(lean.read_operations(text)[1], sampler.graph)
        for name in ("chance", "first", "share", "mark", "price", "odds"):
            if not np.array_equal(getattr(sampler.noise, name), getattr(again, name)):
                out.append(f"the table {name!r} of the sampler does not belong to its operations")
        if sampler.noise.sources != again.sources:
            out.append("the table 'sources' of the sampler does not belong to its operations")
    return out


def _whole(graph: ClusterGraph, marks: Sequence[int]) -> bool:
    """Whether a set of marks that violates no detector contains no smaller one: without the first
    mark they are independent.
    """
    basis: dict[int, int] = {}
    for e in marks[1:]:
        v = sum(1 << c for c in graph.edges[e])
        while v:
            low = v & -v
            if low not in basis:
                basis[low] = v
                break
            v ^= basis[low]
        else:
            return False
    return True


def list_differences(text: Path, sampler: Sampler) -> list[str]:
    """Compare the numbers behind the theorems, which the Lean command ``show_operators`` has
    printed to a file, with the list that the sampler draws from: the price of each mark, the
    largest price and the sum of all prices; the start edges of the search and how many marks each
    of them stands for; and for each size up to ``top`` the number of logical operators and the
    weight of their halves.
    """
    from . import lean

    rows: dict[str, list[list[int]]] = {}
    for line in text.read_text(encoding="utf8").splitlines():
        kind, *numbers = line.split()
        rows.setdefault(kind, []).append(list(map(int, numbers)))
    if set(rows) - {"size"} != {"unit", "largest", "sum", "prices", "start"}:
        raise lean.LeanError(f"not the numbers of a list of logical operators: {text.name}")
    unit = rows["unit"][0][0]
    q = Fraction(rows["largest"][0][0], unit)
    prices = [Fraction(x, unit) for x in rows["prices"][0]]
    many: dict[int, int] = dict(map(tuple, rows.get("size", [])))  # type: ignore[arg-type]
    c, graph = sampler.cover, sampler.graph
    out = [
        f"the price of mark {i}: {b} instead of {a}"
        for i, (a, b) in enumerate(zip(prices, graph.prices))
        if a != b
    ]
    for what, a, b in (
        ("the number of marks", len(prices), len(graph.prices)),
        ("the graph of the list", graph, c.graph),
        ("the largest price", q, graph.largest),
        ("the price of a mark in step 2", float(q), sampler.largest),
        ("the prices in the sampler", [float(x) for x in prices], sampler.noise.price.tolist()),
        ("the sum of the prices", Fraction(rows["sum"][0][0], unit), graph.total),
        (
            "the start edges",
            rows["start"],
            [[e, n] for (e, _), n in zip(c.moves.starts, c.forest.weights)],
        ),
        ("the sizes on the list", list(range(1, c.top + 1)), sorted(many)),
        ("a price for each mark on the list", (False, False), (c.own_prices, sampler._own)),
    ):
        if a != b:
            out.append(f"{what}: {str(b)[:80]} instead of {str(a)[:80]}")
    for w, n in many.items():
        halves = math.comb(w, (w + 1) // 2) * q ** ((w + 1) // 2)
        if c.forest.count(w) != n:
            out.append(f"logical operators with {w} marks: {c.forest.count(w)} instead of {n}")
        if w <= c.size:
            found = c.operators.get(w, np.zeros((0, w), dtype=np.int64))
            # the certificate also counts sets with an edge that the graph has for the sake of a
            # symmetry only
            different = len(np.unique(found, axis=0)) == len(found)
            # A set that falls into two parts is in the list once, but the certificate counts it
            # only for the marks from which the search finds it. So the list may be longer than the
            # number, but not the operators in it.
            whole = len(found) if len(found) <= n else sum(_whole(graph, z) for z in found.tolist())
            if whole > n or (len(found) < n and not c.moves.extra) or not different:
                out.append(
                    f"the list has {len(np.unique(found, axis=0))} different operators with {w} marks instead of {n}"
                )
            if len(found) and not np.array_equal(
                sampler._share[w], np.arange(1, len(found) + 1) / len(found)
            ):
                out.append(f"the operators with {w} marks do not have the same share")
            weight = len(found) * halves
        else:
            slots = c.slots.get(w, 0)
            if slots // w != n:
                out.append(f"the slots for {w} marks: {slots} instead of {n} times {w}")
            weight = Fraction(slots, w) * halves
        if {**c.listed, **c.crude}.get(w, 0) != weight:
            out.append(
                f"the weight of the operators with {w} marks is not the one of their number and the price"
            )
    return out


# --------------------------------------------------------------------------------------------------
# The verdict and the rule
# --------------------------------------------------------------------------------------------------


@njit(cache=True)
def _lightest_classes(
    g: lightest._Arrays,
    s: lightest._State,
    syndrome: np.ndarray,
    own: np.ndarray,
    most: int,
    limit: int,
    odds: np.ndarray,
    hits: np.ndarray,
    pay: np.ndarray,
    keys: np.ndarray,
    counts: np.ndarray,
    mass: np.ndarray,
    first: np.ndarray,
) -> tuple[int, int, int, bool]:
    """All lightest explanations of a syndrome, where all marks weigh one and some explanation has
    at most ``most`` marks.

    Returns their weight; the number of different observables that they flip, which are written to
    ``keys`` with the numbers of explanations in ``counts`` and the sums of the products of the
    ``odds`` of their marks in ``mass``; the length of the first one whose observables are not
    ``own``, which is written to ``first``; and whether the search was finished within ``limit``
    nodes and ``len(keys)`` different observables.
    """
    top = min(most, -(-lightest._payments(g, syndrome, hits, pay) // g.scale))
    lightest._load(g, s, syndrome)
    weight, classes, length = -1, 0, 0
    mine = np.zeros(g.masks.shape[1], np.uint64)
    while True:
        answer = lightest._advance(g, s, top, limit)
        if answer == lightest._STOPPED:
            return weight, classes, length, False
        if answer == lightest._DONE:
            if weight >= 0 or top >= most:
                return weight, classes, length, weight >= 0
            top += 1
            s.now[lightest._FRESH] = 1
            continue
        edges = s.path[: s.now[lightest._DEPTH]]
        weight = top
        mine[:] = 0
        product = 1.0
        for q in edges:
            mine ^= g.masks[q]
            product *= odds[q]
        i = 0
        while i < classes and (keys[i] != mine).any():
            i += 1
        if i == classes:
            if classes == len(keys):
                return weight, classes, length, False
            keys[i], counts[i], mass[i] = mine, 0, 0.0
            classes += 1
        counts[i] += 1
        mass[i] += product
        if length == 0 and (mine != own).any():
            first[: len(edges)] = edges
            length = len(edges)


class Verdict(NamedTuple):
    """What the specifications say about a pattern of faults. ``low`` and ``high`` are two events
    whose probabilities lie below and above the rate of every decoder that meets the specification.
    """

    finished: bool
    """Whether the search for the lightest explanations came to an end. If not, nothing is known.
    """
    sure: bool
    """Every lightest explanation has the wrong observables: every decoder with the fewest marks
    fails.
    """
    possible: bool
    """Some lightest explanation has the wrong observables: some decoder with the fewest marks
    fails.
    """
    low: bool
    high: bool
    majority_low: bool
    majority_high: bool
    first: bool
    """The first lightest explanation that the search finds has the wrong observables. Answering
    with the first one is a decoder with the fewest marks.
    """
    wrong: tuple[int, ...]
    """The first lightest explanation with wrong observables, if a failure is possible."""
    least: bool = False
    """The lightest explanation with the least observables, read as a number with one bit for each
    observable, has the wrong ones. Answering with these is a decoder with the fewest marks, and the
    one that Lean defines as ``Graph.least``.
    """


_SAME = 1e-9
"""Two sums of probabilities that differ by a smaller part count as equal."""


class Judge:
    """Decides about patterns of faults with the specification alone: an exact search for all
    lightest explanations.

    **Ties.** A decoder answers the same for all patterns with one syndrome, so it cannot fail on
    all of them if the lightest explanations disagree. Let ``C`` be the observables of the lightest
    explanations of a syndrome, and for ``a`` in ``C`` let ``k(a)`` be the probability that the
    marks that were flipped are exactly a lightest explanation with the observables ``a``. A decoder
    with the fewest marks answers some ``a`` in ``C``. Among the patterns that are themselves
    lightest explanations it then fails on those with other observables, and their probability is
    least if ``k(a)`` is largest, and largest if ``k(a)`` is least. So with the events

    * ``low``: the pattern is a lightest explanation and its observables are not those with the
      largest ``k``, or it is not and every lightest explanation is wrong,
    * ``high``: the pattern is a lightest explanation and its observables are not those with the
      least ``k``, or it is not and some lightest explanation is wrong,

    every decoder with the fewest marks has ``Pr[low] <= rate <= Pr[high]``. If each syndrome has
    lightest explanations of the same probability for all observables in ``C``, the two events are
    the same for all patterns that are lightest explanations. For the specification *ties by
    majority*, ``C`` is replaced by the observables with the most lightest explanations. All this
    needs marks that are flipped independently; otherwise ``low`` and ``high`` are just the sure and
    the possible failures.
    """

    def __init__(self, graph: ClusterGraph, limit: int = LIMIT, odds: np.ndarray | None = None):
        """``odds[i]`` is ``p / (1 - p)`` for the probability ``p`` that mark ``i`` is flipped, if
        the marks are independent.
        """
        self.graph, self.limit, self.odds = graph, limit, odds
        self.hypergraph = hypergraph(graph)
        self._arrays = self.hypergraph._arrays
        self._state = lightest._state(self._arrays)
        words = self._arrays.masks.shape[1]
        self._hits, self._pay = (
            np.zeros(len(graph.edges), np.int64),
            np.zeros(graph.detectors, np.int64),
        )
        self._keys, self._counts = (
            np.zeros((MOST_CLASSES, words), np.uint64),
            np.zeros(MOST_CLASSES, np.int64),
        )
        self._mass = np.zeros(MOST_CLASSES)
        self._first = np.zeros(len(graph.edges), np.int64)
        self._masks = self._arrays.masks
        self._ones = np.ones(len(graph.edges))

    def outcome(self, marks: Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
        """The syndrome of a set of marks, and the observables that it flips, in words of 64
        bits.
        """
        syndrome = np.zeros(self.graph.detectors, dtype=np.bool_)
        own = np.zeros(self._masks.shape[1], dtype=np.uint64)
        for i in marks:
            for c in self.graph.edges[i]:
                syndrome[c] ^= True
            own ^= self._masks[i]
        return syndrome, own

    def classes(
        self, marks: Sequence[int]
    ) -> tuple[int, list[tuple[bool, int, float]], tuple[int, ...]] | None:
        """The weight of the lightest explanations of the syndrome of these marks; for each of their
        observables, in the order in which the search finds them, whether they are those of the
        marks, the number of lightest explanations and the sum of their odds; and the first lightest
        explanation with other observables. Nothing if the search was stopped.
        """
        syndrome, own = self.outcome(marks)
        keys, counts, mass = self._keys, self._counts, self._mass
        odds = self._ones if self.odds is None else self.odds
        arrays, room = (
            (self._arrays, self._state),
            (self._hits, self._pay, keys, counts, mass, self._first),
        )
        weight, classes, length, finished = _lightest_classes(
            *arrays, syndrome, own, len(marks), self.limit, odds, *room
        )
        if not finished:
            return None
        rows = [
            (bool((keys[i] == own).all()), int(counts[i]), float(mass[i])) for i in range(classes)
        ]
        return weight, rows, tuple(self._first[:length].tolist())

    def verdict(self, marks: Sequence[int]) -> Verdict:
        """The verdict for the pattern in which exactly these marks were flipped an odd number of
        times.
        """
        found = self.classes(marks)
        if found is None:
            return Verdict(False, False, True, False, True, False, True, False, ())
        weight, rows, wrong = found
        mine = [right for right, _, _ in rows]
        sure, possible = True not in mine, False in mine
        most = max(count for _, count, _ in rows)
        best = [count == most for _, count, _ in rows]
        majority_sure = not any(a and b for a, b in zip(mine, best))
        majority_possible = any(b and not a for a, b in zip(mine, best))
        numbers = [
            sum(int(word) << (64 * j) for j, word in enumerate(self._keys[i]))
            for i in range(len(rows))
        ]
        least = not mine[numbers.index(min(numbers))]
        if self.odds is None or weight < len(marks):
            return Verdict(
                True,
                sure,
                possible,
                sure,
                possible,
                majority_sure,
                majority_possible,
                not mine[0],
                wrong,
                least,
            )
        low, high = _ends(rows, [True] * len(rows))
        majority_low, majority_high = _ends(rows, best)
        return Verdict(
            True, sure, possible, low, high, majority_low, majority_high, not mine[0], wrong, least
        )


def _ends(rows: list[tuple[bool, int, float]], allowed: list[bool]) -> tuple[bool, bool]:
    """For a pattern that is a lightest explanation: whether its observables are not the allowed
    ones with the largest sum of odds, and whether they are not those with the least. Among sums
    that are equal the first one counts.
    """
    mass = [m for (_, _, m), ok in zip(rows, allowed) if ok]
    large, small = max(mass), min(mass)
    first_large = next(
        i for i, ((_, _, m), ok) in enumerate(zip(rows, allowed)) if ok and m >= large * (1 - _SAME)
    )
    first_small = next(
        i for i, ((_, _, m), ok) in enumerate(zip(rows, allowed)) if ok and m <= small * (1 + _SAME)
    )
    return not rows[first_large][0], not rows[first_small][0]


def hypergraph(graph: ClusterGraph) -> Hypergraph:
    """The marks of the graph as edges of weight one, with their prices as probabilities."""
    edges = [
        (1, ends, [i for i in range(graph.observables) if flips >> i & 1])
        for ends, flips in zip(graph.edges, graph.flips)
    ]
    return Hypergraph(edges, graph.detectors, graph.observables, [float(p) for p in graph.prices])


def first_operator(graph: ClusterGraph, marks: Sequence[int]) -> tuple[int, ...]:
    """An irreducible logical operator inside a set of marks that violates no detector and flips an
    observable.

    Which one is a matter of a fixed rule: as long as the set contains a smaller one that violates
    no detector, take the first such part that an elimination finds if it flips an observable, and
    the rest otherwise.
    """
    x = sorted(marks)
    while True:
        basis: dict[int, tuple[int, int]] = {}
        part = 0
        for j, e in enumerate(x):
            v, members = sum(1 << c for c in graph.edges[e]), 1 << j
            while v:
                low = v & -v
                if low not in basis:
                    basis[low] = (v, members)
                    break
                v, members = v ^ basis[low][0], members ^ basis[low][1]
            else:
                if part:  # a second part that violates no detector: the set is not irreducible
                    break
                part = members
        else:
            if part != (1 << len(x)) - 1:
                raise ValueError("the marks violate a detector")
            if not _flips(graph, x):
                raise ValueError("the marks flip no observable")
            return tuple(x)
        inner = [e for j, e in enumerate(x) if part >> j & 1]
        x = inner if _flips(graph, inner) else [e for j, e in enumerate(x) if not part >> j & 1]


def selected_way(
    graph: ClusterGraph, top: int, pattern: dict[int, int], wrong: Sequence[int]
) -> tuple[tuple[int, ...], tuple[int, ...], dict[int, int]] | None:
    """**The rule.** The way that is selected for a pattern on which a failure is possible: the
    operator, its half, and for each mark of the half the operation. ``pattern`` has the mark of
    each operation that flips one, and ``wrong`` is the first lightest explanation of its syndrome
    with wrong observables. Nothing if the operator has more than ``top`` marks.
    """
    times: dict[int, int] = {}
    first: dict[int, int] = {}
    for op in sorted(pattern):
        i = pattern[op]
        times[i] = times.get(i, 0) + 1
        first.setdefault(i, op)
    odd = {i for i, n in times.items() if n % 2}
    z = first_operator(graph, sorted(odd.symmetric_difference(wrong)))
    if len(z) > top:
        return None
    half = tuple(i for i in z if i in odd)[: (len(z) + 1) // 2]
    if 2 * len(half) < len(z):
        raise AssertionError("less than half of the operator has occurred")
    return z, half, {first[i]: i for i in half}


def _flips(graph: ClusterGraph, marks: Sequence[int]) -> int:
    """The observables that a set of marks flips."""
    out = 0
    for i in marks:
        out ^= graph.flips[i]
    return out


# --------------------------------------------------------------------------------------------------
# Draws
# --------------------------------------------------------------------------------------------------


def lower_limit(draws: int, hits: int, risk: float) -> float:
    """The lower limit of Clopper and Pearson for a probability: for every smaller one at least so
    many hits have at most the probability ``risk``.
    """
    return float(beta.ppf(risk, hits, draws - hits + 1)) if hits else 0.0


def upper_limit(draws: int, hits: int, risk: float) -> float:
    """The upper limit: for every larger probability at most so many hits have at most the
    probability ``risk``.
    """
    return float(beta.isf(risk, hits + 1, draws - hits)) if hits < draws else 1.0


@dataclass
class Draws:
    """What a number of draws has given."""

    bound: Fraction
    """``U``: each pair of the list was chosen with the probability ``weight / U``."""
    tail: Fraction
    """A bound for the probability of the failures that the list does not cover."""
    draws: int = 0
    operators: int = 0
    """Draws that were not void in step 1."""
    patterns: int = 0
    """Draws that were not void in step 2."""
    covered: int = 0
    """Draws that were accepted."""
    accepted: int = 0
    """Accepted draws on which some decoder with the fewest marks fails. If the rule decides, these
    are all.
    """
    sure: int = 0
    """Accepted draws on which every decoder with the fewest marks fails."""
    low: int = 0
    """Accepted draws in the event ``low`` of :class:`Judge` for the specification "fewest marks".
    """
    high: int = 0
    majority_low: int = 0
    majority_high: int = 0
    first: int = 0
    """Accepted draws on which the decoder fails that answers with the first lightest explanation of
    the search.
    """
    least: int = 0
    """Accepted draws on which the decoder fails that answers with the least observables of a
    lightest explanation.
    """
    undecided: int = 0
    """Draws for which the search for the lightest explanations was stopped. They count for the
    upper limits only.
    """
    failures: dict[str, int] = field(default_factory=dict)
    """For each decoder that was run the number of accepted draws on which it failed."""
    sizes: dict[int, int] = field(default_factory=dict)
    """The accepted draws by the size of the operator."""
    decoded: float = 1.0
    """The share of the accepted draws that the decoders have seen."""
    shown: int = 0
    """The number of accepted draws that the decoders have seen."""
    cross: dict[str, list[int]] = field(default_factory=dict)
    """For each decoder, among the draws that it has seen: how many it got wrong and right where
    every decoder with the fewest marks fails; the same where some of them fail and some do not; and
    the same where none of them fails.
    """
    seconds: float = 0.0

    def __add__(self, other: Draws) -> Draws:
        if (self.bound, self.tail) != (other.bound, other.tail):
            raise ValueError("draws of different lists")
        if self.decoded != other.decoded:
            raise ValueError("draws with different shares for the decoders")
        out = Draws(self.bound, self.tail, decoded=self.decoded)
        for name in (
            "draws",
            "operators",
            "patterns",
            "covered",
            "accepted",
            "sure",
            "low",
            "high",
            "majority_low",
            "majority_high",
            "first",
            "least",
            "undecided",
        ):
            setattr(out, name, getattr(self, name) + getattr(other, name))
        out.failures = {
            k: self.failures.get(k, 0) + other.failures.get(k, 0)
            for k in {*self.failures, *other.failures}
        }
        out.sizes = {
            k: self.sizes.get(k, 0) + other.sizes.get(k, 0) for k in {*self.sizes, *other.sizes}
        }
        out.seconds = self.seconds + other.seconds
        out.shown = self.shown + other.shown
        for name in {*self.cross, *other.cross}:
            out.cross[name] = [
                a + b for a, b in zip(self.cross.get(name, [0] * 6), other.cross.get(name, [0] * 6))
            ]
        return out

    def limits(self, confidence: float = 0.999, kind: str = "fewest") -> tuple[float, float]:
        """Limits for the rate of every decoder that meets a specification: ``"fewest"`` marks, or
        ties by ``"majority"``. The kind ``"patterns"`` is for the fewest marks as well, but without
        the argument about ties: it counts the sure and the possible failures. The kinds ``"least"``
        and ``"first"`` are for one decoder with the fewest marks each: the one that answers with
        the least observables of a lightest explanation, and the one that answers with the first
        lightest explanation of the search. The name of a decoder that was run gives limits for this
        decoder, which hold if it explains every syndrome with the fewest marks.

        If the draws follow the law, both limits hold with at least the given confidence: each side
        has half of the risk.
        """
        risk = (1 - confidence) / 2
        if kind in self.failures:
            U = float(self.bound) / self.decoded
            hits = self.failures[kind]
            return U * lower_limit(self.draws, hits, risk), U * upper_limit(
                self.draws, hits, risk
            ) + float(self.tail)
        else:
            pairs = {
                "patterns": (self.sure, self.accepted),
                "fewest": (self.low, self.high),
                "first": (self.first, self.first),
            }
            pairs["least"] = (self.least, self.least)
            low, high = pairs.get(kind, (self.majority_low, self.majority_high))
        U = float(self.bound)
        return U * lower_limit(self.draws, low, risk), U * upper_limit(
            self.draws, high + self.undecided, risk
        ) + float(self.tail)

    def lower(self, decoder: str, confidence: float = 0.999) -> float:
        """A lower limit for the rate of a decoder that was run on the accepted draws, with the
        given confidence.
        """
        return (
            float(self.bound)
            / self.decoded
            * lower_limit(self.draws, self.failures[decoder], 1 - confidence)
        )

    def estimate(self, kind: str = "possible") -> float:
        """``U`` times the share of the accepted draws of a kind: ``"possible"``, ``"sure"``, or the
        name of a decoder.
        """
        if kind in self.failures:
            return float(self.bound) / self.decoded * self.failures[kind] / max(self.draws, 1)
        hits = self.accepted if kind == "possible" else getattr(self, kind)
        return float(self.bound) * hits / max(self.draws, 1)


class Sampler:
    """Draws patterns of faults from the list behind a union bound, see the comment of this
    module.
    """

    def __init__(
        self,
        circuit: stim.Circuit,
        cover: Cover,
        decoders: dict[str, Callable[[np.ndarray], np.ndarray]] | Sequence[str] = (),
        *,
        bound: Fraction | None = None,
        limit: int = LIMIT,
        threads: int = 4,
        count_ways: bool = False,
        decoded: float = 1.0,
    ):
        """Args:
        decoders: decoders to run on the accepted patterns, by their names in
        ``lightest.PROPOSERS``, or functions from
            rows of detection events to rows of marks.
        bound: ``U``, if it shall be larger than the count of the cover, for example a number that
        Lean has checked. limit: nodes after which the search for the lightest explanations of a
        pattern gives up. count_ways: accept a draw with the probability ``1 / M``, where ``M`` is
        the number of ways to find its pattern,
            instead of asking the rule. This needs a cover in which all operators are known one by
            one.
        decoded: the decoders see each accepted draw with this probability only, which saves time.
        For them ``U`` is
            larger by this factor.
        """
        if not 0 < decoded <= 1:
            raise ValueError("a share between zero and one is expected")
        self.decoded = decoded
        self.keep: list[tuple[int, ...]] | None = None
        """If this is a list, the marks of each accepted pattern are added to it, for a look at
        single draws.
        """
        self.cover, self.graph, self.threads = cover, cover.graph, threads
        self.noise = noise(circuit, cover.graph)
        self.judge = Judge(cover.graph, limit, self.noise.odds)
        self.bound = cover.bound if bound is None else Fraction(bound)
        if self.bound < cover.bound:
            raise ValueError("the bound is less than the sum of the weights of the list")
        if count_ways and cover.crude:
            raise ValueError("the ways can only be counted if all operators are known one by one")
        self.count_ways = count_ways
        if not isinstance(decoders, dict):
            decoders = {name: lightest.PROPOSERS[name](self.judge.hypergraph) for name in decoders}
        self.decoders = decoders
        self.largest = float(cover.graph.largest)
        self._own = cover.own_prices
        # the weight of each operator that is known, as a share of all of its size
        self._share: dict[int, np.ndarray] = {}
        for w, rows in cover.operators.items():
            k = (w + 1) // 2
            value: dict[tuple[float, ...], float] = {}
            weights = []
            for z in rows.tolist():
                prices = tuple(self.noise.price[z].tolist())
                if prices not in value:
                    value[prices] = _symmetric_floats(prices, k)[0][k] if self._own else 1.0
                weights.append(value[prices])
            self._share[w] = np.cumsum(weights) / sum(weights)
        self._pairs: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    # ----------------------------------------------------------------------------------------------
    # step 1

    def _operators(
        self, rng: np.random.Generator, draws: int, result: Draws
    ) -> list[tuple[np.ndarray, bool]]:
        """Step 1 for a number of draws: the operators of those that are not void, each with a flag
        that says whether it is known one by one. The halves are chosen later.
        """
        c = self.cover
        sizes = [*c.listed, *c.crude]
        chance = [float(x / self.bound) for x in (*c.listed.values(), *c.crude.values())]
        shares = np.array(chance + [max(0.0, 1 - sum(chance))])
        many = rng.multinomial(draws, shares / shares.sum())
        out: list[tuple[np.ndarray, bool]] = []
        jobs = []
        for i, (w, n) in enumerate(zip(sizes, many.tolist())):
            if n == 0:
                continue
            if i < len(c.listed):
                rows = c.operators[w][
                    np.searchsorted(self._share[w], rng.random(n), side="right").clip(
                        max=len(c.operators[w]) - 1
                    )
                ]
                out += [(row, True) for row in rows]
                continue
            if w not in self._pairs:
                self._pairs[w] = c.pairs(w)
            chunk = max(1, min(n, 4_000_000))
            for a in range(0, n, chunk):
                jobs.append((w, min(chunk, n - a), int(rng.integers(1 << 62))))

        def work(job: tuple[int, int, int]) -> tuple[list[np.ndarray], int]:
            w, n, seed = job
            state, found, done = np.array([seed], dtype=np.uint64), [], 0
            counts = np.zeros(2, np.int64)
            while done < n:
                room = np.zeros(w * 4096, dtype=np.int64)
                more, hits = _draw_slots(
                    c.tables, c.tree, w, n - done, state, *self._pairs[w], room, counts
                )
                done += more
                found.append(room[: hits * w].reshape(hits, w))
            return found, int(counts[0])

        if jobs:
            with ThreadPoolExecutor(max_workers=self.threads) as pool:
                for found, broken in pool.map(work, jobs):
                    if broken:
                        raise AssertionError(
                            f"{broken} sets have more cycles than the count allows for"
                        )
                    out += [(row, False) for part in found for row in part]
        result.operators += len(out)
        return out

    # ----------------------------------------------------------------------------------------------
    # steps 2 and 3

    def _pattern(
        self, rng: np.random.Generator, z: np.ndarray, known: bool
    ) -> tuple[tuple[int, ...], dict[int, int], dict[int, int]] | None:
        """Steps 2 and 3 for an operator: its half, the operation that each mark of the half has
        chosen, and the pattern, as the mark of each operation that flips one. Nothing if the draw
        is void.
        """
        w, noise = len(z), self.noise
        k = (w + 1) // 2
        prices = noise.price[z]
        if known and self._own and prices.min() != prices.max():
            _, table = _symmetric_floats(prices.tolist(), k)
            half, need = [], k
            # the mark is in the half with the share that the halves with it have
            for j in range(w):
                if need and rng.random() * table[j][need] < prices[j] * table[j + 1][need - 1]:
                    half.append(int(z[j]))
                    need -= 1
        else:
            half = sorted(z[rng.choice(w, k, replace=False)].tolist())
        forced: dict[int, int] = {}
        for i in half:
            x = rng.random() * (noise.price[i] if known and self._own else self.largest)
            for op, p in noise.sources[i]:  # noqa: B007 (the last one is used below)
                x -= p
                if x < 0:
                    break
            else:
                return None
            if op in forced:
                return None
            forced[op] = i
        return tuple(half), forced, noise.pattern(rng, forced)

    # ----------------------------------------------------------------------------------------------
    # step 4

    def ways(self, pattern: dict[int, int]) -> int:
        """``M``: in how many ways the pattern can be found, if all operators are known one by
        one.
        """
        times = np.zeros(len(self.graph.edges), dtype=object)
        for i in pattern.values():
            times[i] += 1
        total = 0
        for w, rows in self.cover.operators.items():
            k = (w + 1) // 2
            table = [np.ones(len(rows), dtype=object)] + [
                np.zeros(len(rows), dtype=object) for _ in range(k)
            ]
            for column in times[rows].T:
                for j in range(k, 0, -1):
                    table[j] = table[j] + column * table[j - 1]
            total += int(table[k].sum())
        return total

    # ----------------------------------------------------------------------------------------------
    # all steps

    def run(self, draws: int, seed: int = 0, block: int = 20_000_000) -> Draws:
        """So many draws. The same seed gives the same result, whatever the number of threads is."""
        began = time.time()
        rng = np.random.default_rng(seed)
        result = Draws(
            self.bound,
            self.cover.tail,
            failures=dict.fromkeys(self.decoders, 0),
            decoded=self.decoded,
        )
        kept_syndromes, kept_flips, kept_events = [], [], []
        known_share = float(sum(self.cover.listed.values(), Fraction(0)) / self.bound)
        # the operators of a block are kept in memory
        block = max(1, min(block, int(200_000 / max(known_share, 1e-9))))
        for a in range(0, draws, block):
            for z, known in self._operators(rng, min(block, draws - a), result):
                made = self._pattern(rng, z, known)
                if made is None:
                    continue
                half, forced, pattern = made
                result.patterns += 1
                times: dict[int, int] = {}
                for i in pattern.values():
                    times[i] = times.get(i, 0) + 1
                odd = sorted(i for i, n in times.items() if n % 2)
                verdict = self.judge.verdict(odd)
                if not verdict.finished:
                    result.undecided += 1
                    continue
                if self.count_ways:
                    if rng.random() * self.ways(pattern) >= 1:
                        continue
                else:
                    if not verdict.possible:
                        continue
                    chosen = selected_way(self.graph, self.cover.top, pattern, verdict.wrong)
                    if (
                        chosen is None
                        or chosen[0] != tuple(z.tolist())
                        or chosen[1] != half
                        or chosen[2] != forced
                    ):
                        continue
                result.covered += 1
                if self.decoders and (self.decoded == 1 or rng.random() < self.decoded):
                    syndrome, own = self.judge.outcome(odd)
                    kept_syndromes.append(syndrome)
                    kept_flips.append(own)
                    kept_events.append((verdict.low, verdict.high))
                if not verdict.possible:
                    continue
                result.accepted += 1
                if self.keep is not None:
                    self.keep.append(tuple(int(i) for i in odd))
                result.sure += verdict.sure
                result.low += verdict.low
                result.high += verdict.high
                result.majority_low += verdict.majority_low
                result.majority_high += verdict.majority_high
                result.first += verdict.first
                result.least += verdict.least
                result.sizes[len(z)] = result.sizes.get(len(z), 0) + 1
        result.draws = draws
        if kept_syndromes and self.decoders:
            syndromes = np.array(kept_syndromes, dtype=np.uint8)
            flips = np.array(kept_flips, dtype=np.uint64)
            h = self.judge.hypergraph
            for name, propose in self.decoders.items():
                answers = lightest._words(h.outcomes(propose(syndromes))[1])
                fails = (answers != flips).any(1)
                result.failures[name] += int(fails.sum())
                low, high = np.array(kept_events, dtype=bool).T
                table = result.cross.setdefault(name, [0] * 6)
                for k, part in enumerate(
                    (
                        low & fails,
                        low & ~fails,
                        high & ~low & fails,
                        high & ~low & ~fails,
                        ~high & fails,
                        ~high & ~fails,
                    )
                ):
                    table[k] += int(part.sum())
            result.shown += len(kept_events)
        result.seconds = time.time() - began
        return result


def _symmetric_floats(prices: Sequence[float], k: int) -> tuple[list[float], list[list[float]]]:
    """The sums of the products of ``0, ..., k`` of these numbers, and the same for the numbers from
    each place on.
    """
    table = [[1.0] + [0.0] * k for _ in range(len(prices) + 1)]
    for j in range(len(prices) - 1, -1, -1):
        for i in range(1, k + 1):
            table[j][i] = table[j + 1][i] + prices[j] * table[j + 1][i - 1]
    return table[0], table


# --------------------------------------------------------------------------------------------------
# With a certificate: the limits as theorems
# --------------------------------------------------------------------------------------------------

SPECIFICATIONS = {
    "least": "the decoder `Graph.least`, which answers each syndrome with the least observables of its lightest explanations, "
    "read as a number with one bit for each observable",
    "first": "the decoder that answers each syndrome with the first lightest explanation of a fixed search",
}
"""The decoders with the fewest symptoms whose mistakes the judge of the draws can count. The first
one is a definition in Lean; the second one is defined by this program only.
"""


def first_part(forest: Forest, price: Fraction, top: int) -> Fraction:
    """The first part of the union bound for logical operators with at most ``top`` marks, as Lean
    computes it: with the numbers of logical operators that the certificate proves, and one price
    for all marks.
    """
    terms = (
        forest.count(w) * math.comb(w, (w + 1) // 2) * price ** ((w + 1) // 2)
        for w in range(1, top + 1)
    )
    return sum(terms, Fraction(0))


def _word(name: str, taken: set[str]) -> str:
    """A name of letters for a theorem about a decoder."""
    word = "".join(c for c in name if c.isalpha()) or "other"
    reserved = {
        "draw",
        "unlikely",
        "proper",
        "drawn",
        "confidence",
        "rule",
        "rest",
        "bound",
        "low",
        "high",
    }
    reserved |= {"channels", "acting", "apart"}
    while word in taken or word in reserved or word.startswith("decoder") or word.endswith("Low"):
        word = "other" + word.removesuffix("Low") + "x"
    taken.add(word)
    return word


def limits_from_draws(
    base: Certificate,
    draws: int,
    confidence: float | str,
    seed: int | None,
    second_kernel: bool = False,
    *,
    specification: str | None = "least",
    decoders: dict[str, Callable[[np.ndarray], np.ndarray]] | Sequence[str] = (),
    top: int | None = None,
    threads: int = 2,
    limit: int = LIMIT,
    states: int = 20_000_000,
    memory: int = 6000,
) -> Certificate:
    """What :meth:`scalerqec.certify.Certificate.drawn` does for a certificate of the cluster route.

    The draws use the bound that Lean checks: ``U`` is at least the first part of the union bound
    with the numbers of logical operators that the certificate proves, each symptom has the largest
    price, and the parity lemma is not used. So ``U`` is somewhat larger than the least number that
    this program could draw with (:meth:`Cover.bound` with its defaults), and the limits need more
    draws by this factor; in return Lean checks the bound itself. That this program draws each
    operator of the list with its probability, and leaves none out, is still only tested, not
    proved.

    Args:
        specification: the decoder with the fewest symptoms whose mistakes are counted, a key of
            :data:`SPECIFICATIONS`, or nothing. Its limits are close from both sides.
        decoders: decoders to run on the accepted draws, as for :class:`Sampler`. Each gets a lower
            limit.
        top: logical operators with up to so many symptoms are on the list; by default enough for
            the rest to be negligible.
        threads, limit: as for :class:`Sampler`.
        states: the largest number of states of the search for logical operators, which is repeated
            here.
        memory: megabytes for Lean.
    """
    from decimal import Decimal

    from .certificate import new_files

    if base.route != "cluster":
        raise Unsupported("these draws need a certificate from the cluster route")
    if specification is not None and specification not in SPECIFICATIONS:
        raise ValueError(
            f"unknown specification {specification!r}: pass {' or '.join(map(repr, SPECIFICATIONS))}, or None"
        )
    risk = 1 - Decimal(str(confidence))
    if not 0 < risk < 1:
        raise ValueError("the confidence lies between zero and one")
    if draws < 1:
        raise ValueError("at least one draw is needed")
    with new_files(base.directory, "Drawn") as name:
        return _limits_from_draws(
            base,
            name,
            draws,
            risk,
            seed,
            second_kernel,
            specification,
            decoders,
            top,
            threads,
            limit,
            states,
            memory,
        )


def _limits_from_draws(
    base: Certificate,
    name: str,
    draws: int,
    risk: Decimal,
    seed: int | None,
    second_kernel: bool,
    specification: str | None,
    decoders: dict[str, Callable[[np.ndarray], np.ndarray]] | Sequence[str],
    top: int | None,
    threads: int,
    limit: int,
    states: int,
    memory: int,
) -> Certificate:
    """The same, with files whose names begin with ``name``. The limits are wrong with the
    probability ``risk`` at most.
    """
    import json
    import re
    import textwrap

    from . import lean
    from .certificate import HEADER, NO_LIMIT, Claim, _rounded_up, finish, write
    from .certificate import Certificate as Result
    from .symptoms import symptom_graph

    folder = base.directory
    circuit = stim.Circuit.from_file(folder / "circuit.stim")
    out = Result("drawn", [], folder, faults=base.faults, distance=base.distance)

    # the list, and the bound that Lean will check
    start = time.time()
    graph = cluster.cluster_graph(circuit)
    moves = cluster.symmetries(graph)
    list_ = cover(
        graph, moves, base.size["searched"], top, limit=states, parity=False, own_prices=False
    )
    price = graph.largest
    least = max(list_.bound, first_part(list_.forest, price, list_.top))
    bound = Fraction(*_rounded_up(least))
    out.seconds["search"] = time.time() - start

    # the draws
    start = time.time()
    if seed is None:
        seed = int(np.random.SeedSequence().generate_state(1, np.uint64)[0] >> 1)
    sampler = Sampler(circuit, list_, decoders, bound=bound, limit=limit, threads=threads)
    found = sampler.run(draws, seed)
    out.seconds["draws"] = time.time() - start
    possible = found.accepted + found.undecided
    counted = {"least": found.least, "first": found.first}.get(specification or "", 0)
    taken: set[str] = set()
    words = {decoder: _word(decoder, taken) for decoder in found.failures}
    lines = [f"draws {draws}", f"sure {found.sure}", f"possible {possible}"]
    if specification:
        lines.append(f"wrong {counted} {counted + found.undecided}")
    lines += [f"lower {words[decoder]} {failures}" for decoder, failures in found.failures.items()]
    lines += [f"top {list_.top}", f"price {price.numerator} {price.denominator}"]
    lines += [f"bound {bound.numerator} {bound.denominator}", f"confidence {1 - risk:f}"]
    write(folder, f"{name}.txt", "\n".join(lines) + "\n")
    out.size = {
        x: getattr(found, x)
        for x in ("draws", "sure", "accepted", "least", "first", "undecided", "low", "high")
    }
    out.size["top"] = list_.top

    # the proof
    imports = "import Proof\nimport LerProof.LoadDrawnCluster\nimport LerProof.ShowOperations\n"
    commands = f'drawn_cluster_certificate draws from run "{name}.txt"\n{NO_LIMIT}show_statement run "{name}statement.txt"\n'
    commands += f'{NO_LIMIT}show_symptom_operations run.circuit run.graph "{name}operations.txt"\n'
    commands += f'{NO_LIMIT}show_operators run {list_.top} "{name}list.txt"\n'
    write(folder, f"{name}Proof.lean", imports + HEADER + NO_LIMIT + commands)
    result = lean.compile_file(folder, f"{name}Proof", memory=memory)
    out.seconds["proof"] = result.seconds
    if wrong := list_differences(folder / f"{name}list.txt", sampler):
        raise lean.LeanError(
            f"the draws do not come from the list in the theorems: {'; '.join(wrong[:3])}"
        )
    if wrong := noise_differences(folder / f"{name}operations.txt", sampler):
        raise lean.LeanError(
            f"the draws do not come from the operations in the theorems: {'; '.join(wrong[:3])}"
        )
    message = next(
        m
        for m in result.messages
        if m.startswith("logical error rate of each decoder within the contract")
    )

    def numbers(pattern: str) -> tuple[int, ...]:
        match = re.search(pattern, message)
        if match is None:
            raise lean.LeanError(f"the message of Lean has no part {pattern!r}")
        return tuple(map(int, match.groups()))

    def lean_number(x: Fraction) -> str:
        return "(0 : Rat)" if x == 0 else f"({x.numerator} : Rat) / {x.denominator}"

    def ratio(a: int, b: int) -> str:
        """A limit as Lean has stated it."""
        return "(0 : Rat)" if a == 0 else f"({a} : Rat) / {b}"

    def cast(a: int, b: int) -> str:
        return f"((({a} : Nat) : Rat) / ({b} : Nat))"

    def wrapped(text: str) -> str:
        return "\n".join(textwrap.wrap(f"{text}.", 120))

    a, b, c, d = numbers(r"within the contract at least (\d+)/(\d+) and at most (\d+)/(\d+)")
    x, y, most, den = numbers(r"with the bound (\d+)/(\d+) and the price (\d+)/(\d+)")
    t1, t2 = numbers(r"faults: at most (\d+)/(\d+)")
    if not Fraction(x, y) == bound == sampler.bound or Fraction(most, den) != price:
        raise lean.LeanError("the theorems are about another bound or another price than the draws")
    low, high = Fraction(a, b), Fraction(c, d)
    side = Fraction(risk) / 2
    half = list_.top // 2
    fewest = "Every decoder that explains each syndrome with the fewest symptoms"
    made = f"The draws were made with the bound U = {bound.numerator}/{bound.denominator}, about {float(bound):.6g}"
    unchecked = (
        f"{made}.  Lean does not check that the draws were independent and had this law for such a rule, nor that they were counted "
        "correctly"
    )
    law = (
        "The law of one draw, with the steps of `Drawn.drawBy`.  The list has every half of every irreducible logical "
        f"operator with at most {list_.top} symptoms (`Graph.halves`).  Each symptom has the price {price}, the largest "
        "price of a symptom of the circuit, and the number after it is at least the sum of the products of the prices, by "
        f"the numbers of logical operators that the certificate proves: it is U, about {float(bound):.6g}.  The noise is that of "
        "the operations `run.circuit.symptomChannels run.graph`, a list that is computed from the circuit: one channel for "
        "each noisy operation, with the probability of each fault and the symptom that it causes.  The draw is accepted if `rule` names its half for "
        "the pattern of faults, and then with one divided by the number of ways to find the pattern from this half"
    )
    same = (
        "The operations in the law of a draw are those of the circuit.  The faults of one operation exclude each other, all "
        "faults behind a symptom together have at most its price, and the circuit ends with a syndrome and observables exactly "
        "as often as the operations leave symptoms that show them"
    )
    asked = (
        "for each pattern of faults on which some decoder within the contract fails, it names a half of a logical operator on the "
        f"list whose symptoms were all flipped, unless more than {half} symptoms were flipped an odd number of times"
    )
    rules = f"There is a rule as the theorems ask for: {asked}"
    rare = (
        f"One of two events has a probability of at most {float(side):g}: that among {draws} independent draws at least "
        f"{found.sure} are accepted on which all these decoders fail, or that at most {possible} are accepted on which one of "
        "them may fail"
    )
    said = (
        f"{fewest} has a logical error rate of at least {float(low):.5g} and at most {float(high):.5g}, or so many sure "
        f"failures or so few possible ones among {draws} draws have a probability of at most {float(side):g}.  {unchecked}"
    )
    worth = f"Limits that are found in this way from {draws} draws are wrong with a probability of at most {float(risk):g}"
    guesses = (
        "Here `guess₁` and `guess₂` stand for any way to guess the limits for all numbers of failures: a guess that does not "
        "pass the check of the proof is replaced by a trivial limit.  The upper limit has the probability of more than "
        f"{half} faults in it"
    )
    keys = dict(
        top=list_.top,
        n=draws,
        U=cast(x, y),
        q=cast(most, den),
        rest=cast(t1, t2),
        side=lean_number(side),
        risk=lean_number(2 * side),
        given=f"{draws} {side.numerator} {side.denominator}",
        sure="Chance.number (Drawn.Sure run.graph 0) l",
        possible="Chance.number (Drawn.Maybe run.graph 0) l",
        wrong="Chance.number (Drawn.Wrong run.graph D) l",
    )
    text = _CLAIMS.format(
        law=wrapped(law),
        rules=wrapped(rules),
        same=wrapped(same),
        rare=wrapped(rare),
        said=wrapped(said),
        guesses=wrapped(f"{worth}.  {guesses}"),
        a=found.sure,
        b=possible,
        low=ratio(a, b),
        high=ratio(c, d),
        **keys,
    )
    law_is_one = "The law of one draw in these theorems is a law: none of its probabilities is negative, and they add up to one"
    out.claims = [
        Claim("drawn_limits", said, low, high),
        Claim("drawn_confidence", worth),
        Claim("oneDraw_proper", law_is_one),
        Claim("rule_exists", rules),
        Claim("operations", same),
    ]
    out.lower_limit, out.limit, out.confidence = low, high, f"{1 - risk:f}"
    out.notes.append(
        f"{found.sure} of {draws} draws were accepted and are failures of all these decoders, {found.accepted} were accepted "
        f"and are failures of some, and for {found.undecided} the search for the lightest explanations was stopped (they "
        "count for the upper limits only); Lean cannot check this, nor that the draws were independent and had the law in "
        "the theorem for a rule with the property that the theorem asks for"
    )
    if specification:
        a, b, c, d = numbers(
            r"of the decoder that is wrong on \d+ to \d+ draws at least (\d+)/(\d+) and at most (\d+)/(\d+)"
        )
        low, high = Fraction(a, b), Fraction(c, d)
        which = SPECIFICATIONS[specification]
        program = (
            f"The program counted {counted} accepted draws on which {which}, is wrong"
            + (
                f", and {found.undecided} more on which this is not known"
                if found.undecided
                else ""
            )
            + f".  {made}"
            + ".  Lean does not check that the draws were independent and had this law for such a rule, nor that the program "
            "computes this decoder"
        )
        rare_one = (
            f"One of two events has a probability of at most {float(side):g}: that among {draws} independent draws at least "
            f"{counted} are accepted on which the decoder `D` is wrong, or that at most {counted + found.undecided} are"
        )
        said_one = (
            "A decoder that explains each syndrome with the fewest symptoms has a logical error rate of at least "
            f"{float(low):.5g} and at most {float(high):.5g}, or the numbers of accepted draws on which this very decoder is "
            f"wrong have a probability of at most {float(side):g}.  This rests on an identity: its rate is the bound times "
            f"the probability that a draw is accepted and the decoder is wrong, up to the probability of more than {half} "
            f"faults.  {program}"
        )
        worth_one = f"For one such decoder: {worth[0].lower()}{worth[1:]}"
        text += _ONE.format(
            rare=wrapped(rare_one),
            said=wrapped(said_one),
            guesses=wrapped(f"{worth_one}.  {guesses}"),
            a=counted,
            b=counted + found.undecided,
            low=ratio(a, b),
            high=ratio(c, d),
            **keys,
        )
        out.claims += [
            Claim("decoder_limits", said_one, low, high),
            Claim("decoder_confidence", worth_one),
        ]
        if specification == "least":
            said_least = (
                f"{which[0].upper()}{which[1:]}, has a logical error rate of at least {float(low):.5g} and at most "
                f"{float(high):.5g}, or these numbers of draws were unlikely: at least {counted} accepted draws among {draws} on "
                f"which it is wrong have a probability of at most {float(side):g}, or at most {counted + found.undecided} do.  "
                "Nothing is assumed about this decoder, because it is a definition in Lean and proved to keep the contract.  "
                f"The draws are accepted by a rule that is only known to be one of these: {asked}.  `rule_exists` says that "
                f"there is such a rule.  {program}"
            )
            text += _LEAST.format(
                said=wrapped(said_least), low=ratio(a, b), high=ratio(c, d), top=list_.top
            )
            out.claims.append(Claim("least_limits", said_least, low, high))
        out.decoder_limits["Graph.least" if specification == "least" else specification] = low, high
        out.notes.append(
            f"{counted} accepted draws are failures of {which}; Lean cannot check that the program that judged the draws "
            "computes this decoder"
        )
    for decoder, word in words.items():
        a, b = numbers(rf"\({word}\) at least (\d+)/(\d+)")
        said_lower = (
            f"A decoder, with or without a contract, has a logical error rate of at least {a / b:.5g}, or at least "
            f"{found.failures[decoder]} accepted draws among {draws} on which it is wrong have a probability of at most "
            f"{float(side):g}.  The program counted so many for the decoder {decoder}.  {made}.  Lean does not check that the draws "
            "were independent and had this law, nor that the program ran this decoder"
        )
        text += _LOWER.format(
            said=wrapped(said_lower), word=word, low=ratio(a, b), k=found.failures[decoder], **keys
        )
        out.claims.append(Claim(f"lower_{word}", said_lower, Fraction(a, b)))
        out.decoder_limits[decoder] = Fraction(a, b), None
        out.notes.append(
            f"{found.failures[decoder]} accepted draws are failures of the decoder {decoder}, which Lean cannot check"
        )
    if out.limit == 1:
        out.notes.append(
            "so few draws give no better upper limit than one for all decoders within the contract"
        )
    out.notes.append(
        "the program drew from the list in the theorems: its prices, start edges, numbers of logical operators and their weights "
        "are those that Lean has printed from the compiled proof"
    )
    out.notes.append(
        lean.same_operations(sampler.noise.ops, "run.circuit.symptomChannels run.graph")
    )
    out.notes.append(f"the seed of the draws is {seed}")
    out.notes.append(
        f"the bound of the draws is {float(bound):.6g}; the list alone needs {float(list_.bound):.6g}, and with the parity "
        f"lemma and the prices of the symptoms {float(list_.priced(graph, list_.top).bound):.6g}"
    )
    edges = symptom_graph(graph)
    finish(folder, out, text, read_circuit(circuit), edges, None, second_kernel, name, "symptoms")
    write(folder, f"{name}summary.json", json.dumps(out.summary(), indent=1) + "\n")
    return out


_CLAIMS = """/-- {law} -/
noncomputable def oneDraw (rule : Drawn.Tally → Nat) : Chance (Option Drawn.Tally) :=
  Drawn.drawHalf run.circuit.den run.graph {top} {q} {U} rule (run.circuit.symptomChannels run.graph)

/-- {same} -/
theorem operations : Acting run.circuit run.dets run.obs run.price (run.circuit.symptomChannels run.graph) :=
  draws.acting

/-- This is a law: none of its probabilities is negative, and they add up to one. -/
theorem oneDraw_proper (rule : Drawn.Tally → Nat) : (oneDraw rule).Proper :=
  draws.proper rule

/-- {rules} -/
theorem rule_exists : ∃ rule, run.graph.Chooses 0 {top} rule :=
  draws.rule

/-- {rare} -/
def unlikelyDraws (rule : Drawn.Tally → Nat) : Prop :=
  Chance.Pr (shots (oneDraw rule) {n}) (fun l => {a} ≤ {sure}) ≤ {side} ∨
    Chance.Pr (shots (oneDraw rule) {n}) (fun l => {possible} ≤ {b}) ≤ {side}

/-- {said} -/
theorem drawn_limits {{rule : Drawn.Tally → Nat}} (chooses : run.graph.Chooses 0 {top} rule) {{D : Nat → Nat}}
    (h : MinWeight run.graph D) : ({low} ≤ run.circuit.ler D ∧
    run.circuit.ler D ≤ {high}) ∨ unlikelyDraws rule :=
  draws.drawn chooses h

/-- {guesses} -/
theorem drawn_confidence (guess₁ guess₂ : Nat → Chance.Guess) {{rule : Drawn.Tally → Nat}}
    (chooses : run.graph.Chooses 0 {top} rule) :
    Chance.Pr (shots (oneDraw rule) {n}) (fun l => ∃ D : Nat → Nat, MinWeight run.graph D ∧
      ¬ (Chance.lowerOf {U} {given} guess₁
            ({sure}) ≤ run.circuit.ler D ∧
          run.circuit.ler D ≤ Chance.upperOf {U} {given} guess₂
            ({possible}) + {rest})) ≤ {risk} :=
  draws.confidence guess₁ guess₂ chooses
"""

_ONE = """
/-- {rare} -/
def unlikelyMistakes (rule : Drawn.Tally → Nat) (D : Nat → Nat) : Prop :=
  Chance.Pr (shots (oneDraw rule) {n}) (fun l => {a} ≤ {wrong}) ≤ {side} ∨
    Chance.Pr (shots (oneDraw rule) {n}) (fun l => {wrong} ≤ {b}) ≤ {side}

/-- {said} -/
theorem decoder_limits {{rule : Drawn.Tally → Nat}} (chooses : run.graph.Chooses 0 {top} rule) {{D : Nat → Nat}}
    (h : MinWeight run.graph D) : ({low} ≤ run.circuit.ler D ∧
    run.circuit.ler D ≤ {high}) ∨ unlikelyMistakes rule D :=
  draws.decoder chooses h

/-- {guesses} -/
theorem decoder_confidence (guess₁ guess₂ : Nat → Chance.Guess) {{rule : Drawn.Tally → Nat}}
    (chooses : run.graph.Chooses 0 {top} rule) {{D : Nat → Nat}} (h : MinWeight run.graph D) :
    Chance.Pr (shots (oneDraw rule) {n}) (fun l =>
      ¬ (Chance.lowerOf {U} {given} guess₁
            ({wrong}) ≤ run.circuit.ler D ∧
          run.circuit.ler D ≤ Chance.upperOf {U} {given} guess₂
            ({wrong}) + {rest})) ≤ {risk} :=
  draws.decoder_confidence guess₁ guess₂ chooses h
"""

_LEAST = """
/-- {said} -/
theorem least_limits {{rule : Drawn.Tally → Nat}} (chooses : run.graph.Chooses 0 {top} rule) :
    ({low} ≤ run.circuit.ler run.graph.least ∧
    run.circuit.ler run.graph.least ≤ {high}) ∨ unlikelyMistakes rule run.graph.least :=
  decoder_limits chooses run.graph.least_minWeight
"""

_LOWER = """
/-- {said} -/
theorem lower_{word} (D : Nat → Nat) (rule : Drawn.Tally → Nat) : {low} ≤ run.circuit.ler D ∨
    Chance.Pr (shots (oneDraw rule) {n}) (fun l => {k} ≤ {wrong}) ≤ {side} :=
  draws.{word} D rule
"""
