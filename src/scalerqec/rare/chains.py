"""How many faults can defeat minimum-weight matching, and the chains of faults that can.

Matching returns a correction of least weight for the syndrome of the faults. Faults and correction
together form closed walks through the decoding graph, whose boundary counts as one node, and the
shot fails only if one of these walks crosses an observable an odd number of times. On every walk
the correction weighs at most as much as the faults on it: each fault c alone can be explained at
the weight D(c), its distance in the graph, and all of them together at no more than the sum. So a
shot with n faults can fail only if some closed odd walk with at most n faults has

    slack = sum of D(c) over its faults - weight of its correction edges  >=  0 .

Such a walk is called a chain. The largest slack is a shortest path problem with one layer for every
number of faults. If it is negative, n faults never fail, whatever they are. Otherwise tables of the
same distances draw random chains, and find those that a shot contains (QEPG/engine/walks.hpp).
"""

from __future__ import annotations

import os
import tempfile
import weakref
from collections.abc import Iterator
from functools import lru_cache
from multiprocessing.shared_memory import SharedMemory

import numpy as np
from pymatching import Matching
from scipy.sparse import csr_array
from scipy.sparse.csgraph import breadth_first_order, connected_components

from .. import _engine
from .experiment import Experiment

# the heaviest edge, in units of the rounded weights. PyMatching rounds in the same way
TOP = 2**24 - 1
# so much may be missing from a slack of zero, because of rounding: the decoder can take either side
TOLERANCE = 200
FAR = 2**32 - 1  # there is no way
# steps of 0.1 us: a shot in which it takes longer to find the shortest chains counts as one without
# any
PATIENCE = 100_000
# so many such steps, the judging of its shots included, are a long time for a try that draws
# chains: what is left of it is thinned out. If the time is limited, so many steps for every second
LONG = 1_000_000, 1e4


def chains_of(experiment: Experiment, seconds: float = np.inf) -> Chains | None:
    """The chains of an experiment, kept with it for the next call.

    None if they say nothing about its decoder, or if it would take more than `seconds` to set them
    up (roughly). Then `experiment._no_chains` says why.
    """
    if not hasattr(experiment, "_chains"):
        # every observable has a graph of its own
        if (
            1e-3 + 1e-4 * float(experiment.sees.sum())
        ) * experiment.model.num_observables > seconds:
            return None
        try:
            experiment._chains = Chains(experiment)
        except NotImplementedError as reason:
            experiment._chains, experiment._no_chains = None, str(reason)
    return experiment._chains


class Chains:
    """The decoding graph of a matching decoder, with the faults of the circuit as further edges.

    Raises NotImplementedError if the argument above does not apply: for other decoders, for
    circuits with random or constant flips, or if a fault flips more than two detectors in one
    connected part of the graph.
    """

    def __init__(self, experiment: Experiment):
        decoder, table = experiment.decoder, experiment.table
        matching = getattr(decoder._decoder, "matcher", decoder._decoder)
        if not isinstance(matching, Matching) or getattr(
            decoder._decoder, "use_correlated_decoding", False
        ):
            raise NotImplementedError("the decoder is not plain minimum-weight matching")
        if not experiment.cancels or experiment.seeded or len(table.constant):
            raise NotImplementedError(
                "the circuit flips detectors or observables even without faults"
            )
        # Nodes: the detectors that matter (matching does not use those of the other basis), and at
        #     last the boundary, which is None.
        edges, seen = matching.edges(), np.flatnonzero(decoder.sees)
        ends = np.array(
            [(-1 if a is None else a, -1 if b is None else b) for a, b, _ in edges], np.int64
        ).reshape(-1, 2)
        node, outside = (
            np.full(
                max(
                    decoder.num_detectors,
                    ends.max(initial=0) + 1,
                    *(b + 1 for b in matching.boundary),
                )
                + 1,
                -1,
            ),
            len(seen),
        )
        node[seen] = np.arange(len(seen))
        node[[-1, *matching.boundary]] = outside
        if (node[ends[ends >= decoder.num_detectors]] < 0).any():
            raise NotImplementedError(
                "the decoding graph has nodes that are neither detectors nor the boundary"
            )
        used = np.flatnonzero((node[ends] >= 0).all(axis=1))
        first, second = node[ends[used]].T
        weight = np.array([edges[i][2]["weight"] for i in used.tolist()], float)
        if weight.min(initial=0) < 0:
            raise NotImplementedError("the decoding graph has edges of negative weight")
        weight = np.maximum(np.rint(weight * (TOP / weight.max(initial=1e-300))), 1).astype(
            np.uint32
        )
        crossed = np.array(
            [(i, o) for i, e in enumerate(used.tolist()) for o in edges[e][2]["fault_ids"]],
            np.int64,
        ).reshape(-1, 2)

        # Every fault becomes one edge in each part of the graph that it touches; a lonely detector
        # is matched to the boundary.
        inner = (first != outside) & (second != outside)
        part = connected_components(
            csr_array(
                (np.ones(inner.sum()), (first[inner], second[inner])), (outside + 1, outside + 1)
            ),
            directed=False,
        )[1]
        column, happens = (
            np.repeat(np.arange(len(experiment.rates)), np.diff(table.start.astype(np.int64))),
            experiment.rates > 0,
        )
        flips = happens[column] & (table.bits >= table.detectors)
        odd = np.zeros((table.observables, len(happens)), np.int64)
        odd[table.bits[flips] - table.detectors, column[flips]] = 1
        touches = happens[column] & (table.bits < table.detectors)
        column, tail = column[touches], node[table.bits[touches]]
        column, tail = (
            column[(tail >= 0) & (tail != outside)],
            tail[(tail >= 0) & (tail != outside)],
        )
        order = np.lexsort((part[tail], column))
        column, tail = column[order], tail[order]
        begins = np.ones(len(tail) + 1, bool)
        begins[1:-1] = (np.diff(column) != 0) | (np.diff(part[tail]) != 0)
        begins = np.flatnonzero(begins)
        size, begins = np.diff(begins), begins[:-1]
        if size.max(initial=0) > 2:
            raise NotImplementedError(
                "a fault flips more than two detectors in one part of the decoding graph"
            )
        head = (
            np.where(size == 2, tail[(begins + 1) % max(len(tail), 1)], outside)
            if len(tail)
            else tail
        )
        # these flip no detector
        lonely = np.flatnonzero(happens & ~np.isin(np.arange(len(happens)), column))
        column, tail, head = (
            np.append(x, y)
            for x, y in (
                (column[begins], lonely),
                (tail[begins], np.full(len(lonely), outside)),
                (head, np.full(len(lonely), outside)),
            )
        )
        self.share = experiment.rates / max(experiment.total_rate, 1e-300)
        # for each of the sheets, as soon as `min_weight` has made them
        self.tables: list[Tables] = []
        self.sheets = [
            Sheet(
                outside + 1,
                first,
                second,
                weight,
                np.isin(np.arange(len(used)), crossed[crossed[:, 1] == i, 0]),
                column,
                tail,
                head,
                odd[i],
                self.share,
            )
            for i in range(table.observables)
        ]

    def bound(self, limit: int = 1000) -> int:
        """The largest n, at most `limit`, for which no chain has fewer than n faults: they never fail,
        if matching returns a correction of least weight.
        """
        n = 0
        while n < limit and all(sheet.slack(n) < -TOLERANCE for sheet in self.sheets):
            n += 1
        return n


class Sheet:
    """The decoding graph for one observable.

    A walk is in state 2 * node + parity, where parity counts its crossings.
    """

    def __init__(self, nodes: int, first, second, weight, crosses, column, tail, head, odd, share):
        self.nodes, crosses = nodes, crosses.astype(np.int64)
        self.graph = _engine.DecodingGraph(
            nodes, *(x.astype(np.uint32) for x in (first, second, weight)), crosses.astype(np.uint8)
        )
        gain, parity = self.graph.explain(tail.astype(np.uint32), head.astype(np.uint32))
        # Only the parity of a whole fault is known. Which of its pieces gets the rest of it does
        # not matter.
        last = np.append(column[1:] != column[:-1], np.ones(min(1, len(column)), bool))
        others = np.bincount(column[~last], parity[~last], len(odd)).astype(np.int64)
        parity = np.where(last, (odd + others)[column] % 2, parity)
        use = (tail != head) | (parity > 0)
        if (gain[use] == FAR).any():
            raise NotImplementedError("the decoder cannot explain every fault")
        self.starts, self.side = _starts(
            nodes,
            np.append(first, tail[use]),
            np.append(second, head[use]),
            np.append(crosses, parity[use]),
        )
        # if all chains begin at the boundary, none has to pass it on its way (walks.hpp)
        self.hub = self.starts[0] if self.starts == [nodes - 1] else nodes
        self.faults = _engine.Passages(
            *(x[use].astype(np.uint32) for x in (column, tail, head, gain)),
            parity[use].astype(np.uint8),
            share[column[use]],
        )
        self._value, self._slack = np.full(2 * nodes, -(2**60), np.int64), []

    def slack(self, n: int) -> int:
        """No closed odd walk with at most n faults has more slack than this."""
        while len(self._slack) <= n:
            if self._slack:
                self._value = self.faults.next_layer(self.graph, self._value)
            else:
                for start in self.starts:
                    way = self.graph.distances(start).astype(np.int64)
                    self._value = np.maximum(self._value, np.where(way < FAR, -way, self._value))
            # Where there are several starts, a walk could end at another one than it began. This
            # can only be too careful.
            self._slack.append(int(self._value[[2 * start + 1 for start in self.starts]].max()))
        return self._slack[n]


def _starts(
    nodes: int, first: np.ndarray, second: np.ndarray, crosses: np.ndarray
) -> tuple[list[int], np.ndarray]:
    """Nodes such that every closed odd walk visits one of them: the boundary, and if there are
    closed odd walks that avoid it, more. If there are none, a bit for every node tells on which
    side of the observable it is: all ways that avoid the boundary cross it as often, modulo 2, as
    these bits of their ends say.

    Moving the observable across a node changes no closed walk. Here it is moved away from a
    spanning tree. Walks that avoid the boundary must use an edge that still crosses it. These edges
    connect two sides, one of which is taken.
    """
    outside = nodes - 1
    inner = (first != outside) & (second != outside)
    starts = [] if inner.all() else [outside]
    first, second, crosses = first[inner], second[inner], crosses[inner]
    sides = side = _potential(nodes, first, second, crosses)[0]
    odd = crosses != side[first] ^ side[second]
    first, second = first[odd], second[odd]
    side, part = _potential(nodes, first, second, np.ones(len(first), np.int64))
    touched = np.unique(np.append(first, second))
    # whether a part has more nodes on side 0 than on side 1
    small = np.bincount(part[touched], 1 - 2 * side[touched], nodes + 1) > 0
    mixed = np.zeros(nodes + 1, bool)
    mixed[part[first[side[first] == side[second]]]] = True  # it has not two sides
    starts += touched[~mixed[part[touched]] & (side[touched] == small[part[touched]])].tolist()
    ends = np.stack([first, second])[:, mixed[part[first]]]
    while ends.size:
        starts.append(int(np.bincount(ends.ravel()).argmax()))
        ends = ends[:, (ends != starts[-1]).all(axis=0)]
    return starts or [outside], sides.astype(np.uint8)


def _potential(
    nodes: int, first: np.ndarray, second: np.ndarray, parity: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """A bit for every node, such that the edges of a spanning tree have as `parity` the sum of the
    bits of their ends, and the number of the connected part to which every node belongs.
    """
    part = connected_components(
        csr_array((np.ones(len(first)), (first, second)), (nodes, nodes)), directed=False
    )[1]
    # of every part. All of them get an edge to one more node, the root
    one = np.unique(part, return_index=True)[1]
    root, first, second = nodes, np.append(first, np.full(len(one), nodes)), np.append(second, one)
    parity = np.append(parity, np.zeros(len(one), np.int64))
    order, before = breadth_first_order(
        csr_array((np.ones(len(first)), (first, second)), (nodes + 1, nodes + 1)),
        root,
        directed=False,
    )
    keys = np.append(first * (nodes + 1) + second, second * (nodes + 1) + first)
    sort, v = np.argsort(keys, kind="stable"), order[1:]
    bit, before[root] = np.zeros(nodes + 1, np.int64), root
    bit[v] = parity[
        sort[np.searchsorted(keys, before[v] * (nodes + 1) + v, sorter=sort)] % len(first)
    ]
    while (before != root).any():
        bit, before = bit ^ bit[before], before[before]
    return bit[:nodes], part


class Tables:
    """The chains of one observable with up to `longest` faults: draws them, and finds the shortest
    ones in given shots.

    A chain that begins at a fault or on the way between two of them is the same walk as one that
    begins at a node of `Sheet.starts`; so all of them begin there, and one that visits several such
    nodes counts several times.
    """

    def __init__(self, ways: _engine.Ways, walks: list[_engine.Walks], starts: list[int]):
        self.ways, self.walks, self.starts = ways, walks, np.array(starts, np.uint32)
        # [m]: the sum over all chains of m faults of the product of their shares
        self.total = np.sum([w.total for w in walks], axis=0)
        self._place: tuple = ()

    @property
    def longest(self) -> int:
        """The most faults that a chain in these tables has."""
        return len(self.total) - 1

    def draw(
        self,
        rng: np.random.Generator,
        m: int,
        size: int,
        power: float,
        branch: np.ndarray,
        judge: float = 0,
        patience: int = LONG[0],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
        """Chains of m faults that contain no shorter ones, from `size` tries: the columns of the
        fault table, the try from which each one came, how often it counts (more than once if a try
        had so many walks that only a part of them could go on), how many tries found any chain,
        also with a shorter one, and how many steps of about 0.1 microseconds it took. Most walks
        are given up before they are chains, so the others go on in several ways; `branch` and
        `power` tell in how many (walks.hpp). On average every chain is found (product of its
        shares) * (product of `branch`) / mass(m, power) times per try. To judge the shot around a
        chain will take `judge` steps. Whenever a try has taken `patience` steps, it goes on with
        half of its walks.
        """
        found, tries, times, arrived, steps = (
            [np.zeros((0, m), np.uint32)],
            [np.zeros(0, np.int64)],
            [np.zeros(0)],
            0,
            0,
        )
        for walks, seed, first, part in self._parts(rng, m, size, power):
            chains, which, often, some, more = walks.draw(
                seed, m, part, power, branch, self.starts, PATIENCE, patience, int(judge)
            )
            found, tries, times, arrived, steps = (
                [*found, chains],
                [*tries, first + which.astype(np.int64)],
                [*times, often],
                arrived + some,
                steps + more,
            )
        return np.concatenate(found), np.concatenate(tries), np.concatenate(times), arrived, steps

    def mass(self, m: int, power: float) -> float:
        """See `draw`; total[m] for power 0."""
        return sum(walks.mass(m, power) for walks in self.walks)

    def survive(self, rng: np.random.Generator, m: int, size: int, power: float) -> np.ndarray:
        """By which factor the number of walks changes with the first, second, ... fault without
        `branch`, and the mean squares of what single walks contribute to these factors. From about
        `size` walks for each.
        """
        return (
            sum(
                walks.survive(seed, m, part, power) * part
                for walks, seed, _, part in self._parts(rng, m, size, power)
            )
            / size
        )

    def _parts(
        self, rng: np.random.Generator, m: int, size: int, power: float
    ) -> Iterator[tuple[_engine.Walks, int, int, int]]:
        """Divides `size` tries among the starts: tables, a seed, the number of tries before these,
        and how many there are.
        """
        mass = np.array([walks.mass(m, power) for walks in self.walks])
        parts = rng.multinomial(size, mass / mass.sum())
        seeds, first = rng.integers(0, 2**64, len(parts), np.uint64), np.cumsum(parts) - parts
        return (
            (self.walks[i], int(seeds[i]), int(first[i]), int(parts[i]))
            for i in np.flatnonzero(parts)
        )

    def shortest(
        self,
        lists: np.ndarray,
        longest: np.ndarray,
        most: int = PATIENCE,
        counted: np.ndarray | int = 0,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        """The number of faults in the shortest chains among the events of each list, if it is at
        most `longest` there (else 0), how many of them there are, in all orders, and how many steps
        it took to find them. Chains with fewer than `counted` faults are not counted: the first one
        is enough. A list that takes more than `most` steps counts as one without a chain; its
        second number tells how many had been found by then.
        """
        return self.ways.shortest(
            self.starts,
            lists,
            np.broadcast_to(longest, len(lists)).astype(np.uint32),
            most,
            np.broadcast_to(counted, len(lists)).astype(np.int64),
        )

    def sets(self, n: int, limit: int) -> np.ndarray | None:
        """All sets of n faults through which a chain leads: one row of columns of the fault table
        for each. None if there are more than `limit` chains.
        """
        found = [np.zeros((0, n), np.uint32)]
        for walks in self.walks:
            sets = walks.sets(n, limit)
            if sets is None:
                return None
            found.append(sets)
        return np.unique(np.sort(np.concatenate(found), axis=1), axis=0)

    def __reduce__(self):  # a worker process does not get a copy; see `publish`
        return _attached, self._place


def publish(tables: list[Tables]) -> None:
    """Lets worker processes use the memory of these tables, which must consist of blocks with a
    name.
    """
    places = tuple(
        (t.ways.memory.name, tuple(t.starts.tolist()), tuple(w.memory.name for w in t.walks))
        for t in tables
    )
    for i, t in enumerate(tables):
        t._place = places, i


def _attached(places: tuple, i: int) -> Tables | None:
    """None if they are gone: `min_weight` may stop while jobs wait in the queue, and nobody wants
    these any longer. An error here would end the process.
    """
    try:
        return _attach(places)[i]
    except FileNotFoundError:
        return None


@lru_cache(maxsize=1)  # every job needs them again
def _attach(places: tuple) -> list[Tables]:
    tables = []
    for name, starts, names in places:
        ways = _engine.Ways(Block(name=name))
        tables.append(Tables(ways, [_engine.Walks(ways, Block(name=n)) for n in names], starts))
    return tables


class Block:
    """Memory that all processes find under its name: shared memory or, if there is too little of
    it, a file. It is gone when the process that made it has no more use for it.
    """

    def __init__(self, size: int = 0, name: str = ""):
        if name:
            self._memory = (
                np.memmap(name, np.uint8, "r+") if os.path.isabs(name) else SharedMemory(name)
            )
        else:
            self._memory = _allocate(size)
            name = (
                self._memory.name
                if isinstance(self._memory, SharedMemory)
                else self._memory.filename
            )
            if os.name != "nt":  # Windows does this without being asked
                weakref.finalize(self, _remove, name)
        self.name, self.buf = name, getattr(self._memory, "buf", self._memory)


def _allocate(size: int) -> SharedMemory | np.memmap:
    try:
        memory = SharedMemory(create=True, size=size)
    except OSError as error:
        raise MemoryError(
            f"no {size / 1e9:.2g} GB of memory for tables that several processes share"
        ) from error
    # otherwise the process would end when it uses memory that is not there
    if hasattr(os, "posix_fallocate"):
        try:
            os.posix_fallocate(memory._fd, 0, size)
        except OSError:
            memory.close()
            memory.unlink()
            file, name = tempfile.mkstemp()
            os.close(file)
            return np.memmap(name, np.uint8, "w+", shape=size)
    return memory


def _remove(name: str) -> None:
    if os.path.isabs(name):
        os.unlink(name)
    else:
        memory = SharedMemory(name)
        memory.close()
        memory.unlink()
