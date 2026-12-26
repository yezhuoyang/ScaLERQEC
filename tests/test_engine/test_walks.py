"""Chains of faults that defeat minimum-weight matching (QEPG/engine/walks.hpp).

The referee lists all walks through a small random graph, one by one, with all rules written down a
second time.
"""

from __future__ import annotations

from collections import Counter
from functools import cache, cached_property

import numpy as np
import pytest

from scalerqec import _engine

FAR, NONE = 2**32 - 1, 32767


def zeros(size: int) -> np.ndarray:
    return np.zeros(size, np.uint8)


class Case:
    """A random graph with faults.

    Some faults are edges, others lead further, some touch the graph twice, and some flip the
    observable although their lightest explanation does not. With a hub, only walks that visit this
    node can be odd.
    """

    def __init__(
        self,
        seed: int,
        *,
        nodes: int = 6,
        edges: int = 12,
        faults: int = 9,
        longest: int = 3,
        fine: int = 25,
        equal: bool = False,
        light: bool = False,
        wrong: float = 0.0,
        hub: int = -1,
    ):
        rng = np.random.default_rng(seed)
        self.nodes, self.longest, self.fine, self.light = nodes, longest, fine, light
        tree = np.arange(1, nodes)  # so that it is connected
        first, second = (
            np.append(tree, rng.integers(0, nodes, edges - nodes + 1)),
            np.append(rng.integers(0, tree), rng.integers(0, nodes, edges - nodes + 1)),
        )
        weight = (
            np.full(edges, 1000)
            if equal
            else 2 ** rng.integers(0, 24, edges)
            if light
            else rng.integers(5_000_000, 2**24, edges)
        )
        parity, self.side, self.hub = (
            rng.integers(0, 2, edges),
            np.random.default_rng([seed, 1]).integers(0, 2, nodes),
            hub if hub >= 0 else nodes,
        )
        parity = np.where(
            (hub >= 0) & (first != hub) & (second != hub),
            self.side[first] ^ self.side[second],
            parity,
        )
        self.edges = np.stack([first, second, weight, parity], axis=1)
        self.graph = _engine.DecodingGraph(
            nodes, *(x.astype(np.uint32) for x in (first, second, weight)), parity.astype(np.uint8)
        )
        tail, head = (
            np.append(first[: faults // 2], rng.integers(0, nodes, faults - faults // 2)),
            np.append(second[: faults // 2], rng.integers(0, nodes, faults - faults // 2)),
        )
        self.gain, odd = self.graph.explain(tail.astype(np.uint32), head.astype(np.uint32))
        self.odd = np.where(rng.random(faults) < wrong, 1 - odd, odd)
        self.odd = np.where(
            (hub >= 0) & (tail != hub) & (head != hub), self.side[tail] ^ self.side[head], self.odd
        )
        self.starts = [hub] if hub >= 0 else [0, 1]
        # the last one belongs to the same fault as the first, and nothing to fault 0
        self.column = np.append(np.arange(faults - 1), 0) + 1
        self.tail, self.head = tail, head
        self.share = rng.dirichlet(np.ones(faults + 1))[self.column]
        self.faults = _engine.Passages(
            *(x.astype(np.uint32) for x in (self.column, tail, head, self.gain)),
            self.odd.astype(np.uint8),
            self.share,
        )
        self.ways = self.make_ways()

    def make_ways(self, **options) -> _engine.Ways:
        return _engine.Ways(
            **dict(
                graph=self.graph,
                faults=self.faults,
                hub=self.hub,
                side=self.side.astype(np.uint8),
                longest=self.longest,
                fine=self.fine,
                allocate=zeros,
            )
            | options
        )

    @cached_property
    def distances(self) -> np.ndarray:
        """Between the states 2 * node + parity."""
        return self.lengths(range(self.nodes))

    @cached_property
    def between(self) -> np.ndarray:
        """The same for ways that do not pass the hub."""
        return self.lengths(x for x in range(self.nodes) if x != self.hub)

    def lengths(self, inner) -> np.ndarray:
        way = np.where(np.eye(2 * self.nodes, dtype=bool), 0, FAR).astype(np.int64)
        for a, b, weight, odd in self.edges:
            for p in (0, 1):
                for s, t in ((2 * a + p, 2 * b + (p ^ odd)), (2 * b + p, 2 * a + (p ^ odd))):
                    way[s, t] = min(way[s, t], weight)
        for node in inner:
            for k in (2 * node, 2 * node + 1):
                way = np.minimum(way, way[:, [k]] + way[[k]])
        return way

    def quanta(self, weight: np.ndarray) -> np.ndarray:
        step = max(1.0, self.edges[:, 2].max() / self.fine)
        return np.minimum(np.floor(weight * (2**self.ways.shift / step) + 0.5), NONE).astype(
            np.int64
        )

    def walks(self, start: int) -> _engine.Walks:
        walks = _engine.Walks(self.ways, start, self.longest)
        walks.allocate(zeros)
        for _ in range(self.longest):
            walks.grow()
        return walks

    @cache  # noqa: B019
    def all_walks(self, start: int) -> dict[int, list[tuple]]:
        """[k]: (faults, slack, whether it is a chain that is drawn and counted) for all walks
        through k faults that the tables contain.
        """
        way, shift, tolerance = self.quanta(self.between), self.ways.shift, self.ways.tolerance
        near = np.minimum(way, way[:, np.arange(2 * self.nodes) ^ 1])  # whatever the parity
        begin = np.concatenate([2 * self.tail, 2 * self.tail + 1, 2 * self.head, 2 * self.head + 1])
        end = np.concatenate(
            [
                2 * self.head + self.odd,
                2 * self.head + 1 - self.odd,
                2 * self.tail + self.odd,
                2 * self.tail + 1 - self.odd,
            ]
        )
        column, gain = np.tile(self.column, 4), np.tile(self.quanta(self.gain), 4)
        rise, home = -(-gain >> shift), 2 * start + 1  # steps are rounded in favour of the walk
        # at first, and after another fault
        allowed, late = np.ones(len(begin), bool), np.ones(len(begin), bool)
        # walks leave the hub in one state and end in the other one, and the others are on one side
        # only
        if self.hub < self.nodes:
            states = np.arange(2 * self.nodes)
            wrong = (states // 2 != self.hub) & (states % 2 != self.side[states // 2])
            allowed = ~wrong[begin] & ~wrong[end] & (begin != home) & (end != home - 1)
            late = allowed & (begin != home - 1)
        found: dict[int, list[tuple]] = {k: [] for k in range(1, self.longest + 1)}

        def is_chain(path: list[int], slack: int) -> bool:
            if slack < -tolerance:
                return False
            # way i leads from ends[i] to begins[i]
            begins, ends = [*begin[path], home], [2 * start, *end[path]]
            for i, p in enumerate(path):  # is it a loss to leave this fault out?
                if (
                    gain[p]
                    - way[ends[i], begins[i]]
                    - way[ends[i + 1], begins[i + 1]]
                    + way[ends[i], begins[i + 1]]
                    <= 2
                ):
                    return False
            # what every piece of the closed walk is worth, and the places between them
            places, worth = [2 * start], []
            for i, p in enumerate(path):
                worth += [-way[ends[i], begins[i]], gain[p]]
                places += [begins[i], ends[i + 1]]
            sums = np.cumsum([0, *worth, -way[ends[-1], home]])
            # cut it in two: neither side may be worth less than the direct way between the cuts
            for i in range(len(places)):
                for j in range(i, len(places)):
                    side = sums[j] - sums[i]
                    if min(side, sums[-1] - side) < -near[places[i], places[j]] - tolerance:
                        return False
            return True

        def go(path: list[int], slack: int, steps: int, before: list[tuple[int, int]]) -> None:
            here = end[path[-1]] if path else 2 * start
            before = [*before, (steps, near[2 * start, here])]
            if path:
                last = steps - (way[here, home] >> shift)
                # no rest of a chain loses more
                if last >= -(tolerance >> shift) and all(
                    (last - s) * 2**shift >= -direct - tolerance for s, direct in before
                ):
                    found[len(path)].append(
                        (
                            tuple(column[path].tolist()),
                            slack - way[here, home],
                            is_chain(path, slack - way[here, home]),
                        )
                    )
            if len(path) < self.longest and not (path and self.hub < self.nodes and here == home):
                then = steps - (way[here, begin] >> shift) + rise
                # it cannot get more than this
                most = then + (self.longest - len(path) - 1) * rise.max()
                for p in np.flatnonzero(
                    (late if path else allowed)
                    & (way[here, begin] < NONE)
                    & (most >= -(tolerance >> shift))
                ).tolist():
                    go([*path, p], slack - way[here, begin[p]] + gain[p], then[p], before)

        go([], 0, 0, [])
        return found

    @cache  # noqa: B019
    def shorter(self, faults: tuple) -> bool:
        """Whether some of these faults are a chain with fewer faults, from any start."""
        have = Counter(faults)
        return any(
            good and not Counter(some) - have
            for start in self.starts
            for k in range(1, len(faults))
            for some, _, good in self.all_walks(start)[k]
        )

    def chance(self, faults: tuple) -> float:
        """P(so many events are these, in this order)"""
        share = dict(zip(self.column.tolist(), self.share.tolist()))
        return float(np.prod([share[f] for f in faults]))


CASES = [
    dict(seed=4),
    dict(seed=4, fine=7),
    dict(seed=3, fine=400, wrong=0.1),
    dict(seed=2, equal=True),
    dict(seed=6, longest=4),
    dict(seed=5, nodes=5, edges=10, faults=10, wrong=0.1),
]
# in the last one, few states are near each other
CASES += [
    dict(seed=21, longest=4, nodes=7, edges=12),
    dict(seed=6, light=True),
    dict(seed=1, nodes=400, edges=4400, faults=60, longest=2, equal=True),
]
CASES += [
    dict(seed=6, hub=2, longest=4, equal=True),
    dict(seed=5, hub=0, nodes=5, edges=8, faults=12, longest=5, fine=9),
    dict(seed=5, hub=2, longest=4, light=True),
]
CASES += [
    dict(seed=3, hub=0, nodes=8, edges=18, faults=14, wrong=0.2),
    dict(seed=1, hub=2, nodes=8, edges=18, faults=14, wrong=0.2),
]


@pytest.fixture(
    scope="module", params=CASES, ids=lambda case: "-".join(f"{k}{int(v)}" for k, v in case.items())
)
def case(request) -> Case:
    return Case(**request.param)


def test_distances(case):
    way = case.distances
    for node in range(case.nodes):
        assert (case.graph.distances(node) == np.minimum(way[2 * node], FAR)).all()
    assert (case.ways.between() == case.quanta(case.between[::2])).all()
    assert (case.between > way).any() == (case.hub < case.nodes)
    even, odd = way[2 * case.tail, 2 * case.head], way[2 * case.tail, 2 * case.head + 1]
    weight, parity = case.graph.explain(case.tail.astype(np.uint32), case.head.astype(np.uint32))
    assert (weight == np.minimum(even, odd)).all() and (parity == (odd < even)).all()


def test_the_largest_slack(case):
    """Layer by layer, against all pairs of a fault and a state."""
    way, start = case.distances, 1
    value = -way[2 * start]
    for _ in range(4):
        after = np.full(2 * case.nodes, -(2**60))
        for u, v, odd, gain in zip(case.tail, case.head, case.odd, case.gain.astype(np.int64)):
            for a in (0, 1):
                for s, t in ((2 * u + a, 2 * v + (a ^ odd)), (2 * v + (a ^ odd), 2 * u + a)):
                    after = np.maximum(after, value[s] + gain - way[t])
        expected = np.maximum(value, after)
        value = case.faults.next_layer(case.graph, value)
        assert (value == expected).all()


def test_the_tables_contain_every_walk_once(case):
    for start in case.starts:
        walks, found = case.walks(start), case.all_walks(start)
        assert walks.ready == walks.longest == case.longest and sum(map(len, found.values())) > 200
        for k, all_ in found.items():
            total = sum(case.chance(faults) for faults, *_ in all_)
            assert walks.total[k] == pytest.approx(total, rel=1e-5) and walks.mass(
                k, 0.0
            ) == pytest.approx(walks.total[k], rel=1e-12)
            sets = {
                tuple(sorted(faults))
                for faults, slack, _ in all_
                if slack >= -case.ways.tolerance and len(set(faults)) == k
            }
            drawn = walks.sets(k, 10**6)
            # it may contain walks that the tables leave out
            assert {tuple(sorted(row)) for row in drawn.tolist()} >= sets


@pytest.mark.parametrize("power, patience", [(0.0, 10**12), (0.4, 10**12), (0.4, 60)])
def test_chains_are_drawn_with_the_claimed_probability(case, power, patience):
    """Also if tries that take long go on with only a part of their walks.

    Chains that contain a shorter one are left out.
    """
    start, starts = case.starts[0], np.array(case.starts, np.uint32)
    walks, found, thinned = case.walks(start), case.all_walks(start), 0
    assert any(good for all_ in found.values() for *_, good in all_)
    for k, all_ in found.items():
        # one set of faults can be passed in several ways
        chains = Counter(faults for faults, _, good in all_ if good)
        factor, square = walks.survive(1, k, 5000, power if k > 1 else 0.0)
        if not chains:
            assert factor[-1] == 0
            continue
        mass = walks.mass(k, power if k > 1 else 0.0)
        assert (
            factor.prod() * mass
            == pytest.approx(
                sum(number * case.chance(faults) for faults, number in chains.items()), rel=0.3
            )
            and (square >= 0.999 * factor**2).all()
        )
        size, parts, exact = (
            20_000,
            40,
            {
                faults: number * case.chance(faults)
                for faults, number in chains.items()
                if not case.shorter(faults)
            },
        )
        branch = np.clip(1 / factor[:-1], 0.2, 4) * (1 if patience > 1e9 else 2)
        # chains per block of tries, for each unit of their probability
        rate = size * branch.prod() / mass
        seen, names = np.zeros((parts, len(exact))), {faults: i for i, faults in enumerate(exact)}
        for part in range(parts):
            drawn, tries, times, arrived, steps = walks.draw(
                1000 + part, k, size, power, branch, starts, 10**9, patience, 5
            )
            assert (
                drawn.shape == (len(tries), k)
                and (np.diff(tries.astype(int)) >= 0).all()
                and tries.max(initial=0) < size
                and steps > 0
            )
            assert (
                len(times) == len(tries)
                and (np.log2(times) % 1 == 0).all()
                and (times == 1).all() | (patience < 1e9)
            )
            assert size >= arrived >= len(set(tries.tolist())) and (
                arrived == len(set(tries.tolist())) or len(exact) < len(chains)
            )
            thinned += np.count_nonzero(times > 1)
            for row, often in zip(drawn.tolist(), times.tolist()):
                # a KeyError: this is no chain, or it contains a shorter one
                seen[part, names[tuple(row)]] += often
        # those without shorter chains are too rare
        if not exact or max(exact.values()) * rate * parts < 300:
            continue
        expected = rate * np.array(list(exact.values()))
        often = expected * parts > 200
        # above 1, because chains of one try resemble each other
        spread = seen.var(axis=0, ddof=1) / expected
        # a single chain is drawn every time
        error = (
            np.sqrt(np.maximum(spread, np.median(spread[often])) * expected / parts)
            + 1e-6 * expected
        )
        z = ((seen.mean(axis=0) - expected) / error)[often]
        assert len(z) and np.abs(z).max() < 5 and np.mean(z**2) < 1 + 5 * np.sqrt(2 / len(z))
        assert abs(seen.sum(axis=1).mean() - expected.sum()) < 4.5 * max(
            seen.sum(axis=1).std(ddof=1), np.sqrt(expected.sum())
        ) / np.sqrt(parts)
    assert thinned > 1000 or patience > 1e9 or case.longest < 3 or case.light


def test_the_time_for_judging_counts(case):
    """If it will take as long as the patience lasts to judge the shot around a chain, then after
    every chain a try goes on with half of its walks. The first one counts once, the next one twice,
    then four times.
    """
    walks, starts, several = case.walks(case.starts[0]), np.array(case.starts, np.uint32), 0
    for k in range(2, case.longest + 1):
        for judge in (0, 10**6):
            _, tries, times, *_ = walks.draw(
                5, k, 5000, 0.0, np.full(k - 1, 4.0), starts, 10**9, 10**6, judge
            )
            # of this chain among those of its try
            number = np.arange(len(tries)) - np.searchsorted(tries, tries)
            assert (times == 2.0 ** (number * (judge > 0))).all()
            several += np.count_nonzero(number)
    assert several > 100 or case.longest < 2 or case.light


def test_the_shortest_chains_in_a_list(case):
    """Lists with equal faults, and with fault 0, which touches nothing.

    The chains are counted from all starts together.
    """
    rng, starts = np.random.default_rng(7), np.array(case.starts, np.uint32)
    found = [case.all_walks(start) for start in case.starts]
    events = rng.integers(0, case.column.max() + 1, (2000, 7)).astype(np.uint32)
    chains = [faults for all_ in found[0].values() for faults, _, good in all_ if good]
    for row in events[:100]:
        faults = chains[rng.integers(len(chains))]
        row[rng.permutation(7)[: len(faults)]] = faults
    # [list, fault]: how often
    have = (events[:, :, None] == np.arange(case.column.max() + 1)).sum(axis=1)
    number = np.zeros((case.longest + 1, len(events)), np.int64)
    for k in range(1, case.longest + 1):
        for all_ in found:
            for faults, times in Counter(faults for faults, _, good in all_[k] if good).items():
                number[k] += times * np.prod(
                    [np.maximum(have[:, f] - faults[:i].count(f), 0) for i, f in enumerate(faults)],
                    axis=0,
                )
    limits = np.minimum(rng.integers(0, 2 * case.longest, len(events)), case.longest).astype(
        np.uint32
    )
    first = np.where(number.any(axis=0), np.argmax(number > 0, axis=0), 99)
    expected = np.where(first <= limits, first, 0)
    every = np.zeros(len(events), np.int64)  # all chains are counted
    length, count, steps = case.ways.shortest(starts, events, limits, 10**9, every)
    assert (length == expected).all() and (
        count == np.where(expected, number[expected, np.arange(len(events))], 0)
    ).all()
    assert len(set(first.tolist())) > (1 if case.light else min(2, case.longest - 1))
    least = rng.integers(0, case.longest + 2, len(events))  # of shorter ones, the first is enough
    short, one, fewer = case.ways.shortest(starts, events, limits, 10**9, least)
    assert (
        (short == expected).all()
        and (one == np.where(expected < least, expected > 0, count)).all()
        and (one < count).any()
        and fewer < steps
    )
    alone = [
        case.ways.shortest(starts, events[[i]], limits[[i]], 10**9, every[:1]) for i in range(50)
    ]
    assert [x[0][0] for x in alone] == length[:50].tolist() and [x[1][0] for x in alone] == count[
        :50
    ].tolist()
    # with so many steps the search just finds them, with one less it gives up
    each = [x[2] for x in alone]
    for i in np.flatnonzero(length[:50])[:10]:
        again = case.ways.shortest(starts, events[[i]], limits[[i]], each[i], every[:1])
        assert (again[0][0], again[1][0]) == (length[i], count[i])
        again = case.ways.shortest(starts, events[[i]], limits[[i]], each[i] - 1, every[:1])
        assert again[0][0] == 0 and 0 <= again[1][0] <= count[i]


def test_other_processes_use_the_same_memory(case):
    walks, starts = case.walks(case.starts[-1]), np.array(case.starts[-1:], np.uint32)
    ways = _engine.Ways(case.ways.memory.copy())
    again = _engine.Walks(ways, walks.memory.copy())
    assert (ways.bytes, ways.longest, ways.tolerance, ways.shift) == (
        case.ways.bytes,
        case.ways.longest,
        case.ways.tolerance,
        case.ways.shift,
    )
    assert (again.total == walks.total).all() and again.ready == walks.ready
    k = int(np.flatnonzero(walks.total)[-1])
    for x, y in zip(
        *(w.draw(3, k, 5000, 0.2, np.ones(k - 1), starts, 10**6, 100, 1) for w in (walks, again))
    ):
        assert np.array_equal(x, y)
    events = np.random.default_rng(1).integers(0, 9, (50, 5)).astype(np.uint32)
    for x, y in zip(
        *(
            w.shortest(starts, events, np.full(50, 3, np.uint32), 10**6, np.zeros(50, np.int64))
            for w in (ways, case.ways)
        )
    ):
        assert np.array_equal(x, y)


@pytest.mark.parametrize("hub", [-1, 0])
def test_threads_change_nothing(hub):
    case = Case(9, nodes=300, edges=900, faults=700, longest=5, hub=hub)
    ways = case.make_ways(threads=3)
    assert (ways.memory == case.ways.memory).all()
    walks = _engine.Walks(ways, case.starts[0], case.longest, threads=3)
    plan = walks.bytes, walks.work()
    walks.allocate(zeros)
    for _ in range(case.longest):
        walks.grow(threads=3)
    alone = case.walks(case.starts[0])
    assert (walks.memory == alone.memory).all() and walks.total[-1] > 0
    assert (
        plan[0] == len(walks.memory) and (plan[1] == alone.work()).all() and (plan[1][1:] > 0).all()
    )


def test_a_long_list_ends_the_search_at_once():
    case = Case(0)
    events = np.full((3, 100_000), 1, np.uint32)
    length, number, steps = case.ways.shortest(
        np.array([0], np.uint32), events, np.full(3, 4, np.uint32), 100_000, np.zeros(3, np.int64)
    )
    assert not length.any() and not number.any() and steps < 20_000


def test_wrong_arguments():
    case, start = Case(0), np.array([0], np.uint32)
    graph = lambda **change: _engine.DecodingGraph(
        **dict(
            nodes=2,
            first=np.array([0], np.uint32),
            second=np.array([1], np.uint32),
            weight=np.array([5], np.uint32),
            parity=np.zeros(1, np.uint8),
        )
        | change
    )
    with pytest.raises(ValueError, match="leads out of the graph"):
        graph(second=np.array([2], np.uint32))
    with pytest.raises(ValueError, match="below 2\\^24"):
        graph(weight=np.array([2**24], np.uint32))
    with pytest.raises(ValueError, match="not in the graph"):
        case.graph.distances(case.nodes)
    with pytest.raises(ValueError, match="leads out of the graph"):
        case.graph.explain(np.array([99], np.uint32), np.array([0], np.uint32))
    with pytest.raises(ValueError, match="at least one fault"):
        case.make_ways(longest=0)
    with pytest.raises(ValueError, match="too long for the tables"):
        case.make_ways(longest=100, fine=1000)
    with pytest.raises(ValueError, match="at most 32768 nodes"):
        case.make_ways(
            graph=_engine.DecodingGraph(32769, *[np.zeros(0, np.uint32)] * 3, np.zeros(0, np.uint8))
        )
    with pytest.raises(ValueError, match="one side for every node"):
        case.make_ways(hub=0, side=np.zeros(1, np.uint8))
    with pytest.raises(ValueError, match="must begin at the hub"):
        _engine.Walks(Case(1, hub=0).ways, 1, 3)
    with pytest.raises(ValueError, match="not made for chains"):
        _engine.Walks(case.ways, 0, case.longest + 1)
    with pytest.raises(ValueError, match="too small"):
        _engine.Walks(case.ways, 0, 3).allocate(lambda size: zeros(size - 1))
    with pytest.raises(MemoryError):
        _engine.Walks(case.ways, 0, 3).allocate(lambda size: (_ for _ in ()).throw(MemoryError()))
    walks = _engine.Walks(case.ways, 0, 3)
    with pytest.raises(RuntimeError, match="no memory yet"):
        walks.grow()
    walks.allocate(zeros)
    walks.grow()
    with pytest.raises(RuntimeError, match="memory already"):
        walks.allocate(zeros)
    with pytest.raises(ValueError, match="no tables for chains"):
        walks.mass(2, 0.0)
    with pytest.raises(ValueError, match="one number for every fault but the last"):
        walks.draw(1, 1, 10, 0.0, np.ones(1), start, 1000, 1000, 1)
    walks = case.walks(0)
    with pytest.raises(ValueError, match="not in the graph"):
        walks.draw(1, 3, 10, 0.0, np.ones(2), np.array([99], np.uint32), 1000, 1000, 1)
    with pytest.raises(ValueError, match="without any patience"):
        walks.draw(1, 3, 10, 0.0, np.ones(2), start, 1000, 0, 1)
    events = np.zeros((2, 3), np.uint32)
    for longest, counted in ((3, 2), (2, 3)):
        with pytest.raises(ValueError, match="one row of events and two lengths"):
            case.ways.shortest(
                start, events, np.ones(longest, np.uint32), 1000, np.ones(counted, np.int64)
            )
    with pytest.raises(ValueError, match="not in the graph"):
        case.ways.shortest(
            np.array([99], np.uint32), events, np.ones(2, np.uint32), 1000, np.ones(2, np.int64)
        )
