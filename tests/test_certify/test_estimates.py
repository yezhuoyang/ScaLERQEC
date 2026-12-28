"""Tests for the estimate of the logical error rate from few decoder calls.

The rules of the search are written down here once more, as plainly as possible, and small cases are
enumerated. The estimates are compared with rates from direct sampling, and with those of the former
estimator, whose tables were dense.
"""

from __future__ import annotations

import itertools
import math
import sys
from collections import Counter, defaultdict
from collections.abc import Iterator
from functools import cache

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.certify.chain import Certificate, edge_prices, find_strip, search
from scalerqec.certify.decoders import ClassWeights
from scalerqec.certify.estimates import Search, _TooMany, estimate
from scalerqec.certify.faults import Faults
from scalerqec.certify.model import error_model, matching_graph, read_circuit

module = sys.modules[Search.__module__]  # its limits are changed in some tests


def memory(distance: int, rounds: int, p: float) -> stim.Circuit:
    """The memory experiments ``memory-uniform`` of the evaluation, which have as many rounds as the
    distance.
    """
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_round_data_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
    )


@cache
def case(
    distance: int,
    rounds: int,
    p: float,
    resolution: float = 32.0,
    radius: float = 3.0,
    slack: float = 0.0,
) -> tuple[stim.DetectorErrorModel, Certificate]:
    """The error model and the tables. The tolerance of the contract is ``slack`` times the weight
    of the heaviest edge.
    """
    circuit = memory(distance, rounds, p)
    model = error_model(circuit)[0]
    strip = find_strip(matching_graph(model))
    tolerance = int(slack * max(w for *_, w in strip.links))
    table = search(
        strip,
        edge_prices(strip, read_circuit(circuit)),
        resolution=resolution,
        radius=radius,
        tolerance=tolerance,
    )
    return model, table


class Rules:
    """The search by the letter, for small cases: states are ``(after a run, node, lane)``."""

    def __init__(self, c: Certificate, chance: np.ndarray):
        self.c, self.chance, strip = c, chance, c.strip
        nodes, self.far, self.near = range(strip.n + 2), strip.far, strip.near
        one = c.X[strip.far, c.zero]
        self.tables = {True: c.X / one, False: c.Y / one}
        # edge and end of each single step
        self.steps: dict[int, list[tuple[int, int]]] = {a: [] for a in nodes}
        single = np.zeros((strip.n + 2, strip.n + 2))
        for i, (u, v, _) in enumerate(strip.links):
            for a, b in ((u, v), (v, u)):
                if a != strip.far and b != strip.near:
                    self.steps[a].append((i, b))
                    single[a, b] += chance[i]
        # the price of all walks from one node to another
        self.walks = np.linalg.inv(np.eye(strip.n + 2) - single)
        self.moves: dict[bool, list[dict[int, tuple[int, bool]]]] = {True: [], False: []}
        for h in nodes:
            for after, pairs, units in (
                (True, c.gaps, -c.gap_units),
                (False, c.runs, c.gain_units),
            ):
                part = range(pairs.start[h], pairs.start[h + 1])
                self.moves[after].append(
                    {int(pairs.other[j]): (int(units[j]), bool(pairs.rim[j])) for j in part}
                )
        # the first run can begin at once
        self.moves[True][strip.near].setdefault(strip.near, (0, False))

    def value(self, state: tuple[bool, int, int]) -> float:
        """``V``"""
        after, a, s = state
        return float(self.tables[after][a, s])

    def next(self, state: tuple[bool, int, int]) -> Iterator[tuple[int, tuple[bool, int, int]]]:
        """The states that can follow, each with the node where it lies."""
        after, h, s = state
        for a, (units, rim) in self.moves[after][h].items():
            lane = min(s + units, int(self.c.zero + self.c.cap[a]))
            if lane >= self.c.zero - self.c.dip[a]:
                yield a, (not after, a, lane)
                if rim:
                    yield a, (after, a, lane)

    @cache  # noqa: B019
    def sum(self, state: tuple[bool, int, int]) -> float:
        """``S``"""
        after, h, _ = state
        return sum(
            (1.0 if after else self.walks[h, a]) * self.value(z) for a, z in self.next(state)
        )

    def ways(self, on: list[int]) -> Iterator[tuple[tuple[int, ...], float]]:
        """The faults and ``R`` for all ways that lie in a pattern."""

        def runs(at: int, used: tuple[int, ...]) -> Iterator[tuple[int, tuple[int, ...]]]:
            for i, b in self.steps[at]:
                if i in on and i not in used:
                    yield b, (*used, i)
                    yield from runs(b, (*used, i))

        def follow(
            state: tuple[bool, int, int], used: tuple[int, ...], r: float
        ) -> Iterator[tuple[tuple[int, ...], float]]:
            after, h, _ = state
            if after and self.value(state) >= 1:
                yield used, r
                return
            if not self.sum(state):
                return
            r *= self.value(state) / self.sum(state)
            ends = defaultdict(list)
            for b, faults in runs(h, used) if not after else ():
                ends[b].append(faults)
            for a, z in self.next(state):
                for faults in [used] if after else ends[a]:
                    yield from follow(z, faults, r)

        return follow((True, self.near, self.c.zero), (), 1.0)

    def total(self, rounds: int = 200) -> float:
        """The sum of the prices of all ways: first those with one move, then those with two, and so
        on.
        """
        lanes = [
            (a, s)
            for a in range(self.c.strip.n + 2)
            for s in range(self.c.zero - self.c.dip[a], self.c.zero + self.c.cap[a] + 1)
        ]
        states = [
            (after, a, s) for after in (True, False) for a, s in lanes if after or a != self.far
        ]
        ends = {z for z in states if z[0] and self.value(z) >= 1}
        terms = {
            z: [(1.0 if z[0] else self.walks[z[1], a], y) for a, y in self.next(z)]
            if z not in ends
            else []
            for z in states
        }
        found = {z: float(z in ends) for z in states}
        for _ in range(rounds):
            found = {
                z: 1.0 if z in ends else sum(q * found[y] for q, y in terms[z]) for z in states
            }
        return found[True, self.near, self.c.zero]


def near_patterns(
    search: Search, faults: Faults, number: int, seed: int
) -> list[tuple[list[int], list[int]]]:
    """Ways and patterns that contain them, as they are drawn for an estimate."""
    rng, out = np.random.default_rng(seed), []
    while len(out) < number:
        way = search.draw(rng)
        if way and len(set(way)) == len(way):
            out.append((way, faults.edges(faults.draw(way, rng).nonzero()[0])))
    return out


# ------------------------------------------------------------------------------------------------
# patterns of faults


def test_faults_as_sparse_matrices() -> None:
    model, c = case(3, 3, 3e-3)
    faults, rng = Faults(model, c.strip), np.random.default_rng(1)
    patterns = faults.ordinary(300, rng)
    syndromes, flipped = faults.outcomes(patterns)
    errors = [ins for ins in model.flattened() if ins.type == "error"]
    for k in range(300):
        mechanisms = patterns.indices[patterns.indptr[k] : patterns.indptr[k + 1]]
        assert len(mechanisms) == len(set(mechanisms.tolist())) > 0
        events, observable = np.zeros(model.num_detectors, int), 0
        for j in mechanisms:
            for t in errors[j].targets_copy():
                if t.is_relative_detector_id():
                    events[t.val] ^= 1
                elif t.is_logical_observable_id():
                    observable ^= 1
        assert (events == syndromes[k]).all() and observable == flipped[k]
        odd = [
            i for i, those in enumerate(faults.on) if len(set(those) & set(mechanisms.tolist())) % 2
        ]
        assert faults.edges(mechanisms) == odd


# ------------------------------------------------------------------------------------------------
# the search


@pytest.mark.parametrize(
    "rounds, p, resolution, radius", [(1, 5e-3, 4, 3), (2, 2e-3, 8, 3), (1, 5e-3, 16, 2)]
)
def test_prices_of_all_ways_add_up_to_the_bound(
    rounds: int, p: float, resolution: float, radius: float
) -> None:
    c = case(3, rounds, p, resolution, radius)[1]
    assert c.gaps.rim.any() and c.runs.rim.any()
    s = Search(c)
    total = Rules(c, s.chance).total()
    assert total <= s.total < 1.002 * total


@pytest.mark.parametrize("distance, rounds, p", [(3, 1, 5e-3), (3, 5, 1e-3), (5, 3, 3e-3)])
def test_no_potential_is_less_than_its_sum(distance: int, rounds: int, p: float) -> None:
    """So no failure counts more than the bound. The sums agree with the rules by the letter."""
    model, c = case(distance, rounds, p)
    s = Search(c, Faults(model, c.strip).odd)
    rules, rng = Rules(c, s.chance), np.random.default_rng(4)
    for after, ratio in zip((True, False), s._ratios):
        assert ratio[ratio > 0].min() >= 1
        for a in rng.integers(0, c.strip.n, 40).tolist():
            for lane in range(c.zero - c.dip[a], c.zero + c.cap[a] + 1):
                total = rules.sum((after, a, lane))
                assert ratio[a, lane] == pytest.approx(
                    rules.value((after, a, lane)) / total if total else 0
                )


def test_draw_has_the_right_frequencies() -> None:
    """All sets of at most two faults, and everything else together. With this radius, a third of
    the ways has a cut.
    """
    model, c = case(3, 1, 5e-3, 8, 1.5)
    s, rng, shots = Search(c, Faults(model, c.strip).odd), np.random.default_rng(2), 8000
    rules = Rules(c, s.chance)
    expected = {}
    for size in (1, 2):
        for on in itertools.combinations(range(len(c.strip.links)), size):
            r = sum(r for faults, r in rules.ways(list(on)) if len(faults) == size)
            expected[on] = shots * math.prod(s.chance[list(on)]) * r / s.total
    found: Counter[tuple[int, ...]] = Counter()
    for _ in range(shots):
        way = s.draw(rng)
        found[tuple(sorted(way)) if len(set(way)) == len(way) else ()] += 1
    often = [on for on, x in expected.items() if x >= 5]
    assert len(often) > 40 and sum(expected[on] for on in often) > 0.5 * shots
    seen, right = [found[on] for on in often], [expected[on] for on in often]
    square = sum(
        (x - y) ** 2 / y for x, y in zip([*seen, shots - sum(seen)], [*right, shots - sum(right)])
    )
    assert abs(square - len(often)) < 4 * math.sqrt(2 * len(often))
    assert not any(found[on] for on, x in expected.items() if x == 0)


def test_walks_have_the_right_frequencies() -> None:
    """The noise is so strong here that many walks go on when they have reached their end, and come
    back.
    """
    c = case(3, 1, 5e-3, 8)[1]
    s, rng, shots = Search(c, np.full(len(c.strip.links), 0.12)), np.random.default_rng(3), 6000
    rules = Rules(c, s.chance)
    a, b = next((u, v) for u, v, _ in c.strip.links if v < c.strip.n and len(rules.steps[v]) >= 5)
    expected, longer = {}, [((), a)]
    for _ in range(3):
        longer = [((*walk, i), end) for walk, at in longer for i, end in rules.steps[at]]
        expected |= {
            walk: shots * math.prod(s.chance[list(walk)]) / rules.walks[a, b]
            for walk, end in longer
            if end == b
        }
    found = Counter(tuple(s._walk(a, b, rng)) for _ in range(shots))
    seen, right = [found[walk] for walk in expected], list(expected.values())
    square = sum(
        (x - y) ** 2 / y for x, y in zip([*seen, shots - sum(seen)], [*right, shots - sum(right)])
    )
    assert min(right) >= 5 and abs(square - len(right)) < 4 * math.sqrt(2 * len(right))


# ------------------------------------------------------------------------------------------------
# the weights


@pytest.mark.parametrize(
    "distance, rounds, p, resolution, radius",
    [(3, 3, 3e-3, 32, 3), (3, 4, 4e-3, 8, 1.5), (5, 5, 1e-3, 16, 3)],
)
@pytest.mark.parametrize(
    "limits",
    [
        {},
        {"_ENOUGH": 1.5},
        {"_PATIENCE": 500},
        {"_PATIENCE": 140},
        {"_BITS": 4, "_ENOUGH": 3.0},
        {"_RUNS": 6},
    ],
)
def test_weights_cancel_for_each_pattern(
    distance: int,
    rounds: int,
    p: float,
    resolution: float,
    radius: float,
    limits: dict[str, float],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The proof in ``estimates.py`` needs this: over the ways in a pattern, ``R`` times the weight
    adds up to the bound. And it has to hold wherever the count ends. With little patience, it goes
    on with the faults of a single way.
    """
    for name, value in limits.items():
        monkeypatch.setattr(module, name, value)
    model, c = case(distance, rounds, p, resolution, radius)
    faults = Faults(model, c.strip)
    s = Search(c, faults.odd)
    s.effort = 10**12
    rules, exact, cut = Rules(c, s.chance), 0, 0
    for _, on in near_patterns(s, faults, 20, seed=7):
        ways = list(itertools.islice(rules.ways(on), 3000))
        total: dict[tuple[int, ...], float] = defaultdict(float)
        for way, r in ways:
            total[tuple(sorted(way))] += r
        if len(ways) == 3000 or len(total) > 60:  # this would take too long
            continue
        if not limits:
            assert s.count(on) == pytest.approx(sum(total.values()))
        try:
            weights = {way: s.weight(on, list(way)) for way in total}
        except _TooMany:  # all ways need faults that were left out
            assert "_BITS" in limits or "_RUNS" in limits
            cut += 1
            continue
        assert sum(r * weights[way] for way, r in total.items()) == pytest.approx(s.total)
        assert max(weights.values()) <= s.total
        exact, cut = exact + 1, cut + (min(weights.values()) == 0)
    assert exact >= 5 and (cut > 0 or not limits)


# ------------------------------------------------------------------------------------------------
# the contract


@pytest.mark.parametrize(
    "distance, rounds, p, strong, slack",
    [
        (3, 1, 1e-3, 5e-2, 0),
        (3, 3, 1e-3, 1e-3, 0),
        (3, 8, 3e-3, 2e-2, 0),
        (5, 2, 1e-3, 2e-2, 0),
        (5, 5, 3e-3, 1e-2, 0),
    ]
    + [(3, 4, 1e-3, 1e-2, 0.3), (5, 5, 1e-3, 5e-3, 0.5)],
)
def test_every_failure_contains_a_way(
    distance: int, rounds: int, p: float, strong: float, slack: float
) -> None:
    """The decoder has the weights for the noise ``p``, but the faults come from the noise
    ``strong``. Both PyMatching and a decoder that uses the whole tolerance to be wrong fail only on
    patterns with a way.
    """
    model, c = case(distance, rounds, p, 16, 3, slack)
    s = Search(c)
    s.effort = 10**12
    faults = Faults(error_model(memory(distance, rounds, strong))[0], c.strip)
    patterns = faults.ordinary(4000, np.random.default_rng(6))
    syndromes, flipped = faults.outcomes(patterns)
    weights = ClassWeights(c.strip)(syndromes)
    wrong = (
        weights[np.arange(len(flipped)), 1 - flipped.astype(int)] <= weights.min(1) + c.tolerance
    )
    answers = pymatching.Matching.from_detector_error_model(model).decode_batch(syndromes)[:, 0]
    assert wrong[answers != flipped].all()
    failures = [
        faults.edges(patterns.indices[patterns.indptr[k] : patterns.indptr[k + 1]])
        for k in wrong.nonzero()[0]
    ]
    assert len(failures) >= 5
    assert all(s.count(on, 0.5) > 0 for on in failures[:400])
    assert s.count([]) == s.count(failures[0][:1]) == 0


# ------------------------------------------------------------------------------------------------
# the estimate

# distance, noise: rate of PyMatching from direct sampling (evaluation/data/samples.jsonl), and its
# error
SAMPLED = {
    (3, 1e-3): (7.6583e-4, 5.1e-6),
    (5, 1e-3): (1.3375e-4, 1.2e-6),
    (7, 1e-3): (1.7465e-5, 3.0e-7),
    (3, 3e-3): (6.5840e-3, 4.7e-5),
    (5, 3e-3): (3.3250e-3, 3.3e-5),
}
# the same from the former estimator, 1000 shots of each kind (evaluation/data/results.jsonl)
FORMER = {
    (5, 1e-3): (1.3316e-4, 2.2e-6),
    (7, 1e-3): (1.7728e-5, 3.9e-7),
    (5, 1e-4): (1.3624e-7, 1.2e-9),
    (7, 1e-4): (1.7357e-9, 2.0e-11),
}


@pytest.mark.parametrize("distance, p", sorted({*SAMPLED, *FORMER}))
def test_estimate(distance: int, p: float) -> None:
    model, c = case(distance, distance, p)
    predict = pymatching.Matching.from_detector_error_model(model).decode_batch
    found = estimate(c, model, predict, 1500, seed=11)
    assert found.kept and not found.direct and found.shots == 3000
    assert found.near.shots == found.ordinary.shots == 1500
    assert found.error < 0.08 * found.value
    for table in (SAMPLED, FORMER):
        if (distance, p) in table:
            value, error = table[distance, p]
            assert abs(found.value - value) < 3.5 * math.hypot(found.error, error)
            assert found.low < value < found.high <= Search(c).total


def test_no_bias_against_the_exact_rate() -> None:
    """For a small code the probabilities of all syndromes give the exact rate of a decoder. This
    one chooses the less likely class whenever the contract allows it.
    """
    model, c = case(3, 3, 3e-3, slack=0.3)
    look, index = c.strip.detectors, np.arange(2 ** (c.strip.n + 1))
    # of the detection events on the strip, and of the observable as one more bit
    chance = np.zeros(len(index))
    chance[0] = 1
    for ins in memory(3, 3, 3e-3).detector_error_model():
        if ins.type == "error":
            p, bits = ins.args_copy()[0], 0
            for t in ins.targets_copy():
                bits ^= (
                    (1 << len(look))
                    if t.is_logical_observable_id()
                    else (1 << look.index(t.val))
                    if t.val in look
                    else 0
                )
            chance = (1 - p) * chance + p * chance[index ^ bits]
    chance = chance.reshape(2, -1)
    events = np.zeros((2 ** len(look), model.num_detectors), dtype=np.uint8)
    events[:, look] = np.arange(len(events))[:, None] >> np.arange(len(look)) & 1
    weights = ClassWeights(c.strip)(events)
    close = abs(weights[:, 0] - weights[:, 1]) <= c.tolerance
    best = weights[:, 1] < weights[:, 0]
    answers = np.where(close, chance[1] < chance[0], best).astype(np.uint8)
    exact = chance[1 - answers, np.arange(len(events))].sum()
    assert exact > 1.1 * chance[1 - best.astype(int), np.arange(len(events))].sum()

    found = estimate(
        c,
        model,
        lambda x: answers[x[:, look].astype(int) @ (1 << np.arange(len(look)))],
        8000,
        seed=9,
    )
    assert found.kept and not found.direct
    assert abs(found.value - exact) < 3.5 * found.error < 0.04 * exact


def test_other_decoders_are_sampled_directly(monkeypatch: pytest.MonkeyPatch) -> None:
    model, c = case(3, 3, 3e-3)
    predict = pymatching.Matching.from_detector_error_model(model).decode_batch
    bad = estimate(c, model, lambda x: 1 - predict(x), 200, seed=1)
    assert bad.direct and not bad.kept and bad.value > 0.9 * Faults(model, c.strip).something
    monkeypatch.setattr(module, "_EFFORT", 0)  # no time to count the ways
    good = estimate(c, model, predict, 4000, seed=1)
    assert good.direct and good.kept and good.low < SAMPLED[3, 3e-3][0] < good.high
    with pytest.raises(ValueError):
        estimate(c, model, predict, 0)
