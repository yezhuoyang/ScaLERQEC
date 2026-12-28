"""Tests of the estimator for small logical error rates.

The reference is the exact probability from a table of all sets of faults, or direct sampling.
"""

import math

import numpy as np
import pytest

from scalerqec.certify.halves import Halves, summary
from scalerqec.certify.lightest import Hypergraph

from .test_lightest import capacity, every_row


def random_code(rng, tolerance=0, least=4):
    """A small hypergraph with at least ``least`` logical operators, and these operators."""
    while True:
        m, n = int(rng.integers(3, 6)), int(rng.integers(8, 11))
        edges = []
        for _ in range(n):
            ends = rng.choice(m, int(rng.integers(1, min(m, 4) + 1)), replace=False)
            edges.append((int(rng.integers(1, 5)), ends, np.nonzero(rng.integers(0, 2, 2))[0]))
        graph = Hypergraph(edges, m, 2, rng.uniform(0.01, 0.2, n))
        operators = [
            x for x in graph.logicals(1000) if sum(graph.edges[q][0] for q in x) > tolerance
        ]
        if len(operators) >= least:
            return graph, operators


def every_pattern(graph):
    """All sets of faults and their probabilities."""
    patterns = every_row(len(graph.edges))
    return patterns, np.where(patterns, graph.probability, 1 - graph.probability).prod(1)


def careless(graph, tolerance, rng):
    """A decoder that keeps the contract and nothing else: for each syndrome it has any explanation
    within the tolerance.
    """
    patterns, places = every_row(len(graph.edges)), 1 << np.arange(graph.detectors)
    weights = patterns @ np.array([w for w, _, _ in graph.edges])
    syndromes, flips = graph.outcomes(patterns)
    code, out = (
        syndromes @ places,
        np.zeros((2**graph.detectors, graph.observables), dtype=np.uint8),
    )
    for s in np.unique(code):
        mine = np.nonzero(code == s)[0]
        out[s] = flips[rng.choice(mine[weights[mine] <= weights[mine].min() + tolerance])]
    return lambda x: out[x @ places]


def contains_half(graph, operators, tolerance, patterns):
    """The definition: the edges of an operator that are not faults weigh at most ``tolerance`` more
    than those that are.
    """
    weights = np.array([w for w, _, _ in graph.edges])
    faults = np.array([patterns[:, x] @ weights[list(x)] for x in operators])
    whole = np.array([weights[list(x)].sum() for x in operators])
    return whole[:, None] - faults <= faults + tolerance


class TestHalves:
    @pytest.mark.parametrize("tolerance", [0, 1, 2])
    def test_every_failure_contains_half(self, tolerance):
        """The theorem behind the estimate, for decoders that keep the contract and nothing else."""
        rng = np.random.default_rng(tolerance)
        failures = 0
        for _ in range(30):
            graph, operators = random_code(rng, tolerance)
            if len(operators) < len(graph.logicals(1000)):
                # an operator that weighs less than the tolerance is half of itself without any
                # fault
                continue
            patterns, _ = every_pattern(graph)
            syndromes, flips = graph.outcomes(patterns)
            failed = (careless(graph, tolerance, rng)(syndromes) != flips).any(1)
            inside = contains_half(graph, operators, tolerance, patterns)
            assert (Halves(graph, operators, tolerance).contain(patterns) == inside.any(0)).all()
            assert inside.any(0)[failed].all()
            failures += failed.sum()
        assert failures > 1000

    @pytest.mark.parametrize("tolerance", [0, 1])
    def test_exact_probability(self, tolerance):
        """The chances and the total are exact, and the estimate agrees with the probability, for
        all operators and for some.
        """
        rng = np.random.default_rng(10 + tolerance)
        far = []
        for k in range(8):
            graph, operators = random_code(rng, tolerance)
            operators = operators[:: 1 + k % 2]
            patterns, probability = every_pattern(graph)
            inside = contains_half(graph, operators, tolerance, patterns)
            halves = Halves(graph, operators, tolerance)
            assert halves.chances == pytest.approx(inside @ probability)
            assert halves.total == pytest.approx((inside @ probability).sum())
            decoder = careless(graph, tolerance, rng)
            syndromes, flips = graph.outcomes(patterns)
            seen = (decoder(syndromes) != flips).any(1) & inside.any(0)
            exact = seen @ probability
            rate = halves.rate(decoder, 20_000, seed=k)
            assert rate.low <= exact <= rate.high
            far.append((rate.value - exact) / rate.error)
        assert np.abs(far).max() < 4 and abs(np.mean(far)) < 4 / math.sqrt(len(far))

    def test_patterns(self):
        """Each set of faults has the probability that the method promises."""
        graph, operators = random_code(np.random.default_rng(3))
        patterns, probability = every_pattern(graph)
        number = contains_half(graph, operators, 0, patterns).sum(0)
        halves, shots = Halves(graph, operators), 200_000
        drawn, counts = halves.patterns(np.random.default_rng(1), shots)
        code = drawn @ (1 << np.arange(len(graph.edges)))
        assert counts == pytest.approx(halves.total / number[code])
        wanted = probability * number / halves.total
        assert wanted.sum() == pytest.approx(1)
        seen = np.bincount(code, minlength=len(patterns)) / shots
        assert (np.abs(seen - wanted) < 6 * np.sqrt(wanted / shots) + 6 / shots).all()

    def test_repetition_code(self):
        """There is one logical operator, so the estimate is exact without any noise, however small
        the rate is.
        """
        for p in (0.1, 1e-3, 1e-9):
            graph = Hypergraph(
                [(1, d, [0] * (i == 0)) for i, d in enumerate([[0], [0, 1], [1, 2], [2, 3], [3]])],
                probability=[p] * 5,
            )
            rate = Halves(graph, graph.logicals(5)).rate(
                lambda x: graph.outcomes(graph.lightest_batch(x).corrections)[1], 100, 1
            )
            exact = sum(math.comb(5, k) * p**k * (1 - p) ** (5 - k) for k in (3, 4, 5))
            assert (
                rate.value == pytest.approx(exact)
                and rate.error < 1e-9 * exact
                and rate.failures == rate.shots == 100
            )

    def test_against_direct_sampling(self):
        """The failures on ordinary shots that contain half of a listed operator are as frequent as
        the estimate says.
        """
        graph = capacity("bb72", 0.02)
        halves = Halves(graph, graph.logicals(8))
        shots = 100_000

        def best(x):
            return graph.outcomes(graph.lightest_batch(x, ties=False).corrections)[1]

        patterns = graph.sample(np.random.default_rng(1), shots)
        syndromes, flips = graph.outcomes(patterns)
        failed = patterns[np.nonzero((best(syndromes) != flips).any(1))[0]].toarray()
        seen = halves.contain(failed).mean()
        assert 0.5 < seen < 1  # some failures come from heavier operators
        direct = seen * len(failed) / shots
        rate = halves.rate(best, 20_000, seed=2)
        assert rate.low <= direct + 4 * math.sqrt(
            direct / shots
        ) and rate.high >= direct - 4 * math.sqrt(direct / shots)
        assert abs(rate.value - direct) < 4 * math.hypot(rate.error, math.sqrt(direct / shots))
        assert rate.value < halves.total

    def test_wrong_input(self):
        graph = Hypergraph([(1, [0], [0]), (1, [0], [])], probability=[0.1, 0.1])
        with pytest.raises(ValueError, match="at least one"):
            Halves(graph, [])
        with pytest.raises(ValueError, match="heavier than the tolerance"):
            Halves(graph, [(0, 1)], tolerance=2)
        with pytest.raises(ValueError, match="probabilities"):
            Halves(Hypergraph(graph.edges), [(0, 1)])


def test_summary():
    """The interval is wider than the one from the normal distribution, and it stays between zero
    and the largest value.
    """
    x = np.random.default_rng(1).random(1000) < 0.3
    rate = summary(2.0 * x, 2.0, int(x.sum()))
    assert rate.value == pytest.approx(2 * x.mean())
    assert (
        0 < rate.low < rate.value - 2 * rate.error and rate.value + 2 * rate.error < rate.high < 2
    )
    assert summary(np.zeros(10), 1.0, 0).low == 0 and summary(np.ones(10), 1.0, 10).high == 1
    with pytest.raises(ValueError, match="two shots"):
        summary(np.zeros(1), 1.0, 0)
