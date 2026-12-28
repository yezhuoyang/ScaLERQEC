"""Tests for the limits from draws of a certificate.

The list of the certificate and the law of a draw are written down here once more, as plainly as
possible and with fractions. Tiny circuits are enumerated completely. The draws of the program are
compared with these numbers, and so are the definitions in Lean. Then come larger circuits with
known rates, and attempts to get a wrong theorem.
"""

from __future__ import annotations

import itertools
import json
import math
import re
import shutil
from collections import Counter, defaultdict
from collections.abc import Iterator
from fractions import Fraction
from functools import cache
from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim
from scipy.stats import binom

from scalerqec.certify import Certificate, LeanError, Unsupported, certify, lean
from scalerqec.certify.__main__ import main
from scalerqec.certify.chain import (
    Strip,
    certificate_text,
    edge_prices,
    find_strip,
    search,
    thresholds,
)
from scalerqec.certify.decoders import ClassWeights
from scalerqec.certify.drawn import (
    Drawn,
    Sample,
    Sampler,
    _draws,
    _follow,
    channels,
    draws_needed,
    limits,
    read_tables,
    strength,
)
from scalerqec.certify.model import error_model, matching_graph, read_circuit

from .test_certify import (
    distribution,
    everywhere,
    matching_answers,
    rate,
    strip_of,
    surface,
    uneven,
)

# ------------------------------------------------------------------------------------------------
# the law by the letter

Fault = tuple[int, int]  # an operation, and the edge that its fault flips


class Letter:
    """``Local.lean`` and ``Drawn.lean`` once more. A stage of the search is (after a run, node,
    slack).
    """

    def __init__(self, sampler: Sampler, noise: list[list[tuple[Fraction, int]]]):
        c = self.c = sampler.c
        self.noise, self.bound = noise, sampler.bound
        n, self.links = c.strip.n, c.strip.links
        self.far, self.near, self.nodes = n, n + 1, range(n + 2)
        distance = [[0.0 if a == b else math.inf for b in self.nodes] for a in self.nodes]
        for u, v, w in self.links:
            distance[u][v] = distance[v][u] = min(w, distance[u][v])
        # no way leads through the boundary
        for k, a, b in itertools.product(range(n), self.nodes, self.nodes):
            distance[a][b] = min(distance[a][b], distance[a][k] + distance[k][b])
        self.distance, self.height = (
            distance,
            [min(distance[a][n], distance[a][n + 1]) for a in range(n)] + [0, 0],
        )
        # each edge with its other end
        self.steps: list[list[tuple[int, int]]] = [[] for _ in self.nodes]
        for i, (u, v, _) in enumerate(self.links):
            for a, b in ((u, v), (v, u)):
                if a != self.far and b != self.near:
                    self.steps[a].append((i, b))

    def sees(self, h: int, a: int) -> bool:
        return h != self.far and a != self.near and self.distance[h][a] < self.c.radius

    def cut(self, h: int, a: int) -> bool:
        return a != self.far and self.c.radius - self.distance[h][a] <= self.c.heaviest

    def onward(self, cut: bool, after: bool, a: int, slack: int) -> Iterator[tuple[bool, int, int]]:
        """The stages after a move to ``a`` that began in the stage ``after``."""
        if slack >= -((self.height[a] + self.c.tolerance) // self.c.step):
            new = min(slack, -(-self.height[a] // self.c.step))
            yield not after, a, new
            if cut:
                yield after, a, new

    def runs(
        self, a: int, options: dict[int, list[int]]
    ) -> Iterator[tuple[tuple[Fault, ...], int]]:
        """The runs from ``a``, shorter ones first. ``options`` has the operations that can flip
        each edge.
        """
        level: list[tuple[tuple[Fault, ...], int]] = [((), a)]
        for _ in self.links:
            level = [
                ((*run, (k, i)), b)
                for run, x in level
                for i, b in self.steps[x]
                if b != a and self.sees(a, b)
                for k in options.get(i, ())
                if k < 0 or k not in [k for k, _ in run]
            ]
            yield from level

    def moves(
        self, stage: tuple[bool, int, int], options: dict[int, list[int]]
    ) -> Iterator[tuple[tuple[Fault, ...], tuple]]:
        after, h, slack = stage
        if after:
            for a in ([self.near] if h == self.near else []) + [
                a for a in range(self.far) if a != h and self.sees(h, a)
            ]:
                for new in self.onward(
                    self.cut(h, a), True, a, slack - int(self.distance[h][a] // self.c.step)
                ):
                    yield (), new
        else:
            for run, a in self.runs(h, options):
                gain = -int(
                    -min(self.distance[h][a], self.height[h] + self.height[a]) // self.c.step
                )
                for new in self.onward(self.cut(h, a), False, a, slack + gain):
                    yield run, new

    def found(self, options: dict[int, list[int]]) -> Iterator[tuple[tuple[Fault, ...], tuple]]:
        """The entries of the list whose edges have such operations, in the order of the list, each
        with its moves.
        """

        def follow(
            count: int, stage: tuple[bool, int, int], used: tuple[Fault, ...], path: tuple
        ) -> Iterator:
            if stage[0] and stage[2] >= int(self.c.stop[stage[1]]) - self.c.zero:
                yield used, path
            elif count:
                for run, new in self.moves(stage, options):
                    if all(k < 0 or k not in [k for k, _ in used] for k, _ in run):
                        yield from follow(
                            count - 1,
                            new,
                            used + run,
                            (*path, (new[1], new[0] == stage[0], len(used + run))),
                        )

        return follow(len(self.links) + 1, (True, self.near, 0), (), ())

    def entries(self) -> list[tuple[int, ...]]:
        """The list itself."""
        return [
            tuple(i for _, i in used)
            for used, _ in self.found({i: [-1] for i in range(len(self.links))})
        ]

    def ways(self, pattern: tuple[Fault, ...]) -> list[tuple[tuple[Fault, ...], tuple]]:
        """All ways to find an entry in a pattern."""
        options = defaultdict(list)
        for k, i in pattern:
            options[i].append(k)
        return list(self.found(options))

    def patterns(self) -> Iterator[tuple[tuple[Fault, ...], Fraction]]:
        """All patterns, with their probabilities."""
        options = []
        for k, faults in enumerate(self.noise):
            flips: Counter[int] = Counter()
            for p, i in faults:
                flips[i] += p
            flips[-1] += 1 - sum(p for p, _ in faults)
            options.append([(k, i, p) for i, p in flips.items() if p])
        for choice in itertools.product(*options):
            yield (
                tuple((k, i) for k, i, _ in choice if i >= 0),
                math.prod((p for *_, p in choice), start=Fraction(1)),
            )

    @cache  # noqa: B019
    def lightest(self) -> dict[tuple[int, bool], int]:
        """The least weight of a set of edges, for all that sets of edges can flip: a mask for the
        detectors, and whether the set touches the near side.
        """
        out = {(0, False): 0}
        for u, v, w in self.links:
            flip = sum(1 << a for a in (u, v) if a < self.far)
            for (events, side), weight in list(out.items()):
                key = events ^ flip, side ^ (self.near in (u, v))
                out[key] = min(out.get(key, math.inf), weight + w)
        return out

    def verdict(self, pattern: tuple[Fault, ...]) -> tuple[bool, bool]:
        """Whether all lightest corrections are wrong, and whether some is wrong, up to the
        tolerance.
        """
        events, side = 0, False
        for _, i in pattern:
            for a in self.links[i][:2]:
                events ^= (1 << a) if a < self.far else 0
                side ^= a == self.near
        right, wrong = (self.lightest().get((events, x), math.inf) for x in (side, not side))
        best = min(right, wrong) + self.c.tolerance
        return right > best, wrong <= best


def tables(
    circuit: stim.Circuit, resolution: float | None = None, radius: float = 3.0, slack: float = 0.0
) -> tuple:
    """The certificate as it is written. The tolerance is ``slack`` times the weight of the heaviest
    edge.
    """
    strip = find_strip(matching_graph(error_model(circuit)[0]))
    program = read_circuit(circuit)
    tolerance = int(slack * max(w for *_, w in strip.links))
    c = search(
        strip,
        edge_prices(strip, program),
        resolution=resolution,
        radius=radius,
        tolerance=tolerance,
    )
    return read_tables(certificate_text(c)), program


# Three bits that are read twice. The noise on two qubits can flip a bit, the first result, or both,
# and several of its 15 faults do the same.
PAIRS = """
    R 0 1 2 3 4
    X_ERROR(0.03) 0 2 4
    CX 0 1 2 3
    CX 2 1 4 3
    DEPOLARIZE2(0.08) 2 1 4 3
    X_ERROR(0.04) 0
    M(0.05) 1 3
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    M 0 2 4
    DETECTOR rec[-3] rec[-2] rec[-5]
    DETECTOR rec[-2] rec[-1] rec[-4]
    OBSERVABLE_INCLUDE(0) rec[-1]
"""


# Half as much noise in some places, still less in others, and no noise before the third measurement
# of the first bit.
WEAKER = (
    PAIRS.replace("X_ERROR(0.03)", "X_ERROR(0.01)")
    .replace("DEPOLARIZE2(0.08)", "DEPOLARIZE2(0.04)")
    .replace("X_ERROR(0.04)", "X_ERROR(0)")
    .replace("M(0.05)", "M(0.02)")
)

# The same with fewer detectors. The list of its certificate has only a few hundred entries.
TINY = """
    R 0 1 2 3 4
    X_ERROR(0.03125) 0 2 4
    CX 0 1 2 3
    CX 2 1 4 3
    DEPOLARIZE2(0.1171875) 2 1
    M(0.0625) 1
    M 3
    DETECTOR rec[-2]
    DETECTOR rec[-1]
    M 0 2 4
    DETECTOR rec[-3] rec[-2] rec[-5]
    OBSERVABLE_INCLUDE(0) rec[-1]
"""

HALF = (
    TINY.replace("X_ERROR(0.03125)", "X_ERROR(0.015625)")
    .replace("DEPOLARIZE2(0.1171875)", "DEPOLARIZE2(0.05859375)")
    .replace("M(0.0625)", "M(0.03125)")
)

# Three bits that are read twice, with single flips.
BITS = str(
    stim.Circuit.generated(
        "repetition_code:memory",
        distance=3,
        rounds=1,
        before_round_data_depolarization=0.02,
        before_measure_flip_probability=0.02,
    )
)

SMALL = [
    pytest.param(BITS, BITS, 4, 3, 0, id="bits"),
    pytest.param(BITS, BITS, 2, 1.5, 0, id="bits-cuts"),
    pytest.param(BITS, BITS, 4, 3, 0.6, id="bits-tolerance"),
    pytest.param(BITS, BITS.replace("0.02", "0.01"), 4, 3, 0.6, id="bits-weaker-tolerance"),
    pytest.param(PAIRS, PAIRS, 4, 3, 0, id="pairs"),
    pytest.param(PAIRS, PAIRS, 2, 1.5, 0, id="pairs-cuts"),
    pytest.param(PAIRS, WEAKER, 4, 3, 0, id="pairs-weaker"),
    pytest.param(TINY, TINY, 2, 3, 0, id="tiny"),
]


def one_pattern(pattern: tuple[Fault, ...]) -> Drawn:
    """A pattern in the form of the program, without a way."""
    on, no = np.array([i for _, i in pattern], dtype=np.int64), np.zeros(0, dtype=np.int64)
    ends = np.array([0, 0])
    return Drawn(ends, no, ends, no, np.array([0, len(on)]), on, np.array([True]))


@pytest.mark.parametrize("first, text, resolution, radius, slack", SMALL)
def test_law(first, text, resolution, radius, slack):
    """All patterns of a small circuit, with the certificate for the first one, which may have
    stronger noise: the verdicts, the way that is accepted, and how often the program accepts each
    pattern.
    """
    c, base = tables(stim.Circuit(first), resolution, radius, slack)
    program = read_circuit(stim.Circuit(text))
    ratio, noise = strength(program, base), channels(program, c.strip)
    least = thresholds(c).faults if text != first else 0
    assert ratio == (1 if text == first else Fraction(1, 2))
    sampler = Sampler(c, program, ratio, least)
    letter = Letter(sampler, noise)
    # before the last step, with the edges in each pattern
    drawn_law: Counter[tuple[int, ...]] = Counter()
    accepted: Counter[tuple[int, ...]] = Counter()
    exact = np.array([Fraction(0), Fraction(0)])
    for pattern, p in letter.patterns():
        ways, edges = letter.ways(pattern), tuple(sorted(i for _, i in pattern))
        assert len(set(ways)) == len(ways) and all(len(used) >= max(least, 1) for used, _ in ways)
        drawn_law[edges] += p * len(ways)
        one = one_pattern(pattern)
        right, wrong = sampler._weights(one)
        sure, possible = (
            bool(right[0] > wrong[0] + c.tolerance),
            bool(wrong[0] <= right[0] + c.tolerance),
        )
        assert (sure, possible) == letter.verdict(pattern)
        exact += p * np.array([sure, possible])
        if possible:
            accepted[edges] += p
            assert canonical(sampler, one, pattern) in ways
    U = letter.bound
    assert sum(drawn_law.values()) <= U and 0 < exact[0] <= exact[1] < U

    # the program against these numbers
    count, rng, seen = 100_000, np.random.default_rng(5), Counter()
    before: Counter[tuple[int, ...]] = Counter()
    for _ in range(count // 1000):
        drawn = _draws(sampler.tables, rng, 1000)
        right, wrong = sampler._weights(drawn)
        taken = sampler._accept(drawn, wrong <= right + c.tolerance, wrong)
        parts = np.split(drawn.pattern, drawn.pattern_at[1:-1])
        before.update(tuple(sorted(x.tolist())) for x in parts)
        seen.update(tuple(sorted(x.tolist())) for x, yes in zip(parts, taken) if yes)
    for law, found in ((drawn_law, before), (accepted, seen)):
        assert set(found) <= {x for x, p in law.items() if p}
        assert deviation({x: float(p / U) for x, p in law.items()}, found, count) < 4
    total = sampler.draw(count, rng)
    for x, p in zip((total.sure, total.possible), exact):
        assert abs(x - count * p / U) < 4 * math.sqrt(count * p / U * (1 - p / U))


def canonical(
    sampler: Sampler, one: Drawn, pattern: tuple[Fault, ...]
) -> tuple[tuple[Fault, ...], tuple]:
    """The way in a pattern that the program accepts."""
    z = sampler._syndromes(one)
    z[:, -1] ^= 1
    correction = [
        sampler._edge[frozenset(e)] for e in sampler.matching.decode_to_edges_array(z[0]).tolist()
    ]
    way, moves = _follow(sampler.tables, sampler._odd(one)[1], np.array(correction, dtype=np.int64))
    first: dict[int, int] = {}
    for k, i in sorted(pattern):
        first.setdefault(i, k)
    path = tuple((m // 4096 // 2, bool(m // 4096 % 2), m % 4096) for m in moves.tolist())
    return tuple((first[i], i) for i in way.tolist()), path


def deviation(law: dict, found: Counter, count: int) -> float:
    """How many standard deviations the chi-square statistic is too large. Rare patterns are put
    together.
    """
    often = [x for x, p in law.items() if p * count >= 10]
    expected = np.array(
        [law[x] * count for x in often] + [count - sum(law[x] for x in often) * count]
    )
    observed = np.array([found[x] for x in often] + [count - sum(found[x] for x in often)])
    square = ((observed - expected) ** 2 / expected).sum()
    return float((square - len(often)) / math.sqrt(2 * len(often)))


# --------------------------------------------------------------------------------------------------
# larger circuits


def rates(circuit: stim.Circuit, strip: Strip, tolerance: int = 0) -> tuple[float, float]:
    """The rates of the sure and of the possible failures, from all syndromes."""
    law = distribution(circuit, strip.detectors)
    right = ClassWeights(strip)(everywhere(circuit, strip.detectors))
    wrong = right[:, ::-1]
    return float(law[right > wrong + tolerance].sum()), float(law[wrong <= right + tolerance].sum())


def heavy(circuit: stim.Circuit) -> int:
    """The weight of the heaviest edge."""
    return max(w for *_, w in strip_of(circuit).links)


def sampler_for(
    circuit: stim.Circuit,
    noise: stim.Circuit | None = None,
    slack: float = 0.0,
    scaled: bool = True,
) -> Sampler:
    """A sampler with the certificate for one circuit and the noise of another one, also with prices
    that are too large.
    """
    c, base = tables(circuit, slack=slack)
    program = base if noise is None else read_circuit(noise)
    return (
        Sampler(c, program, strength(program, base), thresholds(c).faults)
        if scaled
        else Sampler(c, program)
    )


STRONG = surface(1, 4e-3)
EXACT = [
    pytest.param(surface(1), None, 0, True, id="uniform"),
    pytest.param(uneven(surface(1, 5e-3)), None, 0, True, id="uneven"),
    pytest.param(surface(2, 3e-3), None, 0.4, True, id="tolerance"),
    pytest.param(STRONG, uneven(STRONG), 0, True, id="weaker"),
    pytest.param(STRONG, surface(1, 4e-5), 0, True, id="a hundred times weaker"),
    pytest.param(STRONG, surface(1, 1e-3), 0, False, id="prices four times too large"),
]


@pytest.mark.parametrize("circuit, noise, slack, scaled", EXACT)
def test_exact_rates(circuit, noise, slack, scaled):
    """The shares of the accepted draws, compared with sums over all syndromes."""
    sampler = sampler_for(circuit, noise, slack, scaled)
    exact = rates(noise or circuit, sampler.c.strip, sampler.c.tolerance)
    assert (float(sampler.bound) < 10 * exact[1]) == scaled
    n = 40_000
    found = sampler.draw(n, np.random.default_rng(2))
    assert found.draws == n and (exact[0] < 0.9 * exact[1]) == (slack > 0)
    for x, rate_ in zip((found.sure, found.possible), exact):
        share = rate_ / float(sampler.bound)
        assert abs(x - n * share) < 4 * math.sqrt(n * share * (1 - share))
    # PyMatching is one of the decoders that the limits are about
    look = sampler.c.strip.detectors
    if noise is None:
        assert (
            exact[0] * (1 - 1e-9)
            <= rate(circuit, look, matching_answers(circuit, look))
            <= exact[1] * (1 + 1e-9)
        )


def test_direct_samples():
    """A circuit of distance five, where PyMatching fails often enough to count its failures."""
    circuit, n, shots = surface(5, 3e-3, 5), 10_000, 200_000
    sampler = sampler_for(circuit)
    low, high = limits(sampler.draw(n, np.random.default_rng(3)), sampler.bound)
    events, flips = circuit.compile_detector_sampler(seed=4).sample(
        shots, separate_observables=True
    )
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    share = (matching.decode_batch(events) != flips).mean()
    error = math.sqrt(share / shots)
    assert low - 3 * error < share < high + 3 * error and high < 1.1 * low


def test_calibration():
    """Limits with the confidence 0.9 are wrong in at most one of ten cases, and on each side in one
    of twenty.
    """
    circuit = surface(1, 2e-3)
    sampler, rng = sampler_for(circuit), np.random.default_rng(6)
    sure, possible = rates(circuit, sampler.c.strip)
    times = 400
    found = [limits(sampler.draw(300, rng), sampler.bound, 0.9) for _ in range(times)]
    for misses in (sum(low > sure for low, _ in found), sum(high < possible for _, high in found)):
        assert misses <= times / 20 + 3 * math.sqrt(times / 20)


def test_noise_above_the_prices():
    """A certificate says nothing about stronger noise, and cannot draw from it."""
    with pytest.raises(ValueError, match="more likely than its price"):
        sampler_for(surface(1, 1e-3), surface(1, 2e-3), scaled=False)
    with pytest.raises(ValueError, match="is not weaker"):
        sampler_for(surface(1, 1e-3), surface(1, 2e-3))


def test_strength():
    """The largest quotient of two probabilities, and circuits that do not fit together."""
    base = read_circuit(
        stim.Circuit(
            "R 0 1\nX_ERROR(0.1) 0\nDEPOLARIZE2(0.3) 0 1\nH 0\nPAULI_CHANNEL_1(0.1, 0, 0.2) 1\nM 0"
        )
    )
    for text, ratio in [
        (
            "R 0 1\nX_ERROR(0.07) 0\nDEPOLARIZE2(0.2) 0 1\nH 0\nPAULI_CHANNEL_1(0.05, 0, 0.1) 1\nM 0",
            Fraction(7, 10),
        ),
        ("R 0 1\nDEPOLARIZE2(0.03) 0 1\nH 0\nZ_ERROR(0.15) 1\nM 0", Fraction(3, 4)),
        ("R 0 1\nH 0\nX_ERROR(0.4) 1\nM 0", Fraction(4)),
        ("R 0 1\nH 0\nM 0", Fraction(0)),
    ]:
        assert strength(read_circuit(stim.Circuit(text)), base) == ratio
    for text in [
        "R 0 1\nH 1\nM 0",
        "R 0 1\nH 0\nM 0 1",
        "R 0 1\nH 0\nY_ERROR(0.1) 1\nM 0",
        "R 0 1\nH 0",
        "R 0 1\nH 0\nM 0\nDETECTOR rec[-1]",
    ]:
        with pytest.raises(Unsupported, match="differ"):
            strength(read_circuit(stim.Circuit(text)), base)


def test_certain_fault():
    """An operation that always flips one of three edges. The operations after it have their faults
    all the same.
    """
    text = """
        R 0 1 2 3 4
        PAULI_CHANNEL_2(0.34, 0, 0, 0.33, 0.33, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1
        X_ERROR(0.02) 0 1 2 3 4
        M 0 1 2 3 4
        DETECTOR rec[-1] rec[-2]
        DETECTOR rec[-2] rec[-3]
        DETECTOR rec[-3] rec[-4]
        DETECTOR rec[-4] rec[-5]
        OBSERVABLE_INCLUDE(0) rec[-1]
    """
    sampler = sampler_for(stim.Circuit(text))
    letter = Letter(sampler, channels(read_circuit(stim.Circuit(text)), sampler.c.strip))
    exact = float(
        sum(p for pattern, p in letter.patterns() if letter.verdict(pattern)[0]) / sampler.bound
    )
    n = 100_000
    assert abs(sampler.draw(n, np.random.default_rng(1)).sure - n * exact) < 4 * math.sqrt(
        n * exact * (1 - exact)
    )


def test_parallel_edges():
    """Two faults with the same detectors, one of which flips the observable."""
    text = "R 0 1\nX_ERROR(0.01) 0\nX_ERROR(0.02) 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    with pytest.raises(Unsupported):
        sampler_for(stim.Circuit(text))


def test_written_tables():
    """The numbers in the file are those of the search, rounded up."""
    circuit = surface(2, 3e-3)
    strip, program = strip_of(circuit), read_circuit(circuit)
    c = search(strip, edge_prices(strip, program))
    d = read_tables(certificate_text(c))
    assert d.strip.links == strip.links and all(
        p <= q <= p * Fraction(1001, 1000) for p, q in zip(c.price, d.price)
    )
    for a in range(strip.n + 2):
        own = slice(c.zero - c.dip[a], c.zero + c.cap[a] + 1)  # no other slack can occur there
        for old, new in ((c.X[a, own], d.X[a, own]), (c.Y[a, own], d.Y[a, own])):
            assert (new >= old).all() and (new <= old * 1.001 + 1e-30).all()
    for text in ("chain 3\n", "cluster 1\n"):
        with pytest.raises(Unsupported, match="chain route"):
            read_tables(text)


# --------------------------------------------------------------------------------------------------
# the limits


@pytest.mark.parametrize(
    "n, a, b, confidence", [(10_000, 2498, 2512, "0.999"), (500, 3, 9, 0.9), (200, 1, 199, "0.99")]
)
def test_limits(n, a, b, confidence):
    """If one of the limits were the rate, so many or so few failures would have half of the
    probability that is left.
    """
    low, high = limits(Sample(n, a, b), Fraction(1, 1000), confidence)
    side = (1 - float(confidence)) / 2
    assert binom.sf(a - 1, n, low * 1000) == pytest.approx(side)
    assert binom.cdf(b, n, high * 1000) == pytest.approx(side)


def test_trivial_limits():
    """Without any accepted draw there is no lower limit, and if all are accepted, the bound is the
    upper one.
    """
    low, high = limits(Sample(100, 0, 100), Fraction(1, 2))
    assert (low, high) == (0, 0.5)
    # a rate is at most one, whatever the bound is
    assert limits(Sample(100, 0, 100), 20)[1] == 1 and limits(Sample(100, 1, 1), 2)[1] < 1


@pytest.mark.parametrize(
    "a, b, confidence",
    [(5, 4, 0.9), (5, 11, 0.9), (-1, 4, 0.9), (4, 5, 0), (4, 5, 1), (4, 5, "1.5")],
)
def test_numbers_that_do_not_fit(a, b, confidence):
    with pytest.raises(ValueError, match="do not fit|expected"):
        limits(Sample(10, a, b), 1.0, confidence)


@pytest.mark.parametrize("ratio, width", [(1.1, 0.05), (2, 0.05), (4, 0.02), (15, 0.1)])
def test_draws_needed(ratio, width):
    """So many draws are enough, and a few less are not. The formula in the module is close."""
    n = draws_needed(ratio, width)
    for draws, enough in ((n, True), (0.97 * n, False)):
        # the rate is 0.001
        low, high = limits(
            Sample(round(draws), round(draws / ratio), round(draws / ratio)), ratio / 1000
        )
        assert (max(1 - 1000 * low, 1000 * high - 1) <= width * 1.002) == enough
    if ratio >= 2:
        assert n == pytest.approx((3.29 / width) ** 2 * (ratio - 1), rel=0.1)
    with pytest.raises(ValueError, match="larger than the rate"):
        draws_needed(1, width)


# -------------------------------------------------------------------------------------------------
# the definitions in Lean


@pytest.fixture(scope="module")
def tiny(library, tmp_path_factory) -> Certificate:
    """The certificate for the smallest circuit."""
    folder = tmp_path_factory.mktemp("tiny")
    return certify(
        stim.Circuit(TINY),
        route="chain",
        resolution=2,
        shots=0,
        directory=folder,
        tell=lambda _: None,
    )


def next_name(folder: Path) -> str:
    """How the files of the next call of ``drawn`` begin."""
    return next(f"Drawn{k}" for k in itertools.count(1) if not (folder / f"Drawn{k}.txt").exists())


def lean_list(x) -> str:
    """A nested list in Lean's notation. An edge that may be missing is an ``Option``."""
    if isinstance(x, (list, range)):
        return "[" + ", ".join(map(lean_list, x)) + "]"
    if isinstance(x, tuple):
        return f"({x[0]}, {'none' if x[1] < 0 else f'some {x[1]}'})"
    return str(x) if isinstance(x, int) else f"({x.numerator} / {x.denominator})"


@pytest.mark.parametrize("text, about", [(TINY, "run"), (HALF, "weaker")], ids=["run", "weaker"])
def test_same_law_in_lean(tiny, text, about):
    """The noise, the list, the prices and the law of a draw are the same in Lean and here."""
    folder = tiny.directory
    name = next_name(folder)
    circuit, least = (None, 0) if about == "run" else (stim.Circuit(text), tiny.faults)
    tiny.drawn(1000, 0.9, 1, circuit=circuit)
    program, base = read_circuit(stim.Circuit(text)), read_circuit(stim.Circuit(TINY))
    ratio = strength(program, base)
    assert ratio == (1 if circuit is None else Fraction(1, 2))
    sampler = Sampler(read_tables((folder / "certificate.txt").read_text()), program, ratio, least)
    letter = Letter(sampler, channels(program, sampler.c.strip))
    statement = f"{name}statement.txt"
    den = int((folder / statement).read_text().split("\n")[0].split()[1])
    faults = lean_list([[(int(p * den), i) for p, i in own] for own in letter.noise])
    entries = [list(x) for x in letter.entries()]
    # The interpreter of Lean is slow, so the expected value is for a part of the list. The function
    # has a different value for each pattern, so that a wrong probability of any of them can be
    # seen.
    short = [x for x in entries if len(x) <= 3]
    assert len(entries) == 235 and len(short) == 18 and [1, 3, 3] in short
    value = Fraction(0)
    for pattern, p in letter.patterns():
        edges = Counter(i for _, i in pattern)
        if any(Counter(x) <= edges for x in short):
            value += (
                p / letter.bound * math.prod(q ** edges[i] for i, q in enumerate((2, 3, 5, 7, 11)))
            )
    text = f"""import {name}Proof
open DecoderProof LerProof
def faults : List Channel := {faults}
def entries : List (List Nat) := {lean_list(entries)}
def price (i : Nat) : Rat := ({lean_list([Fraction(x) for x in sampler.c.price])} : List Rat).getD i 0
def ratio : Rat := {lean_list(ratio)}
def bound : Rat := {lean_list(letter.bound)}

example : {about}.circuit.channels run.part = faults := by decide +kernel
example : run.search.sets = entries := by decide +kernel
example : ∀ i < 5, run.search.base.price i = price i := by decide +kernel
example : draws.draw = Drawn.draw {den} (fun i => {"1" if about == "run" else "ratio"} * run.search.base.price i) bound
    run.search.sets ({about}.circuit.channels run.part) := rfl

#eval Drawn.draw {den} (fun i => ratio * price i) bound {lean_list(short)} faults fun r => match r with
  | none => 0
  | some n => 2 ^ n 0 * 3 ^ n 1 * 5 ^ n 2 * 7 ^ n 3 * 11 ^ n 4
"""
    (folder / "Same.lean").write_text(text, encoding="utf8")
    said = lean.compile_file(folder, "Same").messages
    assert Fraction(said[-1].replace(" ", "")) == value


# --------------------------------------------------------------------------------------------------
# the theorems

AXIOMS = {"Classical.choice", "Quot.sound", "propext"}


@pytest.fixture(scope="module")
def certificate(library, tmp_path_factory) -> Certificate:
    """The certificate for a small surface code."""
    return certify(
        surface(1),
        route="chain",
        shots=0,
        directory=tmp_path_factory.mktemp("surface"),
        tell=lambda _: None,
    )


def test_limits_in_lean(certificate):
    """The limits contain the exact rate, and they are those of :func:`limits` with five digits."""
    folder = certificate.directory
    exact = rates(surface(1), strip_of(surface(1)))
    out = certificate.drawn(4000, 0.99, 1)
    assert set(out.axioms) == AXIOMS and out.confidence == "0.99"
    names = [
        "drawn_limits",
        "lightest_limits",
        "drawn_confidence",
        "oneDraw_proper",
        "least_limits",
        "least_confidence",
    ]
    assert [x.theorem for x in out.claims] == names
    assert "the seed of the draws is 1" in out.notes
    assert out.lower_limit <= exact[0] <= exact[1] <= out.limit < 1.1 * out.lower_limit
    low, high = limits(
        Sample(4000, out.size["sure"], out.size["possible"]), certificate.bound, 0.99
    )
    assert 0.9998 * low <= out.lower_limit <= low and high <= out.limit <= 1.0002 * high
    said = (folder / "Drawn1Claim.lean").read_text(encoding="utf8")
    assert "or so many sure failures" in said and "sorry" not in said
    with pytest.raises(Unsupported, match="no upper bound"):
        print(out.bound)


def test_weaker_noise_in_lean(certificate):
    """The certificate for one circuit also gives the limits for another one with weaker noise."""
    circuit = uneven(surface(1), shares=(0, 0.3, 1))
    exact = rates(circuit, strip_of(surface(1)))
    out = certificate.drawn(4000, 0.99, 2, circuit=circuit)
    assert set(out.axioms) == AXIOMS and out.lower_limit <= exact[0] <= exact[1] <= out.limit
    assert out.limit < 1.5 * out.lower_limit
    for other, message in [
        (surface(1, 2e-3), "2 times as likely"),
        (surface(2), "differ"),
        (circuit.without_noise(), "noise"),
    ]:
        with pytest.raises(Unsupported, match=message):
            certificate.drawn(100, circuit=other)


def test_tolerance_in_lean(library, tmp_path):
    """Decoders with the weights for other noise that may also answer with corrections that are a
    little heavier than others: then the limits are far apart.
    """
    first = surface(1, 3e-3)
    circuit, strip, tolerance = uneven(first), strip_of(first), int(0.4 * heavy(first))
    options = {"tolerance": tolerance, "weights_from": first, "shots": 0, "directory": tmp_path}
    base = certify(circuit, route="chain", **options, tell=lambda _: None)
    exact = rates(circuit, strip, tolerance)
    out = base.drawn(4000, 0.99, 3)
    assert set(out.axioms) == AXIOMS and base.tolerance == tolerance
    assert out.size["sure"] < 0.9 * out.size["possible"]
    assert (
        out.lower_limit <= exact[0] < exact[1] <= out.limit
        and exact[1] < 1.1 * out.limit < 1.3 * exact[1]
    )


FILES = [
    (
        "draws 1000\nsure 300\npossible 200\nconfidence 0.9\nbound 1 1000",
        "300 sure failures are more than 200 possible ones",
    ),
    (
        "draws 200\nsure 200\npossible 1000\nconfidence 0.9\nbound 1 1000",
        "1000 accepted draws are more than 200 draws",
    ),
    ("draws 1000\nsure 300\npossible 300\nbound 1 1000", "five lines are expected"),
    ("draws 1000\nsure 300\npossible 300\nconfidence 0.9", "five lines are expected"),
    (
        "draws 1000\ndraws 2000\nsure 300\npossible 300\nconfidence 0.9\nbound 1 1000",
        "two lines with the name draws",
    ),
    (
        "draws 1000\ndraws 2000\nsure 300\nconfidence 0.9\nbound 1 1000",
        "two lines with the name draws",
    ),
    (
        "draws 1000\nsure 300 301\npossible 300\nconfidence 0.9\nbound 1 1000",
        "sure is followed by one number",
    ),
    (
        "draws 1000\nsure 300\npossible 300\nconfidence 0.9\nmaybe 3\nbound 1 1000",
        "no line with the name maybe",
    ),
    ("draws 0\nsure 0\npossible 0\nconfidence 0.9\nbound 1 1000", "there are no draws"),
    (
        "draws 1000\nsure 300\npossible 300\nconfidence 0.9\nbound 1 1000",
        "but the certificate has the bound",
    ),
    (
        "draws 1000\nsure 300\npossible 300\nconfidence 0.9\nbound 1",
        "bound is followed by two numbers",
    ),
    ("draws 1000\nsure 300\npossible 300\nconfidence 0.9\nbound 1 0", "not a positive fraction"),
    (
        "draws 1000\nsure 300\npossible 400\nconfidence 0.9\nleast 299\nbound 1 1000",
        "Graph.least is wrong on 299 draws, but 300",
    ),
    (
        "draws 1000\nsure 300\npossible 400\nconfidence 0.9\nleast 401\nbound 1 1000",
        "but only 400 draws are possible failures",
    ),
    ("draws -1000\nsure 300\npossible 300\nconfidence 0.9\nbound 1 1000", "draws is not a number"),
    ("draws 1000\nsure 3e2\npossible 300\nconfidence 0.9\nbound 1 1000", "sure is not a number"),
    ("draws 1000\nsure 300\npossible 300\nconfidence 1\nbound 1 1000", "between zero and one"),
    ("draws 1000\nsure 300\npossible 300\nconfidence 0\nbound 1 1000", "between zero and one"),
]
# Fails if a constant whose name begins with one of the names is in the environment, except for the
# one that is there anyway. The last line is an error on purpose: it shows that the search was made.
NOTHING_LEFT = """open Lean Elab Command in
run_cmd do
  let env ← getEnv
  for name in ({names} : List Name) do
    for (n, _) in env.constants.map₂.toList do
      if name.isPrefixOf n && !({kept}).isPrefixOf n then logError m!"left behind: {{n}}"
  logError "the environment was searched"
"""
UNUSUAL = [  # draws, sure and possible failures, and the limits as parts of the bound
    (1000, 0, 0, 0, 1 - 0.05**0.001),
    (1000, 1000, 1000, 0.05**0.001, 1),
    (1000, 0, 1000, 0, 1),
    (1, 1, 1, 0.05, 1),
]


def test_files_in_lean(certificate):
    """Files with numbers that make no sense, and with unusual ones."""
    folder = certificate.directory
    U = Sampler(
        read_tables((folder / "certificate.txt").read_text(encoding="utf8")),
        read_circuit(surface(1)),
    ).bound
    text = "import Proof\nimport LerProof.LoadDrawn\nopen DecoderProof LerProof\n"
    for k, (n, a, b, _, _) in enumerate(UNUSUAL):
        numbers = f"draws {n}\nsure {a}\npossible {b}\nconfidence 0.9\nbound {U.numerator} {U.denominator}\n"
        (folder / f"file{k}.txt").write_text(numbers, encoding="utf8")
        text += f'drawn_certificate x{k} from run "file{k}.txt"\n'
    (folder / "Files.lean").write_text(text, encoding="utf8")
    said = "\n".join(lean.compile_file(folder, "Files").messages)
    found = re.findall(r"at least (\d+)/(\d+) and at most (\d+)/(\d+)", said)
    assert len(found) == len(UNUSUAL)
    for (*_, low, high), numbers in zip(UNUSUAL, found):
        a, b, c, d = map(int, numbers)
        assert a / b == pytest.approx(low * float(certificate.bound), rel=2e-4)
        assert c / d == pytest.approx(high * float(certificate.bound), rel=2e-4)

    text = "import Proof\nimport LerProof.LoadDrawn\nopen DecoderProof LerProof\n"
    for k, (content, _) in enumerate(FILES):
        (folder / f"wrong{k}.txt").write_text(content, encoding="utf8")
        text += f'drawn_certificate y{k} from run "wrong{k}.txt"\n'
    # a failure at the end takes back what was added before: here the name of the law's theorem is
    # taken
    text += "def taken.proper := 1\n" + 'drawn_certificate taken from run "file1.txt"\n'
    text += NOTHING_LEFT.format(
        names="[`taken, " + ", ".join(f"`y{k}" for k in range(len(FILES))) + "]",
        kept="`taken.proper",
    )
    (folder / "Wrong.lean").write_text(text, encoding="utf8")
    with pytest.raises(LeanError) as error:
        lean.compile_file(folder, "Wrong")
    for k, (_, message) in enumerate(FILES):
        assert re.search(rf'line {k + 4}: ("wrong{k}.txt": )?[^\n]*{message}', str(error.value)), k
    assert "`taken.proper` has already been declared" in str(error.value)
    assert "left behind" not in str(error.value) and "the environment was searched" in str(
        error.value
    )


def test_wrong_claims_in_lean(certificate):
    """What the theorem does not say is not accepted."""
    folder = certificate.directory
    name = next_name(folder)
    out = certificate.drawn(2000, 0.99, 4)
    said = (folder / f"{name}Claim.lean").read_text(encoding="utf8")
    limits_in_text = re.compile(
        r"\((\d+) : Rat\) / (\d+) ≤ .*? ≤ \((\d+) : Rat\) / (\d+)\)", re.DOTALL
    )
    low, below, high, above = map(int, limits_in_text.search(said).groups())
    a, b = out.size["sure"], out.size["possible"]
    assert (Fraction(low, below), Fraction(high, above)) == (out.lower_limit, out.limit)
    # to see soon that a proof does not fit
    head = f"import {name}Proof\nopen DecoderProof LerProof\nset_option maxHeartbeats 5000\n"

    def claim(
        low=low, high=high, n=2000, a=a, b=b, side=200, spec="MinWeight run.graph D", unless=True
    ) -> str:
        other = (
            f" ∨ Chance.Pr (shots draws.draw {n}) (fun l => {a} ≤ Chance.number (Drawn.Sure run.part 0) l) ≤ 1 / {side}"
            f" ∨ Chance.Pr (shots draws.draw {n}) (fun l => Chance.number (Drawn.Maybe run.part 0) l ≤ {b}) ≤ 1 / {side}"
        )
        return (
            f"example (D : Nat → Nat) (h : {spec}) : ({low} / {below} ≤ run.circuit.ler D ∧ run.circuit.ler D ≤ "
            f"{high} / {above}){other if unless else ''} := draws.drawn h\n"
        )

    (folder / "Right.lean").write_text(head + claim(), encoding="utf8")
    lean.compile_file(folder, "Right")
    wrong = [
        claim(low=low + 1),
        claim(high=high - 1),
        claim(n=2001),
        claim(a=a - 1),
        claim(b=b + 1),
        claim(side=201),
        claim(spec="MinWeight run.graph D 1"),
        claim(unless=False),
    ]
    (folder / "Wrong.lean").write_text(head + "".join(wrong), encoding="utf8")
    with pytest.raises(LeanError) as error:
        lean.compile_file(folder, "Wrong")
    for k in range(len(wrong)):
        assert f"line {k + 4}: " in str(error.value)


def test_other_certificate(certificate, tmp_path):
    """The draws come from ``certificate.txt`` and the theorem from ``Proof.olean``. They have to be
    about the same graph.
    """
    folder = tmp_path / "copy"
    shutil.copytree(certificate.directory, folder)
    lines = (folder / "certificate.txt").read_text(encoding="utf8").split("\n")
    weight, rest = lines[4].split(" ", 1)  # the first edge
    lines[4] = f"{int(weight, 16) - 1:x} {rest}"
    (folder / "certificate.txt").write_text("\n".join(lines), encoding="utf8", newline="\n")
    with pytest.raises(
        LeanError, match="not come from the search in the theorems: the weights of the edges"
    ):
        Certificate.load(folder).drawn(100, seed=1)


def test_command_line(certificate, capsys, tmp_path):
    """``python -m scalerqec.certify draw DIR``."""
    folder = str(certificate.directory)
    assert main(["draw", folder, "--draws", "500", "--confidence", "0.95", "--seed", "1"]) == 0
    assert "a logical error rate of at least" in capsys.readouterr().out
    data = json.loads((certificate.directory / "summary.json").read_text(encoding="utf8"))
    (tmp_path / "summary.json").write_text(json.dumps({**data, "route": "exact"}), encoding="utf8")
    assert main(["draw", str(tmp_path)]) == 2
    assert "chain route" in capsys.readouterr().err
