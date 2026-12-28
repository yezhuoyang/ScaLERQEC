"""Draws from the list behind the union bound of the cluster route: the law, the sampler and the
verdicts against complete enumeration on small graphs, where all patterns of faults and all logical
operators can be listed.
"""

import itertools
import math
import os
from collections import Counter
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import cluster, codes
from scalerqec.certify import drawn_cluster as dc

SLOW = pytest.mark.skipif(
    not os.environ.get("SCALERQEC_TEST_SLOW"),
    reason="set SCALERQEC_TEST_SLOW=1 for the tests with 18 qubits",
)

SMALL = {
    "toric": (3, 3, [(0, 0), (1, 0)], [(0, 0), (0, 1)]),
    "three": (3, 3, [(0, 0), (1, 0), (0, 1)], [(0, 0), (2, 0), (0, 2)]),
    "torus": (2, 3, [(0, 0), (1, 0)], [(0, 0), (0, 1)]),
    "cyclic": (7, 1, [(0, 0), (1, 0), (3, 0)], [(0, 0), (2, 0), (6, 0)]),
}
"""Small bicycle codes. The first two have 18 qubits (each mark has two detectors in the first one
and three in the second one) and are for the slow tests; the other two have 12 and 14 qubits, so
that all patterns can be listed in seconds.
"""


def small_code(name, monkeypatch, p=0.05, rounds=0):
    """The circuit for a small code with perfect syndromes, or with noisy rounds."""
    monkeypatch.setitem(codes.BICYCLE, name, SMALL[name])
    code, place = codes.bicycle(name), codes.places(name)
    return (
        codes.phenomenological(*code, rounds, p, p, place=place)
        if rounds
        else codes.capacity(*code, p, place=place)
    )


def random_circuit(seed, detectors=5, marks=8, observables=2, most=3, twice=2, pairs=1):
    """A circuit with random faults. Each of the first ones flips up to ``most`` detectors and some
    of the observables; then ``twice`` of them are repeated with another probability, so that two
    operations flip the same mark; and ``pairs`` times an operation follows that can flip one of
    several marks.
    """
    rng = np.random.default_rng(seed)
    n = detectors + observables
    lines = ["R " + " ".join(map(str, range(n)))]
    faults = []
    for _ in range(marks):
        ends = rng.choice(detectors, rng.integers(1, most + 1), replace=False)
        flips = detectors + np.flatnonzero(rng.random(observables) < 0.4)
        faults.append(" ".join(f"X{q}" for q in sorted([*ends, *flips])))
        lines.append(f"E(0.{rng.integers(3, 20):02d}) {faults[-1]}")
    for i in rng.choice(marks, twice, replace=False):
        lines.append(f"E(0.{rng.integers(3, 20):02d}) {faults[i]}")
    for _ in range(pairs):
        a, b = rng.choice(detectors, 2, replace=False)
        lines.append(f"DEPOLARIZE2(0.{rng.integers(10, 30)}) {a} {b}")
    lines.append("M " + " ".join(map(str, range(n))))
    lines += [f"DETECTOR rec[{c - n}]" for c in range(detectors)]
    lines += [f"OBSERVABLE_INCLUDE({i}) rec[{i - observables}]" for i in range(observables)]
    return stim.Circuit("\n".join(lines))


# --------------------------------------------------------------------------------------------------
# brute force


class Everything:
    """All sets of marks and all patterns of faults of a small circuit, with exact probabilities."""

    def __init__(self, circuit, graph):
        self.graph = graph
        m = len(graph.edges)
        self.m = m
        self.ops = []  # for each operation the marks that it can flip, with the probabilities
        for op in dc.operations(circuit, graph):
            chance = Counter()
            for p, i in op:
                if i >= 0:
                    chance[i] += p
            if chance:
                self.ops.append(sorted(chance.items()))
        self.price = [
            sum((p for op in self.ops for i, p in op if i == j), Fraction(0)) for j in range(m)
        ]
        assert self.price == graph.prices
        ends = [sum(1 << c for c in e) for e in graph.edges]
        self.syndrome, self.flips = [0] * (1 << m), [0] * (1 << m)
        for x in range(1, 1 << m):
            low = (x & -x).bit_length() - 1
            self.syndrome[x] = self.syndrome[x & (x - 1)] ^ ends[low]
            self.flips[x] = self.flips[x & (x - 1)] ^ graph.flips[low]
        closed = [x for x in range(1, 1 << m) if self.syndrome[x] == 0]
        irreducible = [x for x in closed if not any(y != x and y & x == y for y in closed)]
        self.operators = [
            tuple(i for i in range(m) if x >> i & 1) for x in irreducible if self.flips[x]
        ]
        # for each syndrome the least weight, and for each observables the number of lightest
        # explanations
        self.least, self.classes = {}, {}
        for x in range(1 << m):
            s, w = self.syndrome[x], x.bit_count()
            if s not in self.least or w < self.least[s]:
                self.least[s], self.classes[s] = w, Counter()
            if w == self.least[s]:
                self.classes[s][self.flips[x]] += 1

    def patterns(self):
        """All patterns of faults: the mark of each operation that flips one, and the
        probability.
        """
        choices = [[(None, 1 - sum(p for _, p in op))] + op for op in self.ops]
        for choice in itertools.product(*choices):
            yield (
                {k: i for k, (i, _) in enumerate(choice) if i is not None},
                math.prod(p for _, p in choice),
            )

    def odd(self, pattern):
        """The marks that were flipped an odd number of times, as bits."""
        x = 0
        for i in pattern.values():
            x ^= 1 << i
        return x

    def pairs(self, top, operators=None):
        """The list: all operators with at most ``top`` marks (or the given sets of marks) with all
        their halves.
        """
        operators = self.operators if operators is None else operators
        return [
            (z, half)
            for z in operators
            if len(z) <= top
            for half in itertools.combinations(z, (len(z) + 1) // 2)
        ]

    def ways(self, pattern, top, operators=None):
        """All ways to find the pattern: an operator, a half of it, and for each mark of the half an
        operation that flipped it.
        """
        by_mark = {}
        for k, i in pattern.items():
            by_mark.setdefault(i, []).append(k)
        out = []
        for z, half in self.pairs(top, operators):
            if all(i in by_mark for i in half):
                for chosen in itertools.product(*[by_mark[i] for i in half]):
                    out.append((z, half, dict(zip(chosen, half))))
        return out

    def sure(self, x):
        return self.flips[x] not in self.classes[self.syndrome[x]]

    def possible(self, x):
        return any(a != self.flips[x] for a in self.classes[self.syndrome[x]])


def setting(circuit):
    graph = cluster.cluster_graph(circuit)
    return graph, Everything(circuit, graph)


# --------------------------------------------------------------------------------------------------
# the law


@pytest.mark.parametrize("seed", range(6))
def test_identity_by_enumeration(seed):
    """Carry out the four steps of a draw for every choice, with exact fractions: every way to a
    pattern has the probability ``mu / U``, so a pattern is accepted with ``mu / U`` if it is
    accepted with ``1 / M`` or if a rule selects one way.
    """
    circuit = random_circuit(seed, detectors=4, marks=6, twice=2, pairs=1)
    _, all_ = setting(circuit)
    top = 4
    q = max(all_.price)
    pairs = all_.pairs(top)
    if not pairs:
        pytest.skip("no logical operator")
    # the weight of a half: the product of its prices, or a power of the largest price
    for own in (True, False):
        weight = {
            (z, half): math.prod(all_.price[i] for i in half) if own else q ** len(half)
            for z, half in pairs
        }
        U = sum(weight.values()) * Fraction(5, 4)  # some room, as in a crude count
        drawn = Counter()  # the probability of each way together with each pattern
        sources = [
            [(k, p) for k, op in enumerate(all_.ops) for i, p in op if i == j]
            for j in range(all_.m)
        ]
        for (z, half), w in weight.items():
            for chosen in itertools.product(*[sources[i] for i in half]):
                ops = [k for k, _ in chosen]
                if len(set(ops)) < len(ops):
                    continue  # two marks have chosen the same operation
                share = math.prod(
                    p / (all_.price[i] if own else q) for (_, p), i in zip(chosen, half)
                )
                rest = [k for k in range(len(all_.ops)) if k not in ops]
                choices = [[(None, 1 - sum(p for _, p in all_.ops[k]))] + all_.ops[k] for k in rest]
                for choice in itertools.product(*choices):
                    pattern = dict(zip(ops, half)) | {
                        k: i for k, (i, _) in zip(rest, choice) if i is not None
                    }
                    key = (z, half, tuple(sorted(zip(ops, half))), tuple(sorted(pattern.items())))
                    drawn[key] += w / U * share * math.prod(p for _, p in choice)
        total = Fraction(0)
        for pattern, mu in all_.patterns():
            ways = all_.ways(pattern, top)
            for z, half, chosen in ways:
                key = (z, half, tuple(sorted(chosen.items())), tuple(sorted(pattern.items())))
                assert drawn[key] == mu / U
            total += len(ways) * mu / U
        assert sum(drawn.values()) == total  # no other way is ever drawn
        assert total <= 1


@pytest.mark.parametrize("seed", range(40))
def test_rule_and_verdicts(seed):
    """For every pattern of faults of a random circuit: the verdicts against brute force; the rule
    selects one of the ways to the pattern if a failure is possible; and the two events of each
    specification lie below and above the rates of all decoders that meet it.
    """
    circuit = random_circuit(seed, pairs=seed % 2)
    graph, all_ = setting(circuit)
    nz = dc.noise(circuit, graph)
    assert (nz.odds is None) == (seed % 2 == 1) or all(len(op) == 1 for op in all_.ops)
    judge = dc.Judge(graph, odds=nz.odds)
    top = max(map(len, all_.operators), default=0)
    events = Counter()
    by_syndrome = {}
    for pattern, mu in all_.patterns():
        x = all_.odd(pattern)
        marks = [i for i in range(all_.m) if x >> i & 1]
        verdict = judge.verdict(marks)
        assert verdict.finished
        assert (verdict.sure, verdict.possible) == (all_.sure(x), all_.possible(x))
        s, a, light = all_.syndrome[x], all_.flips[x], len(marks) == all_.least[all_.syndrome[x]]
        by_syndrome.setdefault(s, Counter())[a] += mu
        for name in ("sure", "possible", "low", "high", "majority_low", "majority_high"):
            events[name] += mu * getattr(verdict, name)
        if verdict.possible:
            ways = all_.ways(pattern, top)
            chosen = dc.selected_way(graph, top, pattern, verdict.wrong)
            assert chosen in ways
            # with a smaller list the rule either selects a way of this list, or the pattern has
            # many faults
            less = dc.selected_way(graph, top - 1, pattern, verdict.wrong)
            assert less is None and 2 * len(marks) >= top or less in all_.ways(pattern, top - 1)
        if not light:
            assert (verdict.low, verdict.high) == (verdict.sure, verdict.possible)
    # the best and the worst decoder of each specification, syndrome by syndrome
    everything = sum(sum(c.values()) for c in by_syndrome.values())
    assert everything == 1
    for name, allowed in (
        ("", list),
        ("majority_", lambda c: [a for a in c if c[a] == max(c.values())]),
    ):
        best = sum(
            sum(c.values()) - max(c[a] for a in allowed(all_.classes[s]))
            for s, c in by_syndrome.items()
        )
        worst = sum(
            sum(c.values()) - min(c[a] for a in allowed(all_.classes[s]))
            for s, c in by_syndrome.items()
        )
        assert events[name + "low"] <= best <= worst <= events[name + "high"]
        if not name:
            assert events["sure"] <= events["low"] and events["high"] <= events["possible"]


def test_operator_inside():
    """The rule for the operator: the result is irreducible, flips an observable and lies inside the
    set.
    """
    for seed in range(20):
        graph, all_ = setting(random_circuit(seed, detectors=4, marks=9, twice=0, pairs=0))
        for x in range(1, 1 << all_.m):
            if all_.syndrome[x] == 0 and all_.flips[x]:
                marks = [i for i in range(all_.m) if x >> i & 1]
                z = dc.first_operator(graph, marks)
                assert z in all_.operators and set(z) <= set(marks)


# --------------------------------------------------------------------------------------------------
# the sampler

EVENTS = ("sure", "low", "high", "majority_low", "majority_high", "least", "first")


def listed(cover):
    """The sets of marks that a cover lists one by one."""
    return [tuple(z) for rows in cover.operators.values() for z in rows.tolist()]


def exact_shares(circuit, graph, top, operators=None, limit=dc.LIMIT):
    """The probability of each event among the patterns for which the rule selects a way with an
    operator of at most ``top`` marks; of all these patterns (under the name ``accepted``); and of
    all patterns that contain a half of such an operator (or of one of the given sets).
    """
    all_ = Everything(circuit, graph)
    judge = dc.Judge(graph, limit, dc.noise(circuit, graph).odds)
    out = Counter()
    halves = [sum(1 << i for i in half) for _, half in all_.pairs(top, operators)]
    for pattern, mu in all_.patterns():
        x = all_.odd(pattern)
        verdict = judge.verdict([i for i in range(all_.m) if x >> i & 1])
        present = sum(1 << i for i in pattern.values())
        if any(h & present == h for h in halves):
            out["covered"] += mu
        if verdict.possible and dc.selected_way(graph, top, pattern, verdict.wrong) is not None:
            out["accepted"] += mu
            for name in EVENTS:
                out[name] += mu * getattr(verdict, name)
    return all_, out


def close(count, draws, chance, sigmas=4.5):
    """Whether a number of hits fits a probability."""
    return abs(count - draws * chance) <= sigmas * math.sqrt(draws * chance * (1 - chance)) + 1e-9


@pytest.mark.parametrize(
    "name, size, top",
    [
        ("torus", 3, 6),
        ("torus", 2, 5),
        ("torus", 6, 6),
        ("cyclic", 2, 4),
        ("cyclic", 4, 4),
        pytest.param("three", 4, 8, marks=SLOW),
        pytest.param("toric", 3, 6, marks=SLOW),
    ],
)
def test_sampler_against_enumeration(name, size, top, monkeypatch):
    """Draw from the cover of a small code, where most operators come from slots of the crude count,
    and compare the numbers of accepted draws of each kind with the exact probabilities of these
    events, divided by ``U``.
    """
    circuit = small_code(name, monkeypatch, 0.05)
    graph = cluster.cluster_graph(circuit)
    cover = dc.cover(graph, cluster.symmetries(graph), size, top)
    all_, exact = exact_shares(circuit, graph, top, listed(cover) if top <= size else None)
    # the list: all operators are there, those up to the size of the search one by one, and each
    # larger one in its slots. The search may also list sets that are closed and flip an observable,
    # but fall into two closed parts: they make the bound larger, and the rule never selects them.
    for w in range(1, top + 1):
        truth = sorted(z for z in all_.operators if len(z) == w)
        if w <= size:
            found = sorted(map(tuple, cover.operators.get(w, np.zeros((0, w), int)).tolist()))
            assert len(set(found)) == len(found) and set(truth) <= set(found)
            for z in set(found) - set(truth):
                x = sum(1 << i for i in z)
                assert all_.syndrome[x] == 0 and all_.flips[x]
        elif w in cover.slots:
            slots, found = dc.all_slots(cover, w)
            assert slots == cover.slots[w]
            assert Counter(map(tuple, found.tolist())) == Counter(dict.fromkeys(truth, w))
        else:
            assert not truth
    U = float(cover.bound)
    draws = 40_000
    result = dc.Sampler(circuit, cover, threads=2).run(draws, seed=5)
    assert result.undecided == 0
    assert close(result.accepted, draws, float(exact["accepted"]) / U)
    for event in EVENTS:
        assert close(getattr(result, event), draws, float(exact[event]) / U), event
    if top <= size:  # all operators are known one by one: accept with the probability 1 / M instead
        result = dc.Sampler(circuit, cover, threads=2, count_ways=True).run(draws, seed=6)
        assert close(result.covered, draws, float(exact["covered"]) / U)
        # all possible failures contain a half, so the events have the same probabilities as before
        for event in EVENTS:
            assert close(getattr(result, event), draws, float(exact[event]) / U), event


def test_ways_against_brute_force():
    """``M``: the number of ways to find a pattern."""
    for seed in range(8):
        circuit = random_circuit(seed, detectors=4, marks=7)
        graph, all_ = setting(circuit)
        if not all_.operators:
            continue
        top = max(map(len, all_.operators))
        cover = dc.cover(graph, cluster.symmetries(graph), top, top)
        sampler = dc.Sampler(circuit, cover, count_ways=True)
        for pattern, _ in all_.patterns():
            assert sampler.ways(pattern) == len(all_.ways(pattern, top, listed(cover)))


def test_classes_depend_on_the_syndrome(monkeypatch):
    """The argument about ties needs an answer for each syndrome: all patterns with the same
    syndrome see the same lightest weight and the same list of observables, in the same order, with
    the same numbers of lightest explanations.
    """
    circuits = [random_circuit(seed, detectors=5, marks=9) for seed in range(4)] + [
        small_code("torus", monkeypatch)
    ]
    ties = 0
    for circuit in circuits:
        graph, all_ = setting(circuit)
        judge = dc.Judge(graph, odds=dc.noise(circuit, graph).odds)
        seen = {}
        for x in range(1 << all_.m):
            marks = [i for i in range(all_.m) if x >> i & 1]
            weight, rows, _ = judge.classes(marks)
            keys = tuple(map(tuple, judge._keys[: len(rows)].tolist()))
            row = (weight, keys, tuple(count for _, count, _ in rows))
            assert seen.setdefault(all_.syndrome[x], row) == row
            assert sum(right for right, _, _ in rows) <= 1
            ties += len(rows) > 1 and weight == len(marks)
    assert ties > 100


def test_calibration(monkeypatch):
    """Repeat a small experiment many times at the confidence 0.9: each of the two limits may miss
    the exact probability of its event in about one of twenty runs.
    """
    circuit = small_code("torus", monkeypatch, 0.05)
    graph = cluster.cluster_graph(circuit)
    _, exact = exact_shares(circuit, graph, 6)
    cover = dc.cover(graph, cluster.symmetries(graph), 3, 6)
    sampler = dc.Sampler(circuit, cover, threads=2)
    runs, misses = 120, Counter()
    kinds = (
        ("patterns", ("sure", "accepted")),
        ("fewest", ("low", "high")),
        ("majority", ("majority_low", "majority_high")),
    )
    for seed in range(runs):
        result = sampler.run(600, seed=1000 + seed)
        for kind, (low, high) in kinds:
            a, b = result.limits(0.9, kind)
            misses[kind, "low"] += a > float(exact[low])
            misses[kind, "high"] += b - float(cover.tail) < float(exact[high])
    # 5 % of 120 runs are 6; 16 or more would have a probability of about one in a thousand
    assert max(misses.values()) <= 15, misses
    assert sum(misses.values()) >= 1, "limits that never miss are not limits at this confidence"
