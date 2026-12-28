"""Compare the generator for ``cluster_certificate`` with brute force on small codes and on random
graphs, where all sets of edges can be listed.
"""

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import cluster, codes

SMALL = {
    "toric": (3, 3, [(0, 0), (1, 0)], [(0, 0), (0, 1)]),
    "three": (3, 3, [(0, 0), (1, 0), (0, 1)], [(0, 0), (2, 0), (0, 2)]),
}
"""Two codes with 18 qubits: each edge has two detectors in the first one and three in the second
one.
"""


@pytest.fixture(params=SMALL)
def small(request, monkeypatch):
    """The circuit for a small code with code capacity noise."""
    monkeypatch.setitem(codes.BICYCLE, request.param, SMALL[request.param])
    return codes.capacity(*codes.bicycle(request.param), 0.05, place=codes.places(request.param))


def random_circuit(seed, detectors=7, edges=13, observables=2, most=7):
    """A circuit with random faults: each of them flips up to ``most`` detectors, and some of the
    observables.
    """
    rng = np.random.default_rng(seed)
    n = detectors + observables
    lines = ["R " + " ".join(map(str, range(n)))]
    for _ in range(edges):
        ends = rng.choice(detectors, rng.integers(1, most + 1), replace=False)
        flips = detectors + np.flatnonzero(rng.random(observables) < 0.3)
        lines.append("E(0.01) " + " ".join(f"X{q}" for q in sorted([*ends, *flips])))
    lines.append("M " + " ".join(map(str, range(n))))
    lines += [f"DETECTOR rec[{c - n}]" for c in range(detectors)]
    lines += [f"OBSERVABLE_INCLUDE({i}) rec[{i - observables}]" for i in range(observables)]
    return stim.Circuit("\n".join(lines))


def all_sets(graph):
    """What each set of edges flips, as a mask of detectors and observables, and the number of its
    edges.
    """
    flips, size = np.zeros(1, dtype=np.int64), np.zeros(1, dtype=np.int64)
    for ends, flip in zip(graph.edges, graph.flips):
        effect = sum(1 << c for c in ends) | flip << graph.detectors
        flips, size = np.concatenate([flips, flips ^ effect]), np.concatenate([size, size + 1])
    return flips, size


def exact_counts(graph):
    """The number of irreducible logical operators of each size: they contain no smaller cycle."""
    flips, size = all_sets(graph)
    cycles = np.flatnonzero(flips % (1 << graph.detectors) == 0)[1:]
    counts = [0] * (len(graph.edges) + 1)
    for z in cycles[flips[cycles] != 0]:
        if np.count_nonzero(cycles & ~z == 0) == 1:
            counts[size[z]] += 1
    return counts


@pytest.mark.parametrize("size", [3, 4, 5, 6])
def test_no_logical_operator_is_missing(small, size):
    graph = cluster.cluster_graph(small)
    exact = exact_counts(graph)
    distance = next(w for w, count in enumerate(exact) if count)
    plain = cluster.search(graph, cluster.no_symmetries(graph), size)
    moves = cluster.symmetries(graph)
    forest = cluster.search(graph, moves, size)
    assert len(moves.starts) < len(graph.edges) and forest.nodes < plain.nodes
    for found in (plain, forest):
        # the search also meets a few cycles that contain a smaller one, so only the first number
        # has to be exact
        assert all(found.count(w) >= count for w, count in enumerate(exact))
        assert found.distance == min(distance, size + 1)
        if distance <= size:
            assert found.count(distance) == exact[distance]


@pytest.mark.parametrize("seed", range(12))
def test_random_graphs(seed):
    """Edges with up to seven detectors. The search finds all irreducible logical operators,
    whatever its size is.
    """
    graph = cluster.cluster_graph(random_circuit(seed))
    assert max(map(len, graph.edges)) == 7
    moves = cluster.no_symmetries(graph)
    exact = exact_counts(graph)
    everything = [], []
    flips, _ = all_sets(graph)
    for size in range(2, len(graph.edges) + 1):
        forest = cluster.search(graph, moves, size)
        assert all(forest.count(w) >= count for w, count in enumerate(exact))
        assert forest.distance == min(next(w for w, count in enumerate(exact) if count), size + 1)
        found = cluster.logical_operators(graph, moves, forest, size)
        masks = [sum(1 << j for j in edges) for edges in found]
        assert len(set(masks)) == len(masks)
        assert all(flips[x] and flips[x] % (1 << graph.detectors) == 0 for x in masks)
        assert all(sum(len(x) == w for x in found) >= exact[w] for w in range(size + 1))
        everything = found, masks
    # the last search was for all sizes, and so it has found each of them
    cycles = np.flatnonzero(flips % (1 << graph.detectors) == 0)[1:]
    smallest = [z for z in cycles[flips[cycles] != 0] if np.count_nonzero(cycles & ~z == 0) == 1]
    assert set(smallest) <= set(everything[1])


@pytest.mark.parametrize("factor", [1, Fraction(1, 5), Fraction(1, 50)])
def test_bound_is_above_the_error_rate(small, factor):
    """No decoder that takes the fewest edges has a larger logical error rate, whichever of several
    smallest sets it takes.
    """
    graph = cluster.cluster_graph(small)
    flips, size = all_sets(graph)
    n, p = len(graph.edges), float(factor * graph.largest)
    chance = p**size * (1 - p) ** (n - size)
    syndrome, logical = flips % (1 << graph.detectors), flips >> graph.detectors
    fewest = np.full(1 << graph.detectors, n)
    np.minimum.at(fewest, syndrome, size)
    total = np.zeros((1 << graph.detectors, 1 << graph.observables))
    np.add.at(total, (syndrome, logical), chance)
    possible = np.zeros(total.shape, dtype=bool)
    best = size == fewest[syndrome]
    possible[syndrome[best], logical[best]] = True
    seen = possible.any(axis=1)
    assert abs(total.sum() - 1) < 1e-9
    right = np.where(possible, total, 2)[seen].min(axis=1).sum()
    forest = cluster.search(graph, cluster.symmetries(graph), 6)
    bound = cluster.bounds(graph, forest, [factor])[1].value
    assert 1 - right <= bound < min(1, 10 * (1 - right))


def surface(distance, rounds, p):
    """The rotated surface code with noise after each operation, and with the detectors of both
    types.
    """
    kinds = ("after_clifford_depolarization", "before_round_data_depolarization")
    kinds += ("before_measure_flip_probability", "after_reset_flip_probability")
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z", distance=distance, rounds=rounds, **dict.fromkeys(kinds, p)
    )


def test_symptoms_are_those_of_stim():
    code = codes.bicycle("bb72")
    circuits = [
        (
            3,
            codes.phenomenological(
                *code, 3, 0.01, 0.02, noise="DEPOLARIZE1", place=codes.places("bb72")
            ),
        ),
        (
            2,
            stim.Circuit.generated(
                "repetition_code:memory", distance=5, rounds=4, after_clifford_depolarization=0.01
            ),
        ),
        (4, surface(3, 3, 0.001)),
        (6, codes.circuit_level("bb72", 2, 0.001)),
    ]
    for most, circuit in circuits:
        graph = cluster.cluster_graph(circuit)
        assert max(map(len, graph.edges)) == most
        ours = {
            (ends, flip): float(p) for ends, flip, p in zip(graph.edges, graph.flips, graph.prices)
        }
        assert list(ours) == sorted(ours) and len(ours) == len(graph.edges)
        model: dict[tuple[tuple[int, ...], int], float] = {}
        for instruction in circuit.detector_error_model().flattened():
            if instruction.type == "error":
                targets, [p] = instruction.targets_copy(), instruction.args_copy()
                ends = tuple(sorted(t.val for t in targets if t.is_relative_detector_id()))
                key = ends, sum(1 << t.val for t in targets if t.is_logical_observable_id())
                before = model.get(key, 0.0)
                model[key] = before * (1 - p) + p * (1 - before)
        assert ours.keys() == model.keys()
        # Stim takes the faults of a channel as independent, which changes the probabilities only in
        # second order.
        assert all(abs(p - model[key]) < 0.02 * p for key, p in ours.items())


@pytest.mark.parametrize("name, noisy", [("bb72", False), ("bb90", False), ("bb72", True)])
def test_symmetries_take_edges_to_edges(name, noisy):
    """A symmetry in time needs edges from the last round to the first one. With a noisy circuit
    some of them flip observables.
    """
    if noisy:
        circuit = codes.circuit_level(name, 4, 0.001)
    else:
        circuit = codes.phenomenological(
            *codes.bicycle(name), codes.DISTANCE[name], 0.001, 0.001, place=codes.places(name)
        )
    graph = cluster.cluster_graph(circuit)
    found = cluster.symmetries(graph)
    edges = graph.edges + found.extra
    flips = graph.flips + found.flips
    assert found.extra and any(found.flips) == noisy
    assert len(found.starts) <= (10 if noisy else 3) and len(set(edges)) == len(edges)
    for move in found.moves:
        assert sorted(move.edge) == list(range(len(edges))) and sorted(move.detector) == list(
            range(graph.detectors)
        )
        for j, ends in enumerate(edges):
            image = move.edge[j]
            assert sorted(move.detector[list(ends)]) == list(edges[image])
            flip = 0
            for x in [move.more[c] for c in ends] + [
                x for i, x in enumerate(move.observable) if flips[j] >> i & 1
            ]:
                flip ^= x
            assert flip == flips[image]
    reached = set()
    for start, stops in found.starts:
        places = {start}
        for move, times in zip(found.moves, stops):
            layer = places
            for _ in range(times - 1):
                layer = {int(move.edge[j]) for j in layer}
                places = places | layer
        reached |= places
    assert len(reached) == len(edges)


def test_union_bound():
    counts = [0, 0, 0, 5, 7, 11, 13]
    q, T = Fraction(1, 100), Fraction(1, 5)
    small = sum(
        counts[w] * math.comb(w, math.ceil(w / 2)) * q ** math.ceil(w / 2) for w in range(7)
    )
    assert cluster.union_bound(lambda w: counts[w], q, T, 6) == small + T**4 / 24
    # a set of k edges at random has the price T^k / k! at most
    prices = [Fraction(1, x) for x in range(10, 20)]
    for k in range(5):
        exact = sum(math.prod(c) for c in itertools.combinations(prices, k))
        assert exact <= sum(prices) ** k / math.factorial(k)


def test_size_follows_from_the_limit():
    graph = cluster.cluster_graph(
        codes.capacity(*codes.bicycle("bb72"), 0.01, place=codes.places("bb72"))
    )
    moves = cluster.symmetries(graph)
    sizes = [cluster.choose_size(graph, moves, limit=limit) for limit in (10, 1000, 20000)]
    assert sizes[0].size < sizes[1].size < sizes[2].size
    assert all(forest.nodes <= limit for forest, limit in zip(sizes, (10, 1000, 20000)))
    # for a small error rate a larger search no longer helps
    assert (
        cluster.choose_size(graph, moves, [Fraction(1, 10**6)], limit=10**5, gain=1.0).size
        < sizes[2].size
    )


def test_what_is_not_supported():
    eight = stim.Circuit("R 0\nX_ERROR(0.1) 0\nM 0\n" + "DETECTOR rec[-1]\n" * 8)
    none = stim.Circuit("R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    quiet = stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]")
    for circuit, words in (
        (eight, "8 detectors"),
        (none, "no detector"),
        (quiet, "without faults"),
    ):
        with pytest.raises(cluster.Unsupported, match=words):
            cluster.cluster_graph(circuit)
