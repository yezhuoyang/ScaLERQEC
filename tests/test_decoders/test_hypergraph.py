"""The search for the lightest correction, for errors that flip any number of detectors.

The reference is a table of all sets of edges for small hypergraphs, and PyMatching for graphs.
"""

import numpy as np
import pymatching
import pytest
import stim

pytest.importorskip("numba")

from scalerqec import SD6NoiseModel, codes
from scalerqec.hypergraph import Hypergraph, bposd
from tests.test_decoders.small import every_row, steane


def random_graph(rng, detectors=6, edges=11, heaviest=6, most=6):
    """Edges with up to ``most`` detectors, in any combination, also parallel and useless ones."""
    m, n = int(rng.integers(2, detectors + 1)), int(rng.integers(2, edges + 1))
    out = []
    for _ in range(n):
        ends = rng.choice(m, int(rng.integers(0, min(m, most) + 1)), replace=False)
        out.append((int(rng.integers(1, heaviest + 1)), ends, np.nonzero(rng.integers(0, 2, 2))[0]))
    return Hypergraph(out, m, 2)


def table(graph):
    """For each syndrome that has an explanation, the least weight for each combination of flipped
    observables.
    """
    patterns = every_row(len(graph.edges))
    weights = patterns @ np.array([w for w, _, _ in graph.edges])
    out = {}
    for s, f, w in zip(*graph.outcomes(patterns), weights.tolist()):
        least = out.setdefault(tuple(s), {})
        least[tuple(f)] = min(w, least.get(tuple(f), w))
    return out


@pytest.mark.parametrize("seed", range(4))
def test_all_subsets(seed):
    rng = np.random.default_rng(seed)
    for _ in range(40):
        graph = random_graph(rng)
        reference, syndromes = table(graph), every_row(graph.detectors)
        found, short = (
            graph.lightest_batch(syndromes),
            graph.lightest_batch(syndromes, ties=False),
        )
        seen, flips = graph.outcomes(found.corrections)
        assert found.finished.all()
        assert (short.weight == found.weight).all()
        for k, s in enumerate(syndromes):
            least = reference.get(tuple(s))
            assert graph.possible(syndromes)[k] == (least is not None)
            if least is None:
                assert found.weight[k] == -1
                continue
            best = min(least.values())
            assert found.weight[k] == best == found.corrections[k] @ [w for w, _, _ in graph.edges]
            assert (seen[k] == s).all()
            assert least[tuple(flips[k])] == best
            assert found.tied[k] == (list(least.values()).count(best) > 1)


def test_at_most():
    rng = np.random.default_rng(5)
    for _ in range(60):
        graph = random_graph(rng)
        s = graph.outcomes(rng.integers(0, 2, (1, len(graph.edges))))[0][0]
        best = graph.lightest(s)
        assert graph.lightest(s, at_most=best.weight).weight == best.weight
        assert graph.lightest(s, at_most=best.weight).tied == best.tied
        less = graph.lightest(s, at_most=best.weight - 1)
        assert less.edges is None and less.weight is None and less.finished


@pytest.mark.parametrize("seed", range(3))
def test_against_pymatching(seed):
    """Graphs: every edge has one or two detectors."""
    rng = np.random.default_rng(seed)
    for _ in range(15):
        m, n = int(rng.integers(6, 25)), int(rng.integers(20, 60))
        ends = [rng.choice(m, int(rng.integers(1, 3)), replace=False).tolist() for _ in range(n)]
        graph = Hypergraph([(int(rng.integers(1, 30)), d, []) for d in ends], m)
        matching = pymatching.Matching()
        for w, d, _ in graph.edges:
            add = matching.add_edge if len(d) == 2 else matching.add_boundary_edge
            add(*d, weight=w, merge_strategy="smallest-weight")
        matching.ensure_num_fault_ids(1)
        syndromes, _ = graph.outcomes((rng.random((50, n)) < 0.15).astype(np.uint8))
        syndromes = np.c_[syndromes, np.zeros((50, m - syndromes.shape[1]), dtype=np.uint8)]
        weights = [
            matching.decode(s[: matching.num_detectors], return_weight=True)[1] for s in syndromes
        ]
        assert (
            graph.lightest_batch(syndromes).weight.tolist() == np.rint(weights).astype(int).tolist()
        )


def test_surface_code():
    """The matching graph of a circuit with integer weights: the same minimum weights, and the
    answers agree except for ties.
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.004,
    )
    given = pymatching.Matching.from_stim_circuit(circuit)
    matching, edges = pymatching.Matching(), []
    for a, b, data in given.edges():
        edges.append(
            (
                round(100 * data["weight"]),
                [x for x in (a, b) if x is not None],
                data["fault_ids"],
            )
        )
        add = matching.add_edge if b is not None else matching.add_boundary_edge
        add(*edges[-1][1], weight=edges[-1][0], fault_ids=edges[-1][2])
    graph = Hypergraph(edges, circuit.num_detectors, 1)
    syndromes = circuit.compile_detector_sampler(seed=3).sample(400).astype(np.uint8)
    answers, weights = matching.decode_batch(syndromes, return_weights=True)
    found = graph.lightest_batch(syndromes)
    assert found.finished.all()
    assert found.weight.tolist() == np.rint(weights).astype(int).tolist()
    same = graph.outcomes(found.corrections)[1] == answers
    assert (same[:, 0] | found.tied).all()


def test_impossible_syndrome():
    """An edge between two detectors without a boundary explains only an even number of them."""
    graph = Hypergraph([(1, [0, 1], [0]), (1, [2], [])], 4)
    assert graph.possible(every_row(4)).sum() == 4
    for violated in ([0], [1, 2], [3]):
        s = np.isin(np.arange(4), violated)
        assert graph.lightest(s).edges is None
        assert graph.lightest(s).finished


def test_many_observables():
    """Ties are noticed for each of 130 observables."""
    for o in (0, 63, 64, 129):
        graph = Hypergraph([(2, [0], []), (2, [0], [o]), (3, [0], [1])], 1, 130)
        assert graph.lightest([1]).tied
        assert not Hypergraph([(2, [0], [o]), (2, [0], [o])], 1, 130).lightest([1]).tied


def test_limit():
    circuit = SD6NoiseModel(0.02).apply(codes.surface_code(3).memory(3, "Z"))
    model = circuit.detector_error_model(approximate_disjoint_errors=True)
    graph = Hypergraph.from_model(model)
    syndromes = circuit.compile_detector_sampler(seed=1).sample(200).astype(np.uint8)
    found = graph.lightest_batch(syndromes, limit=5)
    assert 0 < found.finished.sum() < 200
    assert (found.nodes <= 5).all()
    best = graph.lightest_batch(syndromes)
    assert best.finished.all()
    assert (found.weight == best.weight)[found.finished].all()


def test_the_heuristic():
    """BP+OSD proposes corrections that explain the syndrome. The search says how good they are."""
    circuit = steane(0.1)
    graph = Hypergraph.from_model(circuit.detector_error_model())
    syndromes = every_row(3)
    proposed = bposd(graph)(syndromes)
    assert (graph.outcomes(proposed)[0] == syndromes).all()
    assert proposed.sum(axis=1).tolist() == graph.lightest_batch(syndromes).weight.tolist()


def test_wrong_input():
    with pytest.raises(ValueError, match="positive"):
        Hypergraph([(0, [0], [])])
    with pytest.raises(ValueError, match="do not exist"):
        Hypergraph([(1, [3], [])], 3)
    with pytest.raises(ValueError, match="one probability"):
        Hypergraph([(1, [0], [])], probability=[0.1, 0.1])
    with pytest.raises(ValueError, match="too large"):
        Hypergraph([(2**60, [0, 1, 2], [])])
    graph = Hypergraph([(1, [0, 1], []), (1, [1], [])])
    for bad in ([1], [[1, 0]], [1, 0, 0]):
        with pytest.raises(ValueError, match="instead of rows of 2 bits"):
            graph.lightest(bad)
    for bad in ([2, 0], [0.5, 1], [-1, 0]):
        with pytest.raises(ValueError, match="syndromes with something else"):
            graph.lightest(bad)
    with pytest.raises(ValueError, match="1 corrections for 2 syndromes"):
        graph.judge([[0, 0], [1, 0]], [[0, 0]])


def test_nothing():
    """Without edges only the empty syndrome has an explanation."""
    graph = Hypergraph([], 3, 1, [])
    assert graph.lightest([0, 0, 0]).edges == ()
    assert graph.lightest([1, 0, 0]).edges is None
