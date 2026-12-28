"""Tests of the search, the bound, the guard and the comparison of decoders with the minimum weight.

The reference is a table of all sets of edges for small hypergraphs, and PyMatching for graphs.
"""

import math

import numpy as np
import pymatching
import pytest
import stim

from scalerqec.certify import codes
from scalerqec.certify.lightest import (
    Hypergraph,
    Undecided,
    conformance,
    excess,
    guarded,
    keeps_contract,
    near_failure,
)
from scalerqec.certify.model import plain_model


def capacity(name, p):
    """The symptoms of a bicycle code with perfect syndromes."""
    return Hypergraph.from_model(plain_model(codes.capacity(*codes.bicycle(name), p)))


def phenomenological(name, rounds, p):
    """The same with several rounds of measurements, which are wrong as often as the data."""
    return Hypergraph.from_model(
        plain_model(codes.phenomenological(*codes.bicycle(name), rounds, p, p))
    )


def every_row(n):
    """All rows of ``n`` bits."""
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(np.uint8)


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


def charge(cuts, violated):
    """`charge` in Cuts.lean: the total amount of the cuts that contain an odd number of these
    detectors.
    """
    return sum(amount for amount, members in cuts if sum(d in violated for d in members) % 2)


def accepts(graph, scale, tolerance, violated, edges, cuts):
    """`accepts` in Cuts.lean for the graph with all weights multiplied by ``scale``, and with edges
    that explain the syndrome.
    """
    packed = all(charge(cuts, set(d)) <= scale * w for w, d, _ in graph.edges)
    return (
        packed
        and scale * sum(graph.edges[q][0] for q in edges) <= charge(cuts, violated) + tolerance
    )


def check_cuts(graph, syndrome):
    """The cuts prove the bound, in exact arithmetic."""
    bound = graph.lower_bound(syndrome)
    violated = set(np.nonzero(syndrome)[0].tolist())
    assert all(isinstance(amount, int) and amount >= 0 for amount, _ in bound.cuts)
    assert all(charge(bound.cuts, set(d)) <= bound.scale * w for w, d, _ in graph.edges)
    assert bound.weight == math.ceil(charge(bound.cuts, violated) / bound.scale)
    return bound


class TestSearch:
    @pytest.mark.parametrize("seed", range(4))
    def test_all_subsets(self, seed):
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
                assert (
                    found.weight[k] == best == found.corrections[k] @ [w for w, _, _ in graph.edges]
                )
                assert (seen[k] == s).all()
                assert least[tuple(flips[k])] == best
                assert found.tied[k] == (list(least.values()).count(best) > 1)

    def test_at_most(self):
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
    def test_against_pymatching(self, seed):
        """Graphs: every edge has one or two detectors."""
        rng = np.random.default_rng(seed)
        for _ in range(15):
            m, n = int(rng.integers(6, 25)), int(rng.integers(20, 60))
            ends = [
                rng.choice(m, int(rng.integers(1, 3)), replace=False).tolist() for _ in range(n)
            ]
            graph = Hypergraph([(int(rng.integers(1, 30)), d, []) for d in ends], m)
            matching = pymatching.Matching()
            for w, d, _ in graph.edges:
                add = matching.add_edge if len(d) == 2 else matching.add_boundary_edge
                add(*d, weight=w, merge_strategy="smallest-weight")
            matching.ensure_num_fault_ids(1)
            syndromes, _ = graph.outcomes((rng.random((50, n)) < 0.15).astype(np.uint8))
            syndromes = np.c_[syndromes, np.zeros((50, m - syndromes.shape[1]), dtype=np.uint8)]
            weights = [
                matching.decode(s[: matching.num_detectors], return_weight=True)[1]
                for s in syndromes
            ]
            assert (
                graph.lightest_batch(syndromes).weight.tolist()
                == np.rint(weights).astype(int).tolist()
            )

    def test_surface_code(self):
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

    def test_impossible_syndrome(self):
        """An edge between two detectors without a boundary explains only an even number of them."""
        graph = Hypergraph([(1, [0, 1], [0]), (1, [2], [])], 4)
        assert graph.possible(every_row(4)).sum() == 4
        for violated in ([0], [1, 2], [3]):
            s = np.isin(np.arange(4), violated)
            assert graph.lightest(s).edges is None
            assert graph.lightest(s).finished
            check_cuts(graph, s)

    def test_many_observables(self):
        """Ties are noticed for each of 130 observables."""
        for o in (0, 63, 64, 129):
            graph = Hypergraph([(2, [0], []), (2, [0], [o]), (3, [0], [1])], 1, 130)
            assert graph.lightest([1]).tied
            assert not Hypergraph([(2, [0], [o]), (2, [0], [o])], 1, 130).lightest([1]).tied

    def test_limit(self):
        graph = capacity("bb72", 0.05)
        syndromes, _ = graph.outcomes(graph.sample(np.random.default_rng(1), 200))
        found = graph.lightest_batch(syndromes, limit=5)
        assert 0 < found.finished.sum() < 200
        assert (found.nodes <= 5).all()
        best = graph.lightest_batch(syndromes)
        assert best.finished.all()
        assert (found.weight == best.weight)[found.finished].all()

    def test_wrong_input(self):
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

    def test_nothing(self):
        """Without edges only the empty syndrome has an explanation."""
        graph = Hypergraph([], 3, 1, [])
        assert graph.lightest([0, 0, 0]).edges == ()
        assert graph.lightest([1, 0, 0]).edges is None
        assert graph.logicals(5) == []
        assert (
            guarded("lightest", graph)(
                graph.outcomes(graph.sample(np.random.default_rng(1), 4))[0]
            ).tolist()
            == [[0]] * 4
        )


class TestBound:
    def test_random_graphs(self):
        """The cuts are a packing. An explanation within the tolerance of the bound passes the test
        in Lean, and no explanation that passes it is too heavy.
        """
        rng = np.random.default_rng(7)
        for _ in range(60):
            graph = random_graph(rng, edges=8)
            reference, patterns = table(graph), every_row(len(graph.edges))
            for pattern, s in zip(patterns, graph.outcomes(patterns)[0]):
                if rng.random() < 0.1:
                    bound, best = check_cuts(graph, s), min(reference[tuple(s)].values())
                    assert bound.weight <= best
                    edges, violated = (
                        np.nonzero(pattern)[0].tolist(),
                        set(np.nonzero(s)[0].tolist()),
                    )
                    weight = sum(graph.edges[q][0] for q in edges)
                    for k in (0, 1, 3):
                        passed = accepts(
                            graph,
                            bound.scale,
                            bound.scale * k + bound.scale - 1,
                            violated,
                            edges,
                            bound.cuts,
                        )
                        assert passed == (weight <= bound.weight + k)
                        assert not passed or weight <= best + k

    @pytest.mark.parametrize("noise", ["phenomenological", "circuit-level"])
    def test_codes(self, noise):
        if noise == "phenomenological":
            graph = phenomenological("bb72", 3, 0.01)
        else:
            graph = Hypergraph.from_model(
                codes.circuit_level("bb72", 2, 0.002).detector_error_model(), 10
            )
        syndromes, _ = graph.outcomes(graph.sample(np.random.default_rng(2), 60))
        best = graph.lightest_batch(syndromes).weight
        bounds = np.array([check_cuts(graph, s).weight for s in syndromes])
        assert (bounds <= best).all()
        assert (bounds == best).mean() > 0.7
        assert (bounds == graph.judge(syndromes, np.zeros((60, len(graph.edges))))[1]).all()

    def test_large_edges(self):
        """For edges with more than ten detectors the payments are rounded down."""
        rng = np.random.default_rng(3)
        ends = [rng.choice(16, int(rng.integers(8, 16)), replace=False) for _ in range(8)]
        graph = Hypergraph([(int(rng.integers(1, 9)), d, []) for d in ends], 16)
        for syndrome, best in (
            (np.array(s), min(least.values())) for s, least in table(graph).items()
        ):
            assert check_cuts(graph, syndrome).weight <= best == graph.lightest(syndrome).weight


class TestGuard:
    @pytest.mark.parametrize("tolerance", [0, 1, 3])
    def test_random_answers(self, tolerance):
        """The contract holds for a decoder that proposes anything: arbitrary edges, or any
        explanation.
        """
        rng = np.random.default_rng(tolerance)
        for _ in range(40):
            graph = random_graph(rng)
            reference, patterns = table(graph), every_row(len(graph.edges))
            syndromes = graph.outcomes(patterns)[0]
            proposals = np.where(
                rng.random((len(patterns), 1)) < 0.3, rng.integers(0, 2, patterns.shape), patterns
            )
            guard = guarded(lambda x: proposals, graph, tolerance)
            corrections = guard.corrections(syndromes)
            weights = np.array([w for w, _, _ in graph.edges])
            best = np.array([min(reference[tuple(s)].values()) for s in syndromes])
            assert (graph.outcomes(corrections)[0] == syndromes).all()
            assert (corrections @ weights <= best + tolerance).all()
            fine = (graph.outcomes(proposals)[0] == syndromes).all(1) & (
                proposals @ weights <= best + tolerance
            )
            assert (corrections[fine] == proposals[fine]).all()  # nothing is replaced without need
            assert guard.replaced == (~fine).sum()
            assert guard.shots == len(patterns) and guard.accepted <= fine.sum()

    def test_interface(self):
        """Rows of detection events to rows of flips, also in several parts."""
        graph = capacity("bb72", 0.02)
        rng = np.random.default_rng(1)
        syndromes, _ = graph.outcomes(graph.sample(rng, 300))
        guard = guarded(lambda x: rng.integers(0, 2, (len(x), 72)), graph)
        flips = guard(syndromes.astype(bool))
        assert flips.shape == (300, 12) and flips.dtype == np.uint8
        best = graph.lightest_batch(syndromes)
        same = (flips == graph.outcomes(best.corrections)[1]).all(1)
        assert (same | best.tied).all()
        assert guard(syndromes[:0]).shape == (0, 12)
        assert (guarded("lightest", graph)(syndromes) == graph.outcomes(best.corrections)[1])[
            ~best.tied
        ].all()

    def test_refuses(self):
        graph = capacity("bb72", 0.05)
        syndromes, _ = graph.outcomes(graph.sample(np.random.default_rng(1), 100))
        with pytest.raises(Undecided, match="5 nodes"):
            guarded(lambda x: np.zeros((len(x), 72)), graph, limit=5)(syndromes)
        with pytest.raises(ValueError, match="unknown decoder"):
            guarded("nothing", graph)
        with pytest.raises(ValueError, match="tolerance"):
            guarded(lambda x: x, graph, tolerance=-1)
        with pytest.raises(ValueError, match="shape"):
            guarded(lambda x: x, graph)(syndromes)
        with pytest.raises(ValueError, match="corrections with something else"):
            guarded(lambda x: np.full((len(x), 72), 2), graph)(syndromes)

    def test_impossible_syndrome(self):
        """Nothing is promised, and the proposal is returned."""
        graph = Hypergraph([(1, [0, 1], [0])])
        assert guarded(lambda x: np.ones((len(x), 1)), graph)([[1, 0]]).tolist() == [[1]]

    @pytest.mark.parametrize(
        "name, package, misses", [("bposd", "scalerqec", False), ("relay-bp", "relay_bp", False)]
    )
    def test_belief_propagation(self, name, package, misses):
        """Near a failure BP+OSD misses the minimum weight sometimes, and the guard repairs that."""
        pytest.importorskip(package)
        graph = capacity("bb72", 0.02)
        syndromes, _ = near_failure(graph, graph.logicals(6), np.random.default_rng(4), 400)
        guard = guarded(name, graph)
        plain = conformance(graph, syndromes, guard.propose(syndromes))
        assert plain.violations > 0 or not misses
        assert plain.invalid == 0 and plain.undecided == 0
        assert conformance(graph, syndromes, guard.corrections(syndromes)).kept
        assert guard.replaced == plain.violations


class TestConformance:
    def test_small_example(self):
        graph = Hypergraph([(1, [0], []), (1, [1], []), (3, [0, 1], [0])])
        syndromes, corrections = (
            [[1, 1]] * 3 + [[0, 0]],
            [[1, 1, 0], [0, 0, 1], [1, 0, 0], [0, 0, 0]],
        )
        more, known = excess(graph, syndromes, corrections)
        assert more.tolist() == [0, 1, -1, 0] and known.all()
        strict, loose = (conformance(graph, syndromes, corrections, k) for k in (0, 1))
        assert (strict.shots, strict.violations, strict.worst, strict.invalid) == (4, 2, 1, 1)
        assert (loose.violations, loose.kept) == (1, False)
        assert "broke the contract on 2 of 4" in str(strict)
        assert "kept the contract on all 2" in str(
            conformance(graph, syndromes[:2], corrections[:2], 1)
        )

    @pytest.mark.parametrize("seed", range(2))
    def test_all_subsets(self, seed):
        rng = np.random.default_rng(seed)
        for _ in range(40):
            graph = random_graph(rng)
            reference, patterns = table(graph), every_row(len(graph.edges))
            syndromes = graph.outcomes(patterns)[0]
            more, known = excess(graph, syndromes, patterns)
            best = np.array([min(reference[tuple(s)].values()) for s in syndromes])
            assert known.all()
            assert (more == patterns @ [w for w, _, _ in graph.edges] - best).all()

    @pytest.mark.parametrize("tolerance", [0, 1, 3])
    def test_contract(self, tolerance):
        """All answers for all syndromes, against the lightest explanation with the same flips."""
        rng, number = np.random.default_rng(20 + tolerance), 0
        for _ in range(60):
            graph = random_graph(rng)
            reference, syndromes = table(graph), every_row(graph.detectors)
            if tolerance and graph.logicals(tolerance):
                with pytest.raises(ValueError, match="not weigh more than the tolerance"):
                    keeps_contract(graph, syndromes, np.zeros((len(syndromes), 2)), tolerance)
                continue
            number += 1
            for flips in every_row(2):
                answers = keeps_contract(
                    graph, syndromes, np.tile(flips, (len(syndromes), 1)), tolerance
                )
                for s, answer in zip(syndromes, answers):
                    # without an explanation nothing is asked for
                    least = reference.get(tuple(s), {tuple(flips): 0})
                    assert answer == (
                        least.get(tuple(flips), math.inf) <= min(least.values()) + tolerance
                    )
        assert number >= 10

    def test_contract_of_guard(self):
        """The guard keeps it. A correction that is too heavy can still have the right flips."""
        graph = capacity("bb72", 0.03)
        syndromes, flips = graph.outcomes(graph.sample(np.random.default_rng(1), 300))
        assert keeps_contract(graph, syndromes, guarded("lightest", graph)(syndromes)).all()
        good = keeps_contract(graph, syndromes, flips)
        best = graph.lightest_batch(syndromes)
        assert 0 < (~good).sum() < 50
        assert (good == (graph.outcomes(best.corrections)[1] == flips).all(1))[~best.tied].all()
        with pytest.raises(Undecided, match="3 nodes"):
            keeps_contract(graph, syndromes, flips, limit=3)
        with pytest.raises(ValueError, match="2 rows of flips for 300"):
            keeps_contract(graph, syndromes, flips[:2])


class TestLogicals:
    def test_all_subsets(self):
        """Irreducible: no smaller set of its edges, except the empty one, violates no detector."""
        rng = np.random.default_rng(11)
        many = 0
        for _ in range(80):
            graph = random_graph(rng, detectors=5, edges=10)
            patterns = every_row(len(graph.edges))
            syndromes, flips = graph.outcomes(patterns)
            closed = patterns[1:][~syndromes[1:].any(1)]
            logical = patterns[1:][~syndromes[1:].any(1) & flips[1:].any(1)]
            inside = (closed @ (1 - logical).T == 0).sum(0)  # each set is inside of itself
            weights = logical @ [w for w, _, _ in graph.edges]
            for top in (5, 100):
                wanted = {
                    tuple(np.nonzero(x)[0].tolist())
                    for x in logical[(inside == 1) & (weights <= top)]
                }
                found = graph.logicals(top)
                assert len(found) == len(set(found)) and set(found) == wanted
                many += len(found)
        assert many > 100

    def test_codes(self):
        """The parameters of the codes, and the numbers of their lightest logical operators."""
        for name, qubits, logical, d, number in (
            ("bb72", 72, 12, 6, 84),
            ("bb90", 90, 8, 10, 558),
            ("bb108", 108, 8, 10, 54),
            ("bb144", 144, 12, 12, 1884),
        ):
            graph = capacity(name, 0.01)
            assert (len(graph.edges), graph.observables) == (qubits, logical)
            assert len(graph.logicals(d)) == number
            assert graph.logicals(d - 1) == []

    def test_limit(self):
        with pytest.raises(Undecided, match="100 nodes"):
            capacity("bb72", 0.01).logicals(6, limit=100)

    def test_near_failure(self):
        """Without other faults the lightest explanations of half of an operator are its two
        halves.
        """
        graph = phenomenological("bb72", 2, 1e-12)
        syndromes, _ = near_failure(graph, graph.logicals(6), np.random.default_rng(1), 200)
        found = graph.lightest_batch(syndromes)
        assert (found.weight == 3).all() and found.tied.all()
        with pytest.raises(ValueError, match="at least one"):
            near_failure(graph, [], np.random.default_rng(1), 1)


class TestModel:
    def test_one_edge_for_each_symptom(self):
        model = stim.DetectorErrorModel("""
            error(0.1) D0 D1 L0
            error(0.2) D1 ^ D0 L0
            error(0.05) D0 D1 D2 D3 ^ D3 D3 ^ L0 L0
            error(0.3) D2 D2
            error(0) D3
            detector D5
        """)
        graph = Hypergraph.from_model(model)
        assert graph.edges == [(1, (0, 1), (0,)), (1, (0, 1, 2, 3), ())]
        assert (graph.detectors, graph.observables) == (6, 1)
        assert np.allclose(graph.probability, [0.1 * 0.8 + 0.2 * 0.9, 0.05])
        weighted = Hypergraph.from_model(model, steps=100)
        assert [w for w, _, _ in weighted.edges] == [
            round(100 * math.log((1 - p) / p)) for p in graph.probability
        ]
        with pytest.raises(ValueError, match="one half"):
            Hypergraph.from_model(stim.DetectorErrorModel("error(0.5) D0"), steps=1)

    def test_sample(self):
        """Every pattern of three edges has the right frequency."""
        p = np.array([0.5, 0.2, 0.01])
        graph = Hypergraph([(1, [i], []) for i in range(3)], probability=p)
        shots = 200_000
        found = graph.sample(np.random.default_rng(1), shots).toarray().astype(int)
        for row in every_row(3):
            wanted = np.where(row, p, 1 - p).prod()
            seen = (found == row).all(1).mean()
            assert abs(seen - wanted) < 5 * math.sqrt(wanted / shots)
        # shots are independent
        assert found[1:, 0] @ found[:-1, 0] / shots == pytest.approx(0.25, abs=0.01)

    def test_sample_some(self):
        """The same frequencies among the patterns with at least one edge."""
        p, shots = np.array([0.02, 0.05, 0.01]), 100_000
        graph = Hypergraph([(1, [i], []) for i in range(3)], probability=p)
        found = graph.sample_some(np.random.default_rng(1), shots).toarray()
        assert found.shape == (shots, 3) and found.any(1).all()
        for row in every_row(3)[1:]:
            wanted = np.where(row, p, 1 - p).prod() / (1 - (1 - p).prod())
            assert abs((found == row).all(1).mean() - wanted) < 5 * math.sqrt(wanted / shots)

    def test_same_as_stim(self):
        """Syndromes of the sampled edges are distributed as those of the circuit."""
        circuit = codes.circuit_level("bb72", 1, 0.01)
        graph = Hypergraph.from_model(circuit.detector_error_model())
        ours = np.hstack(graph.outcomes(graph.sample(np.random.default_rng(1), 40_000)))
        theirs = circuit.compile_detector_sampler(seed=1).sample(40_000, append_observables=True)
        assert np.abs(ours.mean(0) - theirs.mean(0)).max() < 5 * math.sqrt(2 * 0.25 / 40_000)
