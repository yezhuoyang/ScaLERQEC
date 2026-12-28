"""The routes for circuits whose faults flip more than two detectors, and for samples."""

import itertools
from fractions import Fraction

import numpy as np
import pytest
import stim

from scalerqec.certify import Certificate, ContractBroken, Unsupported, certify, cluster, symptoms
from scalerqec.certify.codes import BICYCLE, bicycle, capacity, phenomenological, places
from scalerqec.certify.lightest import Hypergraph, lightest
from scalerqec.certify.model import plain_model
from scalerqec.certify.routes import fingerprints

HAMMING = np.array(
    [[1, 0, 1, 0, 1, 0, 1], [0, 1, 1, 0, 0, 1, 1], [0, 0, 0, 1, 1, 1, 1]], dtype=np.uint8
)
STEANE = HAMMING, HAMMING, np.ones((1, 7), dtype=np.uint8)
"""The check matrices and the logical operator of Steane's code: single faults flip up to three
detectors.
"""


def steane(p):
    return capacity(*STEANE, p)


def surface(distance, p=1e-3):
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=distance,
        after_clifford_depolarization=p,
    )


def failure_rate(graph, predict):
    """The exact logical error rate, summed over all patterns of faults."""
    patterns = np.array(list(itertools.product((0, 1), repeat=len(graph.edges))), dtype=np.uint8)
    syndromes, flips = graph.outcomes(patterns)
    chance = np.where(patterns, graph.probability, 1 - graph.probability).prod(1)
    return float(chance[(predict(syndromes) != flips).any(1)].sum())


def flip_nothing(model):
    return lambda x: np.zeros((len(x), model.num_observables), dtype=np.uint8)


class TestAnswers:
    graph = Hypergraph.from_model(plain_model(steane(0.01)))
    answers = symptoms.Answers(graph)

    def all_syndromes(self):
        return np.array(list(itertools.product((0, 1), repeat=3)), dtype=np.uint8)

    def test_every_answer(self):
        """For each syndrome of Steane's code one of the two answers needs one symptom, and the
        other one two.
        """
        x = self.all_syndromes()
        for flip in (0, 1):
            out = self.answers.test(x, np.full((8, 1), flip, dtype=np.uint8))
            # the empty syndrome needs nothing, or a logical operator with three symptoms; a single
            # fault flips the observable
            assert (out.violations, out.worst) == ((7, 1) if flip == 0 else (1, 3))

    def test_guard(self):
        x = self.all_syndromes()
        fixed = self.answers.guard(lambda x: np.zeros((len(x), 1), dtype=np.uint8))(x)
        assert fixed[:, 0].tolist() == [0] + [1] * 7
        assert self.answers.test(x, fixed).kept


class TestEstimate:
    @pytest.mark.parametrize("p", [0.1, 0.01, 1e-4])
    def test_exact_rate(self, p):
        circuit = steane(p)
        graph, symptoms_ = (
            Hypergraph.from_model(plain_model(circuit)),
            cluster.cluster_graph(circuit),
        )
        moves = cluster.symmetries(symptoms_)
        counted = symptoms.Counted(symptoms_, moves, cluster.choose_size(symptoms_, moves))
        answers = symptoms.Answers(graph)
        predict = answers.guard(lambda x: np.zeros((len(x), 1), dtype=np.uint8))
        out = symptoms._estimate(graph, predict, answers, counted, 1.0, 2000, 1)
        rate = failure_rate(graph, predict)
        assert out.kept and out.low <= rate <= out.high
        assert abs(out.value - rate) < 5 * out.error + 0.001 * rate
        assert out.direct or out.error < 0.05 * rate

    def test_large_code(self):
        """The rate of the code [[72,12,6]] at low noise, compared with the number of its smallest
        logical operators.
        """
        p = 1e-4
        circuit = capacity(*bicycle("bb72"), p)
        graph, symptoms_ = (
            Hypergraph.from_model(plain_model(circuit)),
            cluster.cluster_graph(circuit),
        )
        moves = cluster.symmetries(symptoms_)
        forest = cluster.search(symptoms_, moves, 8)
        assert [forest.count(w) for w in range(9)] == [0, 0, 0, 0, 0, 0, 84, 0, 990]
        # a decoder that is always wrong if half of a logical operator with six symptoms occurs
        # would fail so often
        most = 84 * 20 * p**3
        answers = symptoms.Answers(graph)
        predict = answers.guard(lambda x: np.zeros((len(x), graph.observables), dtype=np.uint8))
        out = symptoms._estimate(
            graph, predict, answers, symptoms.Counted(symptoms_, moves, forest), 1.0, 1000, 1
        )
        assert out.kept and not out.direct
        assert 0.3 * most < out.value < 0.7 * most


@pytest.mark.parametrize("name, rounds, size", [("bb72", 0, 8), ("bb72", 3, 7), ("steane", 2, 5)])
def test_list_of_logical_operators(name, rounds, size):
    """The list that comes from a few searches and the symmetries, compared with a search from every
    edge.
    """
    code = STEANE if name == "steane" else bicycle(name)
    circuit = phenomenological(*code, rounds, 0.01, 0.01) if rounds else capacity(*code, 0.01)
    graph = cluster.cluster_graph(circuit)
    moves = cluster.symmetries(graph)
    forest = cluster.search(graph, moves, size)
    found = cluster.logical_operators(graph, moves, forest, size)
    assert found and sorted(found) == sorted(
        Hypergraph.from_model(plain_model(circuit)).logicals(size)
    )


def test_refused_requests():
    circuit = steane(0.01)
    with pytest.raises(Unsupported, match="exact route"):
        certify(circuit, symptoms_program(), route="cluster")
    with pytest.raises(Unsupported, match="tolerance"):
        certify(circuit, "lightest", route="cluster", tolerance=1)
    with pytest.raises(Unsupported, match="guard"):
        certify(circuit, "lightest", route="sampled", guard=True)
    with pytest.raises(ValueError, match="confidence"):
        certify(circuit, "lightest", route="sampled", confidence=1)
    with pytest.raises(ValueError, match="factors"):
        certify(circuit, "lightest", route="cluster", factors=[2])
    with pytest.raises(Unsupported, match="too strong"):
        certify(capacity(*bicycle("bb72"), 0.2), "lightest", route="cluster")
    eight = stim.Circuit(
        "R 0\nX_ERROR(0.1) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]\n" + "DETECTOR rec[-1]\n" * 8
    )
    with pytest.raises(Unsupported, match="where at most 7 are possible"):
        certify(eight, "lightest", route="cluster")


def symptoms_program():
    from scalerqec.certify import BpOsdProgram

    return BpOsdProgram()


def test_broken_contract():
    with pytest.raises(ContractBroken, match="broke the contract"):
        certify(steane(0.01), flip_nothing, route="cluster", shots=100, seed=1)


class TestWithLean:
    def test_guarded_bp_osd(self, library, tmp_path):
        circuit = capacity(*bicycle("bb72"), 1e-3, place=places("bb72"))
        out = certify(circuit, seed=1, shots=300, directory=tmp_path, factors=["0.1"])
        assert out.route == "cluster" and out.distance == 6 and out.faults == 3
        rate = out.estimate
        assert rate.kept and rate.low < float(out.bound) < 4 * rate.high
        names = [c.theorem for c in out.claims]
        assert names == [
            "fewest_bound",
            "guarded_bound",
            "weaker_noise_1",
            "weaker_noise",
            "faults_corrected",
            "logical_operators",
        ]
        assert out.claims[2].upper < out.bound / 1000 * Fraction(11, 10)
        again = Certificate.load(tmp_path)
        assert again.claims == out.claims and again.distance == 6
        same = fingerprints(circuit)
        assert again.fingerprints == {k: same[k] for k in ("circuit", "symptoms")}
        assert f"the symptoms of the faults in circuit.stim: {same['symptoms']}" in str(again)

    def test_noisy_measurements(self, library, tmp_path):
        """Steane's code with three rounds of noisy measurements, and a decoder that is a function
        with a guard.
        """
        circuit = phenomenological(*STEANE, 3, 1e-3, 1e-3)
        out = certify(
            circuit,
            flip_nothing,
            guard=True,
            route="cluster",
            seed=1,
            shots=300,
            directory=tmp_path,
        )
        assert out.distance == 3 and out.faults == 2
        assert out.estimate.low < float(out.bound) < 3 * out.estimate.high
        assert "single fault" in str(out)

    def test_sample(self, library, tmp_path):
        out = certify(
            surface(3),
            route="sampled",
            shots=20_000,
            seed=1,
            confidence="0.999999",
            directory=tmp_path,
        )
        failures = out.size["failures"]
        assert 1 <= failures <= 15  # the rate is about 2e-4
        assert failures / 20_000 < float(out.limit) < 3e-3 and out.confidence == "0.999999"
        with pytest.raises(Unsupported, match="limit"):
            out.bound
        assert Certificate.load(tmp_path).limit == out.limit


def test_codes():
    for name in ("bb72", "bb144"):
        code = bicycle(name)
        size = 2 * BICYCLE[name][0] * BICYCLE[name][1]
        assert code.HX.shape == code.HZ.shape == (size // 2, size) and len(code.logicals) == 12
        assert not (code.HX @ code.HZ.T % 2).any() and not (code.HX @ code.logicals.T % 2).any()


def test_named_decoder():
    graph = Hypergraph.from_model(plain_model(steane(0.1)))
    assert not lightest(graph)(np.ones((2, 3), dtype=np.uint8)).any()
