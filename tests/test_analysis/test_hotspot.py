"""Hotspot analysis: every number of a report against its exact value on circuits with up to 13
outputs.
"""

from itertools import product

import numpy as np
import pymatching
import pytest
import stim

from scalerqec import qepg
from scalerqec.Analysis import hotspot
from scalerqec.Analysis.hotspot import HotspotAnalyzer
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.noiselabel import NoiseLabelMap
from scalerqec.Clifford.stimparser import rewrite_stim_code
from scalerqec.QEC import StabCode
from scalerqec.QEC.autolabel import auto_label_from_circuit
from scalerqec.QEC.noisemodel import NoiseModel, SIDNoiseModel

from ..test_symbolic.exact_reference import failing_patterns, matching

GENERATED = dict(
    after_clifford_depolarization=0.03,
    before_measure_flip_probability=0.04,
    after_reset_flip_probability=0.01,
    before_round_data_depolarization=0.02,
)


class Repeat:
    """Predicts the first detectors as observables, which is wrong often enough."""

    def __init__(self, observables):
        self.observables = observables

    def decode_batch(self, syndromes):
        return syndromes[:, : self.observables]


def repetition(noise, rounds):
    code = StabCode(n=3, k=1, d=3)
    code.add_stab("ZZI")
    code.add_stab("IZZ")
    code.set_logical_Z(0, "ZZZ")
    code.scheme, code.rounds = "Standard", rounds
    code.construct_circuit()
    return noise.apply(code.stimcirc)


def labels(circuit, data_qubits=3):
    native = qepg.CliffordCircuit()
    native.compile_from_rewrited_stim_string(str(circuit))
    return qepg.auto_label(native, data_qubits)


def three_kinds(circuit):
    """Labels of my own: site s has the kind s mod 3."""
    result = NoiseLabelMap()
    for s in range(qepg.compile_QEPG(str(circuit)).get_total_noise()):
        result.add(s, "abc"[s % 3])
    return result


READOUT = NoiseModel(0.2, p_1q=0, p_2q=0, p_reset=0, p_idle=0)
TWO_OBSERVABLES = stim.Circuit("""
    R 0 1 2
    PAULI_CHANNEL_1(0.1, 0.05, 0.2) 0 1
    H 0
    DEPOLARIZE2(0.3) 0 1 1 2
    H 0
    CX 0 1 1 2
    E(0.2) X0 Z1 Y2
    ELSE_CORRELATED_ERROR(0.3) X1
    X_ERROR(1) 2
    M(0.15) 0 1 2
    DETECTOR rec[-3]
    DETECTOR rec[-2]
    OBSERVABLE_INCLUDE(0) rec[-1]
    OBSERVABLE_INCLUDE(1) rec[-2] rec[-1]
""")
CASES = {  # circuit, labels, decoder, shots that give about 300 logical errors
    "depolarizing": (repetition(SIDNoiseModel(0.02), 3), labels, None, 40_000),
    "strong": (repetition(SIDNoiseModel(0.15), 2), labels, None, 2_000),
    "pairs": (repetition(NoiseModel(0.02), 2), labels, None, 30_000),
    "readout": (repetition(READOUT, 5), labels, None, 6_000),
    "surface code": (
        stim.Circuit.generated("surface_code:rotated_memory_z", distance=3, rounds=1, **GENERATED),
        three_kinds,
        None,
        5_000,
    ),
    "two observables": (TWO_OBSERVABLES, three_kinds, Repeat(2), 500),
}


def analyzer_of(name):
    circuit, label, decoder, shots = CASES[name]
    decoder = decoder or pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    return HotspotAnalyzer(qepg.compile_QEPG(str(circuit)), label(circuit), decoder), shots


def exact(name, groups):
    """LER, and for groups of sites: P(an error happens there), P(an error happens there | logical
    error).

    P(outputs x and no error in the group) is the law of a circuit in which every fault has the
    probability that it had, but shots with a fault in the group do not count. It is found from its
    characters, for all x at once.
    """
    circuit, _, decoder, _ = CASES[name]
    faults = qepg.compile_QEPG(str(circuit)).faults()
    flips = [
        sum(1 << b for b in faults["bits"][i:j].tolist())
        for i, j in zip(faults["start"], faults["start"][1:])
    ]
    sites = [
        set(faults["sites"][i:j].tolist())
        for i, j in zip(faults["site_start"], faults["site_start"][1:])
    ]
    outputs = circuit.num_detectors + circuit.num_observables
    s = np.arange(1 << outputs)

    def law(avoid):
        mean = np.ones(len(s))
        for channel in np.unique(faults["channel"]):
            factor = np.ones(len(s))
            for k in np.flatnonzero(faults["channel"] == channel):
                sign = 0 if sites[k] & avoid else 1 - 2.0 * (np.bitwise_count(s & flips[k]) & 1)
                factor -= faults["probability"][k] * (1 - sign)
            mean *= factor
        for i in range(outputs):
            pairs = mean.reshape(-1, 2, 1 << i)
            mean = np.stack([pairs[:, 0] + pairs[:, 1], pairs[:, 0] - pairs[:, 1]], axis=1) / 2
        return mean.ravel()

    failing = failing_patterns(
        circuit, (lambda syndrome: syndrome[:2]) if decoder else matching(circuit)
    )
    ler = law(set())[failing].sum()
    without = [law(group) for group in groups]
    return (
        ler,
        np.array([1 - x.sum() for x in without]),
        np.array([1 - x[failing].sum() / ler for x in without]),
    )


def reports(result):
    """First the categories, then the sites."""
    return sorted(result.category_reports, key=lambda r: r.category) + sorted(
        result.site_reports, key=lambda r: r.site
    )


@pytest.mark.parametrize("name", CASES)
def test_against_exact_values(name, monkeypatch):
    monkeypatch.setattr(hotspot, "CELLS", 100_000)  # several chunks of shots
    runs = 40
    analyzer, shots = analyzer_of(name)
    results = [
        analyzer.analyze(num_shots=shots, min_config_count=1, seed=seed) for seed in range(runs)
    ]
    all_reports = [reports(r) for r in results]
    kinds = [r.category for r in all_reports[0] if hasattr(r, "count")]
    of_kind = {
        kind: {r.site for r in all_reports[0][len(kinds) :] if r.category == kind} for kind in kinds
    }
    groups = [*of_kind.values()] + [{r.site} for r in all_reports[0][len(kinds) :]]
    ler, fires, given = exact(name, groups)

    failures = np.array([r.num_logical_errors for r in results])
    assert ler * shots > 200
    z = (failures - shots * ler) / np.sqrt(shots * ler * (1 - ler))
    assert abs(z.mean()) < 3 / np.sqrt(runs) and 0.8 < z.std() < 1.25
    assert np.mean([r.low < ler < r.high for r in results]) >= 0.9
    assert all(r.ler == r.num_logical_errors / shots for r in results)

    for row in all_reports:
        assert [r.p_fired for r in row] == pytest.approx(fires, abs=1e-12)
    found = np.array([[r.p_fired_given_error for r in row] for row in all_reports])
    low, high = (
        np.array([[getattr(r, end) for r in row] for row in all_reports]) for end in ("low", "high")
    )
    covered = (low <= given + 1e-12) & (given - 1e-12 <= high)
    assert covered.mean() > 0.94 and covered[:, : len(kinds)].mean() >= 0.9
    error = np.sqrt(given * (1 - given).clip(0) / failures[:, None])
    often = (failures[:, None] ** 2 * error**2).min(axis=0) > 3
    assert often.sum() > 8
    z = (found - given)[:, often] / error[:, often]
    assert np.abs(z.mean(axis=0)).max() < 4 / np.sqrt(runs)
    assert 0.9 < np.sqrt(np.mean(z**2)) < 1.1
    rare = np.abs(failures @ (found - given))[~often]
    assert np.all(
        rare <= 4 * np.sqrt(failures.sum() * (given * (1 - given))[~often].clip(0)) + 1e-9
    )

    # Combinations of categories: how often did nothing outside of these categories fire?
    subsets = [
        {k for k, take in zip(kinds, which) if take}
        for which in product([True, False], repeat=len(kinds))
    ][1:]
    rest = [set().union(*(of_kind[k] for k in kinds if k not in subset)) for subset in subsets]
    share = 1 - exact(name, rest)[2]
    count = [
        sum(c["count"] for r in results for c in r.config_reports if set(c["categories"]) <= subset)
        for subset in subsets
    ]
    assert np.all(
        np.abs(count - failures.sum() * share) <= 4 * np.sqrt(failures.sum() * share.clip(0)) + 1e-9
    )
    assert all(sum(c["count"] for c in r.config_reports) == r.num_logical_errors for r in results)


def test_order_and_ratios():
    """The hottest entry comes first, and a category that never fires comes last (audit CPP-19)."""
    circuit = stim.Circuit(
        "X_ERROR(0) 0 1\nX_ERROR(1) 2\nX_ERROR(0.3) 3\nM 0 1 2 3\nOBSERVABLE_INCLUDE(0) rec[-1] "
        "rec[-2]"
    )
    label_map = NoiseLabelMap()
    for site, label in enumerate(["never", "never", "always", "sometimes"]):
        label_map.add(site, label)
    result = HotspotAnalyzer(qepg.compile_QEPG(str(circuit)), label_map, Constant(1)).analyze(
        num_shots=1000, seed=1
    )
    assert [r.category for r in result.category_reports] == ["sometimes", "always", "never"]
    assert [r.count for r in result.category_reports] == [1, 1, 2]
    assert [r.p_fired for r in result.category_reports] == pytest.approx([0.3, 1, 0])
    assert str(result.category_reports[-1].p_fired) == "0.0"  # not "-0.0"
    assert [r.lift for r in result.category_reports] == pytest.approx(
        [1 / 0.3, 1, np.nan], nan_ok=True
    )
    assert [r.p_error_given_fired for r in result.category_reports] == pytest.approx(
        [result.ler / 0.3, result.ler, np.nan], nan_ok=True
    )
    assert [r.site for r in result.site_reports] == [2, 3, 0, 1] and [
        r.qubit for r in result.site_reports
    ] == [2, 3, 0, 1]
    assert [r.line for r in result.site_reports] == [2, 3, 1, 1]
    n = result.num_logical_errors
    assert result.config_reports == [
        {
            "configuration": "always + sometimes",
            "count": n,
            "fraction": 1.0,
            "categories": ["always", "sometimes"],
        }
    ]


class Constant:
    def __init__(self, value):
        self.value = value

    def decode_batch(self, syndromes):
        return np.full(len(syndromes), self.value)


def test_the_example_of_the_readme(capsys):
    """Section 6 of README.md.

    The labels of the Python package and the noise of the text lead to the same report.
    """
    p = 0.01
    circuit = repetition(SIDNoiseModel(p), 3)
    matcher = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    prog_str = rewrite_stim_code(str(circuit), keep_noise=True)
    graph = qepg.compile_QEPG(prog_str)
    cc_cpp = qepg.CliffordCircuit()
    cc_cpp.compile_from_rewrited_stim_string(prog_str)
    label_map = qepg.auto_label(cc_cpp, 3)
    noise_probs = np.full((graph.get_total_noise(), 3), p / 3)
    analyzer = HotspotAnalyzer(graph, label_map, decoder=matcher)
    result = analyzer.analyze(noise_probs, num_shots=100_000, seed=1)
    assert (
        result
        == analyzer.analyze(num_shots=100_000, seed=1)
        != analyzer.analyze(num_shots=100_000, seed=2)
    )
    assert analyzer.analyze(num_shots=10_000) != analyzer.analyze(num_shots=10_000)

    in_python = CliffordCircuit(5)
    in_python.compile_from_noisy_stim_circuit_str(prog_str)
    assert result == HotspotAnalyzer(graph, auto_label_from_circuit(in_python, 3), matcher).analyze(
        num_shots=100_000, seed=1
    )

    analyzer.print_report(result, sites=3)
    text = capsys.readouterr().out
    assert (
        f"Hotspot Analysis  ({result.num_logical_errors} logical errors, LER = {result.ler:.6f}, "
        "100000 shots)" in text
    )
    for r in result.category_reports:
        assert (
            f"{r.count}  {r.p_fired:8.4f}  {r.p_fired_given_error:11.4f}  "
            f"{r.p_error_given_fired:11.4f}  {r.lift:7.2f}  {r.low:.4f} ... {r.high:.4f}" in text
        )
    assert (
        sum(
            line.split()[:1] == [str(r.site)]
            for r in result.site_reports[:3]
            for line in text.splitlines()
        )
        == 3
    )


def test_probabilities_are_at_most_one():
    """If a category fires always in failing shots and hardly ever in others, its estimate
    fluctuates around 1.
    """
    text = (
        "R 0 1\nX_ERROR(0.01) 0\nX_ERROR(0.0001) 1\nM 1\nDETECTOR rec[-1]\nM "
        "0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    analyzer = HotspotAnalyzer(qepg.compile_QEPG(text), labels(text, 1), Constant(0))
    found = [
        r.p_error_given_fired
        for seed in range(12)
        for r in analyzer.analyze(num_shots=2000, seed=seed).category_reports
        if r.category == "data_qubit_error"
    ]
    assert len(found) == 12 and max(found) == 1 and min(found) > 0.3


def test_noise_from_arrays():
    """Pairs of sites, with the probabilities that DEPOLARIZE2 in the text has."""
    text = (
        "R 0 1 2\n{}\nCX 0 1\n{}\nM 0 1 2\nDETECTOR rec[-3]\nOBSERVABLE_INCLUDE(0) rec[-2] rec[-1]"
    )
    graph = qepg.compile_QEPG(text.format("DEPOLARIZE2(0.2) 0 1", "DEPOLARIZE2(0.2) 1 2"))
    label_map = NoiseLabelMap()
    for site in range(4):
        label_map.add(site, "ab"[site // 2])
    analyzer = HotspotAnalyzer(graph, label_map, Constant(0))
    pairs = dict(
        corr_sources_a=np.array([0, 2]),
        corr_sources_b=np.array([1, 3]),
        corr_probs=np.array([0.2, 0.2]),
    )
    result = analyzer.analyze(np.zeros((4, 3)), 10_000, **pairs, seed=1)
    assert result == analyzer.analyze(num_shots=10_000, seed=1)
    assert [r.p_fired for r in reports(result)] == pytest.approx([0.2, 0.2, 0.16, 0.16, 0.16, 0.16])
    more = analyzer.analyze(np.full((4, 3), 0.1), 10_000, **pairs, seed=1)
    assert [r.p_fired for r in reports(more)] == pytest.approx(
        [1 - 0.8 * 0.7**2] * 2 + [1 - 0.84 * 0.7] * 4
    )


def test_no_logical_errors(capsys):
    analyzer, _ = analyzer_of("depolarizing")
    result = analyzer.analyze(np.zeros((33, 3)), num_shots=1000)
    assert (
        result.num_logical_errors,
        result.ler,
        result.category_reports,
        result.config_reports,
        result.site_reports,
    ) == (0, 0, [], [], [])
    assert result.low == 0 and result.high == pytest.approx(1 - 0.025 ** (1 / 1000))
    analyzer.print_report(result)
    assert (
        "No logical errors observed in 1000 shots: nothing to report, LER < 0.0037"
        in capsys.readouterr().out
    )


def test_refusals():
    text = "X_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
    graph, label_map = qepg.compile_QEPG(text), NoiseLabelMap()
    label_map.add(0, "a")
    with pytest.raises(
        ValueError, match="the circuit has 2 fault sites, but there are labels for 1"
    ):
        HotspotAnalyzer(graph, label_map, Constant(0))
    label_map.add(2, "a")  # two labels, but none for site 1
    with pytest.raises(
        ValueError, match="the circuit has 2 fault sites, but there are labels for 1"
    ):
        HotspotAnalyzer(graph, label_map, Constant(0))
    with pytest.raises(
        ValueError, match="the circuit has 2 fault sites, but there are labels for 33"
    ):
        HotspotAnalyzer(graph, labels(CASES["depolarizing"][0]), Constant(0))
    label_map.add(1, "a")
    with pytest.raises(
        ValueError, match="the circuit has 2 fault sites, but there are labels for 3"
    ):
        HotspotAnalyzer(graph, label_map, Constant(0))
    label_map = three_kinds(text)
    with pytest.raises(TypeError, match="no decode_batch method"):
        HotspotAnalyzer(graph, label_map, "pymatching")
    with pytest.raises(
        ValueError, match="the matching has 2 detectors and 2 observables, the circuit has 1 and 1"
    ):
        HotspotAnalyzer(graph, label_map, pymatching.Matching(np.eye(2)))
    with pytest.raises(ValueError, match="no observable"):
        HotspotAnalyzer(
            qepg.compile_QEPG("X_ERROR(0.1) 0 1\nM 0\nDETECTOR rec[-1]"), label_map, Constant(0)
        )
    analyzer = HotspotAnalyzer(graph, label_map, Constant(0))
    with pytest.raises(ValueError, match="num_shots"):
        analyzer.analyze(num_shots=0)
    with pytest.raises(ValueError, match="noise_probs needs one row for each of the 2 fault sites"):
        analyzer.analyze(np.zeros((3, 3)))
    with pytest.raises(ValueError, match="need noise_probs"):
        analyzer.analyze(
            corr_sources_a=np.array([0]), corr_sources_b=np.array([1]), corr_probs=np.array([0.1])
        )
