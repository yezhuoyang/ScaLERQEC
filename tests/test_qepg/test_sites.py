"""Where faults can happen: the rule for circuits without noise, and which noise a text may have for
which sampler.
"""

import numpy as np
import pytest
import stim

from scalerqec import qepg
from scalerqec.QEC.noisemodel import SIDNoiseModel
from scalerqec.sampling import circuit_text

from .fault_oracle import random_circuit
from .test_three_implementations import PROGRAMS


def test_uniform_noise_model_has_the_same_sites():
    """SIDNoiseModel(p) writes down the noise that qepg assumes for a circuit without noise."""
    circuits = [
        stim.Circuit(random_circuit(np.random.default_rng(seed))).without_noise()
        for seed in range(60)
    ]
    circuits.append(stim.Circuit.from_file(PROGRAMS / "surface" / "surface7"))
    for circuit in circuits:
        assumed = qepg.compile_QEPG(circuit_text(circuit)).faults(error_rate=0.01)
        written = qepg.compile_QEPG(circuit_text(SIDNoiseModel(0.01).apply(circuit))).faults()
        for key in assumed.keys() - {"line"}:
            np.testing.assert_array_equal(assumed[key], written[key], err_msg=key)
    assert len(assumed["probability"]) == 3 * 9121


@pytest.mark.parametrize(
    "text, sites",
    [
        ("H 0 1\nS_DAG 2\nX 0\nI 1", 5),
        ("CX 0 1 2 3\nSWAP 0 1\nISWAP_DAG 1 2\nII 0 1", 10),
        ("SPP X0*Y1*Z2 Z3\nSPP_DAG X1", 5),
        ("M 0 1 !2\nMX 0\nMR 0 1\nMRY 2", 7),
        ("MXX 0 1 2 3\nMZZ !0 1", 6),
        ("MPP X0*X1*X2 !Z3", 4),
        ("R 0\nRX 1\nRY 2\nMPAD 0 1\nTICK\nQUBIT_COORDS(1) 0\nSHIFT_COORDS(1)", 0),
        ("M 0\nCX rec[-1] 1\nCZ 1 rec[-1] sweep[3] 1\nXCZ 1 sweep[0]", 1),
        ("REPEAT 3 {\n  H 0\n  REPEAT 2 {\n    CX 0 1\n  }\n}", 15),
        ("I_ERROR(0.1) 0\nII_ERROR 0 1\nH 0", 1),
    ],
)
def test_sites_of_a_circuit_without_noise(text, sites):
    assert stim.Circuit(text).num_qubits
    assert qepg.compile_QEPG(text).get_total_noise() == sites


def test_sites_of_a_circuit_with_noise():
    text = """R 0 1 2
H 0
DEPOLARIZE1(0.03) 0 1
CX 0 1
DEPOLARIZE2(0.15) 0 1
E(0.1) X0 Y2
ELSE_CORRELATED_ERROR(0.5) Z1
PAULI_CHANNEL_1(0.01, 0, 0.02) 2
HERALDED_ERASE(0.2) 1
M(0.25) 0
MR(0.125) 1
Y_ERROR(0) 0"""
    graph = qepg.compile_QEPG(text)
    assert graph.get_total_noise() == 13
    f = graph.faults()
    pairs = [(a, b) for a in range(4) for b in range(4) if a or b]
    expected = [(0, 3, 0.01, [(0, k)]) for k in (1, 2, 3)] + [
        (1, 3, 0.01, [(1, k)]) for k in (1, 2, 3)
    ]
    expected += [(2, 5, 0.01, [(s, k) for s, k in ((2, a), (3, b)) if k]) for a, b in pairs]
    expected += [(3, 6, 0.1, [(4, 1), (5, 2)]), (3, 7, 0.45, [(6, 3)])]
    expected += [(4, 8, 0.01, [(7, 1)]), (4, 8, 0.02, [(7, 3)])]
    expected += [(5, 9, 0.05, [(8, 1)] + [(9, k)] * (k > 0)) for k in range(4)]
    expected += [(6, 10, 0.25, [(10, 1)]), (7, 11, 0.125, [(11, 1)])]
    found = [
        (c, line, p, list(zip(f["sites"][a:b].tolist(), f["paulis"][a:b].tolist())))
        for c, line, p, a, b in zip(
            f["channel"].tolist(),
            f["line"].tolist(),
            f["probability"].tolist(),
            f["site_start"],
            f["site_start"][1:],
        )
    ]
    assert [x[:2] + x[3:] for x in found] == [x[:2] + x[3:] for x in expected]
    np.testing.assert_allclose([x[2] for x in found], [x[2] for x in expected], rtol=1e-15)


@pytest.mark.parametrize(
    "noise, sites",
    [
        ("X_ERROR(0.1) 0 1", 2),
        ("Y_ERROR(0.1) 0", 1),
        ("Z_ERROR(0.1) 0", 1),
        ("DEPOLARIZE1(0.1) 0 1 0", 3),
        ("DEPOLARIZE2(0.1) 0 1 1 0", 4),
        ("PAULI_CHANNEL_1(0.1, 0, 0) 0", 1),
        ("PAULI_CHANNEL_2(0.1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0) 0 1", 2),
        ("E(0.1) X0 Z1", 2),
        ("HERALDED_ERASE(0.1) 0", 2),
        ("HERALDED_PAULI_CHANNEL_1(0.1, 0, 0, 0) 0", 2),
        ("M(0.1) 0 1", 2),
        ("MR(0.1) 0", 1),
        ("MZZ(0.1) 0 1", 1),
        ("MPP(0.1) Z0*Z1", 1),
        ("MPAD(0.1) 0 1", 2),
        ("REPEAT 3 {\nREPEAT 2 {\nX_ERROR(0) 0\n}\n}", 6),
    ],
)
def test_every_kind_of_noise_counts(noise, sites):
    """One noise instruction, whatever it is, and the sites are its targets instead of the operands
    of the gates.
    """
    graph = qepg.compile_QEPG(f"H 0 0\n{noise}\nM 0 1")
    assert graph.get_total_noise() == sites
    assert (len(graph.faults()["probability"]) > 0) == ("(0)" not in noise)


def test_where_the_sites_are():
    text = """R 0 7
H 0  # one site per qubit of a gate
CX 0 7 7 0
CX rec[-1] 7
MPP X0*Z7 !Y3
MPAD 1
REPEAT 2 {
    M 3 0
}
OBSERVABLE_INCLUDE(4) rec[-1] rec[-3]"""
    graph = qepg.compile_QEPG("M 5\n" + text)
    where = graph.sites()
    assert where["line"].tolist() == [1, 3, 4, 4, 4, 4, 6, 6, 6, 9, 9, 9, 9]
    assert where["qubit"].tolist() == [5, 0, 0, 7, 7, 0, 0, 7, 3, 3, 0, 3, 0]
    assert graph.get_total_observable() == 5
    noisy = (
        "Y_ERROR(0.1) 2\nHERALDED_ERASE(0.1) 3\nMPP(0.1) X1*X2\nMPAD(0.1) 0\nMXX(0.1) 4 5\nE(0.1) "
        "X6 Z1"
    )
    where = qepg.compile_QEPG(noisy).sites()
    assert where["line"].tolist() == [1, 2, 2, 3, 4, 5, 6, 6]
    assert where["qubit"].tolist() == [2, 3, 3, 1, -1, 4, 6, 1]
    assert qepg.compile_QEPG(noisy).get_total_observable() == 0


OUTPUT = "M 0 1\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]"
UNIFORM = [
    lambda g, t: qepg.return_samples(t, 1, 5),
    lambda g, t: qepg.return_samples_numpy(t, 1, 5),
    lambda g, t: qepg.return_samples_with_fixed_QEPG(g, 1, 5),
    lambda g, t: qepg.return_samples_with_fixed_QEPG_numpy(g, 1, 5),
    lambda g, t: qepg.return_samples_many_weights(t, [1], [5]),
    lambda g, t: qepg.return_samples_many_weights_numpy(t, [1], [5]),
    lambda g, t: qepg.return_samples_many_weights_separate_obs(t, [1], [5]),
    lambda g, t: qepg.return_samples_many_weights_separate_obs_with_QEPG(g, [1], [5]),
    lambda g, t: qepg.return_samples_with_noise_vector(t, 1, 5),
    lambda g, t: qepg.return_samples_Monte_separate_obs_with_QEPG(g, 0.1, 5),
    lambda g, t: g.faults(error_rate=0.1),
]


@pytest.mark.parametrize("call", UNIFORM)
def test_uniform_functions_refuse_other_noise(call):
    """They give every site the same law, so noise that is something else must not be dropped."""
    for noise in ["R 0 1", "DEPOLARIZE1(0.1) 0 1", "DEPOLARIZE1(0.1) 0\nDEPOLARIZE1(0.1) 1"]:
        text = f"{noise}\n{OUTPUT}"
        call(qepg.compile_QEPG(text), text)
    for noise, name in [
        ("X_ERROR(0.1) 0", "X_ERROR in line 1"),
        ("DEPOLARIZE1(0.1) 0 1\nDEPOLARIZE2(0.1) 0 1", "DEPOLARIZE2 in line 2"),
        ("DEPOLARIZE1(0.1) 0\nDEPOLARIZE1(0.2) 1", "DEPOLARIZE1 in line 2"),
        ("DEPOLARIZE1(0.1) 0\nM(0.1) 1", "M in line 2"),
        ("E(0.1) X0", "E in line 1"),
    ]:
        text = f"{noise}\n{OUTPUT}"
        with pytest.raises(ValueError, match=f"the circuit has {name}"):
            call(qepg.compile_QEPG(text), text)


def test_faults_needs_noise():
    graph = qepg.compile_QEPG(OUTPUT)
    with pytest.raises(ValueError, match="the circuit has no noise"):
        graph.faults()
    with pytest.raises(ValueError, match="not both"):
        graph.faults(error_rate=0.1, noise_probs=np.zeros((2, 3)))
    with pytest.raises(ValueError, match="need noise_probs"):
        graph.faults(error_rate=0.1, corr_probs=np.zeros(0))
