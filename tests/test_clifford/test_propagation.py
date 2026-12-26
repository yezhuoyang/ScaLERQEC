"""CliffordCircuit and QEPGpython must find the same flips as the C++ core scalerqec.qepg.

tests/test_qepg compares scalerqec.qepg with Stim and with the engine, on circuits of the same kind.
"""

import numpy as np
import pytest
import stim

from scalerqec import qepg
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.QEPGpython import QEPGpython
from scalerqec.sampling import circuit_text

from ..test_qepg.fault_oracle import ONE, TWO, random_circuit
from ..test_qepg.test_three_implementations import FILES, PROGRAMS


def graph_of(text, noisy=False):
    circuit = CliffordCircuit(1)
    (
        circuit.compile_from_noisy_stim_circuit_str
        if noisy
        else circuit.compile_from_stim_circuit_str
    )(text)
    return QEPGpython(circuit)


def matrix(text):
    return np.array(qepg.return_detector_matrix(text), np.uint8)


def test_random_circuits():
    """With the noise that is written in the circuit, and without it."""
    names, ones = set(), 0
    for seed in range(150):
        text = random_circuit(np.random.default_rng(seed), simple=True)
        circuit = stim.Circuit(text)
        names |= {ins.name for ins in circuit.flattened()}
        for t, noisy in [(text, True), (circuit_text(circuit.without_noise()), False)]:
            found = graph_of(t, noisy)._propMatrix
            np.testing.assert_array_equal(found, matrix(t), err_msg=f"seed {seed}, noisy {noisy}")
            ones += int(found.sum())
    assert names >= {
        *ONE,
        *TWO,
        "MPP",
        "MXX",
        "MYY",
        "MZZ",
        "MR",
        "MRX",
        "MRY",
        "MX",
        "MY",
        "RX",
        "RY",
        "ELSE_CORRELATED_ERROR",
    }
    assert ones > 10_000


@pytest.mark.parametrize("name", FILES)
def test_bundled_circuits(name):
    text = (PROGRAMS / name).read_text()
    graph = graph_of(text)
    faults = qepg.compile_QEPG(text).faults(error_rate=0.1)
    detectors = stim.Circuit(text).num_detectors
    # some files declare only observable 11, for example
    bits = np.minimum(faults["bits"], detectors)
    rows = [frozenset(bits[a:b].tolist()) for a, b in zip(faults["start"], faults["start"][1:])]
    assert 3 * graph._total_noise == len(rows)
    for site, (x, z) in enumerate(zip(graph._x, graph._z)):
        assert rows[3 * site : 3 * site + 3] == [x, x ^ z, z]


def test_repeat_and_many_targets():
    """Three rounds of a parity check, written in the two ways; the second needs REPEAT, record
    offsets and all pairs of targets.
    """
    long = """R 0
R 1
R 2
CNOT 0 2
CNOT 1 2
M 2
R 2
DETECTOR rec[-1]
CNOT 0 2
CNOT 1 2
M 2
R 2
DETECTOR rec[-1] rec[-2]
CNOT 0 2
CNOT 1 2
M 2
R 2
DETECTOR rec[-1] rec[-2]
M 0
M 1
DETECTOR rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-1]"""
    short = """R 0 1 2
CX 0 2 1 2 # a comment with 3 4
M 2
R 2
DETECTOR(0, 0) rec[-1]
REPEAT 2 {
    ZCX 0 2 1 2
    M 2
    RZ 2
    SHIFT_COORDS(0, 1)
    DETECTOR[tag](0, 0) rec[-1] rec[-2]
}
MZ 0 1
DETECTOR(1, 0) rec[-1] rec[-2] rec[-3]
OBSERVABLE_INCLUDE(0) rec[-1]"""
    a, b = graph_of(long), graph_of(short)
    assert a._total_noise == b._total_noise == 17
    np.testing.assert_array_equal(a._propMatrix, b._propMatrix)
    np.testing.assert_array_equal(a._propMatrix, matrix(long))
    np.testing.assert_array_equal(a._propMatrix, matrix(short))
    # an X error on qubit 0 before everything: detector 0, not detector 1, and not the observable,
    # which is qubit 1
    assert a.sample_x_error(0) == [1, 0, 0, 0, 0]
    assert a.sample_x_error(2) == [1, 0, 0, 0, 1]
    assert a.sample_z_error(0) == [0, 0, 0, 0, 0]
    assert a.sample_y_error(2) == a.sample_x_error(2)  # Y is X and Z
    for wrong in (17, -1):  # not the Y error at site 0, which is the next row of the matrix
        with pytest.raises(IndexError, match="there are 17 noise sources"):
            a.sample_x_error(wrong)


def test_wrong_results():
    """The noise of M(p) flips a result and leaves the qubit alone."""
    graph = graph_of(
        "R 0\nM(0.1) 0\nM 0\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]", noisy=True
    )
    assert graph._propMatrix.tolist() == [[1, 0], [0, 0], [0, 0]]
    graph = graph_of(
        "R 0\nX_ERROR(0.1) 0\nM 0\nM 0\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        noisy=True,
    )
    assert graph._propMatrix.tolist() == [[0, 1], [0, 1], [0, 0]]


def test_several_errors_cancel():
    graph = graph_of("R 0 1\nCX 0 1\nM 1\nDETECTOR rec[-1]\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
    assert graph._total_noise == 4  # CX 0, CX 1, M 1, M 0
    for sites, flips in [
        ([0], [1, 1]),
        ([0, 1], [0, 1]),
        ([0, 1, 2], [1, 1]),
        ([0, 2, 3], [0, 0]),
        ([0, 1, 1], [1, 1]),
    ]:
        errors = np.bincount(sites, minlength=12)
        assert graph.sample_noise_vector(errors).tolist() == flips
    with pytest.raises(ValueError, match="needs 12 entries"):
        graph.sample_noise_vector(np.ones(4, int))


@pytest.mark.parametrize(
    "text, message",
    [
        ("M 0\nCX rec[-1] 1\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]", "cannot represent 'CX rec"),
        ("CZ sweep[0] 1", "cannot represent"),
        ("MPAD 0 1", "cannot represent 'MPAD"),
        ("MPP X0*X0", "cannot represent 'MPP"),
        (
            "M 0\nDETECTOR rec[-2]",
            r"'DETECTOR rec\[-2\]' refers to a result that does not exist: there are 1 so far",
        ),
        (
            "M 0\nOBSERVABLE_INCLUDE(0) rec[-0]\nM 0",
            "refers to a result that does not exist: there are 1 so far",
        ),
        ("RX 0\nOBSERVABLE_INCLUDE(0) X0", "needs targets like"),
        ("M 0 1\nOBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(4) rec[-2]", r"has 2 \(0, 4\)"),
        ("X_ERROR(0.1) 0", "the circuit has noise"),
        ("M(0.1) 0", "the circuit has noise"),
    ],
)
def test_refused(text, message):
    circuit = CliffordCircuit(3)
    circuit.add_hadamard(0)
    with pytest.raises(ValueError, match=message):
        circuit.compile_from_stim_circuit_str(text)
    assert [str(g) for g in circuit.gatelists] == ["H[0]"]  # nothing of the refused circuit is left


def test_refused_noise():
    with pytest.raises(ValueError, match="cannot represent"):
        CliffordCircuit(1).compile_from_noisy_stim_circuit_str("HERALDED_ERASE(0.1) 0")


@pytest.mark.parametrize(
    "text, message",
    [
        ("H 0\nM 0\nDETECTOR rec[-1]", "detector 0 is random"),
        ("RX 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]", "the observable is random"),
        ("H 0\nM 0\nR 0\nM 0\nDETECTOR rec[-1]\nDETECTOR rec[-2]", "detector 1 is random"),
        # without the first M it would be 0
        ("R 0\nH 0\nM 0\nH 0\nM 0\nDETECTOR rec[-1]", "detector 0 is random"),
    ],
)
def test_random_outputs_are_refused(text, message):
    with pytest.raises(ValueError, match=message):
        graph_of(text)


def test_circuit_built_by_hand():
    """The gate list and the Stim circuit must describe the same circuit; add_cz once forgot the
    latter.
    """
    text = """R 0
R 1
H 0
S 0
CZ 0 1
X 0
Y 0
Z 1
CZ 0 1
S 0
Z 0
H 0
M 0
CX 0 1
M 1
DETECTOR rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1]"""
    c = CliffordCircuit(2)
    c.add_reset(0)
    c.add_reset(1)
    c.add_hadamard(0)
    c.add_phase(0)
    c.add_cz(0, 1)
    c.add_paulix(0)
    c.add_pauliy(0)
    c.add_pauliz(1)
    c.add_cz(0, 1)
    c.add_phase(0)
    c.add_pauliz(0)
    c.add_hadamard(0)
    c.add_measurement(0)
    c.add_cnot(0, 1)
    c.add_measurement(1)
    c.parityMatchGroup, c.observable = [[0]], [1]
    c.compile_detector_and_observable()
    assert c.stimcircuit == stim.Circuit(text)
    read = CliffordCircuit(1)
    read.compile_from_stim_circuit_str(text)
    assert [str(g) for g in read.gatelists if type(g).__name__ != "pauliNoise"] == [
        str(g) for g in c.gatelists
    ]
    assert read.qubitnum == 2 and read.stimcircuit == c.stimcircuit


def test_the_graph_of_a_circuit_that_grows():
    """The columns come from the groups as they are, also before compile_detector_and_observable;
    equal results cancel.
    """
    c = CliffordCircuit(2)
    for qubit in (0, 1):
        c.add_depolarize(qubit)
        c.add_measurement(qubit)
    c.parityMatchGroup, c.observable = [[0, 1, 1], [0, 1]], [0, 1, 0]
    graph = QEPGpython(c)
    assert graph._propMatrix.tolist() == [
        [1, 1, 0],
        [0, 1, 1],
        [1, 1, 0],
        [0, 1, 1],
        [0, 0, 0],
        [0, 0, 0],
    ]
    c.add_reset(0)
    c.add_xflip_noise(0)
    c.add_cnot(0, 1)
    c.add_measurement(1)
    c.parityMatchGroup = [[0], [1, 2]]
    graph.backword_graph_construction()
    assert graph._propMatrix[:3].tolist() == [[1, 0, 0], [0, 0, 1], [0, 1, 0]]
    c.compile_detector_and_observable()
    noisy = str(c.stimcircuit).replace("(0)", "(0.1)").replace("INCLUDE(0.1)", "INCLUDE(0)")
    np.testing.assert_array_equal(
        graph_of(noisy, noisy=True)._propMatrix[:3], graph._propMatrix[:3]
    )


def test_latex_draws_every_operation_in_its_order():
    c = CliffordCircuit(2)
    c.compile_from_noisy_stim_circuit_str(
        "R 0 1\nH 0\nS 0\nX 1\nY 1\nZ 1\nCZ 0 1\nCX 0 1\nDEPOLARIZE1(0.1) 0\nM(0.1) "
        "1\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    c.setShowNoise(True)
    lines = c.get_yquant_latex().splitlines()
    expected = [
        "init {$\\ket0$} q[0];",
        "init {$\\ket0$} q[1];",
        "h q[0];",
        "box {$S$} q[0];",
        "x q[1];",
        "y q[1];",
        "z q[1];",
        "cz q[1] | q[0];",
        "cnot q[1] | q[0];",
        "[fill=red!80]",
        "box {$n_{0}$} q[0];",
        "measure q[1];",
        "cnot c[0] | q[1];",
        "discard q[1];",
        "[fill=red!80]",
        "box {$n_{1}$} c[0];",
    ]
    first = lines.index(expected[0])
    assert lines[first : first + len(expected)] == expected
    c.setShowNoise(False)
    assert "box {$n_" not in c.get_yquant_latex()
