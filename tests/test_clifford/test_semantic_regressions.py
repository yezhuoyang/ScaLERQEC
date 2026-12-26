"""A circuit must keep its meaning, however it is read or rewritten."""

import re

import numpy as np
import pytest
import stim

from scalerqec import qepg
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.QEPGpython import QEPGpython
from scalerqec.Clifford.stimparser import rewrite_stim_code, stimparser
from scalerqec.sampling import circuit_text

from ..test_qepg.fault_oracle import random_circuit


def has_noise(text):
    circuit = stim.Circuit(text)
    return circuit != circuit.without_noise()


def same_faults(a, b):
    """Check that two texts have the same faults with the same probabilities and flips.

    Returns the number of flips.
    """
    a, b = (
        qepg.compile_QEPG(text).faults(error_rate=None if has_noise(text) else 0.1)
        for text in (a, b)
    )
    for key in a.keys() - {"line"}:
        np.testing.assert_array_equal(a[key], b[key], err_msg=key)
    return len(a["bits"])


def test_rewriting_keeps_all_faults():
    flips = 0
    for seed in range(60):
        text = random_circuit(np.random.default_rng(seed))
        flips += same_faults(text, rewrite_stim_code(text, keep_noise=True))
        quiet = rewrite_stim_code(text)
        assert not has_noise(quiet)
        flips += same_faults(circuit_text(stim.Circuit(text).without_noise()), quiet)
    assert flips > 10_000


def test_rewritten_text_has_one_operation_per_line():
    text = """# comment
R[tag] 0 1 2
REPEAT 2 {
    ZCX 0 1 1 2
    SQRT_Z 0
    DEPOLARIZE2(0.1234567891) 0 1 1 2
    MPP(0.25) X0*X1 !Z2
    DETECTOR(1, 2) rec[-1]
    SHIFT_COORDS(0, 1)
}
E(0.1) X0 Y1
TICK
MR 0 !1
OBSERVABLE_INCLUDE(3) rec[-1] rec[-2]"""
    noisy = rewrite_stim_code(text, keep_noise=True).splitlines()
    body = [
        "CX 0 1",
        "CX 1 2",
        "S 0",
        "DEPOLARIZE2(0.1234567891) 0 1",
        "DEPOLARIZE2(0.1234567891) 1 2",
        "MPP(0.25) X0*X1",
        "MPP(0.25) !Z2",
    ]
    assert noisy == [
        "R 0",
        "R 1",
        "R 2",
        *body,
        "DETECTOR(1.0, 2.0) rec[-1]",
        *body,
        "DETECTOR(1.0, 3.0) rec[-1]",
        "E(0.1) X0 Y1",
        "TICK",
        "MR 0",
        "MR !1",
        "OBSERVABLE_INCLUDE(3.0) rec[-1] rec[-2]",
    ]
    quiet = rewrite_stim_code(stim.Circuit(text)).splitlines()
    assert quiet == [
        re.sub(r"^MPP\(.*?\)", "MPP", line)
        for line in noisy
        if not line.startswith(("DEPOLARIZE2", "E("))
    ]
    assert stimparser().rewrite_stim_code(text, keep_noise=True).splitlines() == noisy


def test_repeated_measurement_detector_cancels_earlier_fault():
    # X before both M instructions flips both records and cancels in D0.
    circuit = "R 0\nM 0\nM 0\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    expected = [[0, 1], [1, 1], [0, 1], [1, 1], [0, 0], [0, 0]]
    np.testing.assert_array_equal(np.asarray(qepg.return_detector_matrix(circuit)), expected)
    clifford = CliffordCircuit(1)
    clifford.compile_from_stim_circuit_str(circuit)
    graph = QEPGpython(clifford)
    graph.backword_graph_construction()
    np.testing.assert_array_equal(graph._propMatrix, expected)


def test_recompilation_replaces_python_and_native_circuit():
    circuit = "R 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    python_circuit = CliffordCircuit(1)
    for _ in range(2):
        python_circuit.compile_from_stim_circuit_str(circuit)
        assert python_circuit.totalnoise == 1
        assert python_circuit.stimcircuit.num_measurements == 1
    native_circuit = qepg.CliffordCircuit()
    for _ in range(2):
        native_circuit.compile_from_rewrited_stim_string(circuit)
        assert native_circuit.get_num_noise() == 1


@pytest.mark.parametrize(
    "read", ["compile_from_stim_circuit_str", "compile_from_noisy_stim_circuit_str"]
)
def test_the_stim_circuit_is_the_one_that_was_read(read):
    text = (
        "R 0\nREPEAT 3 {\n    SQRT_X 0\n    TICK\n}\nM 0\nDETECTOR(1) rec[-1] "
        "rec[-1]\nOBSERVABLE_INCLUDE(2) rec[-1] rec[-1]"
    )
    circuit = CliffordCircuit(1)
    getattr(circuit, read)(text)
    assert circuit.stimcircuit == stim.Circuit(text) and circuit.stim_str == text
    assert circuit.parityMatchGroup == [[]] and circuit.observable == []
