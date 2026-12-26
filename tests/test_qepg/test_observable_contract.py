"""Observables: repeated ones add up, and a function with one column for the observable refuses
circuits with several.
"""

import numpy as np
import pytest
import stim

from scalerqec import qepg
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.QEPGpython import QEPGpython

from .fault_oracle import single_faults

HEAD = "R 0 1\nM 0 1\n"


def matrix(text):
    """Three rows (X, Y, Z) per site of a circuit without noise: what Stim says about DEPOLARIZE1 at
    every site.
    """
    noisy = stim.Circuit(text.replace("M 0 1", "DEPOLARIZE1(0.1) 0\nM 0\nDEPOLARIZE1(0.1) 1\nM 1"))
    faults = single_faults(noisy)
    rows = np.zeros((len(faults), noisy.num_detectors + noisy.num_observables), bool)
    for i, fault in enumerate(sorted(faults, key=lambda f: (f.outcome, f.place))):
        rows[i, list(fault.flips)] = True
    return rows


@pytest.mark.parametrize(
    "outputs",
    [
        "OBSERVABLE_INCLUDE(0) rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "OBSERVABLE_INCLUDE(0) rec[-2] rec[-2] rec[-1]",
        "OBSERVABLE_INCLUDE(0) rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]",
        "DETECTOR rec[-1] rec[-1]\nDETECTOR rec[-2] rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-2]",
        "DETECTOR\nOBSERVABLE_INCLUDE(0)\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-2]",
    ],
)
def test_results_that_are_named_twice_cancel(outputs):
    expected = matrix(HEAD + outputs)
    np.testing.assert_array_equal(qepg.return_detector_matrix(HEAD + outputs), expected)
    circuit = CliffordCircuit(0)
    circuit.compile_from_stim_circuit_str(HEAD + outputs)
    graph = QEPGpython(circuit)
    graph.backword_graph_construction()
    np.testing.assert_array_equal(graph._propMatrix, expected)


def one_column_functions(text):
    graph = qepg.compile_QEPG(text)
    empty = np.zeros(0, int)
    return [
        lambda: qepg.return_detector_matrix(text),
        lambda: qepg.return_samples(text, 1, 5),
        lambda: qepg.return_samples_numpy(text, 1, 5),
        lambda: qepg.return_samples_many_weights(text, [1], [5]),
        lambda: qepg.return_samples_many_weights_numpy(text, [1], [5]),
        lambda: qepg.return_samples_many_weights_separate_obs(text, [1], [5]),
        lambda: qepg.return_samples_with_noise_vector(text, 1, 5),
        lambda: qepg.return_samples_with_fixed_QEPG(graph, 1, 5),
        lambda: qepg.return_samples_with_fixed_QEPG_numpy(graph, 1, 5),
        lambda: qepg.return_samples_many_weights_separate_obs_with_QEPG(graph, [1], [5]),
        lambda: qepg.return_samples_Monte_separate_obs_with_QEPG(graph, 0.1, 5),
        lambda: qepg.return_samples_nonuniform_to_numpy(
            graph, np.zeros((2, 3)), empty, empty, np.zeros(0), 5
        ),
    ]


@pytest.mark.parametrize("first, second", [(0, 1), (0, 11), (2, 5)])
def test_several_observables(first, second):
    """Only the functions that return the flips as lists of outputs can tell observables apart."""
    text = (
        f"{HEAD}DETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE({first}) "
        f"rec[-2]\nOBSERVABLE_INCLUDE({second}) rec[-1]"
    )
    faults = qepg.compile_QEPG(text).faults(error_rate=0.3)
    flips = [faults["bits"][a:b].tolist() for a, b in zip(faults["start"], faults["start"][1:])]
    assert flips == [[0, 1 + first]] * 2 + [[]] + [[0, 1 + second]] * 2 + [[]]
    for function in one_column_functions(text):
        with pytest.raises(
            ValueError, match=rf"the circuit has several observables \({first}, {second}\)"
        ):
            function()
    for method in ("compile_from_stim_circuit_str", "compile_from_noisy_stim_circuit_str"):
        with pytest.raises(
            ValueError,
            match=rf"CliffordCircuit has one logical observable, but the circuit has 2 \({first}, {second}\)",
        ):
            getattr(CliffordCircuit(0), method)(text)


@pytest.mark.parametrize("index", [0, 1, 11])
def test_one_observable_with_any_number(index):
    """Some circuits in stimprograms/ldpc declare only observable 11."""
    text = f"{HEAD}DETECTOR rec[-1]\nOBSERVABLE_INCLUDE({index}) rec[-2]"
    # X and Y flip the result of their qubit, Z does not
    expected = [[False, True], [True, False]] * 2 + [[False, False]] * 2
    assert qepg.return_detector_matrix(text) == expected
    for function in one_column_functions(text):
        function()
    circuit = CliffordCircuit(0)
    circuit.compile_from_stim_circuit_str(text)
    graph = QEPGpython(circuit)
    graph.backword_graph_construction()
    np.testing.assert_array_equal(graph._propMatrix, expected)


def test_no_observable():
    """The column is there, and nothing flips it."""
    assert qepg.return_detector_matrix("R 0\nM 0\nDETECTOR rec[-1]") == [
        [True, False],
        [True, False],
        [False, False],
    ]
