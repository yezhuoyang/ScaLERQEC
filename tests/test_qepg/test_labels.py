"""qepg.auto_label: which part of syndrome extraction does a fault site belong to?

The expected labels are written by hand.
"""

import numpy as np
import pytest
import stim

from scalerqec import qepg
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.QEC.autolabel import auto_label_from_circuit

from .fault_oracle import random_circuit

TYPE = {
    "D": qepg.NoiseType.DATA_QUBIT_ERROR,
    "G": qepg.NoiseType.GHOST_ERROR,
    "H": qepg.NoiseType.HOOK_ERROR,
    "M": qepg.NoiseType.MEASUREMENT_ERROR,
}
NAME = {
    TYPE["D"]: "data_qubit_error",
    TYPE["G"]: "ghost_error",
    TYPE["H"]: "hook_error",
    TYPE["M"]: "measurement_error",
}


def label(text, data_qubits):
    circuit = qepg.CliffordCircuit()
    circuit.compile_from_rewrited_stim_string(text)
    found = qepg.auto_label(circuit, data_qubits)
    assert len(found) == found.size() == circuit.get_num_noise()
    return found


def letters(found):
    return "".join(
        next(k for k, v in TYPE.items() if v == found.get_type(i)) for i in range(len(found))
    )


ROUND = "CX 0 3 1 3\nCX 1 4 2 4\nMR 3 4\n"  # the checks Z0 Z1 and Z1 Z2


@pytest.mark.parametrize(
    "text, data_qubits, expected",
    [
        # Two sites (control, target) per gate, one per measurement. The very first site lies before
        # all syndrome gates.
        ("R 0 1 2 3 4\n" + ROUND + "M 0 1 2", 3, "DHGH" + "GHGH" + "MM" + "DDD"),
        # In later rounds the first site is a ghost error, too: a gate on this qubit follows, and
        # earlier gates are done.
        (
            "R 0 1 2 3 4\n" + 3 * ROUND + "M 0 1 2",
            3,
            "DHGH" + "GHGH" + "MM" + 2 * ("GHGH" + "GHGH" + "MM") + "DDD",
        ),
        (
            "R 0 1 2 3 4\nREPEAT 3 {\n" + ROUND + "}\nM 0 1 2",
            3,
            "DHGH" + "GHGH" + "MM" + 2 * ("GHGH" + "GHGH" + "MM") + "DDD",
        ),
        # A reset ends the cycle of an ancilla like a measurement does.
        ("CX 0 1\nM 1\nR 1\nCX 0 1\nM 1", 1, "DH" + "M" + "GH" + "M"),
        ("CX 0 1\nR 1\nCX 0 1\nM 1", 1, "DH" + "GH" + "M"),
        # X check: the ancilla is the control; an error before its last Hadamard has no syndrome
        # gate ahead.
        ("RX 2\nH 2\nH 2\nCX 2 0 2 1\nH 2\nM 2", 2, "HH" + "HDHG" + "M" + "M"),
        # Gates between two ancillas or two data qubits are no syndrome gates; an idle data qubit
        # gets a data error.
        ("CX 0 1\nCX 2 3\nCX 1 2\nM 2 3\nI 1", 2, "DD" + "HM" + "DH" + "MM" + "D"),
        # Any two-qubit gate between data and ancilla counts, and so does a product of three Paulis.
        ("RX 1\nCZ 0 1\nSWAP 1 0\nISWAP 0 1\nMX 1", 1, "DH" + "HG" + "GH" + "M"),
        ("SPP Z0*Z1*X2\nMX 2", 2, "DDH" + "M"),
        # A joint measurement of data and ancilla reads the ancilla; one of data qubits alone reads
        # none.
        ("CX 0 2\nMPP Z0*Z2 Z0*Z1\nM 2", 2, "DH" + "DM" + "DD" + "M"),
        # After the last measurement of an ancilla no round follows, so a data error there is a data
        # error.
        ("CX 0 1\nM 1\nCX 0 1", 1, "DH" + "M" + "DH"),
        # Without any ancilla measurement the end of the circuit counts as the last one.
        ("CX 0 1\nCX 0 1", 1, "DH" + "GH"),
    ],
)
def test_labels(text, data_qubits, expected):
    assert letters(label(text, data_qubits)) == expected


def test_noise_in_the_text():
    """The labels belong to the noise targets.

    A flipped result of an ancilla is a measurement error, and never a hook error (audit CPP-16,
    MS-19, QB-14), although a syndrome gate of the next round follows.
    """
    text = """
        R 0 1 2
        X_ERROR(0.1) 0 1 2
        CX 0 2
        DEPOLARIZE2(0.1) 0 2
        CX 1 2
        DEPOLARIZE2(0.1) 1 2
        M(0.1) 2
        X_ERROR(0.1) 2
        R 2
        X_ERROR(0.1) 2
        CX 0 2
        M(0.1) 2
        M(0.1) 0 1
        MPAD(0.1) 0"""
    found = label(text, 2)
    assert letters(found) == "DDH" + "GH" + "DM" + "M" + "M" + "H" + "M" + "DD" + "M"
    assert [found.get(i).qubit for i in range(len(found))] == [
        0,
        1,
        2,
        0,
        2,
        1,
        2,
        2,
        2,
        2,
        2,
        0,
        1,
        -1,
    ]
    assert [found.get(i).is_data for i in range(len(found))] == [
        q in (0, 1) for q in [0, 1, 2, 0, 2, 1, 2, 2, 2, 2, 2, 0, 1, -1]
    ]


def test_the_label_map():
    found = label("R 0 1 2 3 4\n" + 3 * ROUND + "M 0 1 2", 3)
    assert list(found.category_counts()) == [4, 11, 12, 6]
    assert repr(found) == "<NoiseLabelMap n=33 type0=4 typeI=11 typeII=12 typeIII=6>"
    for kind in TYPE.values():
        assert found.get_indices(kind) == [i for i in range(33) if found.get_type(i) == kind]
    assert [found.get(i).noise_index for i in range(33)] == list(range(33))
    assert repr(found.get(0)) == "<NoiseLabel idx=0 q=0 type=data_qubit_error data>"
    for wrong in (33, 10**12):  # read other memory once
        with pytest.raises(IndexError):
            found.get(wrong)
        with pytest.raises(IndexError):
            found.get_type(wrong)
    with pytest.raises(TypeError):
        found.get_type(-1)
    assert len(label("R 0", 1)) == 0


@pytest.mark.parametrize("data_qubits", [0, 1, 2, 4, 5])
def test_the_python_labels_agree(data_qubits):
    """QEC.autolabel applies the same rules to a CliffordCircuit, with code of its own."""
    # CliffordCircuit writes Pauli products with gates, and there these count as syndrome gates.
    # Detectors do not matter.
    without = {"SPP", "SPP_DAG", "MPP", "MXX", "MYY", "MZZ", "DETECTOR", "OBSERVABLE_INCLUDE"}
    seen = np.zeros(4, int)
    for seed in range(20):
        noisy = stim.Circuit()
        for op in stim.Circuit(
            random_circuit(np.random.default_rng(seed), simple=True)
        ).flattened():
            if op.name not in without:
                noisy.append(op)
        for circuit, read in [
            (noisy, CliffordCircuit.compile_from_noisy_stim_circuit_str),
            (noisy.without_noise(), CliffordCircuit.compile_from_stim_circuit_str),
        ]:
            python = CliffordCircuit(0)
            read(python, str(circuit))
            expected = auto_label_from_circuit(python, data_qubits)
            found = label(str(circuit), data_qubits)
            assert [NAME[found.get_type(i)] for i in range(len(found))] == [
                expected.get_label(i) for i in range(expected.total)
            ]
            seen += found.category_counts()
    assert ((seen > 20) == {0: [0, 0, 0, 1], 5: [1, 0, 0, 0]}.get(data_qubits, [1, 1, 1, 1])).all()
