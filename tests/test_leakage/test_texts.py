"""The two texts that are derived from a circuit: the decoder's (`folded`) and the noiseless one."""

import gzip
import hashlib
import re
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec.leakage import folded, noiseless, repump

DATA = Path(__file__).parent.parent / "test_engine" / "data"


@pytest.mark.parametrize(
    "name, sha256",
    [
        ("surface3", "5e75ca1c0e4c578b756a086242ccb4e261f26df13f1d80e30486a568fb6992ae"),
        ("color3", "f6b35a4f50344d27fc166abc06eb93e0a28b35b9ae1eebb45b58bffbc8d4ce5b"),
    ],
)
def test_folding_gives_the_files_of_qccd(name, sha256):
    """The digests are those of the files circuit.stim that QCCD wrote next to these circuits."""
    text = gzip.decompress((DATA / f"leakage_{name}.clifft.gz").read_bytes()).decode()
    assert hashlib.sha256(folded(text).encode()).hexdigest() == sha256


def test_folding_line_by_line():
    text = """R 0 1  # a comment
        LEAKAGE(0.5) 0 1
        REPEAT 2 {
            CZ 0 1
            leakage[why](0.004) 0
            LEAKAGE_INTERACTION(0.1, 0.1, 0.1, 0) 0 1 1 0
        }
        LEVEL_TRANSITION[cool] 1
        HERALD_LEAKAGE_EVENT 0 1
        M(0.01) 0 1
        DETECTOR rec[-1] rec[-3]"""
    assert [line.strip() for line in folded(text).splitlines()] == [
        "R 0 1",
        "DEPOLARIZE1(0.375) 0 1",
        "REPEAT 2 {",
        "CZ 0 1",
        "DEPOLARIZE1[why](0.003) 0",
        "}",
        "MPAD 0 0",
        "M(0.01) 0 1",
        "DETECTOR rec[-1] rec[-3]",
    ]
    assert stim.Circuit(folded(text)).num_measurements == 4


def test_what_stim_reads_stays_the_same():
    """Every kind of target and argument, and tags with characters that must be escaped."""
    text = r"""QUBIT_COORDS(1, 2.5) 0
        CNOT[a\Cb\Bc\nd* e] 0 1 rec[-1] 2 sweep[3] 1
        MPP(0.001) X0*!Y1*Z2 !Z3
        E(0.1234567890123) X1 Y2
        ELSE_CORRELATED_ERROR(1e-7) Z1
        MXX !0 1
        MPAD 0 1
        SHIFT_COORDS(0, 1)
        DETECTOR(1, 2, 0) rec[-1] rec[-2]
        OBSERVABLE_INCLUDE(3) rec[-1]
        OBSERVABLE_INCLUDE(1) X2 Z3
        SPP_DAG X0*Z1 !Z2
        DETECTOR"""
    assert folded("M 0\n" + text) == folded(stim.Circuit("M 0\n" + text)) and stim.Circuit(
        folded("M 0\n" + text)
    ) == stim.Circuit("M 0\n" + text)


def test_several_instructions_on_a_line():
    """A block may begin behind its brace, and the next instruction may follow the other one, as in
    Stim.
    """
    text = (
        "REPEAT[a{b] 2 { LEAKAGE(0.5) 0\nREPEAT 3 { X_ERROR(0.1) 0\nMR 0\n} HERALD_LEAKAGE_EVENT "
        "0\n} LEAKAGE() 1 # }\nT 1\nM 1"
    )
    assert stim.Circuit(folded(text)) == stim.Circuit(
        "REPEAT 2 {\nDEPOLARIZE1(0.375) 0\nREPEAT 3 {\nX_ERROR(0.1) 0\nMR 0\n}\nMPAD "
        "0\n}\nDEPOLARIZE1(0) 1\nSPP Z1\nM 1"
    )
    assert [line for line in noiseless(text).split("\n") if line] == [
        "REPEAT 2 {",
        "REPEAT 3 {",
        "MR 0",
        "}",
        "MPAD 0",
        "}",
        "T 1",
        "M 1",
    ]


def test_folding_transitions_that_make_qubits_leak():
    """They count like LEAKAGE with the probability to leave |0> or |1>, on average over the two.

    A return counts nothing.
    """
    decay = np.zeros((5, 5))  # to 0, 1, leaked from 0, leaked from 1, lost
    decay[[0, 3, 4], 1] = 0.03, 0.06, 0.01
    text = (
        "R 0 1\nLEVEL_TRANSITION[decay] 0 1\nLEVEL_TRANSITION[back] 0\nLEVEL_TRANSITION[unknown] "
        "1\nM 0"
    )
    circuit = stim.Circuit(folded(text, {"decay": decay, "back": repump(0.5, 0.2)}))
    assert circuit.approx_equals(
        stim.Circuit("R 0 1\nDEPOLARIZE1[decay](0.0375) 0 1\nM 0"), atol=1e-12
    )
    # the name is the tag as it is meant, not as it is written
    assert "DEPOLARIZE1" in folded(r"LEVEL_TRANSITION[a\Cb] 0", {"a]b": decay})


def unitary(text, qubits=2):
    return (
        stim.Circuit(f"I {qubits - 1}\n{text}")
        .without_noise()
        .to_tableau()
        .to_unitary_matrix(endian="little")
    )


PAULIS = {
    "X": np.array([[0, 1], [1, 0]]),
    "Y": np.array([[0, -1j], [1j, 0]]),
    "Z": np.diag([1, -1]),
    "I": np.eye(2),
}


@pytest.mark.parametrize(
    "line, pauli, angle",
    [  # the Paulis of qubits 1 and 0
        ("T 0", "IZ", 0.25),
        ("T_DAG 0", "IZ", -0.25),
        ("R_X(0.02) 0", "IX", 0.02),
        ("R_Y(0.48) 1", "YI", 0.48),
        ("R_Z(-0.9) 0", "IZ", -0.9),
        ("R_Z(1.3) 0", "IZ", 1.3),
        ("RZZ(0.04) 0 1", "ZZ", 0.04),
        ("R_XX(-0.55) 1 0", "XX", -0.55),
        ("R_YY(0.75) 0 1", "YY", 0.75),
        ("TPP X0*Z1", "ZX", 0.25),
        ("TPP_DAG X0*Z1", "ZX", -0.25),
        ("R_PAULI(0.1) !Y0*Z1", "ZY", -0.1),
        ("R_PAULI(0.6) !Y0*!Z1", "ZY", 0.6),
        ("R_X(0.5) 0", "IX", 0.5),
        ("R_X(3.75) 0", "IX", -0.25),
    ],
)
def test_rotations_become_the_nearest_clifford_gate_and_an_error(line, pauli, angle):
    """The rest R of the gate acts as cos |rest| - i sin |rest| P, so P has the weight sin^2 if the
    two parts do not interfere.
    """
    p = np.kron(PAULIS[pauli[0]], PAULIS[pauli[1]])
    gate = np.cos(np.pi / 2 * angle) * np.eye(4) - 1j * np.sin(np.pi / 2 * angle) * p
    text = folded(line)
    rest = gate @ unitary(text).conj().T
    same, flipped = abs(np.trace(rest) / 4) ** 2, abs(np.trace(rest @ p) / 4) ** 2
    # so the Clifford gate is a rotation about the same operator
    assert same + flipped == pytest.approx(1)
    assert same >= flipped - 1e-6  # stim's matrices have single precision
    errors = [float(x) for x in re.findall(r"E\((.*)\)", text)]
    if abs(flipped - np.sin(np.pi / 8) ** 2) < 1e-6:
        assert not errors  # T gates: a Pauli error of 15 % would be no better a guess than none
    else:
        assert errors == pytest.approx([flipped] if flipped > 1e-12 else [], abs=1e-6)
        for error in re.findall(r"E\(.*\) (.*)", text):
            assert set(error.split()) == {f"{x}{1 - i}" for i, x in enumerate(pauli) if x != "I"}


def test_t_and_its_inverse_cancel_in_the_folded_circuit():
    for text in ("T 0\nT_DAG 0", "TPP X0*Z1\nTPP_DAG X0*Z1", "R_Z(0.75) 0\nR_Z(-0.75) 0"):
        assert np.allclose(
            unitary(folded(text)), np.eye(4) * unitary(folded(text))[0, 0], atol=1e-6
        )


@pytest.mark.parametrize("gate", ["CCZ 0 1 2", "CCX 0 1 2", "CH 0 1"])
def test_gates_without_a_clifford_gate_near_them(gate):
    with pytest.raises(ValueError, match=f"line 2: no Clifford gate resembles {gate.split()[0]}"):
        folded(f"R 0 1 2\n{gate}\nM 0")


def test_errors_in_the_circuit_are_reported_with_their_line():
    for text, line in (
        ("R 0\nLEAKAGE 0", 2),
        ("R 0\nM 0\nLEAKAGE(2) 0", 3),
        ("LEAKAGE_INTERACTION(0.1) 0 1", 1),
        ("R 0\nNONSENSE 1", 2),
    ):
        for function in (folded, noiseless):
            with pytest.raises(ValueError, match=f"line {line}"):
                function(text)


def test_the_noiseless_circuit():
    """Compared with Stim, for every instruction that Stim knows, and with the lines for leakage
    taken out.
    """
    text = """R 0 1 2 3
        X_ERROR(0.1) 0
        PAULI_CHANNEL_2(0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.01) 0 1
        REPEAT 3 {
            DEPOLARIZE2(0.1) 0 1 2 3
            LEAKAGE(0.1) 0
            CORRELATED_ERROR(0.1) X0 Z1
            ELSE_CORRELATED_ERROR(0.1) Y1
            MR(0.1) 0 !1
            LEVEL_TRANSITION[cool] 0
            LEAKAGE_INTERACTION(0.1, 0.1, 0.1, 0.1) 0 1
        }
        II_ERROR(0.1) 0 1
        MPP(0.1) X0*X1 !Z2
        MXX(0.1) 0 1
        MPAD(0.1) 0 1 1
        TICK
        HERALDED_ERASE(0.1) 0 1
        MZ(0.2) 2
        HERALD_LEAKAGE_EVENT 2 3
        DETECTOR(1, 2) rec[-1] rec[-4]"""
    only_stim = "\n".join(
        line for line in text.split("\n") if "LEAK" not in line and "LEVEL" not in line
    )
    without = noiseless(text).split("\n")
    assert without[-2] == "MPAD 0 0"
    assert (
        stim.Circuit("\n".join(without[:-2] + without[-1:]))
        == stim.Circuit(only_stim).without_noise()
    )


def test_the_matrix_of_a_repump():
    matrix = repump(0.78, 0.10)
    assert matrix.shape == (5, 5) and matrix.sum() == pytest.approx(2 * 0.88)
    for leaked in (2, 3):  # T[to][from]
        assert matrix[:, leaked].tolist() == [0.78, 0.10, 0, 0, 0]
