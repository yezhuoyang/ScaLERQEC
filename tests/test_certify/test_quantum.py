"""The rates are the probabilities that Born's rule gives. Lean proves it for one circuit at a time."""

import re
from pathlib import Path

import pytest
import stim

from scalerqec.certify import _lean as lean
from scalerqec.certify import _quantum as quantum
from scalerqec.certify._model import Unsupported, circuit_text
from scalerqec.logicalq import _files


def test_the_package_has_the_files_about_quantum_mechanics():
    """The rates take them from ``verified/core``, or in a package from the rules of LogicalQ."""
    verified = Path(__file__).parents[2] / "verified"
    if not verified.exists():
        pytest.skip("this copy has no folder verified")
    own = {n: text for n, text in lean._files().items() if n.startswith("ScalerCore/")}
    shipped = _files.gather(verified)
    assert "ScalerCore/CircuitQuantum.lean" in own
    assert own == {n: shipped[n].replace(b"\r\n", b"\n") for n in own}


def test_the_source_has_gates_and_signs():
    circuit = stim.Circuit("""
        SQRT_Y_DAG 0
        ZCX 0 1
        X 1
        MR(0.25) !1
        MPP(0.5) !X0*Z2*!Y1 !Z1
        SPP !X0*X1 X1
        SPP_DAG !Z0 Z1
        MXX !0 1
        RY 2
        MPAD 1
        DEPOLARIZE1(0) 0
        E(0.25) X0 Y2
        TICK
        DETECTOR rec[-1] rec[-3]
        OBSERVABLE_INCLUDE(1) rec[-5]
    """)
    assert quantum.source_lines(circuit, 4) == [
        *("SQRT_Y_DAG 0", "CX 0 1", "X 1", "MR !Z1 1", "M X0*Z2*Y1 2", "M !Z1 2"),
        *("SPP !X0*X1", "SPP X1", "SPP Z0", "SPP !Z1", "M !X0*X1 0", "R Y2", "MPAD 1 0"),
        *("noise 1 | 0 2 | 2 | ", "detector 4 2", "observable ", "observable 0"),
    ]
    with pytest.raises(lean.LeanError, match="the denominator 3 does not fit"):
        quantum.source_lines(circuit, 3)


@pytest.mark.parametrize(
    "line",
    ["CX rec[-1] 0", "CZ sweep[0] 1", "HERALDED_ERASE(0.1) 0", "ELSE_CORRELATED_ERROR(0.1) X0"],
)
def test_an_instruction_that_is_not_covered_is_refused_with_its_name(line):
    circuit = stim.Circuit("M 0\nE(0.1) X1\n" + line)
    with pytest.raises(Unsupported, match=re.split(r"[ (]", line)[0]):
        quantum.source_lines(circuit, 10)


def all_instructions() -> stim.Circuit:
    """Each gate and then its inverse, and each measurement twice with different signs."""
    circuit = stim.Circuit("RX 0\nRY 1\nR 2\nDEPOLARIZE1(0.03) 1\nDEPOLARIZE2(0.15) 0 2")
    for name, gate in stim.gate_data().items():
        if gate.is_unitary and name not in ("SPP", "SPP_DAG"):
            for one in (name, gate.inverse.name):
                circuit.append(one, [2, 0] if gate.is_two_qubit_gate else [1])
    circuit += stim.Circuit("""
        SPP !X0*Y1 Z2
        SPP_DAG Z2 !X0*Y1
        PAULI_CHANNEL_1(0.01, 0, 0.02) 0
        PAULI_CHANNEL_2(0.01, 0.01, 0, 0, 0, 0, 0, 0, 0, 0.01, 0, 0, 0, 0, 0) 0 1
        Y_ERROR(0.01) 1
        E(0.01) X0 Z1
    """)
    last = "\nDETECTOR rec[-1]"
    for line in ("MX(0.01) !0", "MY 1", "M !2", "MPP !X0*Y1*!Z2", "MPAD(0.01) 1"):
        circuit += stim.Circuit(line + last)
    for line in ("MXX(0.01) !0 1", "MYY 1 !2", "MZZ 2 0", "MPP !X0*X1*!Y2"):
        again = line.replace("!", "", 1)
        circuit += stim.Circuit(f"{line}\n{again}{last} rec[-2]")
    for name in ("MR", "MRX", "MRY"):
        circuit += stim.Circuit(f"{name} 1\n{name}(0.01) !1{last}")
    return circuit + stim.Circuit("OBSERVABLE_INCLUDE(0) rec[-1]")


@pytest.mark.usefixtures("library")
class TestLean:
    def test_a_memory(self, tmp_path):
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=3,
            rounds=2,
            after_clifford_depolarization=1e-3,
            before_measure_flip_probability=1e-3,
        )
        quantum.prove(tmp_path, circuit)
        claim = (tmp_path / "QuantumClaim.lean").read_text(encoding="utf8")
        assert re.search(r"run\.source\.quantum \d+ o E = run\.circuit\.expect fun d x => ", claim)

    def test_all_gates_and_signs(self, tmp_path):
        circuit = all_instructions()
        assert {i.name for i in circuit} >= {
            n for n, g in stim.gate_data().items() if g.is_unitary or g.produces_measurements
        } - {"HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}
        quantum.prove(tmp_path, circuit)

    def test_a_file_with_another_sign(self, tmp_path):
        circuit = stim.Circuit(
            "R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
        text = circuit_text(circuit).replace("M 0", "M !0")
        (tmp_path / "circuit.stim").write_text(text, encoding="utf8")
        with pytest.raises(lean.LeanError, match="'M !Z0 0' instead of 'M Z0 0'"):
            quantum.prove(tmp_path, circuit)

    def test_lean_refuses_an_instruction_with_its_name(self, tmp_path):
        lines = {
            "CX": "CX rec[-1] 1",
            "HERALDED_ERASE": "HERALDED_ERASE(0.1) 0",
            "ELSE_CORRELATED_ERROR": "ELSE_CORRELATED_ERROR(0.1) X0",
            "NEW_GATE": "NEW_GATE 0",
        }
        proof = "import LerProof.LoadQuantum\n"
        for name, line in lines.items():
            (tmp_path / f"{name}.stim").write_text(f"M 0\n{line}\n", encoding="utf8")
            proof += f'circuit_quantum {name} "{name}.stim"\n'
        (tmp_path / "Refused.lean").write_text(proof, encoding="utf8", newline="\n")
        with pytest.raises(lean.LeanError) as error:
            lean.compile_file(tmp_path, "Refused", memory=6000)
        for name in lines:
            assert re.search(rf"{name}\.stim\W+{name}: ", str(error.value)), name

    def test_a_detector_that_is_random_without_noise(self, tmp_path):
        circuit = stim.Circuit("R 0\nH 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
        with pytest.raises(lean.LeanError, match="random even without noise"):
            quantum.prove(tmp_path, circuit)
