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


THREE = """R 0 1 2
X_ERROR(0.1) 0 1 2
MZZ 0 1 1 2
DETECTOR rec[-2]
DETECTOR rec[-1]
M 0 1 2
OBSERVABLE_INCLUDE(0) rec[-3]"""
"""The repetition code with three qubits."""
CHECKS = THREE.replace("MZZ 0 1 1 2", "R 3 4\nCX 0 3 1 3 1 4 2 4\nMR 3 4")
"""The same, with a qubit for each check."""
YY = """R 0 1
H 0 1 1
CX 0 1
H 1
CX 0 1
MX 0
M 1
DETECTOR rec[-1] rec[-2]
OBSERVABLE_INCLUDE(0) rec[-1] rec[-2]"""
"""The detector is 1 without noise, although no instruction has a sign."""


@pytest.mark.parametrize(
    "text, flips, why",
    [
        (CHECKS, "run.source.m r 0", ""),
        (
            CHECKS + " rec[-1] rec[-2]",
            "run.source.m r 0 ^^^ run.source.m r 1 ^^^ run.source.m r 2",
            "",
        ),
        # qubit 0 is measured again, so the result number 2 is not its last one
        (CHECKS + "\nM 0", "(r 2).toNat", ""),
        (THREE, "x", "MZZ"),
        (CHECKS.replace("M 0", "M !0 !0 0"), "x", "M with an inverted target"),
        (CHECKS + "\nX 0", "x", "X"),
        (CHECKS + "\nMY 0", "x", "MY"),
        (YY, "x", "H on qubit 1, where a detector or observable contains Y"),
    ],
)
def test_the_last_step_names_the_results(text, flips, why):
    step = quantum.last_step(stim.Circuit(text))
    assert (step.flips, step.compared) == (flips, why)
    assert ("run.names" in step.head) == (not why)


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


NOT_ZERO = "source.valuesOk = true\nis false|not find that all detectors and observables are 0 "


def prove(folder: Path, circuit: stim.Circuit) -> None:
    """``run.quantum``: each event about detectors and observables has the probability that Born's rule gives."""
    if not (folder / "circuit.stim").exists():
        (folder / "circuit.stim").write_text(circuit_text(circuit), encoding="utf8", newline="\n")
    step = quantum.last_step(circuit)
    zero = "" if step.compared else "example : run.source.valuesOk = true := run.zero\n"
    text = f"""import LerProof.{step.module}
import LerProof.DerivesQuantum
set_option maxRecDepth 100000
open LerProof
{step.head}
{zero}example : (∃ o, run.source.Possible run.qubits o) ∧ ∀ o, run.source.Possible run.qubits o → ∀ E : Nat → Nat → Bool,
    run.source.quantum run.qubits o E = run.circuit.expect fun d x => if E d x then 1 else 0 := run.quantum
#print axioms run.quantum
"""
    (folder / "Quantum.lean").write_text(text, encoding="utf8", newline="\n")
    said = lean.compile_file(folder, "Quantum")
    assert lean.axioms_of(said.messages, "run.quantum") <= lean.AXIOMS
    quantum.compare(folder, circuit)


@pytest.fixture(params=["at once", "by windows"])
def way(request, monkeypatch):
    """The kernel takes all detectors at once, or 128 of them at a time, as for a large circuit."""
    monkeypatch.setattr(quantum, "LARGE", 0 if request.param == "by windows" else 10**9)
    return request.param


def test_a_large_circuit_goes_by_windows(way):
    circuit = stim.Circuit(CHECKS)
    step = quantum.last_step(circuit)
    assert (step.module == "LoadWindows") == (way == "by windows")
    assert ("circuit_quantum_by_windows run" in step.head) == (way == "by windows")
    assert ("circuit_zero_by_windows run" in step.head) == (way == "by windows")
    assert ("theorem run.zero" in step.head) == (way == "at once")


@pytest.mark.usefixtures("library")
class TestLean:
    @pytest.mark.usefixtures("way")
    def test_a_memory(self, tmp_path):
        circuit = stim.Circuit.generated(
            "surface_code:rotated_memory_x",
            distance=3,
            rounds=20,  # 160 detectors
            after_clifford_depolarization=1e-3,
            before_measure_flip_probability=1e-3,
        )
        prove(tmp_path, circuit)

    @pytest.mark.usefixtures("way")
    def test_all_gates_and_signs(self, tmp_path):
        circuit = all_instructions()
        assert {i.name for i in circuit} >= {
            n for n, g in stim.gate_data().items() if g.is_unitary or g.produces_measurements
        } - {"HERALDED_ERASE", "HERALDED_PAULI_CHANNEL_1"}
        prove(tmp_path, circuit)

    @pytest.mark.parametrize(
        "other, message",
        [
            ("MR 0", "'MR Z0 0' instead of 'M Z0 0'"),
            # the result is 1 without noise
            ("M !0", NOT_ZERO),
            ("X 0\nM 0", NOT_ZERO),
        ],
    )
    @pytest.mark.usefixtures("way")
    def test_another_circuit_in_the_file(self, tmp_path, other, message):
        circuit = stim.Circuit(
            "R 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
        text = circuit_text(circuit).replace("M 0", other)
        (tmp_path / "circuit.stim").write_text(text, encoding="utf8")
        with pytest.raises(lean.LeanError, match=message):
            prove(tmp_path, circuit)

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

    def test_the_kernel_finds_the_values(self, tmp_path):
        """The pass accepts the circuits that ``last_step`` accepts, and no wrong name for a result."""
        texts = {"plain": CHECKS, "again": CHECKS + "\nM 0", "yy": YY, "product": THREE}
        texts["sign"] = CHECKS.replace("M 0", "M !0 !0 0")
        proof = "import LerProof.LoadQuantum\nimport LerProof.DerivesQuantum\nopen LerProof Born\n"
        for name, text in texts.items():
            circuit = stim.Circuit(text)
            (tmp_path / f"{name}.stim").write_text(circuit_text(circuit), encoding="utf8")
            fine = "false" if quantum.last_step(circuit).compared else "true"
            proof += f'circuit_quantum {name} "{name}.stim"\n'
            proof += f"example : {name}.source.valuesOk = {fine} := by decide +kernel\n"
        # the result number 2 is the last one of qubit 0, unless this qubit is measured again
        for name, found in (("plain", "true"), ("again", "false")):
            ask = f"seek 2 {name}.source.lines 0 fun rest => lastAre 2 rest [0] [2]"
            proof += f"example : ({ask}) = {found} := by decide +kernel\n"
        (tmp_path / "Values.lean").write_text(proof, encoding="utf8", newline="\n")
        lean.compile_file(tmp_path, "Values", memory=6000)

    def test_a_probability_by_hand(self, tmp_path):
        """The qubit is flipped with probability 1/10, and its result is recorded wrongly with probability 1/4."""
        circuit = stim.Circuit("R 0\nX_ERROR(0.1) 0\nM(0.25) 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
        (tmp_path / "circuit.stim").write_text(circuit_text(circuit), encoding="utf8")
        proof = f"""import LerProof.LoadQuantum
import LerProof.DerivesQuantum
open LerProof
{quantum.last_step(circuit).head}
/-- `ℙ[m[0] ⊕ c ≠ 0] = 1/10 · 3/4 + 9/10 · 1/4` for a decoder that always answers 0. -/
example : run.source.Rate run.qubits (fun _ => some 0)
    (fun r c => ∀ a, c = some a → run.source.m r 0 ^^^ a ≠ 0) .eq (3 / 10) := by
  have event r : (∀ a, some 0 = some a → run.source.m r 0 ^^^ a ≠ 0) ↔ r 0 = true := by
    simp [show run.source.m r 0 = (r 0).toNat from rfl]
  unfold Source.Rate
  simp only [event, Bool.decide_eq_true]
  show run.source.probability run.qubits (fun r => r 0) = 3 / 10
  decide +kernel
"""
        (tmp_path / "Hand.lean").write_text(proof, encoding="utf8", newline="\n")
        lean.compile_file(tmp_path, "Hand", memory=6000)

    @pytest.mark.usefixtures("way")
    def test_a_detector_that_is_random_without_noise(self, tmp_path):
        circuit = stim.Circuit("R 0\nH 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
        with pytest.raises(lean.LeanError, match="random even without noise"):
            prove(tmp_path, circuit)
