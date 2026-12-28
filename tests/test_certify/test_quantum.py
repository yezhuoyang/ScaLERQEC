"""The rates are the probabilities that Born's rule gives. Lean proves it for one circuit at a time."""

import re
from pathlib import Path

import pytest
import stim

from scalerqec.certify import lean, quantum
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
        assert re.search(r"run\.circuit\.quantum \d+ o E = run\.circuit\.expect fun d x => ", claim)

    def test_a_detector_that_is_random_without_noise(self, tmp_path):
        circuit = stim.Circuit("R 0\nH 0\nX_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]")
        circuit.append("OBSERVABLE_INCLUDE", [stim.target_rec(-1)], 0)
        with pytest.raises(lean.LeanError, match="random even without noise"):
            quantum.prove(tmp_path, circuit)
