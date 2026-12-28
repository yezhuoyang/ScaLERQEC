"""The theorems that the package has a record of need neither Lean nor the extra "proofs"."""

import subprocess
import sys

CODE = """
import sys
sys.modules["numba"] = None
from scalerqec import SD6NoiseModel, codes
from scalerqec.certify import error_rate
circuit = SD6NoiseModel(0.001).apply(codes.surface_code(3).memory(rounds=3, common_readout=True))
rate = error_rate(circuit, "matching on one basis", at_least="1/1000", at_most="1/700")
print(rate.claim)
"""


def test_a_recorded_theorem_without_numba():
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", CODE],
        capture_output=True,
        text=True,
        timeout=300,
        encoding="utf-8",
    )
    assert (run.stdout, run.stderr) == ("proved\n", "")
