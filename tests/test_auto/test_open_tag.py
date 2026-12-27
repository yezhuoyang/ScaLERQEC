"""A text that ends within a tag. Stim 1.15 never returns from it and takes more and more memory, so
the functions run in a process of their own, which is stopped after a few seconds.
"""

import subprocess
import sys
import threading

import pytest

from scalerqec.sampling import circuit_text, closed

CALLS = """
import scalerqec as s
from scalerqec import QEC, codes, decoding, equivalence, logical, rare, sampling, tasks
from scalerqec.Clifford.clifford import CliffordCircuit
from scalerqec.Clifford.stimparser import rewrite_stim_code
from scalerqec.Monte.monteLER import count_logical_errors
from scalerqec.Monte.noise_model_parser import extract_noise_model
from scalerqec.QEC import gadgets
from scalerqec.Stratified.general_noise import LinearNoiseModel

text = "R 0\\nH[a"
code, program = codes.surface_code(3), s.Program()
calls = {
    "logical_error_rate": lambda: s.logical_error_rate(text, 0.01),
    "logical_error_rate, error model": lambda: s.logical_error_rate("error(0.1) D0 L0\\nerror[a"),
    "FaultModel": lambda: sampling.FaultModel(text),
    "CompiledDetectorSampler": lambda: s.CompiledDetectorSampler(text),
    "Decoder": lambda: decoding.Decoder(text),
    "circuit_distance": lambda: QEC.circuit_distance(text),
    "protects": lambda: equivalence.protects(text, code),
    "cost": lambda: logical.cost(text),
    "Program.apply": lambda: program.apply(text, program.block(code)),
    "Experiment": lambda: rare.Experiment(text),
    "count_logical_errors": lambda: count_logical_errors(text, 10),
    "extract_noise_model": lambda: extract_noise_model(text),
    "LinearNoiseModel": lambda: LinearNoiseModel(text, 0.01),
    "CliffordCircuit": lambda: CliffordCircuit(2).compile_from_stim_circuit_str(text),
    "rewrite_stim_code": lambda: rewrite_stim_code(text),
    "mirrored": lambda: gadgets.mirrored(text),
    "proven": lambda: gadgets.proven(text, 1, "Z"),
    "CustomNoiseModel": lambda: QEC.CustomNoiseModel(after={"H": "DEPOLARIZE1[a"}),
    "tasks.ler": lambda: tasks.ler(text, p=0.01, noise="SID"),
}
print("ready", flush=True)
for name, call in calls.items():
    try:
        call()
        print("ACCEPTED", name, flush=True)
    except Exception as error:
        print("refused", name, "|", str(error).splitlines()[0], flush=True)
print("done", flush=True)
"""


def test_every_function_refuses_it(tmp_path):
    file = tmp_path / "calls.py"
    file.write_text(CALLS, encoding="utf-8")
    process = subprocess.Popen(
        [sys.executable, str(file)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    lines = []
    reader = threading.Thread(target=lambda: lines.extend(process.stdout), daemon=True)
    reader.start()
    try:
        while reader.is_alive() and not lines:  # the start may take long
            reader.join(0.1)
        reader.join(20)
    finally:
        process.kill()
        process.wait()
    reader.join()
    said = "".join(lines)
    assert said.startswith("ready") and said.endswith("done\n"), said
    assert said.count("A tag wasn't closed") == 18 and "1[a' is no channel" in said, said


@pytest.mark.parametrize("text", ["H[a", "  H[a", "R 0\nH[a # b", "error[", "REPEAT[a"])
def test_it_is_refused(text):
    for read in (closed, circuit_text):
        with pytest.raises(ValueError, match="A tag wasn't closed"):
            read(text)


@pytest.mark.parametrize(
    "text", ["", "H[a] 0", "H[a\n", "H 0  # [a", "M 0\nDETECTOR rec[-1]", "DETECTOR rec[-1"]
)
def test_all_else_is_left_to_the_parser(text):
    assert closed(text) == text
