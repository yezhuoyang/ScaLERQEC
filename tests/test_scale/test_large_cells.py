"""Large codes: the front door keeps its time and its memory, and does not contradict the long runs
of docs/scale.md.

Every cell runs in a process of its own, as a user would start it. All times are CPU times, so a
busy machine does no harm. One code is also compared with the paper that introduced it.
"""

import json
import os
import subprocess
import sys

import pytest

import scalerqec
from benchmark import scale
from scalerqec import SD6NoiseModel
from scalerqec.auto import experiment
from scalerqec.QEC import bicycle_code
from scalerqec.rare import monte_carlo

# Seconds to spend, the most memory in MB, and the logical error rate that long runs found.
CELLS = {
    "surface 17, uniform, 0.003": (10, 600, 1.5e-5),
    "surface 25, SI1000, 0.001": (15, 1500, 2.35e-12),
    "[[144,12,12]], SD6, 0.002": (10, 500, 1.6e-5),
    "[[288,12,18]], uniform, 0.005": (15, 700, 1.66e-3),
}


def test_published_failure_rate_of_a_bicycle_code():
    """[[72,12,6]] at p = 0.003: 5.7e-3 failures per round in Figure 2A of arXiv:2308.07915.

    The BP+OSD of this package fails less often than the decoder of the paper (long runs: 0.70 times
    as often), and the automatic schedule 6.6 times as often as the published one.
    """
    code, rates = bicycle_code("[[72,12,6]]"), []
    for schedule in (code.schedule, None):
        circuits = [
            code._replace(schedule=schedule).memory(6, basis, detectors=basis) for basis in "XZ"
        ]
        fails = [
            monte_carlo(experiment(SD6NoiseModel(0.003).apply(circuit)), shots=30_000).ler
            for circuit in circuits
        ]
        rates.append(1 - ((1 - fails[0]) * (1 - fails[1])) ** (1 / 6))
    assert 0.6 < rates[0] / 5.7e-3 < 0.85
    assert 5 < rates[1] / rates[0] < 9


@pytest.mark.parametrize("cell", CELLS)
def test_large_codes(cell, tmp_path):
    seconds, megabytes, known = CELLS[cell]
    file = tmp_path / "result.jsonl"
    # the same one as in this process
    package = os.path.dirname(os.path.dirname(scalerqec.__file__))
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([package, os.environ.get("PYTHONPATH", "")]),
    }
    command = [
        sys.executable,
        scale.__file__,
        str(file),
        f"--cells=={cell}",
        "--runs=auto",
        f"--seconds={seconds}",
    ]
    done = subprocess.run(
        command, env=environment, capture_output=True, text=True, timeout=20 * seconds
    )
    assert done.returncode == 0, done.stderr
    result = json.loads(file.read_text(encoding="utf-8"))
    assert "refused" not in result, result["refused"]
    assert result["set-up"] < 10 and result["seconds"] < 1.1 * seconds + 2
    assert 50 < result["memory"] < megabytes
    [[(_, ler, low, high), *_]] = result["results"].values()
    assert low <= ler <= high
    assert low < 1.3 * known and high > known / 1.3, (ler, low, high)
