"""The sampling benchmark must keep running.

It takes a few seconds with --quick; its numbers are not judged here.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "benchmark" / "sampling_vs_stim.py"


@pytest.mark.skipif((os.cpu_count() or 1) < 2, reason="needs two processors")
def test_the_sampling_benchmark_runs(tmp_path):
    out = tmp_path / "numbers.json"
    run = subprocess.run(
        [sys.executable, SCRIPT, "--quick", "--json", out],
        capture_output=True,
        text=True,
        timeout=120,
        cwd=tmp_path,
    )
    assert run.returncode == 0, run.stderr
    assert "build: " in run.stdout and "| surface d=3 p=0.001 " in run.stdout
    results = json.loads(out.read_text())["shots per second"]
    assert [r["circuit"] for r in results] == ["surface d=3 p=0.001", "color d=3 p=0.001"]
    for r in results:
        for column in "small", "large", "processes":
            assert set(r[column]) == {"ScaLERQEC", "Stim (PyPI)"} and min(r[column].values()) > 0
        assert r["threads"]["ScaLERQEC"] > 0
