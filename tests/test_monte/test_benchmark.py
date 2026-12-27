"""The benchmarks of speed must keep running. Their numbers are not judged here."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

BENCHMARK = Path(__file__).parents[2] / "benchmark"
SCRIPT = BENCHMARK / "sampling_vs_stim.py"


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


def test_the_comparison_with_sinter_runs(tmp_path):
    """On a copy, because it writes its numbers beside itself, and its pictures into docs/images."""
    (tmp_path / "benchmark").mkdir()
    (tmp_path / "docs").mkdir()
    for name in "sampling_vs_stim.py", "against_sinter.py":
        shutil.copy(BENCHMARK / name, tmp_path / "benchmark")
    script = tmp_path / "benchmark" / "against_sinter.py"
    run = subprocess.run(
        [sys.executable, script, "measure", "--distances", "3", "5", "--seconds", "0.1"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
    )
    assert run.returncode == 0, run.stderr
    rows = json.loads(script.with_suffix(".json").read_text(encoding="utf-8"))
    assert [row["d"] for row in rows] == [3, 5]
    for row in rows:
        assert set(row["draw"]) == {"us", "stim"} and min(row["draw"].values()) > 0
        assert all(row["count"][f"{who} {n}"][0] > 0 for who in ("us", "sinter") for n in (1, 4))
        assert row["counting"] > 0
    pictures = {path.name for path in (tmp_path / "docs" / "images").iterdir()}
    assert pictures == {
        f"{n}-{m}.svg" for n in ("speed", "against_sinter") for m in ("light", "dark")
    }
