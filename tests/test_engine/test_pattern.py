"""The samplers return, bit for bit, what the theorems in verified/prob say, as functions of the
words of the random generator.

The theorems assume that sampler.cpp arranges its tables and its calls of the kernels as Code.lean,
Window.lean and EventSampler.lean describe. verified/prob/pattern.py evaluates their functions in
Python, and evaluate.py lets Lean do it. epsilon.py computes the error bound. The last two tests
compare verified/README.md with what is computed and what is proved.
"""

import pathlib
import re
import shutil
import sys

import pytest
import stim

from scalerqec import _engine

VERIFIED = pathlib.Path(__file__).resolve().parents[2] / "verified"
README = (VERIFIED / "README.md").read_text(encoding="utf-8")
sys.path.insert(0, str(VERIFIED / "prob"))
import epsilon  # noqa: E402
import evaluate  # noqa: E402
import pattern  # noqa: E402

LIBRARY = VERIFIED / "prob" / ".lake" / "build" / "lib" / "lean" / "ScalerProb" / "Engine.olean"


@pytest.mark.parametrize("name", pattern.TABLES)
def test_tables(name):
    table = pattern.random_table(**pattern.TABLES[name])
    pattern.check(table)
    pattern.check_events(table)


@pytest.mark.parametrize(
    "rounds, noise",
    [(2, ""), (60, ""), (2, "HERALDED_ERASE(0.01) 0 1 2\nX_ERROR(0.9) 3\nDEPOLARIZE1(0.75) 4\n")],
)
def test_circuits(rounds, noise):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=3,
        rounds=rounds,
        after_clifford_depolarization=0.01,
    )
    table = _engine.compile_circuit(noise + str(circuit))
    pattern.check(table)
    pattern.check_events(table)


@pytest.mark.skipif(
    not (shutil.which("lake") and LIBRARY.exists()),
    reason="needs Lean, and `lake build` in verified/prob",
)
def test_lean_computes_the_same_shots(capsys):
    """Not a copy, but the functions in the theorems."""
    evaluate.main()
    assert capsys.readouterr().out.count("equal") == len(evaluate.TABLES) + 6


def test_the_error_bound_in_the_readme(capsys):
    row = next(
        line
        for line in README.splitlines()
        if line.startswith("| rotated surface code, d = 5, 5 rounds |")
    )
    shots, chunk, run, column = (number.strip() for number in row.strip("|").split("|")[1:])
    epsilon.main(epsilon.example())
    out = capsys.readouterr().out.replace("e+", "e")
    assert f"{shots} shots per chunk" in out and f"epsilon = {chunk} per chunk" in out
    assert (
        f"up to {run} shots, by the bound for whole runs" in out
        and f"relative error of\n  {column}," in out
    )


def test_the_theorems_in_the_readme_are_audited():
    """`#audit` is an error in Lean if a theorem does not exist, or if it needs more than the three
    standard axioms.
    """
    audits = "".join(f.read_text(encoding="utf-8") for f in VERIFIED.glob("*/Scaler*/Audit*.lean"))
    audited = " ".join(re.findall(r"^#audit (.*(?:\n  .*)*)", audits, re.MULTILINE)).split()
    rows = [line.split(" | ") for line in README.splitlines()]
    names = re.findall(r"`([\w.]+)`", " ".join(row[2] for row in rows if len(row) == 4))
    assert len(names) > 50
    assert [n for n in names if not any(f".{a}".endswith(f".{n}") for a in audited)] == []
