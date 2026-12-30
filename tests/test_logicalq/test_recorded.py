"""What people can do without Lean, with the records of the package."""

import os
import subprocess
import sys

import pytest

from scalerqec import SI1000NoiseModel
from scalerqec.language.checked import Checked
from scalerqec.language.lean import Library
from scalerqec.logicalq import Surface, program, recorded
from scalerqec.logicalq._lean import RULES
from scalerqec.logicalq.rounds import SurfaceRound, memory_program

NONE = "there is no record of memory_program(SurfaceRound)(11): run verified/prob/records.py"
FIRST = """
from scalerqec import SI1000NoiseModel, logical_error_rate
from scalerqec.logicalq.rounds import SurfaceRound, bicycle_round

print(SurfaceRound(5).proof.status)
answer = logical_error_rate(SurfaceRound(5).memory(5), noise=SI1000NoiseModel(0.005), seconds=1)
assert 0 < answer.ler < 0.5
print(answer)
print(bicycle_round("[[144,12,12]]").memory(12).circuit(SI1000NoiseModel(0.003)).num_observables)
"""


def test_the_first_try(tmp_path):
    """A new installation: no Lean, no proofs of its own, and none of our variables."""
    new = {k: v for k, v in os.environ.items() if not k.startswith(("SCALERQEC", "FORCE", "NO_"))}
    path = [f for f in new["PATH"].split(os.pathsep) if "elan" not in f.lower()]
    new |= {"PATH": os.pathsep.join(path), "HOME": str(tmp_path), "USERPROFILE": str(tmp_path)}
    new |= {"PYTHONIOENCODING": "utf-8"}
    (tmp_path / "first.py").write_text(FIRST, encoding="utf-8")
    ran = subprocess.run(
        [sys.executable, "first.py"], cwd=tmp_path, env=new, capture_output=True, encoding="utf-8"
    )
    assert ran.returncode == 0, ran.stderr
    assert ran.stdout.startswith("○ proof for d = 5 checked by Lean")
    assert "not proved" not in ran.stdout.lower() and ran.stdout.split()[-1] == "24"


@pytest.fixture
def no_lean(monkeypatch, tmp_path):
    monkeypatch.setenv("SCALERQEC_LEAN", "off")
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))


def test_a_size_without_a_record_names_one_that_has_it(no_lean, monkeypatch):
    assert "memory_program(SurfaceRound)(11)" in RULES.names, NONE
    said = Surface(12).proof.gap or Surface(12).proof.missing
    assert said.endswith(
        "no record that it was checked. The largest one with a record is Surface(11)"
    )
    assert "is not proved: " in (round_ := SurfaceRound(12).proof.missing)
    assert round_.endswith("The largest one with a record is Surface(11)")
    code = memory_program(SurfaceRound)(13, 2).proof.missing
    assert code.startswith("the code Surface(13) is not proved") and code.endswith(" Surface(11)")
    # how to get Lean, if nobody has switched it off
    monkeypatch.delenv("SCALERQEC_LEAN")
    monkeypatch.setattr("scalerqec.language.lean.tool", lambda name: None)
    assert "'scalerqec lean' says how to get it" in Surface(12).proof.missing


def test_a_program_of_somebody_else_with_the_same_name(no_lean):
    text = "def SurfaceRound (d : ℕ) (q : 𝒬^d) : (q : 𝒬^d) ⊨ X(q[0]) ↦ −X(q[0]) ≔ Z(q[0])"
    said = program(text)(3).proof.missing
    assert said.endswith("there is no record that it was checked")


def test_the_table():
    rows = dict(
        line.strip().split("   ", 1)
        for line in recorded().text.splitlines()[2:]
        if "   " in line.strip()
    )
    assert "memory_program(SurfaceRound)(11)" in RULES.names, NONE
    assert rows["Surface(d)"].strip() == "1 to 11"
    assert rows["memory_program(SurfaceRound)(d)"].strip() == "3, 5, 7, 9, 11"
    assert '  bicycle("[[144,12,12]]")' in recorded().text.splitlines()
    assert "Surface(5)" in RULES.names


def test_the_status_says_how_your_own_lean_checks_it(no_lean, monkeypatch):
    """With Lean, a record of the package is used, too. What stands there works from what people have in their hands."""
    surface, one = Surface(3), SurfaceRound(3)
    memory, model = one.memory(5), SI1000NoiseModel(0.001).written
    have = [
        (surface, surface.proof, "proof.check()"),
        (one, one.proof, "proof.check()"),
        (model, model.proof, "proof.check()"),
        (one.repeated, one.repeated, ".check()"),
        (memory.proof, memory.proof, ".check()"),
    ]
    assert all(proof.recorded and proof.answer.good for _, proof, _ in have)
    monkeypatch.setattr(Library, "find", lambda self: "Lean is here")
    checked = []

    def check(self):
        checked.append(self)

    monkeypatch.setattr(Checked, "check", check)
    for owner, proof, words in have:
        assert f"; your own Lean: {words})" in proof.status.text
        for word in words.removesuffix("()").strip(".").split("."):
            owner = getattr(owner, word)
        owner()
        assert checked.pop() is proof
