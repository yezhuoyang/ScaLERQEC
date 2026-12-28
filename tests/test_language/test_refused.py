"""If Lean refuses a proof, then people read that it is refused, and why. They never read that Lean could not check it.

Lean cannot always print a long statement that is not true. This looked as if Lean itself had failed. So here is a long text of
every kind, with a part that is wrong.
"""

import copy
import re

import pytest

from scalerqec import SI1000NoiseModel, decoders
from scalerqec.language.checked import check_all
from scalerqec.language.shown import Text
from scalerqec.logicalq import program
from scalerqec.logicalq.library import Surface

GHZ = """
def Ghz : (q : 𝒬^30) ⊨ 1 ↦ ∏ i ∈ {0..29}, X(q[i]), 1 ↦ Z(q[0])·Z(q[29]) ≔
  q[0] ← |+⟩ ; for i ∈ {1..29} { q[i] ← |0⟩ ; CX(q[i − 1], q[i]) }
"""
WRONG = {
    "program": (
        lambda: program(GHZ),
        {
            "another sign in one line of a proof": (r"⟨0, 0x7f#30", "⟨2, 0x7f#30"),
            "another operator in one line": (r"0xff#30, 0x0#30", "0xfe#30, 0x0#30"),
            "a line that nobody has proved": (r"H_gate .*\n +--.*\n", ""),
        },
    ),
    "code": (
        lambda: Surface(5),
        {
            "a larger distance": (r"(tLeast|distance ≥) 5", r"\1 6"),
            "another check": (r"(?s)(def rows : Rows where.*?)0x21#25", r"\g<1>0x23#25"),
        },
    ),
    "noise": (
        lambda: SI1000NoiseModel(0.001).written,
        {
            "errors that are more likely": (
                r"each ≤ 5·p|\(\.each \(\.mul \(\.num 5 0\)",
                lambda m: m[0].replace("5", "4"),
            ),
        },
    ),
    "decoder": (
        decoders.union_find,
        {
            "another instruction": (r"\.whole\.words = \[12035,", ".whole.words = [12036,"),
            "another program": (r"(?s)(def source : Stmt :=.*?)\(\.num 1\)", r"\1(.num 2)"),
        },
    ),
}

SAID = re.compile(r"Lean (refuses the proof|finds no proof of a promise.* Lean says): Proof\.lean:")


@pytest.mark.parametrize("kind", WRONG)
def test_a_refusal_is_called_a_refusal(kind, monkeypatch, tmp_path):
    make, changes = WRONG[kind]
    rules = make().proof.library
    if isinstance(why := rules.look(), str):
        pytest.skip(why)
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path))
    proofs = {what: copy.copy(make().proof) for what in ("right", *changes)}
    for what, (old, new) in changes.items():
        text, found = re.subn(old, new, proofs[what].lean)
        assert found, what
        proofs[what].lean = Text(text)
    check_all(proofs.values(), again=True)
    assert proofs.pop("right").answer.good
    for what, proof in proofs.items():
        assert proof.answer.ran and not proof.answer.good, (what, proof.answer.text)
        assert SAID.search(proof.status), (what, proof.status)
        assert "could not" not in proof.status and "Error pretty printing" not in proof.status
