"""Colors are only for people: with them, every text, every proof for Lean and every status is the same."""

import re
from pathlib import Path

import pytest

from scalerqec import SI1000NoiseModel, Test, decoders, logical_error_rate, theorem
from scalerqec.logicalq import Surface, code, noise, program
from scalerqec.logicalq.rounds import SurfaceRound

PAGE = Path(__file__).parents[1] / "docs/claims.md"
THREE, FIVE = re.findall(r'theorem\("""\n(.*?)"""\)', PAGE.read_text(encoding="utf-8"), re.DOTALL)
PARTS = re.split(r"\n\n(?=def|noise|--|theorem)", THREE)
"""The code, the program, the noise model, the decoder and the theorem."""


def of_program():
    return program("\n".join(PARTS[:2]))


def of_decoder():
    return theorem(THREE).decoder  # also what it is in a theorem


MADE = {
    "code": lambda: code(PARTS[0]),
    "program": of_program,
    "noise": lambda: noise(PARTS[2]),
    "decoder": of_decoder,
    "three": lambda: theorem(THREE),
    "five": lambda: theorem(FIVE),
    "surface": lambda: Surface(3),
    "round": lambda: SurfaceRound(3),
    "matching": decoders.matching,
}
SAID = ("text", "brief", "spec", "program", "review", "python", "table", "derived", "source")


def everything(make):
    """All texts of an object that is made now, and of its proof."""
    made, found = make(), {}
    for name, of in {"": made, "proof ": made.proof}.items():
        for said in (*SAID, "status", "lean", "gap"):
            if (value := getattr(of, said, None)) is not None and not callable(value):
                found[name + said] = getattr(value, "text", value)
        found[f"{name}print"] = re.sub(r"\x1b\[[0-9;]*m", "", str(of))
    if hasattr(made, "measured"):
        found["measured"] = str(logical_error_rate(made, p=0.1, seed=1))
    return found


@pytest.mark.parametrize("name", MADE)
def test_colors_change_no_text(name, monkeypatch):
    monkeypatch.setenv("NO_COLOR", "1")
    plain = everything(MADE[name])
    monkeypatch.delenv("NO_COLOR")
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert "\x1b" in str(MADE[name]().proof)
    colored = everything(MADE[name])
    assert plain["proof lean"] and plain["proof status"]
    for said, value in plain.items():
        assert colored[said] == value, said
        assert "\x1b" not in str(value), said


def test_colors_change_no_claim(monkeypatch):
    texts = []
    for name in ("NO_COLOR", "FORCE_COLOR"):
        with monkeypatch.context() as patch:
            patch.setenv(name, "1")
            claim = Test("Memory", SurfaceRound(3).trial(2), SI1000NoiseModel(0.001))
            texts.append(claim.text + claim.review.text)
    assert texts[0] == texts[1] and "\x1b" not in texts[1]
