"""Everything that ScaLERQEC has a program for has a diagram, and what the diagram says is what the program says."""

import re
import sys
from types import SimpleNamespace
from xml.etree import ElementTree

import numpy as np
import pytest
import stim

import scalerqec
from scalerqec import Decoder, Program, codes, decoders, diagram, dynamic
from scalerqec.claims import memory_rate
from scalerqec.diagrams import shown
from scalerqec.diagrams._model import state
from scalerqec.language.shown import plain
from scalerqec.logicalq import library, noises, program
from scalerqec.logicalq._noise import Noise
from scalerqec.logicalq.rounds import SurfaceRound, memory_program
from scalerqec.QEC import SD6NoiseModel, SI1000NoiseModel, StabCode, SurfaceCode
from tests.test_diagrams.example import Flip, Majority, Rep3, Rep3Memory, Wait

LEAK = """
R 0 1 2
LEAKAGE(0.01) 0 1
TICK
CX 0 2
LEAKAGE_INTERACTION(0.01, 0.01, 0.01, 0.02) 0 2
E(0.01) X0 Z1 Y2
ELSE_CORRELATED_ERROR(0.02) Z0 Z1
HERALDED_ERASE(0.01) 1
HERALD_LEAKAGE_EVENT 2
M(0.01) 0 1 2
DETECTOR rec[-1] rec[-4]
"""


def names(d, kind):
    """What the parts of a diagram are (``is``), or what they touch (``of``)."""
    text = "".join(p.svg + "".join(p.text) for p in d.parts)
    return {x for found in re.findall(rf'data-{kind}="([^"]*)"', text) for x in found.split(";")}


def sound(d):
    """Every drawing is one that a browser can read, has a size, and has no number that is none."""
    assert d.parts
    for p in d.parts:
        ElementTree.fromstring(p.svg)
        assert min(p.size) > 10 and not re.search("nan|inf[^o]|None", p.svg.split("<title>")[0])
    page = d.to_html()
    assert "\x1b" not in page and "\\u001b" not in page  # no colors of a terminal
    return d


NOISES = {k: v for k, v in vars(noises).items() if isinstance(v, Noise)}


@pytest.mark.parametrize("name", library.LIBRARY)
def test_every_code_and_program_of_the_library(name):
    """Those with an open number show some members, and each of them is what it would be alone."""
    of = library.LIBRARY[name]
    d = sound(of.diagram())
    assert bool(of.missing) == bool(d.family)
    if d.family:
        label, member = d.family[-1]
        values = {k: int(v) for k, v in re.findall(r"(\w+) = (\d+)", label)}
        assert [*values] == of.missing and member == of(**values).diagram()


@pytest.mark.parametrize("name", NOISES)
def test_every_noise_model(name):
    sound(NOISES[name].diagram())


@pytest.mark.parametrize("model", [SD6NoiseModel(0.001), SI1000NoiseModel(0.001)])
def test_a_noise_model_without_a_text(model):
    assert "E(" in "".join(names(sound(model.diagram()), "is"))


@pytest.mark.parametrize("of", decoders.ours(), ids=lambda x: x.name)
def test_every_decoder(of):
    """What is proved has the green sign, and what is only checked while it runs does not."""
    d = sound(of.diagram())
    good = state(str(of.proof.status.text)) == "proved"
    (own,) = (p for p in d.parts if p.name == of.name)
    assert ("proved by Lean" in own.svg) == good


def words():
    """A code from checks that somebody has typed."""
    c = StabCode(n=5, k=1, d=3)
    for check in "XZZXI", "IXZZX", "XIXZZ", "ZXIXZ":
        c.add_stab(check)
    return c


def lifted():
    """The same code family as in many papers: a matrix over a group."""
    c, y = codes.semidirect(codes.cyclic(7, "c"), codes.cyclic(3, "y"), 2).generators
    return codes.lifted_product([[1 + c, c + y]], [[y + c**3, 1 + y]])


def grid():
    """The Bacon-Shor code: only pairs are measured."""
    x = [[f"X{3 * r + c}*X{3 * r + c + 1}" for r in range(3)] for c in (0, 1)]
    z = [[f"Z{3 * r + c}*Z{3 * r + 3 + c}" for c in range(3)] for r in (0, 1)]
    return codes.MeasurementCode(x + z)


FAMILIES = {
    "surface": lambda: codes.surface_code(3),
    "toric": lambda: codes.toric_code(4),
    "color": lambda: codes.color_code(5),
    "bicycle": lambda: codes.bicycle_code("[[72,12,6]]"),
    "mitten": lambda: codes.mitten_code("[[150,30,10]]"),
    "lifted": lifted,
    "hypergraph": lambda: codes.hypergraph_product([[1, 1, 0], [0, 1, 1]], [[1, 1, 1]]),
    "old surface": lambda: SurfaceCode(3),
    "typed": words,
    "words": lambda: ["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"],
    "honeycomb": lambda: codes.honeycomb_code(4, 6),
    "honeycomb in the plane": lambda: codes.planar_honeycomb_code(6, 9),
    "pairs": grid,
}


@pytest.mark.parametrize("name", FAMILIES)
def test_codes_from_everywhere(name):
    d = sound(diagram(FAMILIES[name]()))
    assert d.codes and all(p.kind == "code" for p in d.parts)


@pytest.mark.parametrize("how", [{"p": "1/1000"}, {"up_to": "1/200", "at": ["1/1000"]}])
def test_a_rate_that_was_found(how):
    """`memory_rate` finds a theorem. Its diagram has the statement, both ends, the circuit with its noise, the code, the graph, and the decoder."""
    memory = memory_program(SurfaceRound)(3, 2)
    rate = memory_rate(memory, noises.SD6, **how)
    d = sound(diagram(rate))
    kinds = [p.kind for p in d.parts]
    assert kinds[:2] == ["circuit", "ends"] and {"steps", "code", "graph", "decoder"} & {*kinds}
    assert {"main", "Memory", "code q", "graph", "Blossom"} <= {p.name for p in d.parts}
    assert {*d.same.values()} == {f"q[{i}]" for i in range(9)}
    # Lean has not checked this one, so there is no check mark
    text = d.parts[0].svg + d.parts[1].svg
    assert d.status.startswith("✗ NOT PROVED") and "proved by Lean" not in text
    assert 'r="7.5"' not in text and "What Memory_3_2 says" in text
    # a click on a star asks the decoder
    assert d.play["errors"] and set(d.play["answers"].values()) <= {0, 1}


def test_a_theorem_has_all_layers_and_they_know_each_other():
    d = sound(Rep3Memory.diagram())
    assert [p.kind for p in d.parts][:4] == ["circuit", "ends", "code", "graph"]
    assert {"q[0]", "d[1]", "Z̄(q)", "c"} <= names(d, "is")
    # what a part touches is somewhere, or it is the line of a program
    assert not {
        x for x in names(d, "of") - names(d, "is") if re.fullmatch(r"[a-zA-Z]\w*\[\d+\]", x)
    }
    # the decoder says what it says, for every set of errors
    play = d.play
    single = {e["name"]: e["d"] for e in play["errors"]}
    assert single == {"X(q[0])": [0], "X(q[1])": [0, 1], "X(q[2])": [1]}
    assert play["answers"] == {"": 0, "0": 1, "0,1": 0, "1": 0}


def test_an_unproved_program_is_not_called_proved():
    text = "def Twice (q : 𝒬) : (q : 𝒬) ⊨ {} ≔ X(q) ; return q"
    good, bad = program(text.format("Z(q) ↦ −Z(q)")), program(text.format("Z(q) ↦ Z(q)"))
    assert "proved by Lean" not in bad.diagram().parts[0].svg
    assert (
        state(str(good.proof.status.text)) != "proved"
        or "proved by Lean" in good.diagram().parts[0].svg
    )
    assert [
        state(x) for x in ("", "✗ NOT PROVED: a gap", "○ checked in every shot", "✓ proof")
    ] == [
        "open",
        "open",
        "checked",
        "proved",
    ]


def test_blocks_of_a_code():
    p = Program()
    a, b = p.block(codes.surface_code(3)), p.block(codes.surface_code(3))
    p.idle(1)
    p.cx(a, b)
    p.idle(1)
    d = sound(p.diagram())
    (code,) = (x for x in d.parts if x.kind == "code")  # one drawing for both blocks
    assert "q0, q1" in code.title


@dynamic
def ready(m, times=2):
    m("R 0 1 2\nH 0\nCX 0 1 1 2")
    while m("M 2"):
        m("H 0")
    for _ in range(times):
        if m("M(0.1) 1"):
            m.x(0)


def test_a_program_with_decisions():
    d = sound(ready.diagram())
    assert "while" in d.parts[0].svg and "if" in d.parts[0].svg
    assert "<iframe" in ready._repr_html_() and "0 times" not in d.to_html()


def test_leakage_and_errors_that_belong_together():
    d = sound(diagram(LEAK))
    assert d.parts[0].svg.count(" star") >= 6 and d.parts[0].cards


def test_a_decoder_from_outside_answers():
    """BP+OSD answers for the clicks, and nothing on the page is called proved."""
    c = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=2, before_round_data_depolarization=0.01
    )
    d = sound(Decoder(c, "bposd").diagram())
    assert d.play["answers"] and "proved by Lean" not in d.to_html()
    one = Decoder(c, "bposd")
    shots = np.zeros((len(d.play["answers"]), c.num_detectors), bool)
    for row, name in zip(shots, d.play["answers"]):
        row[[int(x) for x in name.split(",") if x]] = True
    said = one(np.packbits(shots, axis=1, bitorder="little"))
    assert [int(x) for x in np.asarray(said).reshape(len(shots), -1)[:, 0] & 1] == [
        *d.play["answers"].values()
    ]


def test_what_a_notebook_shows(monkeypatch):
    """The diagram, and the text below. A name of something large is not drawn without being asked."""
    for of in Rep3, Wait, Flip, Majority, Rep3Memory, codes.surface_code(3), SurfaceCode(3):
        assert "<iframe" in of._repr_html_()
    assert "As a text" in Wait._repr_html_()
    assert (
        shown(library.LIBRARY["Surface"](21)) == "" and codes.surface_code(21)._repr_html_() is None
    )
    monkeypatch.setattr(
        sys, "stdout", SimpleNamespace(isatty=lambda: True, write=print, flush=print)
    )
    monkeypatch.setenv("FORCE_COLOR", "1")
    assert "\x1b" in str(Wait) and "\x1b" not in Wait.diagram().to_html()
    with plain():
        assert "\x1b" not in str(Wait)


def test_what_can_be_saved(tmp_path):
    d = Wait.diagram()
    for name in "a.html", "a.svg", "a.json":
        assert d.save(tmp_path / name).stat().st_size > 1000
    ElementTree.parse(tmp_path / "a.svg")
    with pytest.raises(ValueError, match=r"\.svg"):
        d.save(tmp_path / "a.png")
    assert "Diagram of Wait" in repr(d) and scalerqec.Diagram is type(d)


def test_what_has_no_diagram():
    with pytest.raises(TypeError, match="no diagram of int"):
        diagram(3)
    with pytest.raises(TypeError, match="has arguments"):
        diagram(Wait, 3)
    with pytest.raises(TypeError, match="a decoder is asked about"):
        diagram(Wait, decoder="bposd")
    with pytest.raises(TypeError, match="noise goes on an experiment"):
        diagram(Wait, noise=noises.SD6(p=0.01))


def test_noise_goes_on_every_text():
    noise = noises.SD6(p=0.01)
    plain, deciding = "R 0\nTICK\nM 0\n", "R 0\nTICK\nM 0\nIF rec[-1] {\n    X 0\n}\n"
    for text in plain, stim.Circuit(plain), deciding:
        assert "0.01" in diagram(text, noise=noise).to_svg()
        assert "0.01" not in diagram(text).to_svg()


def test_a_code_without_a_name_is_called_by_its_numbers():
    assert diagram(["XZZXI", "IXZZX", "XIXZZ", "ZXIXZ"]).title == "⟦5, 1⟧"
    assert diagram(codes.bicycle_code("[[72,12,6]]")).parts[0].title == "⟦72, 12⟧"
