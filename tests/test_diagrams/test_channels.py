"""The small tables that say what an error does: every kind of noise that a circuit can have."""

import re

import numpy as np
import pytest

from scalerqec import diagram
from scalerqec.diagrams import _channels as channels
from scalerqec.inputs import experiment
from scalerqec.leakage import repump

CIRCUIT = """
R 0 1 2 3 4
REPEAT 2 {
    LEAKAGE(0.002) 0 1 2
    TICK
    CX 0 3 1 4
    LEAKAGE_INTERACTION(0.1, 0.1, 0.1, 0.05) 0 3 1 4
    TICK
    CX 1 3 2 4
    TICK
    LEVEL_TRANSITION[repump] 0 1 2
    MR(0.01) 3 4
}
M 0 1 2
DETECTOR rec[-1] rec[-2] rec[-4]
DETECTOR rec[-2] rec[-3] rec[-5]
OBSERVABLE_INCLUDE(0) rec[-1]
"""

REPUMP = {"repump": repump(0.78, 0.1)}
ONE = {
    "X_ERROR(0.1)": {"X": 0.1},
    "Y_ERROR(0.1)": {"Y": 0.1},
    "Z_ERROR(0.1)": {"Z": 0.1},
    "DEPOLARIZE1(0.03)": {"X": 0.01, "Y": 0.01, "Z": 0.01},
    "PAULI_CHANNEL_1(0.1, 0.2, 0.3)": {"X": 0.1, "Y": 0.2, "Z": 0.3},
    "HERALDED_ERASE(0.04)": dict.fromkeys("IXYZ", 0.01),
    "HERALDED_PAULI_CHANNEL_1(0.1, 0.2, 0.3, 0.05)": {"I": 0.1, "X": 0.2, "Y": 0.3, "Z": 0.05},
    "M(0.01)": {"flip": 0.01},
    "MR(0.01)": {"flip": 0.01},
}


class Never:
    """A decoder that was built elsewhere, and never changes the result."""

    def decode_batch(self, shots, **_):
        return np.zeros((len(shots), 1), dtype=np.uint8)


def table(of):
    """The numbers of a channel, by row and column."""
    return {
        (row + column).strip(): float(str(x))
        for row, xs in zip(of.rows, of.chances, strict=True)
        for column, x in zip(of.columns, xs, strict=True)
        if x is not None
    }


def called(text):
    """The channel of ``DEPOLARIZE1(0.03)``."""
    name, _, rest = text.partition("(")
    return channels.channel(name, [float(x) for x in rest.rstrip(")").split(",") if x])


@pytest.mark.parametrize("text", ONE)
def test_one_qubit(text):
    of = called(text)
    assert table(of) == pytest.approx(ONE[text]) and of.says and of.name == text
    assert text in str(diagram(f"R 0\n{text} 0\nM 0").to_dict())


def test_pairs():
    each = [i / 1000 for i in range(1, 16)]
    of = channels.channel("PAULI_CHANNEL_2", each)
    # in the order of Stim: IX, IY, IZ, XI, …
    assert table(of) == pytest.approx(
        dict(zip([a + b for a in "IXYZ" for b in "IXYZ"][1:], each, strict=True))
    )
    even = table(called("DEPOLARIZE2(0.015)"))
    assert len(even) == 15 and set(even.values()) == {0.001}


@pytest.mark.parametrize("name", ["E", "ELSE_CORRELATED_ERROR", "CORRELATED_ERROR"])
def test_correlated(name):
    of = channels.channel(name, [0.1])
    assert "correlated" in of.says and not of.rows


def test_leaks():
    assert table(called("LEAKAGE(0.002)")) == {"0L": 0.002, "1L": 0.002}
    partner = table(called("LEAKAGE_INTERACTION(0.1, 0.2, 0.3, 0.05)"))
    assert [*partner.values()] == [0.1, 0.2, 0.3, 0.05]


def test_jumps_between_levels():
    of = channels.channel("LEVEL_TRANSITION", (), "repump", matrix=repump(0.78, 0.1))
    assert of.rows == of.columns == ("0", "1", "L₀", "L₁")  # nothing is lost
    assert table(of) == {"L₀0": 0.78, "L₀1": 0.1, "L₁0": 0.78, "L₁1": 0.1}
    lost = np.zeros((5, 5))
    lost[4, 0] = 0.01
    assert table(channels.channel("LEVEL_TRANSITION", (), matrix=lost)) == {"0lost": 0.01}
    assert not channels.channel("LEVEL_TRANSITION", (), "repump").rows


def test_an_experiment_with_leakage_shows_its_jumps():
    of = diagram(experiment(CIRCUIT, transitions=REPUMP))
    assert "0.78" in of.parts[0].cards and "LEVEL_TRANSITION[repump]" in of.parts[0].cards
    assert "0.78" not in diagram(CIRCUIT).parts[0].cards


def test_the_numbers_of_the_results_after_a_loop():
    """They are those of Stim: the loop has 2 results in each of its 2 turns."""
    svg = diagram(CIRCUIT).parts[0].svg
    assert "m[0] in the first turn of the loop, then m[2]" in svg
    assert re.findall(r">(m\[\d\])<", svg) == [f"m[{i}]" for i in (0, 1, 4, 5, 6)]
    inner = "R 0\nREPEAT 3 {\nREPEAT 2 {\nM 0\n}\nM 0\n}\nIF rec[-2] {\nX 0\n}\nM 0"
    svg = diagram(inner).parts[0].svg
    assert re.findall(r">(m\[\d\])<", svg) == [
        "m[7]",
        "m[0]",
        "m[2]",
        "m[9]",
    ]  # the first one is what IF reads


def test_the_graph_with_leaks_as_errors():
    """A leak looks to the decoder like a random error. The graph is the one that the decoder was made from, and a click on a leak says so."""
    text = CIRCUIT.replace("MR(0.01) 3 4", "MR(0.01) 3 4\nDETECTOR rec[-2]\nDETECTOR rec[-1]")
    of = diagram(experiment(text, transitions=REPUMP))
    assert [x.kind for x in of.parts][1:] == ["graph"] and of.play["errors"]
    assert len(of.play["detectors"]) == 6 and of.play["decoder"] == "BP+OSD"
    leak = "a leak, for the decoder X(1) in turn 2"
    assert {e["on"] for e in of.play["errors"] if e["name"] == leak} == {
        "1.0:1"
    }  # not the pulse, which only brings qubits back
    alone = diagram(experiment(CIRCUIT, decoder=Never(), transitions=REPUMP))
    assert "answers" in alone.play and not any(alone.play["answers"].values())
