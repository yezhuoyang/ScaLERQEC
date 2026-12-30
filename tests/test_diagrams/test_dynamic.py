"""The diagrams of programs that decide while they run: written as Python functions, and random ones."""

import re
from contextlib import nullcontext
from html import unescape
from itertools import product

import pytest
import stim

from scalerqec import diagram, dynamic
from scalerqec.inputs import experiment
from scalerqec.logicalq import noise, noises
from tests.test_diagrams.test_kinds import names, sound
from tests.test_feedback import decoded, five, programs, texts

CHECKS = ["CX 0 5 1 5", "CX 1 5 2 5", "CX 2 5 3 5"]
TABLE = {(0, 0): (0, 0, 0), (0, 1): (0, 0, 1), (1, 0): (1, 0, 0), (1, 1): (0, 1, 0)}
ROUND = "R 3 4 5\nTICK\nCX 0 3 1 4\nTICK\nCX 1 3 2 4 0 5\nTICK\nM 3 4 5"


@dynamic(most=20)
def cat(c):
    """A cat state, prepared again until its check passes."""
    bad = True
    while bad:
        c("R 0 1 2 3 4\nH 0\nCX 0 1 1 2 2 3 0 4 3 4")
        bad = c("M 4")
        c.count("tries")
    for q in range(4):
        c(f"M {q}")


@dynamic
def measured(c, n):
    return [c(f"R 5\n{x}\nM 5") for x in CHECKS[:n]]


@dynamic
def repaired(c):
    c("R 0 1 2")
    for _ in range(3):
        s = measured(c, 2)
        if s[0] | s[1]:
            again = measured(c, 2)
            c.x(range(3), when=c.compute(TABLE, *again))
            break
        else:
            c("I 0")
            continue
    else:
        c("Z 1")
    c.observable(0, c("M 0"))


@dynamic
def zero(c):
    """A logical 0 of the repetition code, by a measurement and a gate that depends on it."""
    c("RX 0 1 2")
    for _ in range(3):
        *checks, z = c(ROUND)
        c.syndrome(*checks, z)
    if c.decode(z):
        c("X 0 1 2")
    c.discard(when=z ^ checks[0])
    a, b, d = c("M 0 1 2")
    c.detector(a ^ b)
    c.syndrome(a, b, d)
    c.observable(0, a)


@dynamic
def odd_turns(c):
    """Each turn of the loop does something else, and the results have no names."""
    with nullcontext():
        for q in range(5):
            c("H 0\n" * (q + 1))
    if c("M 0"):
        return
    kept = {}
    kept["a"] = c("M 1")
    try:
        c.x(1, when=kept["a"])
    finally:
        c("REPEAT 3 {\n    M 2\n}")
    match c("M 3") ^ kept["a"]:
        case _:
            c("R 3")


def drawn(of, *args, **options):
    """The diagram, all its words, and the text beside it."""
    d = sound(diagram(of, *args, **options))
    words = "\n".join("".join(re.findall(r">([^<>]*)<", p.svg)) for p in d.parts)
    return d, unescape(words)


def test_until_a_check_passes():
    d, words = drawn(cat)
    assert "at most 20 times" in words and "for q in range(4)" in words and "tries" in words
    assert "bad" in names(d, "is") | names(d, "of")


def test_a_program_that_calls_another_one():
    d, words = drawn(repaired)
    assert [p.name for p in d.parts] == ["repaired", "measured"] and d.parts[1].folded
    assert 'data-opens="measured"' in d.parts[0].svg
    assert "leave the loop" in words and "s[0]" in words and "again[1]" in words


def test_a_program_with_a_decoder():
    d, words = drawn(zero)
    assert "syndrome" in words.lower() and "DISCARD" in words
    assert {"z", "checks[0]", "checks[1]"} <= {
        x.partition(":")[0] for x in names(d, "is") | names(d, "of")
    }


def test_turns_that_differ():
    _, words = drawn(odd_turns)
    assert "turn 2" in words and "more turn" in words and "kept['a']" in words


@pytest.mark.parametrize("of", [cat, repaired, zero, odd_turns], ids=lambda x: x.__name__)
def test_with_noise(of):
    d, _ = drawn(of, noise=noises.SD6(p=0.001))
    assert any(x.startswith("E(") for x in names(d, "is"))


def test_probabilities_that_are_one_together():
    """Stim writes 1/15 with six digits, and does not read fifteen of them again."""
    own = [["", *(f"{x}({q})" for x in "XYZ")] for q in "ab"]
    pairs = ["·".join(filter(None, x)) for x in product(*own)][1:]
    text = "\n".join(["R 0 1", "CX 0 1", "s = M 1", "IF s {", "  X 0", "}", "M 0"])
    rule = "{" + ", ".join(f"{x} : 1/15" for x in pairs) + "}"
    strong = noise(
        f"noise Strong ≔ gate₂(a, b) ↦ {rule} after ; measure ↦ nothing ; reset ↦ nothing"
    )
    d, _ = drawn(dynamic(text), noise=strong())
    assert any(x.startswith("E(") for x in names(d, "is"))


def test_the_flagged_five_qubit_code():
    """Its next steps depend on the flags, and its programs call each other."""
    d, _ = drawn(five.memory(2))
    assert {"five_qubit_memory", "correct"} <= {p.name for p in d.parts}
    assert 'data-opens="correct"' in d.parts[0].svg


@pytest.mark.parametrize("seed", range(16))
def test_random_programs(seed):
    drawn(programs.program(seed))


@pytest.mark.parametrize("seed", range(16))
def test_random_texts(seed):
    drawn(dynamic(texts.written(seed), functions=texts.FUNCTIONS))


@pytest.mark.parametrize("seed", range(8))
def test_random_memories(seed):
    found = decoded.random_memory(seed)
    drawn(found[0] if isinstance(found, tuple) else found)


def test_an_experiment_shows_what_it_samples():
    """A program with its noise, a circuit with its graph, or only the model of the errors."""
    of = diagram(experiment(repaired, noise=noises.SD6(p=0.001)))
    assert of.to_svg() == diagram(repaired, noise=noises.SD6(p=0.001)).to_svg()
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=2, before_round_data_depolarization=0.01
    )
    of = diagram(experiment(circuit))
    assert [x.kind for x in of.parts] == ["circuit", "graph"] and of.play["errors"]
    alone = diagram(experiment(circuit.detector_error_model()))
    assert alone.play["detectors"] == of.play["detectors"]
