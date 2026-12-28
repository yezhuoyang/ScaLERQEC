"""Random lines with and without a meaning: what Stim refuses is refused everywhere in a program, too."""

import random
import re
from collections import Counter

import pytest
import stim

from scalerqec.feedback import dynamic
from scalerqec.feedback.exact import Walk
from scalerqec.feedback.reading import Reading
from scalerqec.language import LanguageError

BITS = {"a": "rec[-5]", "b": "rec[-4]", "s[0]": "rec[-3]"}
START = "a, b = M 0 1\ns[0] = M 2\nM 10 11\n"  # rec[-1] and rec[-2] have no name
PLACES = {
    "alone": "{}",
    "after an IF": "IF b {{\n}}\n{}",
    "in an IF": "IF b {{\n{}\n}}",
    "after a line with an older bit": "IF b {{\n}}\nCX a 5\n{}",
    "in a REPEAT": "REPEAT 2 {{\n{}\n}}",
    "in a REPEAT with a decision": "REPEAT 2 {{\nIF b {{\n}}\n{}\n}}",
    "in a WHILE": "LET w = 1\nWHILE w MAX 2 {{\nLET w = 0\n{}\n}}",
}
GATES = {n: g for n, g in stim.gate_data().items() if n != "REPEAT"}
CONTROLLED = ["CX", "CY", "CZ", "XCZ", "YCZ", "CNOT", "ZCX", "ZCY", "ZCZ"]
# what such a program does not have, although Stim does
MISSING = re.compile(
    "cannot have sweep bits|an observable consists of results|number of an observable is 0 to 63|"
    "ELSE_CORRELATED_ERROR must come right after|there are not so many results before it"
)


def line(r):
    """One line. About every third one has no meaning."""

    def bit():
        return r.choice([*BITS, "rec[-1]", "rec[-2]"])

    name = r.choice([*GATES, *CONTROLLED * 4])
    counts = stim.gate_data(name).num_parens_arguments_range
    qubits = r.sample(range(3, 9), 4)
    if name in CONTROLLED and r.random() < 0.8:
        targets = [bit(), qubits[0]]
        if name in ("XCZ", "YCZ"):
            targets.reverse()
        targets += r.choice([[], [], qubits[1:3]])
    elif name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
        targets = [bit() for _ in range(r.randint(0, 3))]
    elif name in ("TICK", "SHIFT_COORDS"):
        targets = []
    elif name == "MPAD":
        targets = r.choices((0, 1), k=2)
    elif name in ("MPP", "SPP", "SPP_DAG"):
        targets = [f"X{qubits[0]}*{r.choice('XYZ')}{qubits[1]}", f"!Z{qubits[2]}"]
    elif name in ("E", "ELSE_CORRELATED_ERROR"):
        targets = [f"{r.choice('XYZ')}{q}" for q in qubits[:2]]
    else:
        targets = qubits[: r.choice((2, 4))]
    some = r.choice([min(counts), 1 if 1 in counts else min(counts)])
    arguments = [r.choice([0, 0.01, 0.05]) for _ in range(some)]
    if name == "OBSERVABLE_INCLUDE":
        arguments = [r.choice([0, 1, 1, 64])]
    for _ in range(r.choice([0, 1, 1, 2])):  # mistakes, or changes that are none
        match r.randrange(8):
            case 0 if targets:  # another kind of target
                other = [bit(), bit(), f"!{bit()}", 4, "!4", "X4", "!Y4", "Z4*X5", "*", "sweep[0]"]
                other += ["c", "rec[-9]", "rec[0]", "-1", "4.5", str(2**24), "$a", "1a"]
                targets[r.randrange(len(targets))] = r.choice(other)
            case 1 if targets:
                targets.pop(r.randrange(len(targets)))
            case 2 if targets:
                targets.insert(r.randrange(len(targets)), r.choice(targets))
            case 3 | 4 if len(targets) > 1:  # the wrong side
                targets[:2] = targets[1::-1]
            case 5:  # numbers that are no probabilities, or too many of them
                size = r.choice([0, 1, 1, 2, some])
                arguments = [r.choice([-0.1, 0.3, 0.6, 1, 1.5, 2]) for _ in range(size)]
            case 6:
                arguments = arguments[:-1]
            case 7:
                name = r.choice([*GATES, "FOO", "REPEAT"])
    given = f"({', '.join(map(str, arguments))})" if arguments else ""
    return f"{name}{r.choice(['', '', '', '[tag]'])}{given} {' '.join(map(str, targets))}".strip()


def stim_says(text):
    """Why Stim refuses it, if it does so. It says some things only when the circuit runs."""
    for name, record in BITS.items():
        text = re.sub(rf"(?<![\w]){re.escape(name)}(?![\w\[])", record, text)
    try:
        circuit = stim.Circuit(f"M 0 1 2 10 11\n{text}")
        stim.TableauSimulator().do(circuit)
    except (ValueError, IndexError) as error:
        return str(error).partition("\n")[0]
    return None


def we_say(text):
    """The error for a program, or None."""
    try:
        Walk(Reading(dynamic(text)))
    except ValueError as error:
        return error
    return None


def compared(seeds):
    """Random lines in all places: the line, the place, what Stim says, and what we say."""
    for seed in seeds:
        text = line(random.Random(seed))
        theirs = stim_says(text)
        for name, place in PLACES.items():
            if name == "in a WHILE" and "rec[" in text:
                continue  # rec cannot look out of it
            yield text, name, theirs, we_say(START + place.format(text))


@pytest.mark.parametrize("first", range(0, 600, 200))
def test_what_stim_refuses_is_refused_everywhere(first):
    count = Counter()
    for text, place, theirs, ours in compared(range(first, first + 200)):
        if theirs:
            assert isinstance(ours, LanguageError), f"{text} {place}: Stim says {theirs}"
        elif ours:
            assert MISSING.search(str(ours)), f"{text} {place}: {ours}"
        count[bool(theirs), bool(ours)] += 1
    assert count[True, True] > 250 and count[False, False] > 500


@pytest.mark.parametrize("place", PLACES)
def test_a_bit_can_only_be_the_control(place):
    for wrong, bit in {
        "CX 1 a": "a",
        "CY 1 a": "a",
        "CNOT 3 4 1 s[0]": "s[0]",
        "XCZ a 1": "a",
        "YCZ b 1": "b",
        "CX a b": "b",
        "XCZ a b": "a",
    }.items():
        text = START + PLACES[place].format(wrong)
        error = str(we_say(text))
        there = next(i for i, x in enumerate(text.split("\n"), 1) if x == wrong)
        assert error.startswith(f"line {there}, column "), error
        assert f"would change the bit {bit}: a bit can only control a gate" in error
    for right in ("CX a 1", "CY 3 4 a 1", "XCZ 1 a", "YCZ 1 a", "CZ 1 a a 1", "CZ a b", "ZCX a 1"):
        assert stim_says(right) is None
        assert we_say(START + PLACES[place].format(right)) is None, right
