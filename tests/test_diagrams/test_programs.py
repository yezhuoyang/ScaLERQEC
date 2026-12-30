"""Programs in LogicalQ that decide while they run, discard shots, and call other programs or themselves."""

import pytest

from scalerqec import diagram
from scalerqec.diagrams import _logicalq
from scalerqec.diagrams._model import Frame, Op
from scalerqec.logicalq import program
from tests.test_logicalq.examples import RIGHT, TRY


def picture(text, *numbers):
    of = program(text)
    return _logicalq.picture(of(*numbers) if numbers else of)


def walk(items, inside=()):
    """Each step, and the labels of the boxes around it."""
    for x in items:
        if isinstance(x, Frame):
            yield from walk(x.items, (*inside, x.label))
        elif isinstance(x, Op):
            yield x, inside


def results(x):
    """The names that a step writes."""
    return [mark.text for mark in x.marks if mark.sign == "bit"]


@pytest.mark.parametrize("name", RIGHT)
def test_every_program_has_a_picture(name):
    of = diagram(program(RIGHT[name]))
    first = of.family[0][1] if of.family else of
    assert "at the end, not proved" in first.parts[0].svg and first.play is None


def test_a_program_without_a_specification():
    assert "at the end" not in diagram(program("def T (a : 𝒬) : (a : 𝒬) ≔ H(a)")).parts[0].svg


def test_a_result_without_a_name_has_none():
    """In the other branch the result with the same number is r."""
    steps = [*walk(picture(RIGHT["different numbers of results"]).items)]
    found = [(results(x), inside) for x, inside in steps if x.kind == "measure"]
    assert found == [
        (["x"], ()),
        ([], ("if x",)),
        ([], ("if x",)),
        (["r"], ("if x",)),
        (["r"], ("else",)),
    ]


def test_discarded_shots():
    steps = [*walk(picture(RIGHT["discarded shots"]).items)]
    assert [inside for x, inside in steps if x.kind == "stop"] == [("if x",), ("if z",)]


def test_a_program_that_calls_itself():
    """Each call stands in a box, and what depends on a result inside has a dot on it."""
    steps = [*walk(picture(TRY, 2).items)]
    assert [inside for _, inside in steps][:3] == [(), (), ("if m", "Try(a, b, 1)")]
    ((last, _),) = [(x, i) for x, i in steps if x.kind == "stop"]
    assert [mark.wire for mark in last.marks if mark.sign == "dot"] == ["Try.m"]
    assert len(steps) == 5  # two measurements in each of two calls


def test_commands_of_a_condition_with_both_sides():
    """A decision inside a program that is called: its commands stand in one line, each with a dot."""
    text = """def Turn (a : 𝒬) : (a : 𝒬) ≔ m ← M(Z(a)) ; if m { X(a) } else { H(a) }
def T (a : 𝒬) : (a : 𝒬) ≔ a ← Turn(a)"""
    steps = [x for x, _ in walk(picture(text).items)]
    assert [x.kind for x in steps] == ["measure", "pauli", "gate"]
    assert steps[2].text == "not" and steps[2].marks[-1].wire == "Turn.m"
    twice = text.replace("X(a)", "if m { X(a) }")
    assert [x.marks for x, _ in walk(picture(twice).items)] == [x.marks for x in steps]
