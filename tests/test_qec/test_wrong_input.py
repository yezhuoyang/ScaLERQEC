"""What somebody gets who calls a function for the first time, and gives it something wrong: at once,
a ValueError or a TypeError with a sentence that says what is wanted.

The other test files have the wrong inputs that belong to one feature. Here are those that would
otherwise end somewhere inside, in numpy, in Stim or in a loop without an end.
"""

import pytest
import stim

from scalerqec import Program, codes, cultivate, distill, schemes
from scalerqec.QEC import groups

SURFACE, STEANE = codes.surface_code(3), codes.color_code(3)
TORUS = codes.honeycomb_code(4, 6)
CHECK = [[1, 1, 1, 1]]
(X,) = codes.cyclic(5).generators


def program(action, *some, state="0"):
    """The action on a program with these blocks, after a round of checks."""

    def run():
        p = Program()
        blocks = [p.block(code, state) for code in some]
        p.idle(1)
        action(p, *blocks)

    return run


CODES = {
    "bicycle_code: no polynomials": (
        lambda: codes.bicycle_code(6, 6, None, None),
        "as polynomials such as 'x\\^3",
    ),
    "a schedule that is no text": (
        lambda: codes.quasi_cyclic_code("[[544,80,12]]", None),
        '"cardinal", "coloration" or four lists, not None',
    ),
    "a schedule of ragged lists": (
        lambda: codes.lifted_product([[X]], [[X]], [[1], [2], [3], [[1], [2, 3]]]),
        "four lists of time steps",
    ),
    "two_block_code: None": (lambda: codes.two_block_code(None, X), "None"),
    "lifted_product: numbers": (lambda: codes.lifted_product(5, 5), "matrices of them"),
    "lifted_product: a row that is none": (
        lambda: codes.lifted_product([5], [X]),
        "matrices of them",
    ),
    "regular_checks: a seed that is none": (
        lambda: codes.regular_checks(4, 2, 4, "a"),
        "seed must be an integer",
    ),
    "checks of different lengths": (
        lambda: codes.CheckMatrices([[1, 1], [1]], CHECK),
        "hx must be a matrix of 0 and 1",
    ),
    "checks as text": (lambda: codes.CheckMatrices(["XX"], ["ZZ"]), "hx must be a matrix"),
    "checks that do not commute": (
        lambda: codes.CheckMatrices([[1, 1, 0]], [[1, 0, 0]]),
        "X check 0 and Z check 0 do not commute",
    ),
    "a schedule with a name": (
        lambda: codes.CheckMatrices(CHECK, CHECK, "fast"),
        "a schedule consists of two matrices, for hx and for hz, not 'fast'",
    ),
    "a schedule of another shape": (
        lambda: codes.CheckMatrices(CHECK, CHECK, ([[1]], [[1]])),
        "a time step 1, 2, ... at every 1 of hx",
    ),
    "positions as text": (
        lambda: codes.CheckMatrices(CHECK, CHECK, None, "here"),
        r"a row of two numbers \(x, y\) for each of the 6 qubits",
    ),
    "positions of too few qubits": (
        lambda: codes.CheckMatrices(CHECK, CHECK, None, [[1, 2]]),
        "for each of the 6 qubits",
    ),
    "ideal: no text": (lambda: SURFACE.memory(2, ideal=True), 'ideal must be "", "start"'),
    "ideal: a word that is unknown, in both bases": (
        lambda: SURFACE.memory(2, "XZ", ideal="middle"),
        'ideal must be "", "start"',
    ),
    "a scheme that returns a number": (
        lambda: SURFACE.memory(2, scheme=lambda weight: 5),
        "must return the circuit for a check of weight 2",
    ),
    "a readout error that is no number": (
        lambda: SURFACE.phenomenological(1, "X_ERROR(0.1)", "a"),
        "readout must be a probability",
    ),
}
GROUPS = {
    "a group that is too large": (lambda: codes.cyclic(10**6), "for up to 6000"),
    "permutations without an end": (lambda: codes.symmetric(20), "for up to 6000"),
    "a product that is too large": (
        lambda: codes.direct_product(codes.cyclic(100), codes.cyclic(100)),
        "10000 elements",
    ),
    "a product of numbers": (lambda: codes.direct_product(5), "made of groups"),
    "semidirect: numbers": (lambda: codes.semidirect(7, 3, 2), "made of groups"),
    "semidirect: an action that is text": (
        lambda: codes.semidirect(codes.cyclic(7), codes.cyclic(3), "2"),
        "the action is a number k",
    ),
    "semidirect: an action that returns a number": (
        lambda: codes.semidirect(codes.cyclic(7), codes.cyclic(3), lambda a: 5),
        "a single group element",
    ),
    "permutation_group: a list": (
        lambda: codes.permutation_group([[1, 0]]),
        "generators with their names",
    ),
    "permutation_group: None": (
        lambda: codes.permutation_group({"a": None}),
        "a permutation of the same numbers",
    ),
    "Group: no table": (lambda: codes.Group(5, {"a": 1}), "square matrix"),
    "Group: ragged": (lambda: codes.Group([[0, 1], [1]], {"a": 1}), "square matrix"),
    "Group: a generator that does not exist": (
        lambda: codes.Group([[0, 1], [1, 0]], {"a": 7}),
        "an element 0 to 1, not 7",
    ),
    "Group: generators without names": (
        lambda: codes.Group([[0, 1], [1, 0]], ["a"]),
        "must be a dictionary",
    ),
    "a sum of nothing": (lambda: codes.cyclic(3)(None), "write a sum of group elements"),
    "all_words: a number": (lambda: codes.all_words(5), "the orders of the generators"),
}
FLOQUET = {
    "layers: None": (lambda: codes.MeasurementCode(None), "lists of Pauli products"),
    "layers: a number in a layer": (lambda: codes.MeasurementCode([[5]]), "a Pauli product looks"),
    "layers: a text": (lambda: codes.MeasurementCode("X0*X1"), "lists of Pauli products"),
    "cells: a number": (
        lambda: codes.MeasurementCode([["X0*X1"], ["Z0*Z1"]], 5),
        "the cells are lists of qubits",
    ),
    "coordinates: a number": (
        lambda: codes.MeasurementCode([["X0*X1"], ["Z0*Z1"]], coordinates=5),
        "coordinates are a dictionary",
    ),
    "coordinates: of different lengths": (
        lambda: codes.MeasurementCode([["X0*X1"], ["Z0*Z1"]], coordinates={0: (0, 0), 1: (1,)}),
        "with as many numbers for each qubit",
    ),
    "faces: a number": (lambda: codes.floquet_code(5, 5), "the faces are lists of qubits"),
    "colours: lists": (lambda: codes.floquet_code([[0, 1, 2]], [[0]]), "one of the colours"),
    "ideal: None": (lambda: TORUS.memory(6, ideal=None), 'ideal must be "", "start"'),
    "extraction: returns nothing": (
        lambda: TORUS.memory(6, extraction=lambda t, layer: None),
        "one outcome for each of the 12 measurements",
    ),
    "extraction: measures nothing": (
        lambda: TORUS.memory(6, extraction=lambda t, layer: "H 0"),
        "one outcome for each of the 12 measurements",
    ),
    "extraction: an unknown gate": (
        lambda: TORUS.memory(6, extraction=lambda t, layer: "FOO"),
        "unknown instruction FOO",
    ),
}
PROGRAMS = {
    "OnBlocks: a number": (lambda: schemes.OnBlocks(5), "takes a function of the program"),
    "Gadgets: a number": (lambda: schemes.Gadgets(5), "Gadgets takes functions"),
    "OnBlocks.memory: a basis": (lambda: schemes.steane().memory(SURFACE, 2, "Y"), "basis must be"),
    "OnBlocks.memory: no code": (lambda: schemes.steane().memory(5, 2), "needs a CSS code"),
    "block: a circuit": (
        lambda: Program().block(stim.Circuit("H 0")),
        r"a block needs a CSS code, such as codes.surface_code\(3\), not Circuit",
    ),
    "block: a Floquet code": (lambda: Program().block(TORUS), "not MeasurementCode"),
    "s: a fold with other numbers": (
        program(lambda p, a: p.s(a, [9] * 9), SURFACE),
        "fold must exchange pairs",
    ),
    "s: a fold of fractions": (
        program(lambda p, a: p.s(a, [1.5] * 9), SURFACE),
        "fold must exchange pairs",
    ),
    "turn: a ragged order": (
        program(lambda p, a: p.turn(a, [[1], [2, 3]]), SURFACE),
        "the number of every data qubit once",
    ),
    "apply: a gate on many qubits": (
        program(lambda p, a: p.apply("SPP Z0*Z1*Z2", a), STEANE),
        "only gates on one or two qubits can act on blocks, not SPP Z0",
    ),
    "apply: an outcome": (
        program(lambda p, a: p.apply("CX rec[-1] 0", a), STEANE),
        r"only gates on one or two qubits can act on blocks, not CX rec\[-1\] 0",
    ),
    "apply: T gates": (
        program(lambda p, a: p.apply("S[T] 0 1 2 3 4 5 6", a), STEANE),
        r"Program.apply needs a Clifford circuit.*T states come with p.block\(code, \"T\"\)",
    ),
    "grow: no code": (program(lambda p, a: p.grow(a, 5), SURFACE), "needs a CSS code"),
    "grow: ragged places": (
        program(lambda p, a: p.grow(a, codes.surface_code(5), [[1], [2, 3]]), SURFACE),
        "a different number of the 25 qubits",
    ),
    "surgery: blocks without letters": (
        program(lambda p, a, b: p.surgery(a, b, rounds=2), SURFACE, SURFACE),
        r'write p.surgery\("ZZ", a, b, rounds=5\)',
    ),
    "surgery: nothing": (
        program(lambda p, a: p.surgery((), rounds=2), SURFACE),
        r'write p.surgery\("ZZ", a, b, rounds=5\)',
    ),
    "surgery: a width that is no integer": (
        program(lambda p, a, b: p.surgery("ZZ", a, b, rounds=2, width=1.5), SURFACE, SURFACE),
        "width must be a positive number of columns",
    ),
    "surgery: a region that is no code": (
        program(lambda p, a, b: p.surgery("ZZ", a, b, rounds=2, region=5), SURFACE, SURFACE),
        "region= needs a CSS code",
    ),
    "distill: half a protocol": (
        lambda: distill(Program(), (1,), SURFACE, rounds=1),
        "a protocol is one of",
    ),
    "distill: fractions of outputs": (
        lambda: distill(Program(), (1.5, "ZZ1"), SURFACE, rounds=1),
        "a protocol is one of",
    ),
    "distill: products that are numbers": (
        lambda: distill(Program(), (1, [5]), SURFACE, rounds=1),
        "a protocol is one of",
    ),
    "distill: no code": (
        lambda: distill(Program(), "7-to-1", None, rounds=1),
        "distill needs a CSS code",
    ),
    "distill: an output that is no code": (
        lambda: distill(Program(), "7-to-1", SURFACE, rounds=1, output=5),
        "distill needs a CSS code",
    ),
    "distill: no program": (
        lambda: distill(None, "7-to-1", SURFACE, rounds=1),
        "the first argument is the Program",
    ),
    "distill: magic that is no function": (
        lambda: distill(Program(), "7-to-1", SURFACE, rounds=1, magic=5),
        "magic must be a function",
    ),
    "cultivate: one distance": (lambda: cultivate(Program(), 5), "distances must be odd numbers"),
    "cultivate: no program": (lambda: cultivate(5, (3,)), "the first argument is the Program"),
}
WRONG = CODES | GROUPS | FLOQUET | PROGRAMS


@pytest.mark.parametrize("name", WRONG)
def test_every_wrong_input_gets_a_sentence(name):
    call, words = WRONG[name]
    with pytest.raises((ValueError, TypeError), match=words):
        call()


def test_a_group_as_large_as_allowed():
    """The table of S_7 is made from those of the generators, without a product of permutations for
    each of its 25 million entries.
    """
    assert codes.symmetric(6).order == 720 and groups.MOST >= 5040
