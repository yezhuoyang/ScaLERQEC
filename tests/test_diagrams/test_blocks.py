"""The pictures of programs on blocks say what the programs do."""

import html
import random
import re

import numpy as np
import pytest
import stim

from scalerqec import Program, codes, cultivate, diagram, distill, schemes
from scalerqec.diagrams import _blocks, _code
from scalerqec.logicalq import noises
from scalerqec.QEC.gadgets import Gadgets

COLOR, SURFACE = codes.color_code(3), codes.surface_code(3)
FOUR = codes.CheckMatrices([[1, 1, 1, 1]], [[1, 1, 1, 1]])


def surgery():
    p = Program()
    a, b = p.block(SURFACE, "0", "a"), p.block(SURFACE, "+", "b")
    p.idle(1)
    p.surgery("ZZ", a, b, rounds=3)
    p.measure(a, "Z")
    return p


def drawn(p):
    """The picture of the steps, and its steps."""
    return _blocks.picture(p.steps, "p", p.scheme)


def ways(p):
    _, made = drawn(p)
    return _blocks.Ways(p.steps, made.names), made.names


def bits(word):
    return _code._bits(word)


def random_program(r):
    """Gates, checks, measurements and new blocks of the seven-qubit code, in any order."""
    p = Program()
    some = [p.block(COLOR, r.choice([None, "0", "+", "S"]), name) for name in "abc"]
    p.idle(1)
    for i in range(r.randrange(3, 12)):
        a, b = r.sample(some, 2)
        what = r.choice(["h", "s", "cx", "cz", "swap", "check", "end", "idle"])
        if what in "hs":
            getattr(p, what)(a)
        elif what in ("cx", "cz", "swap"):
            getattr(p, what)(a, b)
        elif what == "check":
            p.check(r.choice(["XX", "ZZ", "YY", "XZ"]), a, b, scheme="standard")
        elif what == "idle":
            p.idle(1, a)
        elif len(some) > 2:
            p.measure(a, r.choice("XZ"))
            some[some.index(a)] = p.block(COLOR, r.choice(["0", "+", None]), f"{a.name}{i}")
    return p


@pytest.mark.parametrize("seed", range(25))
def test_the_ways_are_those_that_the_circuit_has(seed):
    """What the picture says about the logical operators is what `Program.flows` finds in the finished circuit: they generate the same group."""
    p = random_program(random.Random(seed))
    found, _names = ways(p)
    k = p._k

    def pair(before, after):
        """Two operators as one number."""
        return bits(before) << 2 * k | bits(after)

    def word(pattern):
        out = stim.PauliString(k)
        for i in range(k):
            out[i] = (pattern >> i & 1, pattern >> k + i & 1) and "IXZY"[
                (pattern >> i & 1) + 2 * (pattern >> k + i & 1)
            ]
        return out

    inputs = {
        step.after[_blocks.made(step)].first
        for step in p.steps
        if step.name == "block" and _blocks.values(step)["state"] is None
    }
    mine = []
    for way in found.every:
        before = stim.PauliString(k)
        for origin in way.origins.values():
            if not isinstance(origin, int) and {*origin.pauli_indices()} <= inputs:
                before *= origin
        after = stim.PauliString(k) if way.told else way.now
        mine.append(pair(before / before.sign, after))
    there = [pair(word(before), word(after)) for before, after in p._finished()[1]]
    there, mine = [x for x in there if x], [x for x in mine if x]
    rank = _code._rank
    assert rank(there) == rank(mine) == rank([*there, *mine])


def test_a_surgery_and_the_code_that_it_makes():
    p = surgery()
    made = diagram(p)
    parts = {x.name: x for x in made.parts}
    assert [*parts] == ["blocks", "code a", "joined ZZ a, b", "standard X4", "main"]
    assert [x.name for x in made.parts if x.folded] == ["joined ZZ a, b", "standard X4"]
    assert "a and b, joined for " in re.sub("<[^>]+>", "", parts["joined ZZ a, b"].svg)
    text = html.unescape(re.sub("<[^>]+>", "", "\n".join(parts["blocks"].text)))
    assert text.splitlines() == [
        'a = p.block(⟦9, 1⟧, "0", "a")',
        'b = p.block(⟦9, 1⟧, "+", "b")',
        "p.idle(1)",
        'p.surgery("ZZ", a, b, rounds=3)',
        'p.measure(a, "Z")',
    ]
    assert made.same["0"] == "a[0]" and {"a", "joined"} == {*made.codes}


PRODUCTS = [
    (SURFACE, "ZZ", 2),
    (SURFACE, "XX", 2),
    (SURFACE, "ZZZ", 3),
    (COLOR, "XX", 2),
    (codes.bicycle_code(6, 6, "x3 + y + y2", "y3 + x + x2"), "ZZ", 2),
]


@pytest.mark.parametrize("code, product, number", PRODUCTS)
def test_the_marked_checks_give_the_outcome(code, product, number):
    """The product of the marked checks is the product of the logical operators, and of nothing else."""
    p = Program()
    some = [p.block(code) for _ in range(number)]
    p.surgery(product, *(b[0] for b in some), rounds=1)
    (joined,) = p.steps[-1].joined
    drawing, (_, marked) = _blocks.joining(joined)
    total = np.zeros(joined.code.n, int)
    for i in marked.lit:
        letters = drawing.checks[i]
        assert {*letters.values()} == {product[0]}
        total[[*letters]] += 1
    assert marked.lit and {int(q) for q in np.flatnonzero(total % 2)} == {*marked.letters}
    first = 0
    for b, row in zip(some, joined.operators, strict=True):
        # it is the logical operator of the block, up to its checks
        h = b.code.hx if product[0] == "X" else b.code.hz
        rows = [[int(q) for q in np.flatnonzero(x)] for x in h]
        same = b.code.logicals["XZ".index(product[0])][0]
        other = [int(q) for q in np.flatnonzero((row + same) % 2)]
        assert not other or _blocks.solved(rows, other)
        first += len(row)
    assert joined.code.n >= first


@pytest.mark.parametrize("product, number", [("ZZ", 2), ("XX", 2), ("ZZZ", 3)])
def test_the_strip_stands_between_its_blocks(product, number):
    """In the picture of the circuit all gates of a lattice surgery are short, and no two qubits stand at one place."""
    p = Program()
    some = [p.block(SURFACE, "0") for _ in range(number)]
    p.idle(1)
    p.surgery(product, *some, rounds=2)
    where = _blocks.places(p)
    assert where and len({*where.values()}) == len(where)
    far = [
        np.hypot(*np.subtract(where[str(a.value)], where[str(b.value)]))
        for op in p.circuit().flattened()
        if op.name == "CX"
        for a, b in op.target_groups()
    ]
    assert max(far) < 1.5


def test_one_block_needs_no_places():
    p = Program()
    p.block(SURFACE, "0")
    p.idle(1)
    assert _blocks.places(p) is None
    p.block(SURFACE, "0")
    assert _blocks.places(p) == {}  # they have nothing to do with each other


def opened(made):
    """The names of the pictures that boxes open."""
    return {html.unescape(x) for p in made.parts for x in re.findall('data-opens="([^"]*)"', p.svg)}


def all_steps():
    p = Program()
    a, b = p.block(SURFACE, "0", "a"), p.block(SURFACE, "X" * 9, "b")
    p.idle(1, a, checks="X", scheme="flag")
    p.idle(1, b)
    p.apply("SWAP 0 9 1 10 2 11 3 12 4 13 5 14 6 15 7 16 8 17", a, b)
    p.h(a)
    p.turn(a)
    p.grow(b, codes.surface_code(5))
    p.idle(2, checks="unknown")
    p.check("X", a, times=2, scheme="flag")
    p.postselect("flag", "detectors", lambda *_: False)
    p.postselect()
    p.measure(b, "X", detect=True)
    return p


def factory():
    p = Program()
    distill(p, "7-to-1", codes.surface_code(2), rounds=1)
    return p


def magic():
    p = Program()
    cultivate(p, (3, 5))
    return p


def on_blocks():
    p = Program(scheme="steane")
    a, b = p.block(COLOR, None, "a"), p.block(COLOR, "S", "b")
    p.idle(2)
    p.cz(a, b)
    p.idle(1, scheme="knill")
    p.s(b)
    return p


def two_each():
    p = Program()
    a, b = p.block(FOUR, "0", "a"), p.block(FOUR, "+", "b")
    p.cx(a, b)
    p.apply("H 0 1 2 3", a)
    p.check("ZZ", a[0], b[1])
    p.measure(a, "X")
    return p


@pytest.mark.parametrize("make", [surgery, all_steps, factory, magic, on_blocks, two_each])
def test_every_program_has_its_pictures(make):
    p = make()
    before = str(p.circuit()), str(p.logical), len(p.steps)
    made = diagram(p)
    assert (str(p.circuit()), str(p.logical), len(p.steps)) == before
    assert made.parts[0].name == "blocks" and made.parts[-1].name == "main"
    assert len({x.name for x in made.parts}) == len(made.parts)
    if make is not factory:  # which has more joined codes than are drawn
        assert opened(made) <= {x.name for x in made.parts}
    assert "blocks" in made.to_html() and made.to_svg()


def said(part):
    """The words of a drawing."""
    return "".join(html.unescape(re.sub("<[^>]+>", " ", part.svg)).split())


def test_what_stands_in_the_boxes():
    text = said(diagram(all_steps()).parts[0])
    for words in (
        "product state",
        "1 round: X checks, flag",
        "2 rounds: new checks",
        "grow to ⟦25, 1⟧",
        "flag × 2",
        "“flag” fires or any detector fires",
        "any detector fires or any outcome is −1",
        "detector",
    ):
        assert words.replace(" ", "") in text, words
    text = said(diagram(magic()).parts[0])
    assert "(X+Y)/√2" in text and "|T⟩" in text
    assert (
        "outcome" not in text.partition("discard")[0]
    )  # no product of Pauli operators has a value
    made = diagram(magic())
    assert any("(X̄(q0) + Ȳ(q0))/√2" in x for x in made.parts[0].notes)


def test_a_block_with_few_logical_qubits_has_a_wire_for_each():
    found, _ = drawn(two_each())
    assert [w.name for w in found.wires] == ["a:0", "a:1", "b:0", "b:1"]
    assert [len(b.wires) for b in found.bands] == [2, 2]
    p = Program()
    a = p.block(PRODUCTS[-1][0], "0", "a")
    p.check("ZZ", a[0], a[5], scheme="standard")
    found, _ = drawn(p)
    assert [w.name for w in found.wires] == ["a"] and not found.flows
    ops = [x for x in found.items if getattr(x, "kind", "") == "measure"]
    assert ops[0].text == "Z̄[0](a)·Z̄[5](a), standard"


def test_a_measured_block_ends():
    """Its wire ends at the measurement. A new block with the same name begins again."""
    p = Program()
    for _ in range(2):
        a = p.block(SURFACE, "0", "a")
        p.idle(1)
        p.measure(a, "Z")
    svg = diagram(p).parts[0].svg
    (wire,) = re.findall(r'<path class="w" d="([^"]*)"', svg)
    points = [float(x) for x in re.findall(r"[MH]([\d.]+)", wire)]
    assert len(points) == 4 and points == sorted(points) and points[1] < points[2]


ALL = [
    "standard",
    schemes.flag(),
    schemes.flag(2),
    schemes.shor(),
    schemes.superdense(),
    schemes.steane(),
    schemes.knill(0),
]


@pytest.mark.parametrize("scheme", ALL, ids=lambda x: getattr(x, "name", x))
def test_every_scheme_has_a_picture(scheme):
    of = schemes.named(scheme)
    made = of.diagram()
    assert not made.parts[0].folded and of.name in made.title
    assert opened(made) <= {x.name for x in made.parts}
    assert of._repr_html_()
    if isinstance(of, Gadgets):
        for kind in "XZ" if of.both is None else ["XZ"]:
            circuit, names, notes = _blocks.gadget(of, kind, 4)
            assert [*names.values()][:4] == [f"data {q}" for q in range(4)]
            assert circuit.num_qubits == len(names) and circuit.num_detectors == len(
                of.gadget(kind, 4).flags
            )
            for letter, note in zip(kind, notes, strict=False):
                product, _, told = note.partition(" is the product of the outcomes ")
                assert product == "·".join(f"{letter}{q}" for q in range(4))
                told = [int(i) for i in re.findall(r"\d+", told)]
                flow = stim.Flow(
                    f"{'*'.join(f'{letter}{q}' for q in range(4))} -> 1 xor "
                    + " xor ".join(f"rec[{i}]" for i in told)
                )
                assert circuit.has_flow(flow, unsigned=True)


def test_noise_goes_on_the_circuit_of_a_program():
    made = diagram(surgery(), noise=noises.SI1000(0.001))
    assert made.parts[0].name == "blocks" and "graph" in {x.name for x in made.parts}
    assert made.play and made.codes.keys() >= {"a", "joined"}
    answered = diagram(surgery(), noise=noises.SI1000(0.001), decoder="pymatching")
    assert answered.play["decoder"]


def test_steps_are_written_down_only_if_they_are_done():
    p = Program()
    a = p.block(SURFACE, "0", "a")
    with pytest.raises(ValueError, match="s"):
        p.s(a)
    p.idle(1, scheme="standard")
    assert [s.name for s in p.steps] == ["block", "idle"]
    assert str(p.logical) == "R 0" and [*p.steps[0].before] == [] and [*p.steps[0].after] == ["a"]
    assert not Program().steps
    assert diagram(Program_without_steps(p)).parts[0].name == "main"


def Program_without_steps(p):
    p.steps = []
    return p


def test_a_long_program_is_shortened():
    p = Program()
    a = p.block(SURFACE, "0", "a")
    for _ in range(_blocks.STEPS):
        p.idle(1)
        p.turn(a)
    found, _ = drawn(p)
    assert found.notes[0] == f"Here are the first {_blocks.STEPS} of {2 * _blocks.STEPS + 1} steps"
    assert not found.flows
