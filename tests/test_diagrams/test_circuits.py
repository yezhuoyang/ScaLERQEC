"""What a diagram says about a circuit is what Stim says about it."""

import random
import re
from collections import Counter
from xml.etree import ElementTree

import pytest
import stim

from scalerqec import diagram
from scalerqec.diagrams._errors import places
from scalerqec.diagrams._fold import folded, shortened
from tests.test_feedback.texts import written

NOISE = {
    f"{name}_flip_probability": 0.01
    for name in ("before_measure", "after_reset", "before_round_data")
}
del NOISE["before_round_data_flip_probability"]
NOISE["after_clifford_depolarization"] = 0.01
TASKS = [
    "repetition_code:memory",
    "surface_code:rotated_memory_x",
    "surface_code:rotated_memory_z",
    "surface_code:unrotated_memory_z",
    "color_code:memory_xyz",
]


def circuit(task, rounds, d=3, **noise):
    return stim.Circuit.generated(task, distance=d, rounds=rounds, **(noise or NOISE))


@pytest.mark.parametrize("task", TASKS)
def test_rounds_are_found_and_the_circuit_is_the_same(task):
    """A circuit whose rounds are written out has the same ones as the circuit with a loop."""
    one = circuit(task, 9)
    found = folded(one.flattened())
    assert found.flattened() == one.flattened()
    # the first two rounds of the color code are others: they have no detectors
    loops = [x.repeat_count for x in found if isinstance(x, stim.CircuitRepeatBlock)]
    assert max(loops) >= 6 and len(found) < len(one.flattened()) / 2


@pytest.mark.parametrize("seed", range(40))
def test_random_rounds_are_found(seed):
    """With something in front of them, behind them, and between two loops."""
    r = random.Random(seed)

    def part(size):
        out = stim.Circuit()
        for _ in range(size):
            name = r.choice(["H", "CX", "M", "DEPOLARIZE1", "TICK", "S", "MR"])
            on = (
                r.sample(range(5), 2 if name == "CX" else r.randrange(1, 5))
                if name != "TICK"
                else []
            )
            out.append(name, on, [0.01] if name == "DEPOLARIZE1" else [])
        out.append("M", [r.randrange(5)])
        out.append("DETECTOR", [stim.target_rec(-1)], [r.randrange(3), 0])
        return out

    whole = part(r.randrange(6))
    for _ in range(r.randrange(1, 3)):
        body = part(r.randrange(4, 9))
        body.append("SHIFT_COORDS", [], [0, 1])
        whole.append(stim.CircuitRepeatBlock(r.randrange(4, 9), body))
        whole += part(r.randrange(6))
    flat = whole.flattened()
    found = folded(flat)
    assert found.flattened() == flat and len(found) < len(flat)


@pytest.mark.parametrize("task", TASKS)
def test_a_circuit_with_fewer_rounds_is_the_one_with_fewer_rounds(task):
    """Stim makes the circuit with so many rounds itself."""
    short, left, there = shortened(circuit(task, 30))
    assert left < there
    first = circuit(task, 30 - there + left)
    assert short.flattened() == first.flattened() or same(short, first)
    assert short.detector_error_model().num_detectors == first.num_detectors


def same(a, b):
    """The same instructions, and each detector reads the same results: they may be written in another order."""

    def reads(x):
        at, out = 0, []
        for op in x.flattened():
            if op.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
                out.append((op.name, *sorted(at + t.value for t in op.targets_copy())))
            at += op.num_measurements
        return out

    gates = lambda x: [y for y in map(str, x.flattened()) if not y.startswith(("DET", "OBS"))]
    return gates(a) == gates(b) and reads(a) == reads(b)


def test_a_circuit_without_rounds_stays_as_it_is():
    one = stim.Circuit("H 0\nCX 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]")
    assert folded(one) is one and shortened(one) == (one, 0, 0)


def insert(circuit, place, name):
    """The circuit without noise, and with the Pauli operators or the flipped results of this error at its place."""
    path, start = place.split(":")
    path = [*map(int, path.split("."))]
    turns = [*map(int, re.findall(r"\d+", name.partition(" in turn ")[2]))]
    said = name.partition(" in turn ")[0].split(" and ")
    out, results, flips = stim.Circuit(), 0, []

    def walk(some, path, turns, here):
        nonlocal results
        for i, op in enumerate(some):
            there = here and bool(path) and i == path[0]
            if isinstance(op, stim.CircuitRepeatBlock):
                for t in range(op.repeat_count):
                    inside = there and len(path) > 1 and t + 1 == turns[0]
                    walk(op.body_copy(), path[1:], turns[1:], inside)
                continue
            if there and len(path) == 1:
                for x in said:
                    if m := re.fullmatch(r"([XYZ]+)\(([\d, ]+)\)", x):
                        for letter, q in zip(m[1], m[2].split(", "), strict=True):
                            out.append(letter, [int(q)])
                    elif m := re.fullmatch(r"result (\d+) flipped", x):
                        flips.append(int(m[1]))
                    else:
                        raise AssertionError(name)
            one = stim.Circuit()
            one.append(op)
            quiet = one.without_noise()
            for y in quiet:
                out.append(y)
            results += op.num_measurements

    walk(circuit, path, turns, True)
    return out, flips


def flipped(of, circuit, flips=()):
    """The detectors and logical values of `of` that are 1 with the results of the other circuit, if these ones are flipped."""
    record = circuit.reference_sample().copy()
    for i in flips:
        record[i] ^= True
    d, v = (
        of.without_noise()
        .compile_m2d_converter()
        .convert(measurements=record[None, :], separate_observables=True)
    )
    return [int(i) for i in d[0].nonzero()[0]], [int(i) for i in v[0].nonzero()[0]]


SMALL = {
    "repetition": lambda: circuit("repetition_code:memory", 3),
    "surface": lambda: circuit(
        "surface_code:rotated_memory_z", 2, after_clifford_depolarization=0.01
    ),
    "results and products": lambda: stim.Circuit(
        """
        RX 0 1
        R 2 3
        PAULI_CHANNEL_1(0.01, 0.02, 0.03) 0 2
        MPP(0.01) X0*X1 Z2*Z3
        CORRELATED_ERROR(0.01) X0 Y1 Z3
        MXX(0.02) 0 1
        MZ(0.03) 2 3
        DETECTOR rec[-5] rec[-3]
        DETECTOR rec[-4] rec[-2] rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        """
    ),
}


@pytest.mark.parametrize("name", SMALL)
def test_every_error_does_what_the_page_says(name):
    """The error is put into the circuit at its place, and Stim says which detectors are 1 then."""
    of = SMALL[name]()
    short, left, _ = shortened(folded(of))
    of = short if left else of
    errors = diagram(of).play["errors"]
    assert len(errors) > 10
    seen = Counter()
    for e in errors[:: max(1, len(errors) // 150)]:
        made, flips = insert(folded(of), e["on"], e["name"])
        assert flipped(of, made, flips) == (sorted(e["d"]), sorted(e["v"])), e
        seen[bool(e["d"])] += 1
    assert seen[True]


def test_no_error_is_missing():
    """All lines of Stim's detector error model belong to a star."""
    of = SMALL["repetition"]()
    said = {(tuple(sorted(e["d"])), tuple(sorted(e["v"]))) for e in diagram(of).play["errors"]}
    model = {
        (
            tuple(sorted(t.val for t in x.targets_copy() if t.is_relative_detector_id())),
            tuple(sorted(t.val for t in x.targets_copy() if t.is_logical_observable_id())),
        )
        for x in of.flattened().detector_error_model()
        if x.type == "error"
    }
    assert model == {x for x in said if x != ((), ())}


def test_a_result_knows_its_detectors():
    """Results 0 and 1, and then a product and one more in each of two rounds."""
    found = places(stim.Circuit("M 0 1\nREPEAT 2 {\n MPP X0*X1 Z2\n DETECTOR rec[-1] rec[-3]\n}"))
    # the first round reads results 3 and 1, and the second one 5 and 3
    assert found == {"0:1": ["D0"], "1.0:3": ["D0", "D1"]}


@pytest.mark.parametrize("part", range(4))
def test_random_programs_with_decisions(part):
    """Of every kind of line of the Clifford layer, with noise, tables, decoders, loops and decisions."""
    for seed in range(100 * part, 100 * part + 40):
        d = diagram(written(seed))
        for p in d.parts:
            ElementTree.fromstring(p.svg)
        assert d.to_html()


def order(items):
    """What happens on each wire, step after step."""
    from scalerqec.diagrams._model import every

    out = {}
    for op in every(items):
        for m in getattr(op, "marks", ()):
            out.setdefault(m.wire, []).append((op.line, m.sign, m.text))
    return out


@pytest.mark.parametrize("task", TASKS)
def test_steps_keep_the_order_on_every_qubit(task):
    """A picture of a step may show an operation earlier, but not before another one on the same qubit."""
    from scalerqec.diagrams._model import Cut
    from scalerqec.diagrams._steps import _early
    from scalerqec.diagrams._text import Drawer, lines_of

    lines = lines_of(str(circuit(task, 2).flattened()))
    items = Drawer(lines).items(lines)
    ops = [x for x in items if not isinstance(x, Cut)]
    early = [op for step in _early(ops) for op in step]
    assert Counter(map(id, early)) == Counter(map(id, ops)) and order(early) == order(ops)
