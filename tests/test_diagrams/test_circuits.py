"""What a diagram says about a circuit is what Stim says about it."""

import random
import re
from collections import Counter
from xml.etree import ElementTree

import pytest
import stim

from scalerqec import diagram
from scalerqec.diagrams import _dynamic, _noisy
from scalerqec.diagrams._errors import places
from scalerqec.diagrams._fold import folded, shortened
from scalerqec.feedback.text import from_text
from scalerqec.language import clifford
from scalerqec.logicalq import library, noises
from scalerqec.logicalq import noise as noise_of
from scalerqec.QEC import NoiseModel, SI1000NoiseModel
from tests.test_feedback.test_text import shot
from tests.test_feedback.texts import FUNCTIONS, Interpreter, written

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
    path = place.split(":")[0]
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


@pytest.mark.parametrize(
    "name, noise, rounds",
    [
        ("SurfaceRound", noises.SI1000(p=0.001), 3),
        ("SurfaceRoundH", noises.SD6(p=0.001), 1),
        ("ColorRound", noises.SD6(p=0.001), 2),
        ("ToricRound", noises.SD6(p=0.001), 2),
    ],
)
def test_what_is_left_of_an_error_is_what_the_detectors_say(name, noise, rounds):
    """The picture of the code shows what an error has become at the end of the experiment.

    All detectors of one check together compare its first value with its last one, and both of these measurements are perfect. So they are flipped
    if and only if the check is −1 for what is left. The same for the logical operators.
    """
    of = diagram(library.LIBRARY[name](d=3).memory(rounds), noise=noise)
    (block, data), play = *of.codes.items(), of.play
    place = {qubit: int(at[len(block) + 1 : -1]) for qubit, at in of.same.items()}
    assert sorted(place.values()) == [*range(data["n"])]

    def flips(some, word):
        """Whether this error and this operator of the code do not commute."""
        qubits, says = word
        there = dict(zip(qubits, says if len(says) > 1 else says * len(qubits), strict=True))
        return sum(there.get(q, letter) != letter for q, letter in some) % 2

    left, n = Counter(), len(data["checks"])
    assert len(play["detectors"]) == n * (rounds + 1) and len(play["errors"]) > 400
    for e in play["errors"]:
        word, _, on = e["end"].partition("(")
        end = (
            [(place[q], p) for q, p in zip(on[:-1].split(", "), word, strict=True) if q in place]
            if on
            else []
        )
        assert [flips(end, w) for w in data["checks"]] == [
            sum(d % n == i for d in e["d"]) % 2 for i in range(n)
        ], e
        assert {i for i, w in enumerate((*data["X"], *data["Z"])) if flips(end, w)} == {*e["v"]}, e
        left[len(end)] += 1
    assert len(left) > 2, left


def test_an_experiment_has_the_names_and_the_places_of_its_program():
    noise = noises.SD6(p=0.001)
    small, large = (
        diagram(library.LIBRARY[x](d=3).memory(2), noise=noise)
        for x in ("ColorRound", "SurfaceRound")
    )
    assert "2 times" in small.title and "SD6(p = 0.001)" in small.title
    for of, kind in ((small, "circuit"), (large, "steps")):
        assert [p.kind for p in of.parts] == [kind, "code", "graph", "circuit"]
        assert any("reference qubit" in x for x in of.parts[0].notes), of.parts[0].notes
        assert "q[3]" in of.parts[0].svg and "x[1, " in of.parts[0].svg
    assert "reference 13" in small.parts[0].svg
    # the checks of one kind are measured together, and nothing of that has noise
    assert (
        large.parts[0].svg.count("without noise") == 2
        and "2 × measure XX, 2 × measure XXXX" in large.parts[0].svg
    )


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


ERASED = """noise Erased (p s : ℝ) ≔ gate₂(a, b) ↦ {erased : s·p, others : (1 − s)·p/15} after ;
  gate₁ ↦ {erased : s·p, others : (1 − s)·p/3} after ; reset ↦ flip(p/20) after ; measure ↦ flip(p) before"""


class Ours(Interpreter):
    """Runs the lines of a diagram. ``rec`` does not count the reports of errors."""

    def operation(self, line):
        before = [*self.record]
        super().operation(line)
        if any(x.startswith("report[") for x in line.results):
            self.record = before


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("model", ["SD6", "SI1000", "reports", "every gate"])
def test_the_noise_of_a_program_with_decisions(model):
    """What is drawn is a program, too. Shot by shot it does the same as the program with the noise model."""
    noise = {
        "SD6": noises.SD6(p=0.1),
        "SI1000": SI1000NoiseModel(0.02),
        "reports": noise_of(ERASED)(p=0.2, s=0.9).compile(unproved=True),
        "every gate": NoiseModel(0.1, p_idle=0.05, p_after_meas=0.02),
    }[model]
    same, other, reports, why = 0, 0, 0, Counter()
    for seed in range(150):
        text = written(seed)
        try:
            of = from_text(text, FUNCTIONS)
            runs, _ = _dynamic.explore(of, (), noise)
        except (
            ValueError
        ) as error:  # no program, or a gate or a measurement that this model does not know
            why[str(error).splitlines()[0][-60:]] += 1
            continue
        noisy = _noisy.Noisy(of, runs)
        drawn = clifford.Program(tuple(noisy.lines(of.tree.lines)))
        reports += noisy.reports
        if noisy.notes:  # such as a loop with other noise in its first turn
            other += 1
            continue
        for s in range(6):

            def run(machine, of=of):
                machine.noise = noise
                of(machine)

            assert shot(Ours(drawn), s) == shot(run, s), (seed, s, text, str(drawn))
        same += 1
    assert same > 30 and (reports > 30) == (model == "reports"), (same, other, reports, why)


@pytest.mark.parametrize(
    "text, read",
    [
        ("a = M 0\nIF a { x = M 0 } ELSE { y = M 1 }\nDETECTOR rec[-1]", {"x", "y"}),
        ("a = M 0\nIF a { x = M 0 } ELSE { y = M 1 }\nDETECTOR rec[-2]", {"a"}),
        ("a = M 0\nIF a { x = M 0 } ELSE { x = M 1 }\nDETECTOR rec[-1] rec[-2]", {"a", "x"}),
        ("a = M 0\nb = M 1\nIF a { X 0 }\nDETECTOR rec[-1]", {"b"}),
        ("a = M 0\nREPEAT 3 { s = M 1 }\nDETECTOR rec[-1] rec[-4]", {"s", "a"}),
        ("a = M 0\nREPEAT 3 { s = M 1 }\nDETECTOR rec[-1] rec[-2]", {"s"}),
    ],
)
def test_what_rec_means_behind_a_decision(text, read):
    """A result of the way that was taken, whichever it was."""
    part = diagram(text.replace("{ ", "{\n").replace(" }", "\n}")).parts[0]
    from scalerqec.diagrams._text import Drawer, lines_of

    d = Drawer(lines_of(text.replace("{ ", "{\n").replace(" }", "\n}")))
    (sum_,) = [x for x in d.items(d.lines) if getattr(x, "marks", ()) and x.marks[-1].wire == "D0"]
    assert {m.wire for m in sum_.marks[:-1]} == read
    assert "D0" in part.svg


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


def flips(play):
    """The errors that flip something, without their places."""
    return Counter(
        (e["name"], *map(tuple, (e["d"], e["v"]))) for e in play["errors"] if e["d"] or e["v"]
    )


def stars(of):
    """The line of the circuit at each star, by its place."""
    found = re.findall(r'data-is="E\(([\d.]+:\d+)\)"[^>]*><title>([^<]*)<', of.parts[0].svg)
    return {place: text.splitlines()[1] for place, text in found}


@pytest.mark.parametrize("rounds", [2, 9])
@pytest.mark.parametrize("model", ["SD6", "SI1000", "SI1000M", "Uniform"])
@pytest.mark.parametrize("task", ["repetition_code:memory", "surface_code:rotated_memory_x"])
def test_a_star_with_the_rule_of_a_model_flips_what_stim_says(task, model, rounds):
    """The picture has a line for each rule, and Stim joins some of them: a click still makes the error of this star."""
    noise = getattr(noises, model)(p=0.001)
    bare = circuit(task, rounds, after_clifford_depolarization=0)
    of, stims = diagram(bare, noise=noise), diagram(noise.on(bare).circuit)
    assert flips(of.play) == flips(stims.play)
    assert of.play["edges"] == stims.play["edges"]
    there = stars(of)
    seen = [e for e in of.play["errors"] if e["on"] in there and "(" in e["name"]]
    assert len(seen) > len(of.play["errors"]) / 2  # of a large circuit not all steps are drawn
    for e in seen:
        qubits = re.findall(r"\d+", e["name"].partition(" in turn")[0])
        assert {*qubits} <= {*there[e["on"]].split()[1:]}, e


def test_a_model_and_a_decoder_of_ones_own():
    """The answers after a click are those of this decoder, and the stars keep their rules."""
    bare = circuit("repetition_code:memory", 2, after_clifford_depolarization=0)
    of = diagram(bare, noise=noises.SD6(p=0.001), decoder="bposd")
    assert of.play["decoder"] == "BP+OSD" and "reset ↦ flip(p) after" in of.parts[0].svg


def test_open_rates_have_no_graph():
    bare = circuit("repetition_code:memory", 2, after_clifford_depolarization=0)
    assert [x.kind for x in diagram(bare, noise=noises.SD6).parts] == ["circuit"]


def test_a_pair_that_becomes_random_has_a_graph():
    """Stim has other lines for it, and an error of these lines has no star of its own."""
    text = "R 0 1\nTICK\nMXX 0 1\nTICK\nMXX 0 1\nTICK\nM 0 1\nDETECTOR rec[-3] rec[-4]"
    noise = noise_of(
        "noise Pairs (p : ℝ) ⊨ p ≤ 1 ≔\n  reset ↦ nothing ; measure ↦ nothing ; joint ↦ uniform(p)"
    )(p=0.01)
    of = diagram(stim.Circuit(text), noise=noise)
    assert [x.kind for x in of.parts] == ["circuit", "graph"] and of.play["edges"]
