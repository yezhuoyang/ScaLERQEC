"""Texts with IF and WHILE against an interpreter, density matrices, Stim, and Python functions."""

import gc
import linecache
import pickle

import numpy as np
import pymatching
import pytest
import stim

from scalerqec import NoiseModel
from scalerqec.feedback import PathSum, dynamic, run
from scalerqec.feedback.exact import Walk
from scalerqec.feedback.fast import Counting
from scalerqec.feedback.program import Bit, Stop
from scalerqec.feedback.reading import Reading
from scalerqec.feedback.single import Single
from scalerqec.language import LanguageError
from scalerqec.language.clifford import parse
from scalerqec.language.tables import Table

from .branches import ends
from .programs import QUBITS
from .test_exact import law, reference, same
from .texts import FUNCTIONS, Interpreter, written


class Logged(Single):
    """One shot that writes down what a decoder gets. The decoder says something that depends on it."""

    def __init__(self, seed):
        super().__init__(None, {}, seed, False)
        self.log = []

    def _run(self, text):
        # Stim makes one instruction out of two equal ones, and then takes other random numbers
        before = len(self.simulator.current_measurement_record())
        for op in text.circuit:
            for group in op.target_groups() or [[]]:
                if op.name == "MPP":
                    group = [x for t in group for x in (t, stim.target_combiner())][:-1]
                part = stim.Circuit()
                part.append(op.name, group, op.gate_args_copy())
                self.simulator.do(part)
        return [Bit(self, 0, v) for v in self.simulator.current_measurement_record()[before:]]

    def _detect(self, bit, coordinates, tag, where):
        self.log.append(f"{bit.flip} at {coordinates} {tag}")

    def _syndrome(self, bit):
        self.log.append(f"{bit.flip}")

    def _decode(self, bit, decoder):
        ones = sum(self.simulator.current_measurement_record())
        return Bit(self, 0, sum(x.startswith("True") for x in self.log) + ones + bit.flip & 1)


def shot(function, seed):
    """All that happens in a shot."""
    m = Logged(seed)
    try:
        function(m)
    except Stop as stop:
        return stop.how, stop.limit, m.counts
    record = m.simulator.current_measurement_record()
    return sorted(m.log), {k: v % 2 for k, v in m.values.items()}, m.counts, record


@pytest.mark.parametrize("first", range(0, 200, 50))
def test_random_texts_shot_by_shot(first):
    ended = 0
    for seed in range(first, first + 50):
        text = written(seed)
        try:
            p = dynamic(text, functions=FUNCTIONS)
        except LanguageError as error:
            assert "has no value on every way" in str(error)
            continue
        for s in range(8):
            found = shot(p, s)
            assert found == shot(Interpreter(parse(text)), s), text
            ended += len(found) == 4
    assert ended > 200


@pytest.mark.parametrize("first", range(0, 40, 10))
def test_random_texts_exactly(first):
    done = 0
    for seed in range(first, first + 10):
        text = written(seed, decoder=False)
        try:
            p = dynamic(text, functions=FUNCTIONS)
        except LanguageError:
            continue
        joined = law(Walk(Reading(p)))
        assert same(joined, law(Walk(Reading(p, join=False)))), text
        if found := ends(Interpreter(parse(text)), QUBITS, most=40):
            done += 1
            assert same(joined, reference(*found)), text
    assert done


def test_a_table_does_not_change_when_it_is_used():
    """Not even the first time, and before the program has asked for a result."""
    fix = Table.of(lambda a, b: (a and b, a or b), inputs=2, outputs=2)
    before = pickle.dumps(fix)
    p = dynamic(
        "x, y = CALL fix 1 0\nCX y 0\nX_ERROR(0.25) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]",
        functions={"fix": fix},
    )
    assert PathSum(p).ler == pytest.approx(0.25)
    assert pickle.dumps(fix) == before and pickle.loads(before) == fix


@pytest.mark.parametrize("task", ["surface_code:rotated_memory_x", "color_code:memory_xyz"])
def test_circuits_of_stim(task):
    """They are one text. A decision without consequences makes many, which mean the same."""
    circuit = stim.Circuit.generated(task, distance=3, rounds=4, after_clifford_depolarization=0.01)
    text = str(circuit)
    split = text.replace("    TICK\n", "    IF 1 {\n}\n", 1)
    assert split != text
    detectors = []

    class Seen(Logged):
        def _detect(self, bit, coordinates, tag, where):
            detectors[-1].append((bit.flip, coordinates))

    for one in (text, split, Interpreter(parse(split))):
        detectors.append([])
        (dynamic(one) if isinstance(one, str) else one)(Seen(5))
    assert detectors[0] == detectors[1] == detectors[2]
    places = circuit.get_detector_coordinates()
    assert [at for _, at in detectors[0]] == [tuple(places[i]) for i in range(len(places))]
    whole = Counting(dynamic(text), None, None).run(2000, 1)
    assert (
        whole.wrong == Counting(dynamic(lambda c: c(text) and None), None, None).run(2000, 1).wrong
    )


REPEATED = """
R 0 1 2 3 4
REPEAT 3 {
    CX 0 3 1 4
    CX 1 3 2 4
    a, b = MR 3 4
    SYNDROME a b
    IF a & b {
        TICK
        SYNDROME rec[-1]
    }
}
SYNDROME rec[-1] a
M 0 1 2
DETECTOR rec[-1] rec[-2] b
LET d = rec[-2] ^ rec[-3]
SYNDROME d
OBSERVABLE_INCLUDE(0) rec[-1]
"""


def test_syndrome():
    """The same as a function."""

    @dynamic
    def f(c):
        c("R 0 1 2 3 4")
        for _ in range(3):
            a, b = c("CX 0 3 1 4\nCX 1 3 2 4\nMR 3 4")
            c.syndrome(a, b)
            if a & b:
                c("TICK")
                c.syndrome(b)
        c.syndrome(b, a)
        x, y, z = c("M 0 1 2")
        c.detector(y, z, b)
        c.syndrome(x ^ y)
        c.observable(0, z)

    noise = NoiseModel(0.05, p_idle=0.02)
    a, b = PathSum(dynamic(REPEATED), noise), PathSum(f, noise)
    assert a.ler == pytest.approx(b.ler, rel=1e-12)
    assert 0 < a.ler < 0.2


def test_time_steps():
    """What needs only bits does not end a step, so waiting qubits get the same noise."""

    def exact(text, noise):
        return law(Walk(Reading(dynamic(text), noise)))

    noise = NoiseModel(0.05, p_idle=0.1)
    plain = "R 0 1 2 3\nTICK\nCX 0 1\nM 1 0\nCX rec[-1] 2 rec[-2] 2\nCX 2 3\nTICK\nM 3\n"
    named = (
        "R 0 1 2 3\nTICK\nCX 0 1\na, b = M 1 0\nLET s = a ^ b\nCOUNT n\nFAIL IF s & !s\nCX s 2\n"
        "CX 2 3\nTICK\nM 3\n"
    )
    end = "OBSERVABLE_INCLUDE(0) rec[-1]"
    found = exact(named + end, noise)
    assert found.pop("n") == pytest.approx(1)
    assert same(found, exact(plain + end, noise))
    # with another bit, the operator is between two steps
    cut = named.replace("CX s 2\n", "LET t = s | 0\nCX t 2\n")
    more = plain.replace("CX rec[-1] 2 rec[-2] 2\n", "CX rec[-1] 2 rec[-2] 2\nTICK\n")
    found = exact(cut + end, noise)
    assert found.pop("n") == pytest.approx(1)
    assert same(found, exact(more + end, noise))
    assert not same(found, exact(plain + end, noise))


def test_names_get_other_values():
    """In one time step, where an instruction uses the results of the same text directly."""
    text = """
        R 0 1 2 3 4
        X 0
        a = M 0
        LET b = a
        CX a 1
        LET a = a & 0
        CX a 2 b 3
        b = M 4
        CX b 2
        LET b = !b
        CX b 4
        M 1 2 3 4
    """
    m = Logged(1)
    dynamic(text)(m)
    assert m.simulator.current_measurement_record()[-4:] == [True, False, True, True]


def test_loops_that_look_back_across_a_decision():
    text = """
        X 0
        M 0
        IF 1 {
        }
        REPEAT 2 {
            REPEAT 3 {
                SHIFT_COORDS(1)
            }
            M 1
            DETECTOR(0, 5) rec[-1] rec[-2]
            X 1
        }
        M 0
        SHIFT_COORDS(1, 0, 1)
        DETECTOR(1) rec[-1]
        REPEAT 2 {
            M 1
            SHIFT_COORDS(0, 1)
            REPEAT 2 {
                SHIFT_COORDS(10)
            }
        }
        IF 1 {
        }
        DETECTOR(0, 0, 7) rec[-1]
    """
    m = Logged(1)
    dynamic(text)(m)
    first, last = ["True at (3.0, 5.0) ", "True at (6.0, 5.0) "], "False at (47.0, 2.0, 8.0) "
    assert m.log == [*first, "True at (8.0,) ", last]


def test_wait():
    noise, text = (
        NoiseModel(0, p_idle=0.1),
        "R 0 1\nIF {} {{\n}}\nM 1\nOBSERVABLE_INCLUDE(0) rec[-1]",
    )
    known = PathSum(dynamic(text.format("0"), wait=3), noise).ler
    assert known == pytest.approx(PathSum(dynamic(text.format("0")), noise).ler)
    asked = text.format("rec[-1]").replace("R 0 1", "R 1\nMR 0")
    assert PathSum(dynamic(asked, wait=3), noise).ler > PathSum(dynamic(asked), noise).ler == 0


@pytest.mark.parametrize("then", ["FAIL", "DISCARD"])
def test_most_turns(then):
    text = f"R 0\nLET a = 1\nWHILE a MAX 3 THEN {then} {{\nCOUNT n\nH 0\na = MR 0\n}}"
    found = law(Walk(Reading(dynamic(text))))
    assert found[then.lower()] == found["limit"] == pytest.approx(1 / 8)
    assert found["n"] == pytest.approx(1 + 1 / 2 + 1 / 4)


def test_a_loop_that_goes_on():
    """After the last turn the program has the last result, and nobody asks for it."""
    text = "R 0\nLET a = 1\nWHILE a MAX 3 THEN GO ON {\nCOUNT n\nX_ERROR(0.5) 0\na = MR 0\n}\nIF a {\nX 0\n}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    walk = Walk(Reading(dynamic(text)))
    found = law(walk)
    assert found["fail"] == found["discard"] == found["limit"] == 0
    assert found["n"] == pytest.approx(1 + 1 / 2 + 1 / 4)
    assert PathSum(dynamic(text)).ler == pytest.approx(1 / 8)
    assert "WHILE a MAX 3 THEN GO ON {" in str(parse(text)) and parse(str(parse(text))) == parse(
        text
    )


def test_a_decoder_in_the_loop():
    """It says what a random result would be without errors, as far as it can know then."""
    text = """
        RX 0
        R 1 2 3 4 5
        CX 0 1 1 2 0 5
        X_ERROR(0.1) 0 1 2
        CX 0 3 1 3 1 4 2 4
        M 3 4
        CHECKS
        a = M 0
        v = DECODENAME BITS
        CX v 5
        LET wrong = v ^ a
        IF wrong {
            COUNT flips
        }
        M 5
        OBSERVABLE_INCLUDE(0) rec[-1]
    """
    text = text.replace("CHECKS", "DETECTOR(1) rec[-1]\nDETECTOR(2) rec[-2]")
    for name, functions, bits in (
        ("", None, "a"),
        ("[mine]", {"mine": "bposd"}, "rec[-1]"),
        ("[pymatching]", None, "a rec[-2] rec[-2]"),
    ):
        p = dynamic(text.replace("NAME", name).replace("BITS", bits), functions=functions)
        found = PathSum(p)
        assert found.ler == pytest.approx(3 * 0.1**2 * 0.9 + 0.1**3, rel=1e-9)
        assert found.counts["flips"] == pytest.approx(0.1 * 0.9**2 + 0.9 * 0.1**2, rel=1e-9)
    assert run(p, 200, seed=1).ler == pytest.approx(0.028, abs=0.04)


def test_which_decoder_is_in_the_loop():
    """Without a name, it is the one that decodes at the end."""
    text = "R 0 1\nX_ERROR(0.1) 0\nM 0\nSYNDROME rec[-1]\nMX 1\nv = DECODENAME rec[-1]\nLET same = v ^ rec[-1]\nFAIL IF same"
    for name, seen in (("", True), ("[mine]", False)):
        asked = []

        def decoder(dem, asked=asked):
            asked.append(dem)
            return pymatching.Matching.from_detector_error_model(dem)

        p = dynamic(text.replace("NAME", name), functions={"mine": "bposd"})
        assert PathSum(p, decoder=decoder).ler == 0
        assert bool(asked) == seen


def test_the_same_text_with_other_functions():
    """Two programs with the same code are not the same."""
    text = "R 0\nr = M 0\na = CALL f r\nCX a 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    yes, no = (dynamic(text, functions={"f": np.array([v, v])}) for v in (True, False))

    @dynamic
    def both(c, one, other):
        one(c)
        c("R 0")
        other(c)
        c.observable(1, c("M 0"))

    for one, other in ((yes, no), (no, yes), (yes, yes)):
        for join in (True, False):
            (values, p) = Walk(Reading(dynamic(lambda c: both(c, one, other)), join=join)).values[0]
            assert p == 1
            assert values == {0: (one is yes) ^ (other is yes), 1: other is yes}


def test_long_and_deep():
    many = "".join(f"}} ELIF rec[-{k}] {{\nX 0\n" for k in range(2, 130))
    text = f"R 0\nM {'0 ' * 200}\nIF rec[-1] {{\nX 0\n{many}}}\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
    assert run(dynamic(text), 3).ler == 0
    deep = "REPEAT 1 {\n" * 6 + "IF rec[-1] {\n}\nM 0\n" + "}\n" * 6
    assert run(dynamic("M 0\n" + deep + "OBSERVABLE_INCLUDE(0) rec[-1]"), 3).ler == 0
    with pytest.raises(LanguageError, match="too many blocks are inside of each other"):
        dynamic("M 0\n" + "WHILE 0 MAX 1 {\n" * 60 + "}\n" * 60)


def test_large_repeats_stay_a_part_of_the_text():
    text = "R 0\nREPEAT 100000 {\nM 0\nSHIFT_COORDS(1)\n}\na = M 0\nREPEAT 1000 {\nM 0\n}\nIF a {\nX 0\n}"
    assert run(dynamic(text), 1).failed == 0


def test_tables():
    """A lookup decoder for the bit flip code, as a table of the language and as an array."""
    text = """
        R 0 1 2 3 4
        X_ERROR(0.1) 0 1 2
        CX 0 3 1 3 1 4 2 4
        s[0], s[1] = M 3 4
        x[0], x[1], x[2] = CALL fix s[0] s[1]
        CX x[0] 0 x[1] 1 x[2] 2
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
    """
    fix = Table.of(lambda a, b: (a and not b, a and b, b and not a), inputs=2, outputs=3)
    array = np.zeros((2, 2, 3), bool)
    array[1, 0, 0] = array[1, 1, 1] = array[0, 1, 2] = True
    wrong = 3 * 0.1**2 * 0.9 + 0.1**3
    counted = []
    for function in (fix, array):
        p = dynamic(text, functions={"fix": function})
        assert PathSum(p).ler == pytest.approx(wrong, rel=1e-12)
        counted.append(Counting(p, None, None).run(100_000, 1))
        assert run(p, 100, seed=1).ler < 0.12
    assert counted[0].wrong == counted[1].wrong == pytest.approx(1e5 * wrong, rel=0.1)

    @dynamic
    def f(c):
        c("R 0 1 2 3 4\nX_ERROR(0.1) 0 1 2\nCX 0 3 1 3 1 4 2 4")
        c.x(range(3), when=c.compute(fix, *c("M 3 4")))
        c.observable(0, c("M 0"))

    assert PathSum(f).ler == pytest.approx(wrong, rel=1e-12)
    for change, message in (
        ("fix s[0]", "fix takes 2 bits, but here is 1"),
        ("fix 0 0 0", "are 3"),
    ):
        with pytest.raises(LanguageError, match=message):
            dynamic(text.replace("fix s[0] s[1]", change), functions={"fix": fix})


@pytest.mark.parametrize(
    "text, place, message",
    [
        ("M 0\nCX sweep[0] 1", (2, 4), "cannot have sweep bits"),
        ("M 0\nDETECTOR sweep[0]", None, "."),
        ("IF 1 {\nOBSERVABLE_INCLUDE(0) X0\n}", (2, 23), "consists of results, not of X0"),
        ("REPEAT 2 {\nOBSERVABLE_INCLUDE(0) Z1\n}", (2, 23), "consists of results"),
        ("M 0\na = CALL f rec[-1]", (2, 1), "has the name f: none are given"),
        ("M 0\na = CALL f 1", (2, 1), "has the name f: known are g"),
        (
            "M 0\na = DECODE[best] rec[-1]",
            (2, 1),
            "best: known are pymatching, correlated, correlated_by_basis, bposd, g",
        ),
        ("a = DECODE 0", (1, 12), "expected a result"),
        ("M 0\n\na, b = CALL g rec[-1]", (3, 1), "g gives 1 bits, but there are 2 names"),
        ("M 0\nb = CALL g rec[-1] 0 0", None, "g gives 2 bits|shape"),
        ("FOR a in 0..3 {\n}", (1, 1), "FOR has to be unrolled first"),
        ("LET a = b", (1, 9), "b has no value"),
        ("M 0\ns[$i] = M 0", (2, 1), "has no value yet"),
        ("LET a = 0 ^ 1 & 1", (1, 15), "need parentheses"),
        ("IF 1", (1, 5), "expected '{'"),
    ],
)
def test_refused(text, place, message):
    functions = {} if "none" in message else {"g": np.array([0, 1])}
    with pytest.raises(ValueError, match=message) as error:
        run(dynamic(text, functions=functions), 1)
    if place:
        assert error.value.place == place


def test_settings():
    with pytest.raises(ValueError, match="every WHILE says itself"):
        dynamic("M 0", most=3)
    with pytest.raises(ValueError, match="functions is only for a text"):
        dynamic(lambda c: None, functions={})
    assert repr(dynamic("M 0")) == "<dynamic program program>"
    tree = parse("M 0")
    assert run(dynamic(tree), 1) == run(dynamic("M 0"), 1)


def test_names_of_texts():
    """Different texts have different names as long as they are in use."""

    def name(program):
        return program.function.__code__.co_filename

    gc.collect()  # other tests may have left programs whose names would become free in between
    text = "R 0\nTICK 9"
    a, b, c = (dynamic(text.replace("9", x)) for x in ("", "# one", ""))
    assert name(a) == name(c) != name(b)
    file = name(a)
    del a
    gc.collect()
    assert linecache.getline(file, 1) == "R 0\n"
    del c
    gc.collect()
    assert linecache.getline(file, 1) == "" and linecache.getline(name(b), 2) == "TICK # one\n"
    assert name(dynamic("H 0")) == file


def test_messages_have_the_line_of_the_text():
    end = "M 1\nOBSERVABLE_INCLUDE(0) rec[-1]"
    with pytest.raises(
        ValueError, match=r"'DETECTOR rec\[-1\]' in the text at line 2 of <program.*>"
    ):
        PathSum(dynamic(f"\nH 0\nM 0\nDETECTOR rec[-1]\n{end}"))
    with pytest.raises(ValueError, match="line 5 of <program.*>"):
        PathSum(dynamic(f"H 0\nM 0\nIF 1 {{\nTICK\nDETECTOR rec[-1] rec[-1] rec[-1]\n}}\n{end}"))
