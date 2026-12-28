"""Decoders from a text: every part of the language does what Python does, what the text promises
holds, and an error in it has a message with its place.
"""

import itertools
import pickle
import random
import re
import textwrap
from typing import ClassVar

import numpy as np
import pymatching
import pytest
import stim

from scalerqec import decoder_language, logical_error_rate
from scalerqec.certified import Refused
from scalerqec.decoder_language import Graph, Size, decoder, union_find
from scalerqec.decoding import Decoder
from scalerqec.Monte.monteLER import MonteLERcalc
from scalerqec.rare import Elimination, Exact, Experiment, exact, monte_carlo, stratified
from scalerqec.Symbolic.symbolicLER import SymbolicLERcalc
from tests.test_decoders.small import tried

GREEDY = textwrap.dedent(decoder_language.__doc__.split("'''")[1])
WORDS = stim.DetectorErrorModel("error(0.01) D0 L31\ndetector D63")  # the syndrome is two inputs


def surface(distance: int, rounds: int, p: float = 0.004) -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=distance,
        rounds=rounds,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
    )


def answer(text: str, *inputs: int) -> int | None:
    """The answer of a program whose syndrome has these two words, or None if it has none."""
    det = np.array(inputs, dtype="<u4").view(np.uint8)[None]
    predicted, silent = tried(text)(WORDS).attempt(det)
    return None if silent[0] else int.from_bytes(predicted[0].tobytes(), "little")


def refuse(condition: bool) -> None:
    """What ``require`` does, in Python."""
    if condition:
        raise Refused("no answer")


def program(body: str, before: str = "") -> str:
    """A decoder that has the two words of the syndrome in ``a`` and ``b``."""
    return f"""{before}
decoder Test (g : Graph₂, s : Syndrome) ⊨ total ≔ {{
  array t[8] ; bits u[40] ; a ← 0 ; b ← 0 ; a ← a + (t[0] + u[0]) ;
  for i < 32 {{ a ← a | (s[i] << i) ; b ← b | (s[i + 32] << i) }} ;
  {body}
}}"""  # an array that nobody reads would be an error


PARTS = """
def least(x, y, t) ≔ { t[2] ← t[2] + 1 ; z ← x ; if y < x { z ← y } ; return z }
def stir(x, t, u) ≔ {
  if x > 9 { least(x, 5, t) ; u[x & 31] ← u[x & 31] ⊕ 1 } ;
  t[x & 7] ← t[x & 7] ⊕ 3 ;
  return 0
}"""


def least(x: int, y: int, t: list[int]) -> int:
    """The first one of `PARTS` in Python."""
    t[2] = (t[2] + 1) % 2**32
    return min(x, y)


def stir(x: int, t: list[int], u: list[int]) -> None:
    """The second one."""
    if x > 9:
        least(x, 5, t)
        u[x & 31] ^= 1
    t[x & 7] ^= 3


class Writer:
    """Random programs in the language, with calls of `PARTS`, and the same ones in Python."""

    signed = "(({0} ^ 1 << 31) - (1 << 31))"
    operations: ClassVar[dict[str, str]] = {
        "+": "{0} + {1}",
        "-": "{0} - {1}",
        "*": "{0} * {1}",
        "&": "{0} & {1}",
        "|": "{0} | {1}",
        "⊕": "{0} ^ {1}",
        "<<": "{0} << ({1} & 31)",
        ">>": "{0} >> ({1} & 31)",
        ">>±": signed + " >> ({1} & 31)",
        "<": "int({0} < {1})",
        "≤": "int({0} <= {1})",
        ">": "int({0} > {1})",
        "≥": "int({0} >= {1})",
        "=": "int({0} == {1})",
        "≠": "int({0} != {1})",
        "<±": f"int({signed} < {signed.replace('{0}', '{1}')})",
        "≥±": f"int({signed} >= {signed.replace('{0}', '{1}')})",
        "∧": "int({0} != 0 and {1} != 0)",
        "∨": "int({0} != 0 or {1} != 0)",
    }

    def __init__(self, seed: int):
        self.random = random.Random(seed)
        self.names = ["a", "b"]
        self.fixed: list[str] = []
        self.count = itertools.count()

    def value(self, depth: int = 3) -> tuple[str, str]:
        r = self.random
        kind = r.random()
        if depth == 0 or kind < 0.25:
            number = r.choice([0, 1, 2, 31, 255, 2047, 2048, 65536, 2**31, 2**32 - 1])
            name = r.choice(self.names + self.fixed)
            return (name, name) if r.random() < 0.6 else (str(number), str(number))
        x, y = self.value(depth - 1)
        if kind < 0.35:
            return f"t[({x}) & 7]", f"t[({y}) & 7]"
        if kind < 0.45:
            return f"u[({x}) & 31]", f"u[({y}) & 31]"
        if kind < 0.5:
            return f"(¬({x}))", f"int(({y}) == 0)"
        z, w = self.value(depth - 1)
        name = r.choice(list(self.operations))
        return (
            f"({x}) {name} ({z})",
            f"({self.operations[name].format(f'({y})', f'({w})')}) % 2**32",
        )

    def block(self, depth: int, indent: str) -> tuple[list[str], list[str]]:
        known, texts, lines = list(self.names), [], []
        for _ in range(self.random.randint(1, 4)):
            text, more = self.statement(depth, indent)
            texts.append(text)
            lines += more
        self.names = known  # a name belongs to its block
        return texts, lines

    def call(self, x: str, y: str, indent: str) -> tuple[str, list[str]]:
        """A call. If its result goes into an array, the place is read before it."""
        (i, j), (z, w), name = self.value(1), self.value(1), self.random.choice(self.names)
        text, line = f"least({x}, {z}, t)", f"least({y}, {w}, t)"
        return self.random.choice(
            [
                (text, [indent + line]),
                (f"stir({x}, t, u)", [f"{indent}stir({y}, t, u)"]),
                (f"{name} ← {text}", [f"{indent}{name} = {line}"]),
                (
                    f"t[({i}) & 7] ← {text}",
                    [
                        f"{indent}place = ({j}) & 7",
                        f"{indent}value = {line}",
                        f"{indent}t[place] = value",
                    ],
                ),
            ]
        )

    def statement(self, depth: int, indent: str) -> tuple[str, list[str]]:
        r = self.random
        kind = r.random()
        x, y = self.value()
        if r.random() < 0.15:
            return self.call(x, y, indent)
        if kind < 0.35 or depth == 0:
            name = r.choice(self.names)
            return f"{name} ← {x}", [f"{indent}{name} = {y}"]
        if kind < 0.5:
            i, j = self.value(1)
            return f"t[({i}) & 7] ← {x}", [f"{indent}place = ({j}) & 7", f"{indent}t[place] = {y}"]
        if kind < 0.6:
            i, j = self.value(1)
            return (
                f"u[({i}) & 31] ← {x}",
                [f"{indent}place = ({j}) & 31", f"{indent}u[place] = ({y}) & 1"],
            )
        if kind < 0.65:
            name = f"v{next(self.count)}"
            self.names.append(name)  # `_` is not needed: it is read here
            return f"{name} ← {x} ; b ← b ⊕ {name}", [
                f"{indent}{name} = {y}",
                f"{indent}b ^= {name}",
            ]
        if kind < 0.8:
            texts, lines = self.block(depth - 1, indent + " ")
            others, more = self.block(depth - 1, indent + " ")
            return (
                f"if {x} {{ {' ; '.join(texts)} }} else {{ {' ; '.join(others)} }}",
                [f"{indent}if {y}:", *lines, f"{indent}else:", *more],
            )
        name, turns = f"i{next(self.count)}", r.randint(0, 4)
        self.fixed.append(name)
        texts, lines = self.block(depth - 1, indent + " ")
        self.fixed.remove(name)
        if kind < 0.9:
            return (
                f"for {name} < {turns} {{ b ← b + {name} ; {' ; '.join(texts)} }}",
                [
                    f"{indent}for {name} in range({turns}):",
                    f"{indent} b = (b + {name}) % 2**32",
                    *lines,
                ],
            )
        return (
            f"{name} ← 0 ; while {name} < {turns} max 9 {{ {' ; '.join(texts)} ; {name} ← {name} + 1 }}",
            [
                f"{indent}{name} = 0",
                f"{indent}while {name} < {turns}:",
                *lines,
                f"{indent} {name} += 1",
            ],
        )


@pytest.mark.parametrize("seed", range(60))
def test_random_programs_do_what_python_does(seed):
    writer = Writer(seed)
    texts, lines = writer.block(3, "")
    total = "a ⊕ b ⊕ u[7]" + "".join(f" ⊕ t[{i}]" for i in range(8))
    text = program(" ; ".join(texts) + f" ; return {total}", PARTS)
    for _ in range(3):
        a, b = (writer.random.choice([0, 1, writer.random.getrandbits(32)]) for _ in range(2))
        state = {"a": a, "b": b, "t": [0] * 8, "u": [0] * 40, "least": least, "stir": stir}
        exec("\n".join(lines), state)
        expected = state["a"] ^ state["b"] ^ state["u"][7]
        for word in state["t"]:
            expected ^= word
        assert answer(text, a, b) == expected, text


@pytest.mark.parametrize("seed", range(60))
def test_a_check_is_left_out_only_if_its_outcome_is_known(seed):
    """The compiler drops a check that stands there twice. What it compares can have changed since."""
    r, count = random.Random(seed), itertools.count()
    limit = r.choice(["b", "t[b]", "t[a]", "t[2]"])  # the same one everywhere

    def steps(depth: int, indent: str) -> tuple[list[str], list[str]]:
        texts, lines = [], []
        for _ in range(r.randint(2, 5)):
            kind = r.random()
            if kind < 0.35:
                texts.append(f"require a < {limit}")
                lines.append(f"{indent}refuse(a >= {limit})")
            elif kind < 0.75 or depth == 0:
                name, value = r.choice(["b", "t[b]", "t[a]", "t[2]"]), r.choice(["b + 1", "0", "7"])
                if r.random() < 0.2:
                    name, value = "a", "a + 7"
                texts.append(f"{name} ← ({value}) & 7")
                lines.append(f"{indent}{name} = ({value}) & 7")
            else:
                inner, more = steps(depth - 1, indent + " ")
                name = f"i{next(count)}"
                loop = r.random() < 0.5
                head = f"for _{name} < 2" if loop else f"if a < {limit}"
                texts.append(f"{head} {{ {' ; '.join(inner)} }}")
                head = f"for {name} in range(2)" if loop else head
                lines += [f"{indent}{head}:", *more]
        return texts, lines

    texts, lines = steps(2, "")
    start = " ; ".join(f"t[{i}] ← {7 - i // 2}" for i in range(8))
    text = program(f"{start} ; {' ; '.join(texts)} ; return (a << 3) | b")
    code = compile("\n".join(lines), "steps", "exec")
    for a, b in itertools.product(range(3), (1, 3, 5)):
        state = {"a": a, "b": b, "t": [7 - i // 2 for i in range(8)], "refuse": refuse}
        try:
            exec(code, state)
            expected = state["a"] << 3 | state["b"]
        except Refused:
            expected = None
        assert answer(text, a, b) == expected, text


def test_definitions():
    """A definition has names of its own, and gets arrays as they are."""
    before = """
    def least(x, y) ≔ { c ← x ; if y < x { c ← y } ; return c }
    def fill(where, x) ≔ { for i < 8 { where[i] ← x + i } ; m ← least(x, 5) ; return m }
    """
    body = "x ← least(b, a) ; y ← fill(t, x + 1) ; return (x * 100) + (y + t[7])"
    assert answer(program(body, before), 50, 3) == 300 + 4 + 11
    assert answer(program(body, before), 7, 9) == 700 + 5 + 15


def test_constants():
    """As values they are words, and as sizes they are numbers."""
    assert answer(program("return (0 - 1) + (a + b)"), 0, 0) == 2**32 - 1
    assert answer(program("return (65536 * 65537) + (a + b)"), 1, 1) == 65538
    assert (
        answer(program("c ← 2^5 - 2 ; for i < (3·4) - 2 { c ← c + i } ; return a + c"), 1, 0) == 76
    )
    with pytest.raises(ValueError, match="numbers with more than 32 bits"):
        answer(program("for i < 2^33 { a ← a + i } ; return a"), 0, 0)
    with pytest.raises(ValueError, match="there are no negative sizes"):
        answer(program("return a + (g.edges - 2)"), 0, 0)


def test_and_and_or_compute_the_right_side_only_if_it_matters():
    body = "c ← 7 ; if (a < 8) ∧ (t[a] = 0) { c ← 1 } ; if (a ≥ 8) ∨ (t[a] = 1) { c ← c + 2 } ; return c + (0 * b)"
    assert answer(program(body), 3, 0) == 1
    assert answer(program(body), 200, 0) == 9  # `t[200]` would end the program


@pytest.mark.parametrize(
    "body, inputs",
    [
        ("require a ; return b", (0, 1)),
        ("return t[a] + b", (8, 0)),
        ("u[a] ← 1 ; return b", (40, 0)),
        ("while a > 0 max 3 { a ← a - 1 } ; return b", (4, 0)),
        ("for a ≤ i < b max 3 { t[0] ← i } ; return t[0]", (0, 4)),
        ("for d ∈ g.ends[a] { b ← d } ; return b", (1, 0)),
    ],
)
def test_there_is_no_answer(body, inputs):
    assert answer(program(body), *inputs) is None
    fewer = [max(0, x - 1) for x in inputs]
    if "require" not in body:
        assert answer(program(body), *fewer) is not None


@pytest.mark.parametrize(
    "body, message",
    [
        ("return c", r"line 5, column 10: 'c' has no value here"),
        ("a ← 1 + b * 2 ; return a", "write parentheses to say which operation comes first"),
        ("c ← 1 ; return a", "the value of 'c' is never used"),
        ("if a { c ← 1 ; b ← c } ; return c", "'c' has no value here"),
        ("while a { a ← 0 } ; return b", "expected 'max'"),
        ("while a max b { a ← 0 } ; return b", "a number of turns can only depend on numbers and"),
        (
            "for i < b { a ← i } ; return a",
            "the turns of this loop do not follow from the graph",
        ),
        ("for i < 4 { i ← a } ; return b", "counts the turns of a loop, which only the loop"),
        ("return a ; b ← 1", "expected '}'"),
        ("g.flips[0] ← a ; return b", "a decoder cannot change the graph"),
        ("return t", "'t' is an array: write t"),
        ("return g.colour", "but no 'colour'"),
        ("for d < 2 { array x[3] } ; return a", "write 'array ...' at the start of the decoder"),
        ("while ← 3 ; return a", "expected"),
        ("return a^2", "powers are only for numbers and sizes of the graph"),
        ("return a $ b", "'\\$'"),
        ("b ← 4294967296 ; return b", "4294967296"),
    ],
)
def test_the_message_for_an_error_in_the_text(body, message):
    with pytest.raises(ValueError, match=message):
        decoder(program(body))


def test_names_and_recursion():
    with pytest.raises(ValueError, match="'while' is a word of the language"):
        decoder("def while(x) ≔ { return x }")
    with pytest.raises(ValueError, match="'f'"):  # no definition calls itself
        decoder(program("x ← f(1) ; return x", "def f(n) ≔ { m ← f(n) ; return m }"))
    with pytest.raises(ValueError, match="the promises are"):
        decoder(GREEDY.replace("total", "perfect"))


def reference(g: Graph, syndrome: np.ndarray) -> int | None:
    """The decoder ``Greedy`` in Python."""
    s, out = [int(x) for x in syndrome], 0
    for _ in range(g.detectors + 1):
        if not any(s):
            return out
        near = [e for e, (ends, _, _) in enumerate(g.edges) if any(s[d] for d in ends)]
        if not near:
            return None
        ends, flips, _ = g.edges[min(near, key=lambda e: g.edges[e][2])]
        for d in ends:
            s[d] ^= 1
        out ^= flips
    return None


@pytest.mark.parametrize("split", [True, False])
def test_greedy(split):
    """The example in the documentation, for edges and for errors with up to four detectors."""
    circuit = surface(3, 3)
    model = circuit.detector_error_model(decompose_errors=split)
    g, greedy = Graph.of(model), tried(GREEDY if split else GREEDY.replace("Graph₂", "Graph"))
    det = circuit.compile_detector_sampler(seed=1).sample(200)
    predicted, silent = greedy(model).attempt(np.packbits(det, axis=1, bitorder="little"))
    found = [None if no else int(row[0]) for row, no in zip(predicted, silent)]
    assert found == [reference(g, row) for row in det]
    assert any(found)


def test_the_text_says_which_graph_it_takes():
    """In a Graph an error is one edge, also if Stim has split it. In a Graph₂ its parts are the edges."""
    split = stim.DetectorErrorModel("error(0.1) D0 D1 ^ D2 L0\nerror(0.1) D0 D1\nerror(0.1) D2 L0")
    text = "decoder First (g : Graph, s : Syndrome) ⊨ total ≔ { return g.flips[0] & s[0] }"
    for graph, edges in ("Graph", 3), ("Graph₂", 2), ("Graph2", 2):
        ours = tried(text.replace("Graph", graph))
        assert ours.pairs == (edges == 2)
        assert ours.program == tried(str(ours.program)).program
        g = ours.graph(split)
        assert len(g.edges) == edges
        assert max(len(ends) for ends, _, _ in g.edges) == edges
        if edges == 3:  # a text may rely on this order
            assert [ends for ends, _, _ in g.edges] == [(0, 1), (0, 1, 2), (2,)]
    whole = stim.DetectorErrorModel("error(0.1) D0 D1 D2 L0")
    assert len(tried(text).graph(whole).edges) == 1
    with pytest.raises(ValueError, match="takes a Graph₂, .* flips the detectors 0, 1 and 2"):
        tried(text.replace("Graph", "Graph₂"))(whole)


def test_union_find():
    """It corrects every single edge, it is about as good as matching, and it keeps its promise."""
    circuit = surface(3, 3)
    model = circuit.detector_error_model(decompose_errors=True)
    written, g = union_find(), Graph.of(model)
    built = written(model)
    single = np.zeros((len(g.edges), g.detectors), dtype=bool)
    for row, (ends, _, _) in zip(single, g.edges):
        row[list(ends)] = True
    assert built.decode_batch(single)[:, 0].tolist() == [flips for _, flips, _ in g.edges]
    det, obs = circuit.compile_detector_sampler(seed=1).sample(20_000, separate_observables=True)
    wrong = (built.decode_batch(det) != obs).sum()
    assert wrong < 1.3 * (pymatching.Matching(model).decode_batch(det) != obs).sum()
    noise = np.random.default_rng(2).integers(0, 256, (500, 3), dtype=np.uint8)
    steps = built._run(noise, 1)[2]
    assert steps.max() <= written.steps(g) <= 200 * (len(g.edges) + 100) ** 2
    assert (
        built.replay(det[:3])
        == built._run(np.packbits(det[:3], axis=1, bitorder="little"), 1)[2].sum()
    )


def test_the_promised_steps_hold():
    """A program that needs more has no answer."""
    slow = program("while a > 0 max 1000000 { a ← a - 1 } ; return b")
    fast = slow.replace("total", "total, steps ≤ 3000 + g.edges")
    assert answer(slow, 5000, 1) == 1 and answer(fast, 5000, 1) is None and answer(fast, 9, 1) == 1
    g = Graph.of(WORDS)
    assert decoder(fast).steps(g) <= 3001 < decoder(slow).steps(g)
    built = tried(fast)(WORDS)
    every = np.full((1, 8), 255, dtype=np.uint8)
    assert built._run(every, 1)[2][0] <= 3001
    with pytest.raises(ValueError, match="promises at most 5 steps"):
        tried(slow.replace("total", "steps ≤ 5"))(WORDS)


def test_a_shot_without_an_answer_counts_as_wrong():
    text = """decoder Few (g : Graph₂, s : Syndrome) ≔ {
      n ← 0 ; for d < g.detectors { n ← n + s[d] } ; require n < 3 ; return 0 }"""
    circuit = surface(3, 2, 0.01)
    det, obs = circuit.compile_detector_sampler(seed=3).sample(
        5000, separate_observables=True, bit_packed=True
    )
    silent = np.unpackbits(det, axis=1).sum(axis=1) >= 3
    assert 0.05 < silent.mean() < 0.95
    for remember in (None, False):
        inner = Decoder(circuit, tried(text), remember=remember)
        assert (inner.failures(det, obs) == (silent | (obs[:, 0] != 0))).all()
    with pytest.raises(Refused, match="Few has no answer for shot"):
        inner._decoder.decode_batch(det, bit_packed_shots=True)
    rates = [
        Exact(Experiment(circuit, tried(text))).ler(),
        Elimination(Experiment(circuit, tried(text))).ler(),
        SymbolicLERcalc(decoder=tried(text)).calculate_LER_from_stim_circuit(circuit),
    ]
    assert rates == pytest.approx([rates[0]] * 3, rel=1e-9)
    shots = monte_carlo(Experiment(circuit, tried(text)), shots=40_000, seed=1)
    assert shots.ler == pytest.approx(rates[0], abs=5 * (rates[0] / 40_000) ** 0.5)
    assert rates[0] > silent.mean()


def test_every_method_says_how_many_shots_had_no_answer(tmp_path, capsys):
    text = """decoder Few (g : Graph₂, s : Syndrome) ≔ {
      n ← 0 ; for d < g.detectors { n ← n + s[d] } ; require n < 3 ; return 0 }"""
    circuit = surface(3, 2, 0.01)

    def said(estimate) -> tuple[int, int]:
        (warning,) = (w for w in estimate.warnings if "no answer" in w)
        assert warning.startswith("Few had no answer for ")
        n, total = re.search(r"([\d,]+) of the ([\d,]+) ", warning).groups()
        return int(n.replace(",", "")), int(total.replace(",", ""))

    def new(**options) -> Experiment:
        return Experiment(circuit, tried(text), **options)

    # exactly: how many syndromes, and how probable they are
    det = circuit.compile_detector_sampler(seed=2).sample(100_000)
    share = (det.sum(axis=1) >= 3).mean()
    for result in (exact(new()), logical_error_rate(circuit, decoder=tried(text))):
        assert result.method == "exact"
        n, total = said(result)
        bits = int(np.log2(total))
        assert total == 2**bits and n == total - 1 - bits - bits * (bits - 1) // 2
        (warning,) = (w for w in result.warnings if "no answer" in w)
        p = float(re.search(r"probability (\S+)", warning)[1])
        assert p == pytest.approx(share, rel=0.06)
    assert Elimination(new()).warnings() == Exact(new()).warnings() != ()
    capsys.readouterr()
    SymbolicLERcalc(decoder=tried(text)).calculate_LER_from_stim_circuit(circuit)
    assert f"Few had no answer for {n:,} of the {total:,} syndromes" in capsys.readouterr().out

    # samples: of the shots with detection events, also if other processes judge them
    n, total = said(monte_carlo(new(), shots=20_000, seed=1))
    assert n / 20_000 == pytest.approx(share, rel=0.1) and total < 20_000
    with new(workers=2) as experiment:
        two = monte_carlo(experiment, shots=20_000, seed=1)
    assert said(two) == (n, total)
    assert said(stratified(new(), shots=5000, seed=1))[0] > 0
    calculator = MonteLERcalc(samplebudget=20_000, MIN_NUM_LE_EVENT=10**6, decoder=tried(text))
    ler = calculator.calculate_LER_from_stim_circuit(circuit)
    assert said(calculator.estimate)[0] / 20_000 == pytest.approx(share, rel=0.1)
    (path := tmp_path / "few.stim").write_text(str(circuit), encoding="utf-8")
    theirs = MonteLERcalc(MIN_NUM_LE_EVENT=4000, decoder=tried(text), workers=1, seed=1)
    assert theirs.calculate_LER_from_file_sinter(20_000, path) == pytest.approx(ler, rel=0.15)
    assert said(theirs.estimate)[0] > 0

    # nothing to say
    assert not [w for w in exact(Experiment(circuit)).warnings if "no answer" in w]
    # no answer if nothing happened: all quiet shots are among them
    never = "decoder Never (g : Graph₂, s : Syndrome) ≔ { require s[0] > 1 ; return 0 }"
    result = monte_carlo(Experiment(circuit, tried(never)), shots=1000, seed=1)
    assert result.ler == 1 and "for 1,000 of the 1,000 shots" in str(result)


def test_other_processes_can_have_it():
    model = surface(3, 1).detector_error_model(decompose_errors=True)
    built = pickle.loads(pickle.dumps(union_find()(model)))
    det = np.eye(built.num_detectors, dtype=bool)
    assert (built.decode_batch(det) == union_find()(model).decode_batch(det)).all()


def test_the_graph():
    model = stim.DetectorErrorModel("""
        error(0.1) D0 D1 ^ D2 L0
        error(0.1) D0 D1
        error(0.2) D1 D1 D3 L1
        error(0) D3
        error(0.1) L0
        detector D4
    """)
    g = Graph.of(model)
    weight = {0.1: 141, 0.18: 97, 0.2: 89}
    assert g.edges == [((0, 1), 0, weight[0.18]), ((2,), 1, weight[0.1]), ((3,), 2, weight[0.2])]
    assert (g.detectors, g.observables, g.near) == (5, 2, [[0], [0], [1], [2], []])


def test_sizes():
    g = Graph(4, 1, [((0, 1), 0, 5)])
    size = Size(name="detectors").then("−", Size(name="edges")).then("^", Size(3))
    assert size(g) == 27 and str(size) == "(g.detectors − g.edges)³"
    with pytest.raises(ValueError, match="there are no negative sizes"):
        Size(name="edges").then("−", Size(name="detectors"))(g)
