"""Decoders as Python functions: the same program as from the text, the same answers, and an error for everything else."""

import importlib.util
import inspect
import itertools
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from scalerqec import decoder_tree, decoders, logical_error_rate
from scalerqec.decoder_language import (
    Errors,
    Graph,
    L,
    Syndrome,
    WrittenDecoder,
    WrittenProgram,
    answer,
    array,
    at_most,
    boundary,
    decoder,
    ensures,
    invariant,
    part,
    require,
    requires,
    signed,
    size,
    steps,
    total,
    union_find,
)
from tests.fair import covers
from tests.test_decoders.in_lean import compiled
from tests.test_decoders.small import surface, tried
from verified.decoders import records

HEAD = "from scalerqec.decoder_language import *\n"
HUGE = 0xFFFFFFFF


def G(g):
    return (
        g.edges == g.detectors + 1
        and all(g.near[d] == {d, d + 1} for d in range(g.detectors))
        and all(g.flips[e] == (e == 0) for e in range(g.edges))
    )


@decoder
def Majority(g: Graph, s: Syndrome, T: Errors):
    requires(s == boundary(T), 2 * size(T) < g.edges, G(g))
    ensures(total, answer == L(T))
    x = 0
    w = 0
    for d in range(g.detectors):
        invariant(x == T[0] ^ T[d])
        invariant(w == sum(T[0] ^ T[i] for i in range(1, d + 1)))
        x ^= s[d]
        w += x
    return w > g.detectors - w


@part
def switch(g, s, e, on):
    """The detectors of an edge. It has no return."""
    if on:
        for d in g.ends[e]:
            s[d] ^= 1


@part
def flipped(g, s, e):
    """How many ends of an edge fired."""
    odd = 0
    for d in g.ends[e]:
        odd += s[d]
    return odd


@decoder
def greedy(g: Graph, s: Syndrome):
    """The lightest edge at a detector that fired, again and again."""
    ensures(total, steps <= 100 * (g.edges + 9) ** 2)
    out = 0
    left = 0
    for d in range(g.detectors):
        left += s[d]
    while left > 0:
        at_most(g.detectors)  # one edge in each turn
        best = HUGE
        pick = 0
        for e in range(g.edges):
            odd = flipped(g, s, e)
            if odd > 0 and g.weight[e] < best:
                best = g.weight[e]
                pick = e
        require(best < HUGE)
        print("left", left, "edge", pick)
        for d in g.ends[pick]:
            left = (left + 1) - 2 * s[d]
        switch(g, s, pick, 1)
        nothing = switch(g, s, pick, 0)
        out ^= g.flips[pick] + nothing
    return out


def loaded(folder: Path, source: str, name: str = "written_here"):
    """A module with this source, from a file, because the source of a function is read again."""
    path = folder / f"{name}.py"
    path.write_text(HEAD + source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    finally:
        del sys.modules[name]
    return module


def both(d: WrittenDecoder, g, rows: np.ndarray) -> int:
    """The compiled program and the function have the same answers for these syndromes. How many there are."""
    try:
        program = WrittenProgram(d.compile(unproved=True), g)
    except ValueError as error:  # a size is negative, or too large for a word
        with pytest.raises(ValueError, match=re.escape(str(error))):
            d.run_in_python(g, rows[0])
        return 0
    predicted, silent = program.attempt(np.packbits(rows, axis=1, bitorder="little"))
    mask = (1 << g.observables) - 1
    ours = [
        None if q else int.from_bytes(row, "little") & mask for q, row in zip(silent, predicted)
    ]
    theirs = [d.run_in_python(g, row) for row in rows]
    assert ours == theirs, f"{g}\n{d}"
    return sum(x is not None for x in ours)


# ---------------------------------------------------------------- the same object as from the text


def test_the_function_is_the_text_of_the_guide():
    """The page has the function and what `print` shows. Both are the same program with the same theorem in Lean, which has
    a record.
    """
    text = decoder(
        re.search(
            r"```text\n(decoder Majority .*?)```", records.PAGE.read_text("utf-8"), re.DOTALL
        )[1]
    )
    assert records.documented()[0] == text and text.name == "Majority" == Majority.name
    assert Majority == text and hash(Majority) == hash(text) and Majority.tree == text.tree
    assert Majority.lean == text.lean and Majority.proof.recorded
    assert Majority.derivation == text.derivation


@pytest.mark.parametrize("k", range(6))
def test_there_and_back(tmp_path, k):
    """Every decoder of the documentation and of the package, from its text to a function, and from this to the text."""
    d = [*records.documented(), records.described(), union_find(), decoders.blossom()][k]
    again = getattr(loaded(tmp_path, d.python), d.name)
    assert again == d and again.lean == d.lean and again.python == d.python
    assert again.proof.recorded == d.proof.recorded


def test_what_is_written_is_what_was_read():
    """`python` gives the function back, with the condition ``G`` above it."""
    here = inspect.getsource(sys.modules[__name__])
    helper, whole = Majority.python.split("\n\n\n", 1)
    assert helper.strip() in here and whole.strip() in here
    assert Majority.source in here


def test_a_function_is_a_decoder_for_all_methods(capsys):
    circuit = surface(3, 2, 0.004)
    model = circuit.detector_error_model(decompose_errors=True)
    ours = greedy.compile(unproved=True)
    assert ours == tried(str(greedy.program)) and ours.source == greedy.source
    # with enough time the answer is exact, so the number has all its digits
    assert covers(logical_error_rate(circuit, decoder=ours, seed=1), 0.10760039088063189)
    capsys.readouterr()
    rows = circuit.compile_detector_sampler(seed=2).sample(200)
    assert both(greedy, Graph.of(model), rows) == 200
    assert "left 2 edge" in capsys.readouterr().out  # the function runs in Python, with its prints
    again = pickle.loads(pickle.dumps(greedy))  # for other processes
    assert again.tree == greedy.tree and np.array_equal(again.code, greedy.code)
    assert again == greedy == decoder(str(greedy.program)) and greedy != Majority


def test_what_is_printed():
    text = str(greedy.program)
    assert text.startswith("-- The lightest edge at a detector that fired, again and again.\n")
    assert "decoder greedy (g : Graph, s : Syndrome) ⊨ total, steps ≤ 100·(g.edges + 9)² ≔" in text
    assert "def flipped(g, s, e) ≔ {" in text and "print" not in text and "0xffffffff" in text
    assert greedy.source.startswith("@decoder\n") and "at_most(g.detectors)  # one" in greedy.source
    assert decoder_tree.tree(text) == greedy.tree
    assert "@part\ndef flipped(g, s, e):" in greedy.python and repr(flipped) == str(flipped.tree)


# ---------------------------------------------------------------- promises


SOME = "answer is None or any(boundary(C) == s and answer == L(C) for C in Errors)"
LEAST = (
    "answer is None or any(boundary(C) == s and answer == L(C)"
    " and all(weight(C) <= weight(T){} for T in Errors if boundary(T) == s) for C in Errors)"
)
LOWEST = (
    "answer is None or any(boundary(C) == s and answer == L(C) and all(all(any(g.weight[e] <= g.weight[i]"
    " for i in T) for e in C) for T in Errors if boundary(T) == s) for C in Errors)"
)
LIKELIEST = (
    "answer is None or all(ℙ(boundary(T) == s and L(T) == o for T in Errors)"
    " <= ℙ(boundary(T) == s and L(T) == answer for T in Errors) + g.edges / 2**30 for o in ℕ)"
)


@pytest.mark.parametrize(
    ("said", "text"),
    [
        ("ensures(total, steps <= 9 * g.edges)", "total, steps ≤ 9·g.edges"),
        (
            "requires(s == boundary(T), size(T) <= 1)\n    ensures(answer == L(T))",
            "∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }",
        ),
        (
            "ensures(total)\n    ensures(answer == L(T), when=s == boundary(T) and size(T) <= 1)\n"
            "    ensures(answer == L(T), when=s == boundary(T) and 2 * weight(T) < g.distance)",
            "total, ∀ T, |T| ≤ 1: { s = ∂T } ↦ { c = L(T) }, "
            "∀ T, 2·weight(T) < g.distance: { s = ∂T } ↦ { c = L(T) }",
        ),
        (f"ensures({SOME})", "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) }"),
        (
            f"ensures({LEAST.format('')})",
            "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) }",
        ),
        (
            f"ensures({LEAST.format(' + 4')})",
            "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) + 4 }",
        ),
        (
            f"ensures({LEAST.format(' + dB(3)')})",
            "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → weight(C) ≤ weight(T) + 3 dB }",
        ),
        (
            f"ensures({LEAST.format('').replace('weight', 'size')})",
            "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → |C| ≤ |T| }",
        ),
        (
            "requires(s == boundary(T), size(T) <= 4, all(size(g.near[d]) <= 6 for d in range(g.detectors)))\n"
            "    ensures(answer is not None)",
            "∀ T, |T| ≤ 4 ∧ ∀ d < g.detectors, |g.near[d]| ≤ 6: { s = ∂T } ↦ { c ≠ ⊥ }",
        ),
        ("ensures(assume(total))", "assume total"),
        (
            "requires(s == boundary(T), size(T) <= 1)\n    ensures(answer is not None)",
            "∀ T, |T| ≤ 1: { s = ∂T } ↦ { c ≠ ⊥ }",
        ),
        (
            "requires(s == boundary(T), 2 ** g.detectors < 2**30)\n"
            "    ensures(answer == L(T), assume(answer is not None))",
            "∀ T, 2^g.detectors < 2³⁰: { s = ∂T } ↦ { c = L(T) }, "
            "assume ∀ T, 2^g.detectors < 2³⁰: { s = ∂T } ↦ { c ≠ ⊥ }",
        ),
        (
            f"ensures({LOWEST})",
            "{ any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) ∧ ∀ T, ∂T = s → "
            "∀ e ∈ C, ∃ i ∈ T, g.weight[e] ≤ g.weight[i] }",
        ),
        (
            f"ensures({LIKELIEST})",
            "{ any s } ↦ { c = ⊥ ∨ ∀ o, ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + g.edges/2³⁰ }",
        ),
        (
            f"ensures({LIKELIEST.replace('ℙ', 'P').replace('g.edges', '7')})",
            "{ any s } ↦ { c = ⊥ ∨ ∀ o, ℙ[∂T = s ∧ L(T) = o] ≤ ℙ[∂T = s ∧ L(T) = c] + 7/2³⁰ }",
        ),
    ],
)
def test_every_promise(tmp_path, said, text):
    """Each one is the promise of the text, and the way back gives the same function."""
    T = ", T: Errors" if "== boundary(T)" in said else ""
    source = f"@decoder\ndef test(g: Graph, s: Syndrome{T}):\n    {said}\n    return s[0]\n"
    d = loaded(tmp_path, source).test
    assert d.tree == decoder_tree.tree(
        f"decoder test (g : Graph, s : Syndrome) ⊨ {text} ≔ {{\n  return s[0]\n}}"
    )
    assert loaded(tmp_path, d.python).test == d


@pytest.mark.parametrize(
    ("head", "message", "line"),
    [
        ("@decoder\ndef f(g: Graph):", "def Name(g: Graph, s: Syndrome)", 1),
        ("@decoder\ndef f(g: Syndrome, s: Graph):", "the first input is the graph", 1),
        ("@decoder\ndef f(g, s, k):", "is a set of errors in its promise, k: Errors", 1),
        ("@decoder\ndef f(g: Graph, s: Syndrome=0):", "are names, without * and =", 1),
        ("@decoder\ndef f(g: Graph, *s):", "the parameters of a function are names", 1),
        ("@part\ndef f(g, s, *, k):", "the parameters of a function are names", 1),
        ("@part\n@print\ndef f(g, s):", "the decorator stands directly above def", 0),
        ("@part\n@functools.cache\ndef f(g, s):", "the decorator stands directly above def", 0),
        ("@part\n@twice\ndef f(g, s):", "the decorator stands directly above def", 0),
        ("part(lambda g, s: 0)\ndef f():", "has to be a function that begins with def", 0),
        ("@decoder\nasync def f(g: Graph, s: Syndrome):", "has to be a function that begins", 0),
        ("@decoder\ndef invariant(g: Graph, s: Syndrome):", "is a word of the language", 1),
        ("@decoder\ndef f(g: Graph, s: Syndrome):\n    ensures(totl)", "'totl' has no value", 2),
        ("@decoder\ndef f(g: Graph, s: Syndrome):\n    ensures(1 < 2)", "no proof rules for", 2),
        (
            "@decoder\ndef f(g: Graph, s: Syndrome, T: Errors):\n    ensures(answer == L(T))",
            "s == boundary(T)",
            2,
        ),
        (
            "@decoder\ndef f(g: Graph, s: Syndrome, T: Errors):\n    requires(s == boundary(T))\n"
            "    ensures(total)",
            "T",
            2,
        ),
        (
            "@decoder\ndef f(g: Graph, s: Syndrome):\n    x = 1\n    requires(x == 1)",
            "requires(...) stands at the top of the function",
            3,
        ),
        (
            "@decoder\ndef f(g: Graph, s: Syndrome):\n    x = 1\n    ensures(total)\n    s[0] = x",
            "ensures(...) stands at the top of the function, or directly above return",
            3,
        ),
        ("@decoder\ndef f(g: Graph, s: Syndrome):\n    ensures(steps <= 2.5)", "whole", 2),
        (
            f"@decoder\ndef f(g: Graph, s: Syndrome):\n    ensures({LEAST.format(' + 1.5')})",
            "write a whole number after weight(T) +",
            2,
        ),
    ],
)
def test_the_first_lines(tmp_path, head, message, line):
    twice = """import functools
def twice(f):
    @functools.wraps(f)
    def again(*x):
        return f(*x)
    return again
"""
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        loaded(tmp_path, f"{twice}{head}\n    return s[0]\n")
    if line:  # 8 lines above
        assert f"written_here.py, line {8 + line}" in str(error.value)


# ---------------------------------------------------------------- the function runs in Python, too


@decoder
def odd(g: Graph, s: Syndrome):
    """What a word does at its ends: it goes on at the other end, and all else has no answer."""
    ensures(total, steps <= 3000)
    n = 0
    for d in range(g.detectors):
        n = 2 * n + s[d]
    t = array(3)
    x = 0
    if n == 1:
        x = n - 2 > n  # a difference below 0 is a large number
    if n == 2:
        x = 0xFFFFFFFF * 0xFFFFFFFF + 3 == 4
    if n == 3:
        x = (n << 31) + (n << 33) == 0x80000006
    if n == 4:
        x = signed(n - 5) < signed(n) and signed(n - 8) >> 1 == HUGE - 1
    if n == 6:
        x = t[n] + 1
    if n == 7:
        while x < 5:
            at_most(4)
            x += 1
    if n == 8:
        for x_of in range(3, n):
            at_most(5)
            x = x_of == 7
    if n == 9:
        t[n - 10] = 1
    if n == 10:
        require(x)
    if n == 11:
        while n:
            at_most(1000000)
            n |= 1
    return x


def test_the_words_of_the_machine():
    """In Python there are words of 32 bits, too, and the same cases without an answer."""
    g = Graph(4, 1, [])
    rows = np.array([[n >> 3 & 1, n >> 2 & 1, n >> 1 & 1, n & 1] for n in range(12)], np.uint8)
    answers = [0, 1, 1, 1, 1, 0, None, None, 1, None, None, None]
    assert [odd.run_in_python(g, row) for row in rows] == answers
    assert both(odd, g, rows) == 7


@pytest.mark.parametrize(
    "name", ["elimination", "one_turn", "one_turn_sweep", "fewest", "lightest", "likeliest"]
)
def test_whole_programs_run_in_python_too(tmp_path, name):
    """They have rows, powers and ghosts, and a graph with chances in the place of weights."""
    text = getattr(decoders, name)()
    d = getattr(loaded(tmp_path, text.python), text.name)
    r = np.random.default_rng(5)
    ends = [(0,), (0, 1), (0, 1, 2), (1, 3), (2, 3), (3,)]
    g = Graph(4, 2, [(e, int(r.integers(4)), int(r.integers(1, 2**30))) for e in ends])
    rows = np.array([[n >> d & 1 for d in range(4)] for n in range(16)], np.uint8)
    assert both(d, g, rows) == 16


def test_a_text_runs_in_python_too(tmp_path):
    """`python` is a function that runs, also if the decoder was a text."""
    with pytest.raises(ValueError, match="put it into a file"):
        union_find().run_in_python(Graph(1, 1, []), [0])
    d = loaded(tmp_path, union_find().python).UnionFind
    g = Graph.of(surface(3, 2, 0.004).detector_error_model(decompose_errors=True))
    rows = np.random.default_rng(3).integers(0, 2, (60, g.detectors), np.uint8)
    assert both(d, g, rows) > 50


def test_what_python_needs():
    with pytest.raises(ValueError, match="the graph has 2 detectors, and the syndrome 3"):
        greedy.run_in_python(Graph(2, 1, []), [0, 1, 0])
    with pytest.raises(ValueError, match="only a decoder can call it"):
        flipped(1, 2, 3)
    with pytest.raises(ValueError, match="array\\(n\\) can only stand in a function with"):
        array(3)
    names = {}
    exec("def unknown(g, s):\n    return 0", names)
    with pytest.raises(ValueError, match="write the function in a file or in a notebook, or give"):
        decoder(names["unknown"])


# ---------------------------------------------------------------- random functions

CHANGING = ["+", "-", "*", "&", "|", "^", "<<", ">>"]


class Writer:
    """Random functions."""

    def __init__(self, seed: int):
        self.random, self.count = random.Random(seed), itertools.count()
        self.names, self.fixed = ["a", "b"], ["g.edges"]

    def value(self, depth: int = 3) -> str:
        r = self.random
        kind = r.random()
        if depth == 0 or kind < 0.25:
            number = r.choice(["0", "1", "2", "31", "0xffff", "HUGE", "0x80000000", "2**31 - 1"])
            return r.choice(self.names + self.fixed) if r.random() < 0.6 else f"({number})"
        x, y = self.value(depth - 1), self.value(depth - 1)
        if kind < 0.35:
            return f"t[{x} & 7]"
        if kind < 0.38:
            return f"w[{x} & 3, {y} & 7]"
        if kind < 0.45:
            return f"u[{x} & 31]"
        if kind < 0.5:
            return f"(not {x})"
        if kind < 0.55:
            return f"g.weight[{x}]" if r.random() < 0.2 else f"({x} <= {y} and {y} < {x})"
        if kind < 0.6:
            return f"(signed({x}) {r.choice(['<', '<=', '>', '>='])} signed({y}))"
        if kind < 0.65:
            return f"(signed({x}) >> {y})"
        sign = r.choice([*CHANGING, "<", "<=", ">", ">=", "==", "!=", "and", "or"])
        return f"({x} {sign} {y})"

    def block(self, depth: int, indent: str) -> list[str]:
        known, lines = list(self.names), []
        for _ in range(self.random.randint(1, 4)):
            lines += [indent + line for line in self.statement(depth)]
        self.names = known
        return lines

    def statement(self, depth: int) -> list[str]:
        r = self.random
        kind, x = r.random(), self.value()
        to = r.choice([*self.names, f"t[{self.value(1)} & 7]", f"u[{self.value(1)} & 31]"])
        if r.random() < 0.02:
            to = f"t[{self.value(1)}]"
        elif r.random() < 0.1:
            to = f"w[{self.value(1)} & {r.choice([1, 3, 7])}, {self.value(1)} & 7]"
        if kind < 0.3 or depth == 0:
            return [f"{to} = {x}"]
        if kind < 0.45:
            return [f"{to} {r.choice(CHANGING)}= {x}"]
        if kind < 0.5:
            call = f"least({x}, {self.value(1)}, t)"
            return [r.choice([f"{to} = {call}", f"{to} = {call}", call, f"stir({x}, t, u)"])]
        if kind < 0.55:
            name = f"v{next(self.count)}"
            lines = [f"{name} = {x}", f"b ^= {name}"]
            self.names.append(name)
            return lines
        if kind < 0.57:
            return [f"require({x})"]
        if kind < 0.7:
            return [f"if {x}:", *self.block(depth - 1, " "), "else:", *self.block(depth - 1, " ")]
        name = f"i{next(self.count)}"
        self.fixed.append(name)
        body = self.block(depth - 1, " ")
        self.fixed.remove(name)
        if kind < 0.8:
            over = r.choice(
                ["range(3)", "range(1, g.edges)", "g.near[a & 1]", "range(g.detectors)"]
            )
            return [f"for {name} in {over}:", f" b += {name}", *body]
        if kind < 0.9:
            return [f"for {name} in range(a & 3, b & 7):", " at_most(4)", f" b ^= {name}", *body]
        limit = r.choice(["g.edges", "5", "g.detectors - 1"])
        head = [f"{name} = {self.value(1)} & 3", f"while {name} < 5:", f" at_most({limit})"]
        return [*head, *body, f" {name} += 1"]


PART = """HUGE = 0xffffffff
@part
def least(x, y, t):
    t[2] += 1
    z = x
    if y < x:
        z = y
    return z

@part
def stir(x, t, u):
    if x > 9:
        least(x, 5, t)
        u[x & 31] ^= 1
    t[x & 7] ^= 3

"""


def random_function(folder: Path, seed: int) -> WrittenDecoder:
    """The first one from this seed on that is not refused, because an expression is too deep or its order is not clear."""
    body = "\n".join(Writer(seed).block(3, "    "))
    sums = " ^ ".join(f"t[{i}]" for i in range(8))
    source = f"""{PART}@decoder
def test(g: Graph, s: Syndrome):
    ensures(total)
    t = array(8)
    u = bits(40)
    w = array(4, 8)
    a = 0
    b = 0
    for i in range(g.detectors):
        a = (a << 5) ^ (a >> 3) ^ s[i] * 0x9e3779b1
{body}
    return a ^ b ^ u[7] ^ w[3, 7] ^ {sums}
"""
    try:
        return loaded(folder, source).test
    except ValueError as error:
        assert re.search("an expression is too deep|the call can change what the place", str(error))
        return random_function(folder, seed + 1000)


@pytest.mark.parametrize("seed", range(40))
def test_random_functions_have_the_same_answers(tmp_path, seed):
    d = random_function(tmp_path, seed)
    assert decoder_tree.tree(str(d.program)) == d.tree
    assert loaded(tmp_path, d.python).test == d
    answers(d, seed)


def answers(d, seed):
    """For how many of 24 syndromes a random function has an answer. It is the same in Python and compiled."""
    r, found = np.random.default_rng(seed), 0
    for n, m in (2, 1), (3, 4), (6, 9):
        ends = [tuple(sorted({*map(int, r.integers(0, n, 2))})) for _ in range(m)]
        g = Graph(n, 32, [(e, int(r.integers(2**32)), int(r.integers(1, 2**32))) for e in ends])
        found += both(d, g, r.integers(0, 2, (8, n), np.uint8))
    return found


def test_lean_gives_random_functions_the_same_meaning(library, tmp_path):
    texts = [random_function(tmp_path, seed).lean for seed in range(12)]
    head = texts[0][: texts[0].index("/-- The text of")]
    for k, text in enumerate(texts):
        said = text[text.index("/-- The text of") : text.index("/-- The program test in DecoderIR")]
        assert "theorem text_named" in said
        head += f"namespace N{k}\n{said}\nend N{k}\n"
    compiled(library, tmp_path, "Random", head)


def test_most_have_an_answer(tmp_path):
    """If hardly one of them had an answer, the test before would say little."""
    seeds = range(12)
    assert sum(answers(random_function(tmp_path, seed), seed) for seed in seeds) > 12 * len(seeds)


# ---------------------------------------------------------------- what the language does not have


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ("x = a / 2", "there is no division: x >> 3 divides by 8"),
        ("x = a // 2", "there is no division"),
        ("x = a % 2", "there is no remainder: x & 7"),
        ("x = 0.5", "0.5 is no whole number"),
        ("x = -1", "words have no sign: write 0xffffffff"),
        ("x = ~a", "write x ^ 0xffffffff"),
        ("x = 0x100000000", "4294967296 is too large for a word"),
        ("x = [1, 2]", "there are no lists: array(n) has n words"),
        ("x = [i for i in range(3)]", "there are no lists"),
        ("x = t[1:2]", "there are no slices"),
        ("x = {}", "'{}' is not in the language"),
        ("x = 1 if a else 2", "write if and else as statements"),
        ("x = (y := 1)", "write the assignment as a statement of its own"),
        ("x = a is b", "compare with <, <=, >, >=, ==, !="),
        ("x = 1 < a < 3", "write a < b and b < c"),
        ("x = min(a, b)", "min(...) can only stand in a formula"),
        ("x = len(t)", "len cannot be called here"),
        ("x = np.sum(t)", "np.sum cannot be called here"),
        ("x = f(a) + 1", "a call stands alone"),
        ("x = f(x=a)", "give the values without their names"),
        ("x = f(a, b)", "f needs 1 value, not 2"),
        ("x = signed(a)", "signed(...) cannot stand here"),
        ("x = signed(a) < b", "write signed(a) < signed(b), and == without signed"),
        ("x = signed(a) == signed(b)", "write signed(a) < signed(b), and == without signed"),
        ("x = other", "'other' is not from this function. From outside there can be whole numbers"),
        ("x = less", "words have no sign"),
        ("x = nothing", "'nothing' has no value"),
        ("x = t", "t is an array, and an array has one name"),
        ("t = 1", "t is an array: write t[...]"),
        ("a = t.x", "only the graph has a property 'x', not t"),
        ("g.weight[0] = 1", "a decoder cannot change the graph"),
        ("x = array", "array cannot stand here"),
        ("t[0], x = array(2), 1", "write one assignment for each name"),
        ("t[0] = array(2)", "write name = array(n)"),
        ("a, b = b, a", "write one assignment for each name"),
        ("a = b = a + 1", "write one assignment for each name"),
        ("a = b = f(a)", "write one assignment for each name"),
        ("t[t[2]] = f(a)", "write x = f(...) first: the call can change what the place depends on"),
        ("a, b = t", "write one assignment for each name"),
        ("a, b = f(a)", "write one assignment for each name"),
        ("x = array(n=2)", "write array(n), or array(n, m) for n rows with m entries"),
        ("x = array(1, 2, 3)", "write array(n), or array(n, m)"),
        ("a = t[0, 1]", "this array has no rows"),
        ("a = t[0, 1, 2]", "'0, 1, 2' is not in the language"),
        ("a = g.weight[0, 1]", "'0, 1' is not in the language"),
        ("a = 2**b", "a power can only depend on numbers and on the graph"),
        ("x = array(a)", "a length can only depend on numbers and on the graph"),
        ("while a:\n  a -= 1", "a while needs a limit: write at_most(n) as its first line"),
        ("while a:\n  a -= 1\n  at_most(2)", "a while needs a limit"),
        ("at_most(2)", "at_most(...) stands in the first lines of a loop"),
        ("while a:\n  at_most(2)\n  break", "there is no break"),
        ("while a:\n  at_most(2)\n  continue", "there is no continue"),
        ("while a:\n  at_most(2)\n  invariant('a')", "there are no texts"),
        ("while a:\n  at_most(2)\nelse:\n  a = 1", "a loop has no else here"),
        (
            "for i in t:\n  a = 1",
            "a loop goes through range(n), range(a, b), g.ends[e] or g.near[d]",
        ),
        ("for i in range(1, 5, 2):\n  a = 1", "write range(n) or range(a, b)"),
        ("for i, j in t:\n  a = 1", "a loop has one variable"),
        ("for i in range(a):\n  b = 1", "add at_most(n)"),
        ("for i in range(3):\n  i = 1", "'i' counts the turns of a loop"),
        ("if a:\n  x = 1\n  b = x\na = x", "'x' has no value here"),
        ("return a", "return is the last statement of the function"),
        ("x = f(a)\nf(a, b)", "f needs 1 value, not 2"),
        ("assert a", "write require(...): then there is no answer"),
        ("def h(): pass", "write this function outside, with @part"),
        ("try:\n  a = 1\nexcept: pass", "nothing can be caught"),
        ("import os", "'import os' is not in the language"),
        ("a", "this statement does nothing"),
        ("max = 3", "'max' is a word of the language and no name"),
        ("xor = 3", "'xor' is a word of the language and no name"),
        (f"a = {'(1 + a * ' * 12}2{')' * 12}", "an expression is too deep"),
        ("x = 3", "the value of 'x' is never used"),
        ("a = u[t]", "'t' is an array: write t[...]"),
    ],
)
def test_what_is_refused(tmp_path, lines, message):
    """The error names the line of the function."""
    inside = "\n".join(f"    {line}" for line in lines.split("\n"))
    source = f"""import numpy as np
other, less = "text", -1
@part
def f(x):
    return x + 1

@decoder
def test(g: Graph, s: Syndrome):
    ensures(total)
    t = array(8)
    u = bits(3)
    a = s[0]
    b = 0
    t[0] = b
    u[0] = a
{inside}
    return a ^ t[0] ^ u[0]
"""
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        loaded(tmp_path, source)
    first = 17
    line = int(str(error.value).split("written_here.py, line ")[1].split(":")[0].split(",")[0])
    assert first <= line <= first + lines.count("\n")
