"""Decoders as Python functions: the same text, the same answers, and an error for everything else."""

import importlib.util
import itertools
import pickle
import random
import re
import sys
from pathlib import Path

import numpy as np
import pytest

from scalerqec import decoder_tree, decoders, logical_error_rate
from scalerqec.decoder_language import Graph, WrittenProgram, union_find
from scalerqec.decoder_python import (
    PythonDecoder,
    array,
    at_most,
    bits,
    decoder,
    ghost,
    invariant,
    part,
    require,
    signed,
)
from tests.test_decoders.in_lean import compiled
from tests.test_decoders.small import surface, tried

HEAD = "from scalerqec.decoder_python import *\n"
HUGE = 0xFFFFFFFF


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


@decoder("total, steps ≤ 100·(g.edges + 9)²")
def greedy(g, s):
    """The lightest edge at a detector that fired, again and again."""
    out = left = 0
    for d in range(g.detectors):
        left += s[d]
    while left > 0:
        at_most(g.detectors)  # one edge in each turn
        best, pick = HUGE, 0
        for e in range(g.edges):
            odd = flipped(g, s, e)
            if odd > 0 and g.weight[e] < best:
                best, pick = g.weight[e], e
        require(best < HUGE)
        print("left", left, "edge", pick)
        for d in g.ends[pick]:
            left = (left + 1) - 2 * s[d]
        switch(g, s, pick, 1)
        nothing = switch(g, s, pick, 0)
        out ^= g.flips[pick] + nothing
    return out


@decoder(", ".join(map(str, union_find().promises)))
def UnionFind(g, s):
    """The union-find decoder of the package."""
    one, two = array(g.edges), array(g.edges)
    cluster = array(g.detectors + 1)
    odd = array(g.detectors + 1)
    grown, rate = array(g.edges), array(g.edges)
    degree, link = array(g.detectors + 1), array(g.detectors + 1)
    x = ghost(bits(g.edges))
    left = 0
    out = 0
    for e in range(g.edges):
        one[e], two[e] = g.detectors, g.detectors
        for d in g.ends[e]:
            one[e] = two[e]
            two[e] = d
    for v in range(g.detectors + 1):
        cluster[v] = v
    for d in range(g.detectors):
        odd[d] = s[d]
        left += s[d]
    while left > 0:
        at_most(g.detectors)
        length = HUGE
        for e in range(g.edges):
            i, j = cluster[one[e]], cluster[two[e]]
            ends = 0
            if i != j:
                ends = odd[i] + odd[j]
            rate[e] = ends
            if ends:
                needed = (2 * g.weight[e] - grown[e]) >> (ends - 1)
                if needed < length:
                    length = needed
        require(length < HUGE)
        for e in range(g.edges):
            if rate[e]:
                grown[e] += rate[e] * length
                a, b = one[e], two[e]
                i, j = cluster[a], cluster[b]
                if grown[e] == 2 * g.weight[e] and i != j:
                    if i == g.detectors:
                        i = j
                        j = g.detectors
                    for v in range(g.detectors):
                        if cluster[v] == i:
                            cluster[v] = j
                    ends = odd[i] + odd[j]
                    both = (ends & 1) & (j < g.detectors)
                    left = (left + both) - ends
                    odd[i], odd[j] = 0, both
                    degree[a] += 1
                    link[a] ^= e
                    degree[b] += 1
                    link[b] ^= e
    for d in range(g.detectors):
        invariant("out = ⊕ e < g.edges, x[e]·g.flips[e]")
        invariant("∀ v < g.detectors, s[v] ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v])")
        v = d
        while v < g.detectors and degree[v] == 1:
            at_most(g.detectors)
            e = link[v]
            w = (one[e] ^ two[e]) ^ v
            degree[v] = 0
            degree[w] -= 1
            link[w] ^= e
            if s[v]:
                out ^= g.flips[e]
                x[e] ^= 1
                for a in g.ends[e]:
                    invariant("out = ⊕ i < g.edges, x[i]·g.flips[i]")
                    invariant(
                        "∀ u < g.detectors, "
                        "s[u] ⊕ (⊕ b ∈ rest, (b = u)) ⊕ (⊕ i ∈ g.near[u], x[i]) = old(s[u])"
                    )
                    s[a] ^= 1
            v = w
    for d in range(g.detectors):
        invariant("∀ v < d, s[v] = 0")
        require(not s[d])
    return out


def test_a_function_is_a_decoder_for_all_methods(capsys):
    circuit = surface(3, 2, 0.004)
    model = circuit.detector_error_model(decompose_errors=True)
    theirs = logical_error_rate(circuit, decoder=tried(str(greedy.program)), seed=1)
    ours = greedy.compile(unproved=True)
    assert ours.source is greedy.source
    assert logical_error_rate(circuit, decoder=ours, seed=1).ler == theirs.ler
    capsys.readouterr()
    rows = circuit.compile_detector_sampler(seed=2).sample(200)
    assert both(greedy, Graph.of(model), rows) == 200
    assert "left 2 edge" in capsys.readouterr().out  # the function runs in Python, with its prints
    again = pickle.loads(pickle.dumps(greedy))  # for other processes
    assert again.tree == greedy.tree and np.array_equal(again.code, greedy.code)
    assert again == greedy == decoders.decoder(str(greedy)) and greedy != UnionFind


@pytest.mark.parametrize(
    ("head", "message"),
    [
        ('@decoder("total")\ndef f(g):', "a decoder has two inputs, the graph and the syndrome"),
        ('@decoder("total")\ndef f(g, s, k):', "a decoder has two inputs"),
        (
            '@decoder("total")\ndef f(g, s=0):',
            "the inputs of a function are names, without * and =",
        ),
        ('@decoder("total")\ndef f(g, *s):', "the inputs of a function are names"),
        ("@part\ndef f(g, s, *, k):", "the inputs of a function are names"),
        ("@part\n@print\ndef f(g, s):", "@decoder and @part stand directly above def"),
        ("@part\n@functools.cache\ndef f(g, s):", "@decoder and @part stand directly above def"),
        ("@part\n@twice\ndef f(g, s):", "@decoder and @part stand directly above"),
        ("part(lambda g, s: 0)\ndef f():", "<lambda> has to be a function that begins with def"),
        ('@decoder("totl")\ndef f(g, s):', "'totl'"),
        ('@decoder("total")\nasync def f(g, s):', "f has to be a function that begins with def"),
        ('@decoder("total")\ndef invariant(g, s):', "is a word of the language and no name"),
    ],
)
def test_the_first_lines(tmp_path, head, message):
    twice = """import functools
def twice(f):
    @functools.wraps(f)
    def again(*x):
        return f(*x)
    return again
"""
    with pytest.raises(ValueError, match=re.escape(message)):
        loaded(tmp_path, f"{twice}{head}\n    return s[0]\n")


def test_the_words_of_the_machine():
    """In Python there are words of 32 bits, too, and the same cases without an answer."""
    g = Graph(4, 1, [])
    rows = np.array([[n >> 3 & 1, n >> 2 & 1, n >> 1 & 1, n & 1] for n in range(12)], np.uint8)
    answers = [0, 1, 1, 1, 1, 0, None, None, 1, None, None, None]
    assert [odd.python(g, row) for row in rows] == answers
    assert both(odd, g, rows) == 7


def test_what_python_needs():
    with pytest.raises(ValueError, match="the graph has 2 detectors, and the syndrome 3"):
        greedy.python(Graph(2, 1, []), [0, 1, 0])
    with pytest.raises(ValueError, match="only a decoder can call it"):
        flipped(1, 2, 3)
    with pytest.raises(ValueError, match="can only stand in a function with @decoder or @part"):
        array(3)
    with pytest.raises(TypeError, match='write @decoder\\("total"\\) above the function'):
        decoder(lambda g, s: 0)
    names = {}
    exec("def unknown(g, s):\n    return 0", names)
    with pytest.raises(ValueError, match="write the function in a file or in a notebook, or use"):
        decoder("total")(names["unknown"])


def test_what_is_printed():
    text = str(greedy.program)
    assert text.startswith("-- The lightest edge at a detector that fired, again and again.\n")
    assert (
        "decoder greedy (g : Graph, s : Syndrome) ⊨ total, steps ≤ 100·(g.edges + 9)² ≔ {" in text
    )
    assert "def flipped(g, s, e) ≔ {" in text and "print" not in text and "0xffffffff" in text
    assert (
        str(greedy.source).startswith("@decoder(")
        and "at_most(g.detectors)  # one" in greedy.source
    )
    assert decoder_tree.tree(text) == greedy.tree
    assert repr(flipped) == str(flipped.tree)


def test_the_same_program_has_the_same_proof():
    """A function whose text is that of the package has the theorem of the package, and its explanation."""
    theirs = union_find()
    assert UnionFind.tree.body == theirs.tree.body and UnionFind.tree.answer == theirs.tree.answer
    assert UnionFind.half is not None and UnionFind.derivation is not None
    assert np.array_equal(UnionFind.code, theirs.code) and UnionFind.lean == theirs.lean
    g = Graph.of(surface(3, 2, 0.004).detector_error_model(decompose_errors=True))
    assert (
        both(UnionFind, g, np.random.default_rng(3).integers(0, 2, (60, g.detectors), np.uint8))
        > 50
    )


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


def both(d: PythonDecoder, g: Graph, rows: np.ndarray) -> int:
    """The compiled program and the function have the same answers for these syndromes. How many there are."""
    try:
        program = WrittenProgram(d.compile(unproved=True), g)
    except ValueError as error:  # a size is negative, or too large for a word
        with pytest.raises(ValueError, match=re.escape(str(error))):
            d.python(g, rows[0])
        return 0
    predicted, silent = program.attempt(np.packbits(rows, axis=1, bitorder="little"))
    mask = (1 << g.observables) - 1
    ours = [
        None if q else int.from_bytes(row, "little") & mask for q, row in zip(silent, predicted)
    ]
    theirs = [d.python(g, row) for row in rows]
    assert ours == theirs, f"{g}\n{d}"
    return sum(x is not None for x in ours)


@decoder("total, steps ≤ 3000")
def odd(g, s):
    """What a word does at its ends: it goes on at the other end, and all else has no answer."""
    n = 0
    for d in range(g.detectors):
        n = 2 * n + s[d]
    t, x = array(3), 0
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
        if kind < 0.45:
            return f"u[{x} & 31]"
        if kind < 0.5:
            return f"(not {x})"
        if kind < 0.55:
            return f"g.weight[{x}]" if r.random() < 0.2 else f"({x} <= {y} < {self.value(0)})"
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


def random_function(folder: Path, seed: int) -> PythonDecoder:
    """The first one from this seed on whose expressions are not too deep for the compiler."""
    body = "\n".join(Writer(seed).block(3, "    "))
    sums = " ^ ".join(f"t[{i}]" for i in range(8))
    source = f"""{PART}@decoder("total")
def test(g, s):
    t, u = array(8), bits(40)
    a = b = 0
    for i in range(g.detectors):
        a = (a << 5) ^ (a >> 3) ^ s[i] * 0x9e3779b1
{body}
    return a ^ b ^ u[7] ^ {sums}
"""
    try:
        return loaded(folder, source).test
    except ValueError as error:
        assert "an expression is too deep" in str(error)
        return random_function(folder, seed + 1000)


@pytest.mark.parametrize("seed", range(40))
def test_random_functions_have_the_same_answers(tmp_path, seed):
    d = random_function(tmp_path, seed)
    assert decoder_tree.tree(str(d)) == d.tree
    r, answers = np.random.default_rng(seed), 0
    for n, m in (2, 1), (3, 4), (6, 9):
        ends = [tuple(sorted({*map(int, r.integers(0, n, 2))})) for _ in range(m)]
        g = Graph(n, 32, [(e, int(r.integers(2**32)), int(r.integers(1, 2**32))) for e in ends])
        answers += both(d, g, r.integers(0, 2, (8, n), np.uint8))
    COUNT.append(answers)


def test_lean_gives_random_functions_the_same_meaning(library, tmp_path):
    texts = [random_function(tmp_path, seed).lean for seed in range(12)]
    head = texts[0][: texts[0].index("/-- The text of")]
    for k, text in enumerate(texts):
        said = text[text.index("/-- The text of") : text.index("/-- The program test in DecoderIR")]
        assert "theorem text_named" in said
        head += f"namespace N{k}\n{said}\nend N{k}\n"
    compiled(library, tmp_path, "Random", head)


COUNT: list[int] = []


def test_most_have_an_answer():
    assert sum(COUNT) > 12 * len(COUNT)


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
        ("x = {}", "'{}' is not in the language for decoders"),
        ("x = 1 if a else 2", "write if and else as statements"),
        ("x = (y := 1)", "write the assignment as a statement of its own"),
        ("x = a is b", "compare with <, <=, >, >=, == or !="),
        ("x = min(a, b)", "min cannot be called here: a function needs @part"),
        ("x = len(t)", "len cannot be called here"),
        ("x = np.sum(t)", "only functions that are imported by their name can be called here"),
        ("x = f(a) + 1", "a call stands alone: x = f(...)"),
        ("x = f(x=a)", "give the values without their names"),
        ("x = f(a, b)", "f needs 1 value, not 2"),
        ("x = signed(a)", "signed(...) cannot stand here"),
        ("x = signed(a) < b", "write signed(a) < signed(b), and == without signed"),
        ("x = signed(a) == signed(b)", "write signed(a) < signed(b), and == without signed"),
        ("x = other", "'other' is not from this function. From outside there can be whole numbers"),
        ("x = less", "'less' is -1, and words have no sign"),
        ("x = nothing", "'nothing' has no value"),
        ("x = t", "t is an array, and an array has one name"),
        ("t = 1", "t is an array: write t[...]"),
        ("a = t.x", "only the graph has a property 'x', not t"),
        ("g.weight[0] = 1", "a decoder cannot change the graph"),
        ("x = array", "'array' is not from this function"),
        ("t[0], x = array(2), 1", "write name = array(n)"),
        ("a, b = b, a", "write one assignment after the other"),
        ("a = b = a + 1", "only a number can go to several places at once"),
        ("a = b = f(a)", "only a number can go to several places at once"),
        ("x = y = array(3)", "only a number can go to several places at once"),
        ("t[t[2]] = f(a)", "write x = f(...) first: the call can change what the place depends on"),
        ("a, b = t", "write one assignment for each name"),
        ("x = array(n=2)", "array needs one value"),
        ("x = array(1, 2)", "array needs one value"),
        ("x = array(a)", "a length can only depend on numbers and on the graph"),
        ("while a:\n  a -= 1", "a while needs a limit: write at_most(n) as its first line"),
        ("while a:\n  a -= 1\n  at_most(2)", "a while needs a limit"),
        ("at_most(2)", "at_most(...) stands in the first lines of a loop"),
        ("while a:\n  at_most(2)\n  break", "there is no break"),
        ("while a:\n  at_most(2)\n  continue", "there is no continue"),
        ("while a:\n  at_most(2)\n  invariant(a)", 'a formula is a text: invariant("left = 0")'),
        ("while a:\n  at_most(2)\n  invariant('a = ')", "in the formula, line 1, column"),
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
        ("import os", "'import os' is not in the language for decoders"),
        ("a", "this statement does nothing in a decoder"),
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

@decoder("total")
def test(g, s):
    t, u, a, b = array(8), bits(3), s[0], 0
    t[0], u[0] = b, a
{inside}
    return a ^ t[0] ^ u[0]
"""
    with pytest.raises(ValueError, match=re.escape(message)) as error:
        loaded(tmp_path, source)
    first = 12
    line = int(str(error.value).split("written_here.py, line ")[1].split(":")[0])
    assert first <= line <= first + lines.count("\n")
