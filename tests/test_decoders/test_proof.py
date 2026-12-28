"""Invariants, ghosts and derivations: what the formulas say is true in every run, nothing of them is in the
code, and Lean accepts the proofs.
"""

import itertools
import random
import re
from collections.abc import Iterable, Iterator

import numpy as np
import pytest
import stim

from scalerqec import decoder_language, decoder_library, decoder_proof, decoder_shown, decoders
from scalerqec import decoder_names as n
from scalerqec.certified import Refused
from scalerqec.decoder_ir import value
from scalerqec.decoder_language import (
    Graph,
    WrittenProgram,
    at_most,
    decoder,
    invariant,
    rest,
    union_find,
)
from scalerqec.decoder_tree import tree
from scalerqec.language.lean import Answer
from tests.test_decoders.in_lean import Refused as NotAccepted
from tests.test_decoders.in_lean import compiled
from tests.test_decoders.small import SOME, tried
from tests.test_decoders.test_language import PARTS, Writer, program

GREEDY = """decoder Greedy (g : Graph₂, s : Syndrome) ⊨ total, explains, steps ≤ 100·(g.edges + 9)² ≔ {
  ghost bits x[g.edges] ;                       -- the correction
  out ← 0 ; left ← 0 ;
  for d < g.detectors { left ← left + s[d] } ;
  while left > 0 max g.detectors                -- one edge in each turn
      invariant out = ⊕ e < g.edges, x[e]·g.flips[e]
      invariant ∀ v < g.detectors, s[v] ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v]) {
    best ← 0xffffffff ; pick ← 0 ;
    for e < g.edges {
      odd ← 0 ;
      for d ∈ g.ends[e] { odd ← odd + s[d] } ;
      if odd > 0 ∧ g.weight[e] < best { best ← g.weight[e] ; pick ← e }
    } ;
    require best < 0xffffffff ∧ pick < g.edges ;
    out ← out ⊕ g.flips[pick] ;
    ghost x[pick] ← x[pick] ⊕ 1 ;
    for a ∈ g.ends[pick]
        invariant out = ⊕ e < g.edges, x[e]·g.flips[e]
        invariant ∀ v < g.detectors, s[v] ⊕ (⊕ b ∈ rest, (b = v)) ⊕ (⊕ e ∈ g.near[v], x[e]) = old(s[v]) {
      left ← (left + 1) − (2·s[a]) ;
      s[a] ← s[a] ⊕ 1
    }
  } ;
  for d < g.detectors invariant ∀ v < d, s[v] = 0 { require ¬ s[d] } ;
  return out
}"""


DOCS = decoder_language.__doc__.split("'''")[1]


def bare(text: str) -> str:
    """The text without the lines that are only for the proof."""
    kept = []
    for line in text.replace("explains, ", "").split("\n"):
        head, found, rest = line.partition("invariant")
        if found:
            line = head + "{" + rest.partition("{")[2] if "{" in rest else ""
        if "ghost" not in line:
            kept.append(line)
    return "\n".join(kept)


# ---------------------------------------------------------------- the meaning of programs with names


class Run:
    """Runs a program with names as Named.lean defines it, and looks at every invariant on the way."""

    def __init__(self, g: Graph, syndrome: list[int], errors: Iterable[int] = ()):
        self.g, self.start, self.seen = g, syndrome, 0
        self.errors = {*errors}
        self.var: dict[int, int] = {}
        self.array: dict[int, dict[int, int]] = {n.SYNDROME: dict(enumerate(syndrome))}
        self.rest: list[int] = []

    def value(self, e: n.Exp) -> int:
        if isinstance(e, n.Num):
            return e.value
        if isinstance(e, n.Var):
            return self.var.get(e.number, 0)
        if isinstance(e, n.Known):
            return e.size(self.g)
        if isinstance(e, n.Column):
            return self.g.edges[self.value(e.at)][2 if e.name == "weight" else 1]
        if isinstance(e, n.Entry):
            return self.array.get(e.array, {}).get(self.value(e.at), 0)
        return value(e.name, self.value(e.left), self.value(e.right))

    def put(self, array: int, at: int, value: int) -> None:
        self.array.setdefault(array, {})[at] = value

    def block(self, p: n.Block) -> None:
        for s in p:
            self.one(s)

    def one(self, s: n.Stmt) -> None:
        if isinstance(s, n.Ghost):
            self.one(s.of)
        elif isinstance(s, n.Set):
            self.var[s.variable] = self.value(s.value)
        elif isinstance(s, n.Put):
            self.put(s.array, self.value(s.at), self.value(s.value))
        elif isinstance(s, n.PutBit):
            self.put(s.array, self.value(s.at), self.value(s.value) & 1)
        elif isinstance(s, n.If):
            self.block(s.then if self.value(s.condition) else s.other)
        elif isinstance(s, n.Check):
            if not self.value(s.condition):
                assert not s.known
                raise Refused("no answer")
        elif isinstance(s, n.Loop):
            while self.holds(s.invariants) and self.value(s.condition):
                self.block(s.body)
        else:
            numbers = self.g.lists(s.table)[self.value(s.at)]
            for i in range(len(numbers) + 1):
                self.rest = numbers[i:]
                self.holds(s.invariants)
                if i < len(numbers):
                    self.var[s.variable] = numbers[i]
                    self.block(s.body)

    def proof(self, p: decoder_proof.Proof) -> None:
        """Runs a derivation, and looks at all that it says before each turn: also what was known before the loop."""
        for q in p:
            if isinstance(q, decoder_proof.Branch):
                self.proof(q.then if self.value(q.condition) else q.other)
            elif not isinstance(q, decoder_proof.Turns):
                self.block(q.of)
            elif isinstance(q.loop, n.Loop):
                while self.holds(q.invariant) and self.value(q.loop.condition):
                    self.proof(q.body)
            else:
                numbers = self.g.lists(q.loop.table)[self.value(q.loop.at)]
                for i in range(len(numbers) + 1):
                    self.rest = numbers[i:]
                    self.holds(q.invariant)
                    if i < len(numbers):
                        self.var[q.loop.variable] = numbers[i]
                        self.proof(q.body)

    # -------- formulas

    def holds(self, facts: tuple[n.Fact, ...]) -> bool:
        for f in facts:
            assert self.fact(f, {}), f
            self.seen += 1
        return True

    def range(self, f: n.Fact, bound: dict[int, int]) -> Iterator[tuple[dict[int, int], n.Fact]]:
        """The numbers of a quantifier or of a sum."""
        x, a, b, of = f.parts
        if f.name.endswith("In"):
            near = {True: "near", False: "ends"}
            numbers = self.rest if a is None else self.g.lists(near[a])[self.fact(b, bound)]
        else:
            numbers = range(self.fact(a, bound), self.fact(b, bound))
        return ((bound | {x: d}, of) for d in numbers)

    def fact(self, f: n.Fact, bound: dict[int, int], old: bool = False) -> int:
        name, parts = f.name, f.parts
        if name == "given":
            return self.value(parts[0]) != 0
        if name in ("all", "allIn"):
            return all(self.fact(of, b) for b, of in self.range(f, bound))
        if name in ("ex", "exIn"):
            return any(self.fact(of, b) for b, of in self.range(f, bound))
        if name in ("sum", "sumIn", "xorTo", "xorIn"):
            values = [self.fact(of, b, old) for b, of in self.range(f, bound)]
            return (
                sum(values) if name.startswith("sum") else int(np.bitwise_xor.reduce(values or [0]))
            )
        if name == "num":
            return parts[0]
        if name == "size":
            return parts[0](self.g)
        if name == "var":
            return bound[parts[0]] if parts[0] in bound else self.var.get(parts[0], 0)
        if name in ("weight", "flips"):
            return self.g.edges[self.fact(parts[0], bound, old)][2 if name == "weight" else 1]
        if name in ("word", "bit"):
            at = self.fact(parts[1], bound, old)
            return self.start[at] if old else self.array.get(parts[0], {}).get(at, 0)
        if name == "old":
            return self.fact(parts[0], bound, True)
        if name == "did":  # `T[i]` in the text
            return int(self.fact(parts[0], bound, old) in self.errors)
        a, *b = (self.fact(p, bound, old) for p in parts)
        return {
            "not": lambda: not a,
            "eq": lambda: a == b[0],
            "lt": lambda: a < b[0],
            "le": lambda: a <= b[0],
            "and": lambda: a and b[0],
            "or": lambda: a or b[0],
            "imp": lambda: not a or b[0],
            "add": lambda: a + b[0],
            "mul": lambda: a * b[0],
            "xor": lambda: a ^ b[0],
            "shl": lambda: a << b[0],
            "same": lambda: int(a == b[0]),
            "less": lambda: int(a < b[0]),
        }[name]()


def graphs(seed: int) -> Graph:
    """A small graph with edges that have one or two ends."""
    r = random.Random(seed)
    detectors = r.randint(1, 4)
    edges = {}
    for _ in range(r.randint(1, 8)):
        ends = tuple(sorted(r.sample(range(detectors), min(detectors, r.randint(1, 2)))))
        edges[ends, r.getrandbits(2)] = r.randint(1, 9)
    return Graph(detectors, 2, [(ends, flips, w) for (ends, flips), w in sorted(edges.items())])


@pytest.mark.parametrize("text", [union_find().program, GREEDY], ids=["UnionFind", "Greedy"])
def test_the_invariants_are_true_in_every_run(text):
    made, seen, answers = tried(text), 0, 0
    for seed in range(80):
        g = graphs(seed)
        built = WrittenProgram(made, g)
        reached = {0}
        for ends, _, _ in g.edges:
            reached |= {s ^ sum(1 << d for d in ends) for s in reached}
        for syndrome in reached if text != GREEDY else range(1 << g.detectors):
            bits = [syndrome >> d & 1 for d in range(g.detectors)]
            run, found = Run(g, bits), None
            try:
                run.block(made.named)
            except Refused:
                pass
            else:
                found, x = run.var[n.ANSWER], run.array.get(made.correction, {})
                chosen = [g.edges[e] for e in range(len(g.edges)) if x.get(e)]
                fired = [sum(d in ends for ends, _, _ in chosen) % 2 for d in range(g.detectors)]
                assert fired == bits
                assert found == np.bitwise_xor.reduce([flips for _, flips, _ in chosen] or [0])
            det = np.packbits(np.array([bits], dtype=np.uint8), axis=1, bitorder="little")
            predicted, silent = built.attempt(det)
            assert found == (
                None if silent[0] else predicted[0, 0]
            )  # the machine code does the same
            seen, answers = seen + run.seen, answers + (found is not None)
    assert seen > 5000
    assert answers > 250


def test_the_invariant_of_a_while_knows_how_many_turns_are_left():
    text = decoder(
        "decoder Down (g : Graph, s : Syndrome) ⊨ total ≔ { n ← 0 ; while n < g.detectors max 2·g.detectors "
        "invariant n + rest = 2·g.detectors { n ← n + 1 } ; return n & s[0] }"
    )

    @decoder
    def Down(g, s):
        n = 0
        while n < g.detectors:
            at_most(2 * g.detectors)
            invariant(n + rest == 2 * g.detectors)
            n += 1
        return n & s[0]

    assert Down.named == text.named
    for seed in range(5):
        g = graphs(seed)
        run = Run(g, [1] * g.detectors)
        run.block(text.named)
        assert run.seen == g.detectors + 1


def test_the_turns_that_are_left_in_a_loop_of_the_body():
    """There one turn is counted already, so `rest + 1` stands in the place of `rest`."""
    made = decoder("""decoder Down (g : Graph, s : Syndrome) ⊨ total ≔ {
  a ← g.edges ; n ← 0 ;
  while a > 0 max g.edges + 1 invariant a < rest invariant rest ≤ g.edges + 1 {
    k ← 0 ;
    for d < g.detectors invariant k ≤ d { if s[d] { k ← k + 1 } } ;
    a ← a - 1 ; n ← n ⊕ k
  } ;
  return n
}""")
    proof = decoder_library.outline(made.named, None)
    for seed in range(5):
        g = graphs(seed)
        run = Run(g, [1, 0, 1, 1][: g.detectors])
        run.proof(proof)
        assert run.seen > len(g.edges) * g.detectors * 5
    shown = str(decoder_shown.proved(made.tree, proof, "c = 0", ""))
    assert "{ a > 0 ∧ a < rest + 1 ∧ rest + 1 ≤ g.edges + 1 ∧ k ≤ 0 }" in shown
    assert "{ a < g.edges + 1 ∧ g.edges + 1 ≤ g.edges + 1 }" in shown
    assert "{ ¬ (a > 0) ∧ a < rest ∧ rest ≤ g.edges + 1 }" in shown


# ---------------------------------------------------------------- ghosts


@pytest.mark.parametrize("text", [union_find().program, GREEDY], ids=["UnionFind", "Greedy"])
def test_nothing_of_a_proof_is_in_the_code(text):
    with_proof, without = decoder(text), decoder(bare(text))
    assert "ghost" not in without.program
    assert "invariant" not in without.program
    assert with_proof.code.tolist() == without.code.tolist()
    assert with_proof.derivation is not None
    assert without.derivation is None


def body(steps: str, promise: str = "explains") -> str:
    return f"decoder T (g : Graph₂, s : Syndrome) ⊨ {promise} ≔ {{ {steps} ; return s[0] & 0 }}"


@pytest.mark.parametrize(
    ("steps", "message"),
    [
        (
            "ghost bits x[g.edges] ; y ← x[0]",
            "column 81: x[0] is a ghost: only ghosts and invariants",
        ),
        ("ghost bits x[3] ; if x[0] { require 0 }", "x[0] is a ghost"),
        ("ghost bits x[3] ; bits a[3] ; a[x[1]] ← a[0]", "x[1] is a ghost"),
        ("ghost y ← 1 ; while 0 < 1 max y { require 1 }", "y is a ghost"),
        ("ghost bits x[3] ; x[0] ← 1", "x[0] is a ghost: write 'ghost x[0] ← 1'"),
        ("bits a[3] ; ghost a[0] ← 1", "a[0] is no ghost: write it without 'ghost'"),
        ("ghost bits x[g.edges] ; e ← s[0] ; ghost x[e] ← 1", "write a 'require' before this"),
        ("ghost bits x[g.edges] ; ghost x[0] ← 1", "write a 'require' before this"),
        ("ghost bits x[g.edges] ; ghost x[g.edges] ← 1", "takes several steps"),
        ("ghost bits x[3] ; ghost g.weight[0] ← 1", "cannot change the graph"),
        ("for d < 3 { ghost bits x[3] }", "at the start of the decoder"),
        ("ghost if 1 { require 1 }", "'if' is a word of the language"),
    ],
)
def test_no_other_line_reads_a_ghost(steps, message):
    with pytest.raises(ValueError, match="line 1") as error:
        decoder(body(steps))
    assert message in str(error.value)


def test_a_definition_gets_a_ghost_and_has_no_ghosts_of_its_own_in_the_code():
    text = "def f(x, e) ≔ { require e < 3 ; ghost x[e] ← 1 ; return e }\n"
    use = "for d < g.detectors { y ← f(x, s[d]) ; require y < 2 }"
    plain = text.replace("ghost x[e] ← 1 ; ", "").replace("x, ", "")
    made = decoder(text + body(f"ghost bits x[3] ; {use}"))
    assert made.code.tolist() == decoder(plain + body(use.replace("x, ", ""))).code.tolist()
    with pytest.raises(ValueError, match="no call"):
        decoder(text + body("ghost bits x[3] ; ghost y ← f(x, 1)"))


# ---------------------------------------------------------------- formulas


@pytest.mark.parametrize(
    ("formula", "message"),
    [
        ("v = 0", "'v' has no value here"),
        ("∀ v < 9, s[v] = 0", "the formula has to say that v is less than g.detectors"),
        ("∀ v ≤ 9, s[v] = 0", "a loop is 'for i < n'"),
        ("∀ v < g.detectors, s[v] = 0 ∧ d − 1 = 0", "formulas have no −"),
        ("∀ d < 3, d = 0", "'d' has a meaning here already"),
        ("(⊕ b ∈ rest, b) = 0", "only the invariant of 'for x ∈ g...' has a rest"),
        ("rest = 0", "'rest' has no value here"),
        ("old(d) = 0", "d has no value at the start"),
        ("d <± 3", "numbers in a formula have no sign"),
        ("s = 0", "'s' is an array"),
        ("g.flips[d] = 0", "the formula has to say that d is less than g.edges"),
        ("(d | 1) = 0", "cannot be a number in a formula"),
    ],
)
def test_mistakes_in_invariants(formula, message):
    with pytest.raises(ValueError, match="line 1") as error:
        decoder(body(f"for d < g.detectors invariant {formula} {{ require 1 }}"))
    assert message in str(error.value)


@pytest.mark.parametrize(
    ("formula", "lean"),
    [
        ("∀ v < d, s[v] = 0", "(.all 2 (.num 0) (.var 1) (.eq (.bit 0 (.var 2)) (.num 0)))"),
        ("d < g.detectors → s[d] ≠ 1", "(.imp (.lt (.var 1) (.size .detectors)) (.not (.eq (.bit 0 (.var 1)) (.num 1))))"),
        ("¬ s[0] ∨ d > 2", "(.or (.eq (.bit 0 (.num 0)) (.num 0)) (.lt (.num 2) (.var 1)))"),
        ("∃ e ∈ g.near[0], g.weight[e] = 1", "(.exIn 2 (some true) (.num 0) (.eq (.weight (.var 2)) (.num 1)))"),
        ("(Σ v < 2·g.edges, v) ≥ d", "(.le (.var 1) (.sum 2 (.num 0) (.mul (.num 2) (.size .edges)) (.var 2)))"),
        ("d ≤ Σ v < 3, v", "(.le (.var 1) (.sum 2 (.num 0) (.num 3) (.var 2)))"),
    ],
)  # fmt: skip
def test_lean_gets_the_formula_node_by_node(formula, lean):
    graph_of_three = f"bits u[3] ; for d < g.detectors invariant {formula} {{ require ¬ u[1] }}"
    if "[0]" in formula:  # whether there is a detector 0 is not known for every graph
        with pytest.raises(ValueError, match="0 is less than g.detectors"):
            decoder(body(graph_of_three))
        return
    loop = next(s for s in decoder(body(graph_of_three)).named if isinstance(s, n.Loop))
    assert n.lean_fact(loop.invariants[0]).replace("«", "").replace("»", "") == lean


@pytest.mark.parametrize(
    "steps",
    [
        # what an invariant says is known in the ones after it
        "i ← 0 ; for v < 9 invariant i < g.detectors invariant s[i] = 0 { require v < 9 }",
        "for v < 9 invariant ∀ i < g.detectors, ∀ j < i, s[j] = 0 { require v < 9 }",
        # a condition is known in its branch, and a place that has been checked exists until the end of the block
        "i ← 0 ; if i < g.detectors { for v < 9 invariant s[i] = 0 { require v < 9 } }",
        "i ← 0 ; require s[i] ; for v < 9 invariant s[i] = 1 { require v < 9 }",
        # two parts of one array
        "bits b[g.detectors + g.edges] ; for v < 9 invariant ∀ e < g.edges, b[g.detectors + e] = 0 { require v < 9 }",
    ],
)
def test_what_an_invariant_can_use(steps):
    loop = next(s for s in _steps(decoder(body(steps)).named) if isinstance(s, n.Loop))
    assert loop.invariants


@pytest.mark.parametrize(
    "steps",
    [
        "i ← 0 ; for v < 9 invariant s[i] = 0 { require v < 9 }",
        "i ← 0 ; if i < g.detectors { require 1 } ; for v < 9 invariant s[i] = 0 { require v < 9 }",
        "i ← 0 ; if i < g.detectors { i ← i + 1 ; for v < 9 invariant s[i] = 0 { require v < 9 } }",
        "i ← 0 ; if i < g.detectors { for v < 9 invariant s[i] = 0 { i ← i + v } }",
        "i ← 0 ; if s[0] { require s[i] } ; for v < 9 invariant s[i] = 0 { require v < 9 }",
        "i ← 0 ; require s[i] ; i ← i + 1 ; for v < 9 invariant s[i] = 1 { require v < 9 }",
    ],
)
def test_a_variable_with_another_value_is_no_longer_a_place(steps):
    with pytest.raises(ValueError, match="i is less than g.detectors"):
        decoder(body(steps))


def _steps(steps):
    """The statements, also those in branches."""
    for s in steps:
        yield s
        if isinstance(s, n.If):
            yield from _steps((*s.then, *s.other))


def test_texts_with_invariants_are_printed_and_read_again():
    for text in (union_find().program, GREEDY):
        assert tree(str(tree(text))) == tree(text)
    short = tree(body("for d < g.detectors invariant ∀ v < d, s[v] = 0 { require ¬ s[d] }"))
    assert str(short).split("\n")[1] == (
        "  for d < g.detectors invariant ∀ v < d, s[v] = 0 { require ¬ s[d] } ;"
    )


# ---------------------------------------------------------------- derivations


def test_the_printed_derivation():
    """An assertion, the command after it, and the rule; each long assertion has a name."""
    shown = union_find().derived
    lines = [line.split() for line in shown.split("\n")]
    assert lines[0] == ["I1", "out", "=", "⊕", "e", "<", "g.edges,", "x[e]·g.flips[e]"]
    numbered = {line[0]: line[1:] for line in lines if line and re.fullmatch(r"[\d.]+", line[0])}
    assert list(numbered)[:5] == ["1", "2", "3", "3.1", "3.2"] and len(numbered) == 16
    assert " ".join(numbered["3"]) == "{ I1 ∧ I2 }"
    after = {line[0]: " ".join(then) for line, then in itertools.pairwise(lines) if line}
    assert after["3"] == "for d < g.detectors by H-for, lines 3.1 to 3.2"
    assert after["4.1"] == "require ¬ s[d] by H-require and H-weaken"
    assert shown.endswith(
        "∴  { x = 0 ∧ s = old(s) } UnionFind { ∂x = old(s) ∧ c = L(x) }   by H-seq, lines 1 to 4, and H-weaken"
    )
    assert shown in decoders.union_find().proof.text


def test_what_a_loop_changes_needs_an_invariant():
    first = "  for i < 2 { out ← out ⊕ i } ;\n  for d < g.detectors { left"
    with pytest.raises(ValueError, match="line 4, column 3: this loop needs an invariant"):
        decoder(GREEDY.replace("  for d < g.detectors { left", first)).derivation


def test_the_derivation_is_about_the_program():
    for text in (union_find().program, GREEDY):
        made = decoder(text)
        assert decoder_proof.program(made.derivation) == made.named


# ---------------------------------------------------------------- Lean


@pytest.fixture
def asked(library, monkeypatch, tmp_path):
    """Lean is asked now, whatever was proved before."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))


def test_explains_is_proved_for_every_graph(asked):
    proof = decoder(GREEDY).proof
    assert "theorem explains " in proof.lean
    assert proof.status.startswith("✓ proved for every graph, checked by Lean")


def test_the_tables_of_a_circuit_are_its_graph(asked):
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=1, before_round_data_depolarization=0.01
    )
    proof = tried(GREEDY)(circuit.detector_error_model()).proof
    assert {"program_tables", "program_explains"} <= {*proof.claims}
    assert proof.check().startswith("✓ proved for this circuit, checked by Lean")


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("ghost x[pick] ← x[pick] ⊕ 1", "ghost x[pick] ← 1"),
        ("s[a] ← s[a] ⊕ 1", "s[a] ← 0"),
        ("out ← out ⊕ g.flips[pick]", "out ← out | g.flips[pick]"),
        ("{ require ¬ s[d] }", "{ require s[d] }"),
    ],
)
def test_what_is_wrong_is_not_proved(asked, old, new):
    assert old in GREEDY
    status = decoder(GREEDY.replace(old, new)).proof.status
    assert status.startswith(
        f"✗ NOT PROVED: the program and its invariants do not prove `{SOME}` for every graph"
    )


@pytest.mark.parametrize(
    ("name", "about"), [("machine", False), ("text_right", True), ("explains", False)]
)
def test_not_every_error_is_about_the_invariants(name, about):
    """Such as an error in the compiler."""
    proof = decoder(GREEDY).proof
    line = proof.lean[: proof.lean.index(f"theorem {name}")].count("\n") + 1
    proof._answer = Answer(False, f"Proof.lean:{line}:2: error: this is not true", True, "v4")
    assert (
        ".proof.answer.text has the step" if about else "error: this is not true"
    ) in proof.status
    assert (f"the program and its invariants do not prove `{SOME}`" in proof.status) == about
    circuit = stim.Circuit("X_ERROR(0.1) 0\nM 0\nDETECTOR rec[-1]\nOBSERVABLE_INCLUDE(0) rec[-1]")
    here = tried(GREEDY)(circuit.detector_error_model()).proof
    here._answer = proof._answer
    assert (f"the program and its invariants do not prove `{SOME}`" in here.status) == about


SIGNS = """def half(x, a) ≔ { a[0] ← x >> 1 ; return a[0] & 0x7fffffff }

def twice(x, a) ≔ { y ← half(x, a) ; return 2·y }

decoder Signs (g : Graph₂, s : Syndrome) ⊨ total, steps ≤ ((3·g.edges) + 20)² + 2¹² ≔ {
  array a[g.edges + 3] ; bits b[(2·g.detectors) + 40] ; ghost n ← 0 ;
  x ← 0 ; y ← 7 − 9 ;
  for d < g.detectors { x ← x | (s[d] << d) ; b[d + 1] ← x < 3 } ;
  if (x <± y ∨ b[x]) ∧ ¬ (a[x] ≥ 5) { y ← (x − 1) >>± 2 } else if x ≠ 0 { y ← 1 } else { y ← 2 } ;
  while a[y & 1] > 0 ∧ x ≤ y max 12 { a[y & 1] ← a[1] − 1 } ;
  for 1 ≤ i < x + 2 max 9 { y ← twice(i, a) ; twice(y, a) } ;
  for e < g.edges − 1 { for d ∈ g.ends[e] { y ← y + (g.weight[e]·d) } } ;
  if y = 0 { for e ∈ g.near[y] { x ← x ⊕ g.flips[e] } } ;
  ghost n ← n + 1 ;
  require g.observables ≥ 1 ∧ (y ≥± 0 ∨ x >± 1 ∨ x ≤± 2) ;
  return (x & 1) ⊕ (y & 0)
}"""


# a definition that is called without using its answer, with something after it
CALL = """def add(x, a) ≔ { a[1] ← a[0] ; a[0] ← a[0] + x ; return a[1] }

decoder Call (g : Graph₂, s : Syndrome) ⊨ total ≔ {
  array a[2] ; x ← s[0] ;
  add(x + 1, a) ;
  x ← a[0] ;
  return x + a[1]
}"""
CALLS = CALL.replace("add(x + 1, a) ;", "add(x + 1, a) ; add(3, a) ;")
INSIDE = CALL.replace(
    "add(x + 1, a) ;",
    """for d < g.detectors {
    if s[d] { add(d, a) ; a[1] ← a[0] ⊕ d } else { add(1, a) ; add(a[1], a) } ;
    add(x, a) ;
    x ← x + 1
  } ;""",
)
ALL = [SIGNS, GREEDY, union_find().program, DOCS, CALL, CALLS, INSIDE]


@pytest.mark.parametrize("text", ALL)
def test_lean_says_what_the_text_means(library, tmp_path, text):
    """And another text, or another program, is refused."""
    made = decoder(text)
    start = made.lean[: made.lean.index("/-- The program " + made.name + " in DecoderIR")]
    compiled(library, tmp_path, "Good", start)
    at = start.index("#guard written.text")
    for old, new in (("(.number 1)", "(.number 2)"), ("(.set 1 ", "(.set 2 ")):
        part = start[:at] if "number" in old else start[at:]
        assert old in part
        part = part.replace(old, new, 1)
        wrong = part + start[at:] if "number" in old else start[:at] + part
        with pytest.raises(NotAccepted):
            compiled(library, tmp_path, "Wrong", wrong)


def test_lean_gives_random_texts_the_same_meaning(library, tmp_path):
    """The meaning in Lean, `Meant.lean`, is what the translator in Python makes of the text."""
    head, texts = "", []
    for seed in range(12):
        steps, _ = Writer(seed).block(3, "")
        lean = decoder(program(f"{' ; '.join(steps)} ; return a ⊕ b ⊕ t[2]", PARTS)).lean
        start = lean.index("/-- The text of")
        said = lean[start : lean.index("/-- The program Test in DecoderIR")]
        assert "theorem text_named" in said
        head = lean[:start]
        texts.append(f"namespace N{seed}\n{said}\nend N{seed}\n")
    compiled(library, tmp_path, "Random", head + "".join(texts))


def test_lean_refuses_another_plan(library, tmp_path):
    """The compiler in Python can make a mistake: then the program is not the one with names."""
    text = decoder(GREEDY).lean
    assert text.count("[.var 15, .var 0, .var 1, ") == 1
    wrong = text.replace("[.var 15, .var 0, .var 1, ", "[.var 15, .var 0, .var 0, ")
    at = text[: text.index("theorem source_named")].count("\n") + 1
    with pytest.raises(NotAccepted, match=rf"^Wrong.lean:({at}|{at + 1}|{at + 2}):\d+: error"):
        compiled(library, tmp_path, "Wrong", wrong)
