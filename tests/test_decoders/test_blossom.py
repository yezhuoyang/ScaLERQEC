"""Minimum-weight matching as one program (``written/blossom.decoder``) against all sets of edges and PyMatching."""

import hashlib
import math
import pickle
import random
import re
from functools import cache
from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim

import scalerqec.decoder_language as language
from scalerqec import decoders
from scalerqec.decoder_language import (
    Graph,
    WrittenDecoder,
    WrittenProgram,
    decoder,
)
from scalerqec.decoder_lean import CircuitProof
from scalerqec.decoder_lines import _LINE, PARTS, _split, _walk
from scalerqec.decoder_names import Num, Set
from scalerqec.specified import EACH_GRAPH, EACH_SHOT, EVERY_GRAPH

TEXT = Path(language.__file__).with_name("written") / "blossom.decoder"
DERIVED = TEXT.with_name("lean") / "DecoderProof" / "BlossomDerived.lean"
SUM = ("out ← out ⊕ flips[(64·i) + j]", "out ← out + cost[(64·i) + j] + (0·flips[(64·i) + j])")


@cache
def matching(weight: bool = False, most: int = 64) -> WrittenDecoder:
    """The decoder, or a copy whose answer is the weight of its correction."""
    text = str.__str__(decoders.blossom(most=most).program)
    if weight:
        old, new = (x.replace("64", str(most)) for x in SUM)
        assert old in text
        text = re.sub(r"⊨ total,.*?≔", "⊨ total ≔", text.replace(old, new), flags=re.DOTALL)
    return decoder(text).compile(unproved=True)


def answers(g: Graph, shots: np.ndarray, weight: bool = False, most: int = 64) -> list[int | None]:
    """The answer for each syndrome as a number, or None."""
    packed = np.packbits(shots, axis=1, bitorder="little")
    out, refused, _ = WrittenProgram(matching(weight, most), g)._run(packed, 1)
    return [
        None if no else int.from_bytes(row.tobytes(), "little")
        for row, no in zip(out, refused, strict=True)
    ]


def some_graph(rng: random.Random, detectors: int, edges: int) -> Graph:
    """A random graph for matching, with weights 0, equal weights, or any."""
    top, border = rng.choice([0, 1, 2, 5, 100, 5000]), rng.random() < 0.7
    out = []
    for _ in range(edges):
        alone = detectors == 1 or (border and rng.random() < 0.3)
        ends = tuple(sorted(rng.sample(range(detectors), 1 if alone else 2)))
        out.append((ends, rng.randrange(16), rng.randint(0, top)))
    return Graph(detectors, 32, out)


def lightest(g: Graph) -> dict[int, tuple[int, set[int]]]:
    """For each syndrome the least weight of a correction, and what the lightest ones flip."""
    out: dict[int, tuple[int, set[int]]] = {0: (0, {0})}
    for ends, flips, w in g.edges:
        new = dict(out)
        for s, (weight, all_) in out.items():
            t, weight, all_ = s ^ sum(1 << d for d in ends), weight + w, {o ^ flips for o in all_}
            if t not in new or weight < new[t][0]:
                new[t] = weight, all_
            elif weight == new[t][0]:
                new[t] = weight, new[t][1] | all_
        out = new
    return out


@pytest.mark.parametrize("seed", range(4))
def test_every_syndrome_of_small_graphs(seed):
    rng = random.Random(seed)
    for _ in range(40):
        g = some_graph(rng, rng.randint(1, 6), rng.randint(1, 14))
        n = g.detectors
        shots = np.array([[s >> d & 1 for d in range(n)] for s in range(1 << n)], np.uint8)
        best = lightest(g)
        for s, (o, w) in enumerate(
            zip(answers(g, shots), answers(g, shots, weight=True), strict=True)
        ):
            assert (o is None) == (w is None) == (s not in best)
            if s in best:
                assert w == best[s][0]
                assert o in best[s][1]


def reference(g: Graph) -> pymatching.Matching:
    m = pymatching.Matching()
    for ends, _, w in g.edges:
        add = m.add_boundary_edge if len(ends) == 1 else m.add_edge
        add(*ends, weight=w, merge_strategy="smallest-weight")
    return m


@pytest.mark.parametrize("equal", [False, True])
@pytest.mark.parametrize(("d", "p", "shots"), [(3, 0.05, 400), (5, 0.02, 60)])
def test_the_weight_is_the_one_of_pymatching(d, p, shots, equal):
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=d,
        after_clifford_depolarization=p,
        before_measure_flip_probability=p,
        after_reset_flip_probability=p,
        before_round_data_depolarization=p,
    )
    g = Graph.of(circuit.detector_error_model(decompose_errors=True))
    g = Graph(g.detectors, 32, [(ends, flips, 1 if equal else w) for ends, flips, w in g.edges])
    # the samples of one seed are not the same on every machine: take the first ones with more than 15 detectors
    samples = (circuit.compile_detector_sampler(seed=s).sample(shots) for s in range(d, 50))
    fired = next(x for x in samples if x.sum(1).max() > 15)
    m = reference(g)
    assert answers(g, fired, weight=True) == [
        round(m.decode(s, return_weight=True)[1]) for s in fired
    ]


def test_more_than_63_fired_detectors_have_no_answer():
    g = Graph(66, 1, [((d,), 1, 1) for d in range(66)])
    shots = np.array([[d < k for d in range(66)] for k in (62, 63, 64, 65)], np.uint8)
    assert answers(g, shots) == [0, 1, 0, None]


def test_the_program_for_64_detectors_is_the_one_in_the_records():
    """Each record of a proof is about these machine words. With another limit it is another program."""
    d = decoders.blossom()
    assert d.program == TEXT.read_text(encoding="utf-8") == decoders.blossom(most=64).program
    words = hashlib.sha256(d.code.astype("<u4").tobytes()).hexdigest()
    assert words == "151d3bf41914dcde280a2156e19d985d7398eb410defe9853e5f88d6a93c7c44"
    assert decoders.blossom(most=66).program != d.program


@pytest.mark.parametrize(
    ("limits", "words"),
    [
        ({}, "99d7db594a3b3941883de49ab39bd8041a39075d6bd43ebffb0cc709a3c01629"),
        (
            {"most": 48, "scale": 4800},
            "258e583e16e0bc7f7bed6c1643d65125c42864094a94fdb64dbf5d26b5ec0c16",
        ),
    ],
)
def test_the_program_with_its_graph_stays_the_same(limits, words):
    """The machine words, and the graph and the limits in the memory. A new lemma about ``blossom`` must not change them."""
    model = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=3,
        rounds=2,
        after_clifford_depolarization=0.001,
    ).detector_error_model(decompose_errors=True)
    d = decoders.blossom(**limits)
    all_words = np.array([*d.code, *d.tables(d.graph(model))], "<u4")
    assert hashlib.sha256(all_words.tobytes()).hexdigest() == words


@pytest.mark.parametrize("most", [2, 96, 256, 1024])
def test_a_larger_limit_is_the_same_program_with_other_numbers(most):
    """And the same proof is for it."""
    d, long = decoders.blossom(most=most), language.longest(most)
    assert d.limits == (most, long) and d.matched and d != decoders.blossom()
    assert (4 * most + 2) * long < 2**32 <= (4 * most + 2) * 2 * long
    assert {str(d.way(p)) for p in d.promises} == {EVERY_GRAPH}
    lean = str(d.lean)
    assert f"instance limits : Named.Limits := ⟨{most}, {long}, " in lean
    assert "Named.Limits" not in str(decoders.blossom().lean)
    assert f"more than {most} detectors" in str(d.review)
    derived = str.__str__(d.derived)
    assert f"for r < k max {most}" in derived and "cap" not in derived and "long" not in derived
    unlike = str(d.program).replace(f"[{most}²]", f"[{most + 1}²]", 1)
    assert not decoder(unlike).matched


@pytest.mark.parametrize("most", [0, 63, 1026, 2**20])
def test_other_limits_are_refused(most):
    with pytest.raises(ValueError, match=f"an even number from 2 to 1024, not {most}"):
        decoders.blossom(most=most)


def rare(p: float) -> stim.DetectorErrorModel:
    """Three detectors in a row. One error has the probability ``p``."""
    return stim.DetectorErrorModel(
        f"error({p}) D0 D1\nerror(0.01) D1 D2\nerror(0.01) D0\nerror(0.01) D2 L0"
    )


def test_the_scale_of_the_weights():
    """64 is the usual one, and then nothing changes. The program is always the same."""
    usual, fine = decoders.blossom(), decoders.blossom(scale=1024)
    assert decoders.blossom(scale=64) == usual != fine and fine.program == usual.program
    assert (fine.code == usual.code).all() and str(fine.lean) == str(usual.lean)
    graphs = [d.graph(rare(1e-4)) for d in (usual, fine)]
    odds = [math.log((1 - p) / p) for p in (0.01, 1e-4, 0.01, 0.01)]
    assert [w for _, _, w in graphs[0].edges] == [round(64 * x) for x in odds]
    assert [w for _, _, w in graphs[1].edges] == [round(1024 * x) for x in odds]
    assert pickle.loads(pickle.dumps(fine)).scale == 1024
    assert "has 1024·ln((1 − p)/p)" in str(fine.review) and "has 64·ln(" in str(usual.review)
    with pytest.raises(ValueError, match="scale has to be a whole number from 1 on, not 0"):
        decoders.blossom(scale=0)


def test_the_scale_and_the_limit_have_to_fit():
    """At p = 1e-4, the rarest edge of a surface code has the probability 8p/15 or so: it weighs 674 with the usual scale.
    128 errors weigh less than 2²¹ with 16 times this scale, and 256 errors weigh more than 2²⁰."""
    model = rare(2.67e-5)
    assert max(w for _, _, w in decoders.blossom().graph(model).edges) == 674
    heavy = max(w for _, _, w in decoders.blossom(most=256, scale=1024).graph(model).edges)
    assert 128 * heavy < 2**21
    with pytest.raises(ValueError, match="256 errors, .* less than 2²⁰ together") as problem:
        decoders.blossom(most=512, scale=1024).compile(unproved=True)(model)
    largest = int(re.search(r"take scale=(\d+) or less", str(problem.value))[1])
    assert 64 < largest < 1024
    decoders.blossom(most=512, scale=largest).graph(model)
    with pytest.raises(ValueError, match=f"take scale={largest} or less"):
        decoders.blossom(most=512, scale=largest + 1).graph(model)


def test_more_fired_detectors_with_a_larger_limit():
    g = Graph(130, 1, [((d,), 1, 1) for d in range(130)])
    shots = np.array([[d < k for d in range(130)] for k in (64, 65, 127, 128, 129)], np.uint8)
    assert answers(g, shots) == [0, None, None, None, None]
    assert answers(g, shots, most=128) == [0, 1, 1, 0, None]


def test_the_weight_for_more_than_64_detectors():
    """The surface code of distance 7 with much noise, against PyMatching."""
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=7,
        rounds=7,
        after_clifford_depolarization=0.03,
        before_measure_flip_probability=0.03,
    )
    g = Graph.of(circuit.detector_error_model(decompose_errors=True))
    g = Graph(g.detectors, 32, g.edges)
    fired = circuit.compile_detector_sampler(seed=5).sample(16)
    fired = fired[fired.sum(1) > 64]
    assert len(fired) > 8 and fired.sum(1).max() <= 256
    found = [round(reference(g).decode(s, return_weight=True)[1]) for s in fired]
    assert answers(g, fired, weight=True, most=256) == found
    assert answers(g, fired, weight=True) == [None] * len(fired)


def test_it_is_the_program_with_the_proof():
    d = matching()
    assert d.matched
    assert {str(d.way(p)) for p in d.promises} == {EVERY_GRAPH}
    text = str(d.lean)
    assert [p.name for p in d.promises] == ["total", "lightest", "answers", "corrects"]
    for name in (
        *("gives_lightest", "gives_answer", "corrects_half"),
        *("proved_answers", "proved_corrects"),
    ):
        assert f"theorem {name} " in text and f"#print axioms {name}" in text
    changed = TEXT.read_text(encoding="utf-8").replace("least < 0xffffffff", "least < 0xfffffffe")
    other = decoder(changed).compile(unproved=True)
    assert not other.matched
    assert [other.way(p) for p in other.promises[1:]] == [EACH_SHOT, EACH_GRAPH, EACH_GRAPH]
    less = decoder(TEXT.read_text(encoding="utf-8").replace("|∂T| ≤ 64", "|∂T| ≤ 65"))
    assert less.matched and [less.way(p) for p in less.promises[2:]] == [EACH_GRAPH, EACH_GRAPH]
    assert "gives_lightest" not in str(other.lean)


def test_what_is_open():
    d = decoders.blossom()
    assert d.program == matching().program
    assert "more than 64 detectors" in str(d.review)


def test_one_circuit_has_enough_turns():
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=1, before_round_data_depolarization=0.01
    )
    built = decoders.blossom().compile(unproved=True)(
        circuit.detector_error_model(decompose_errors=True)
    )
    claims = CircuitProof(built).claims
    assert {"program_lightest", "program_answers", "program_corrects_half"} <= {*claims}
    assert "at most 64 detectors fired" in claims["program_answers"]
    # the arrays are not written out
    assert len(str(CircuitProof(built).lean)) < 150_000


def chain(n: int) -> Graph:
    """Detectors in a row, with an edge between each two neighbours."""
    return Graph(n, 1, [((d, d + 1), 0, 1) for d in range(n - 1)])


@pytest.mark.parametrize("n", [3, 9000])
def test_the_number_of_turns_has_two_words(n):
    """The limits of the loops allow more than 2^32 turns together, and still 64 detectors may fire."""
    d, g = matching(), chain(n)
    assert 2**32 < d.turns(g) == d.turning(g) < 2**64 and d.enough(g)
    low, high, *_ = WrittenProgram(d, g)._tables.tolist()
    assert high * 2**32 + low == d.turns(g) and high > 0
    proof = CircuitProof(WrittenProgram(d, g))
    assert "at most 64 detectors fired" in proof.claims["program_answers"]
    # Lean looks up the longest list of edges at a detector once and not for each edge
    assert ("Named.Size.val_direct" in str(proof.lean)) == (n > 5000)


def test_limits_that_allow_too_many_turns_are_refused():
    """Three loops of 2^30 turns inside of each other. The message has their number, and the loop with the largest limit."""
    loops = "for i < g.edges { c ← i ; while a max 1073741824 { while b max 1073741823 { while c max 1073741822 { a ← s[0] } } } }"
    d = decoder(
        f"decoder T (g : Graph, s : Syndrome) ⊨ total ≔ {{ a ← 1 ; b ← 1 ; c ← 1 ; {loops} ; return a }}"
    )
    turns = 3 * (((1073741822 + 1) * 1073741823 + 1) * 1073741824 + 1)
    assert d.turning(chain(4)) == turns >= 2**64
    with pytest.raises(
        ValueError,
        match=rf"T = {turns} turns .* The largest limit is 1073741824, for the loop 'while a max 0x40000000'",
    ):
        d.compile(unproved=True)(
            stim.DetectorErrorModel("error(0.1) D0 D1\nerror(0.1) D1 D2\nerror(0.1) D2 D3")
        )


def test_a_promise_about_the_steps_can_leave_too_few_turns():
    g = Graph(3, 1, [((0, 1), 0, 1), ((1, 2), 1, 1), ((2,), 0, 1)])
    text = TEXT.read_text(encoding="utf-8")
    for steps in (10_000_000, 2000):
        d = decoder(text.replace("⊨ total,", f"⊨ total, steps ≤ {steps},")).compile(unproved=True)
        built = WrittenProgram(d, g)
        assert d.matched and not d.enough(g)
        assert "program_answers" not in CircuitProof(built).claims
        assert "program_lightest" in CircuitProof(built).claims


def test_the_derivation_has_all_commands_and_all_lines():
    d = decoders.blossom()
    text = str.__str__(d.derived)
    proved = re.findall(r"^theorem line_(\w+)", DERIVED.read_text(encoding="utf-8"), re.MULTILINE)
    shown = re.findall(r"^  (\d[\d.]*)  ", text, re.MULTILINE)
    assert {x.replace("_", ".") for x in proved} == {*shown} == {*PARTS["Blossom"]}
    assert "while mate[r] = r ∧ ¬ opened max 64" in text
    assert "{ Listing ∧ Costs(i) ∧ Alone(i) ∧ Reached ∧ Settled ∧ from = node[i] ∧ i < k }" in text
    assert "∴  { Given } Blossom { Lightest }   by H-seq, lines 1 to 5" in text
    legend = text.partition("\n\n")[0]
    assert (
        "Dual(Y)       2·cost[u, v] + 2·high[u, v] = slack[u, v] + Y[u] + Y[v] for u < v;" in legend
    )
    assert max(map(len, text.splitlines())) < 150


def test_the_lines_are_the_whole_program():
    d = decoders.blossom()
    without = {k: v for k, v in PARTS["Blossom"].items() if k != "3.3"}
    with pytest.raises(ValueError, match="have 5 of 9 commands"):
        [*_walk(d.tree, d.tree.body, without)]


def test_the_variables_of_the_assertions():
    """In Lean, variables have numbers. `SAYS` has their names."""
    text = TEXT.read_text(encoding="utf-8").splitlines()
    found = set()

    def look(steps):
        for s in steps:
            if isinstance(s, Set) and isinstance(s.value, Num):
                line = text[s.where.line - 1]
                found.update(
                    (n, s.variable) for n in ("again", "opened", "go") if f"{n} ← " in line
                )
            for part in ("body", "then", "other"):
                look(getattr(s, part, ()))

    look(decoders.blossom().named)
    assert {("again", 12), ("opened", 42), ("go", 77)} <= found


def starts_in_lean() -> dict[str, tuple[str, int]]:
    """For each line the list of commands in Lean, and how many commands of this list are before it."""
    out, before = {}, 0
    turns = DERIVED.with_name("BlossomTurns.lean").read_text(encoding="utf-8")
    for m in _LINE.finditer(DERIVED.read_text(encoding="utf-8")):
        holds = re.sub(r"\s+", " ", m[2]).partition(" : Holds B ")[2]
        part = re.sub(r"[()]", "", _split(holds, " ")[1])
        name, _, drop = part.removesuffix(".body").partition(".drop ")
        if name.startswith("part_"):
            listed = re.search(rf"def {name} : List Cmd := \[(.*?)\]\n(?=def|\n)", turns, re.DOTALL)
            out[m[1]] = "cmd", before
            before += len(_split(listed[1].replace("[", "(").replace("]", ")"), ", "))
        else:
            name = name.partition(".take ")[0].removesuffix(".body")
            out[m[1].replace("_", ".")] = name, int(drop.partition(".")[0] or 0)
    return out


def test_the_lines_in_lean_have_the_commands_of_the_text():
    """`PARTS` says which commands of the text belong to a line. The theorem has just these commands."""
    d = decoders.blossom()
    blocks = []

    def look(steps):
        blocks.append([str(s.where) for s in steps])
        for s in steps:
            for part in ("body", "then", "other"):
                look(getattr(s, part, ()))

    look(d.named)
    lean, compared = starts_in_lean(), 0
    assert {*lean} == {*PARTS["Blossom"]}
    for number, steps in _walk(d.tree, d.tree.body, PARTS["Blossom"]):
        name, start = lean[number]
        if number.endswith("1") and number != "1":
            # the first line of a loop comes after the two commands that count its turns
            assert start == (2 if name in ("rounds", "phases", "search", "walk") else 0)
            continue
        place = str(steps[0].place)
        (block,) = [b for b in blocks if place in b]
        counts = 2 if name == "paths" else 0  # in Lean, they are not in the list
        assert block.index(place) - counts == start, number
        compared += 1
    assert compared == 11  # and seven first lines


def test_the_table_for_the_five_qubit_code():
    """Each entry of the table in docs/decoders_reference.md has its syndrome, and is the only set of at most two errors with it."""
    page = (Path(__file__).parents[2] / "docs/decoders_reference.md").read_text(encoding="utf-8")
    table = page.partition("**Five qubits.**")[2].partition("**A blossom.**")[0]
    rows = re.findall(r"^\| \*\*(\d\d)··\*\* \|(.*)\|$", table, re.MULTILINE)
    seen = {1: {4}, 2: {1}, 3: {1, 2}, 4: {2, 3}, 5: {3, 4}}  # the checks that see X on a qubit
    found = {}
    for first, entries in rows:
        for last, entry in zip(("00", "01", "10", "11"), entries.split("|"), strict=True):
            qubits = {"₁₂₃₄₅".index(c) + 1 for c in entry if c in "₁₂₃₄₅"}
            fired = set()
            for q in qubits:
                fired ^= seen[q]
            assert "".join(str(int(d in fired)) for d in range(1, 5)) == first + last
            assert len(qubits) <= 2
            found[first + last] = qubits
    assert len(found) == len({*map(frozenset, found.values())}) == 16
