"""Minimum-weight matching as one program (``written/blossom.decoder``) against all sets of edges and PyMatching."""

import random
import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pymatching
import pytest
import stim

import scalerqec.decoder_language as language
from scalerqec import Decoder, decoders
from scalerqec.decoder_language import (
    Graph,
    WrittenDecoder,
    WrittenProgram,
    decoder,
    matching_turns,
    most_fired,
)
from scalerqec.decoder_lean import CircuitProof
from scalerqec.decoder_lines import _LINE, PARTS, _split, _walk
from scalerqec.decoder_names import Num, Set
from scalerqec.specified import EACH_GRAPH, EACH_SHOT, EVERY_GRAPH

TEXT = Path(language.__file__).with_name("written") / "blossom.decoder"
DERIVED = TEXT.with_name("lean") / "DecoderProof" / "BlossomDerived.lean"
SUM = ("out ← out ⊕ flips[(64·i) + j]", "out ← out + cost[(64·i) + j] + (0·flips[(64·i) + j])")


@cache
def matching(weight: bool = False) -> WrittenDecoder:
    """The decoder, or a copy whose answer is the weight of its correction."""
    text = TEXT.read_text(encoding="utf-8")
    if weight:
        assert SUM[0] in text
        text = re.sub(r"⊨ total,.*?≔", "⊨ total ≔", text.replace(*SUM), flags=re.DOTALL)
    return decoder(text).compile(unproved=True)


def answers(g: Graph, shots: np.ndarray, weight: bool = False) -> list[int | None]:
    """The answer for each syndrome as a number, or None."""
    packed = np.packbits(shots, axis=1, bitorder="little")
    out, refused, _ = WrittenProgram(matching(weight), g)._run(packed, 1)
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
    fired = circuit.compile_detector_sampler(seed=d).sample(shots)
    assert fired.sum(1).max() > 15
    m = reference(g)
    assert answers(g, fired, weight=True) == [
        round(m.decode(s, return_weight=True)[1]) for s in fired
    ]


def test_more_than_63_fired_detectors_have_no_answer():
    g = Graph(66, 1, [((d,), 1, 1) for d in range(66)])
    shots = np.array([[d < k for d in range(66)] for k in (62, 63, 64, 65)], np.uint8)
    assert answers(g, shots) == [0, 1, 0, None]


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
    turns = matching().turns(built.graph)
    assert built.most_fired == most_fired(built.graph, turns) == 64
    assert "at most 64 detectors fired" in claims["program_answers"]
    # the arrays are not written out
    assert len(str(CircuitProof(built).lean)) < 150_000


def test_in_a_large_graph_fewer_detectors_may_fire():
    n = 9000
    g = Graph(n, 1, [((d, d + 1), 0, 1) for d in range(n - 1)])
    k = most_fired(g, matching().turns(g))
    assert 40 <= k < 64
    claims = CircuitProof(WrittenProgram(matching(), g)).claims
    assert f"at most {k} detectors fired" in claims["program_answers"]
    assert not matching().enough(g)


def test_the_promise_with_64_detectors_is_not_known_for_a_large_graph():
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=4500, before_round_data_depolarization=0.001
    )
    built = Decoder(circuit, decoders.blossom())
    fired = built._decoder.most_fired
    assert 0 < fired < 64
    assert built.review.count(f"It is proved with {fired} in place of 64.") == 2  # both promises
    assert str(built.review).count("NOT KNOWN for this circuit") == 1


def test_a_promise_about_the_steps_can_leave_too_few_turns():
    g = Graph(3, 1, [((0, 1), 0, 1), ((1, 2), 1, 1), ((2,), 0, 1)])
    text = TEXT.read_text(encoding="utf-8")
    for steps, few in ((10_000_000, True), (2000, False)):
        d = decoder(text.replace("⊨ total,", f"⊨ total, steps ≤ {steps},")).compile(unproved=True)
        built = WrittenProgram(d, g)
        assert d.matched and not d.enough(g)
        assert (built.most_fired is not None) == few
        assert ("program_answers" in CircuitProof(built).claims) == few
        assert "program_lightest" in CircuitProof(built).claims


@pytest.mark.parametrize("d", [3, 17])
def test_one_basis_of_a_surface_code_fits(d):
    # the numbers of detectors and edges for d rounds with circuit-level noise
    detectors, edges = {3: (16, 55), 17: (2592, 13873)}[d]
    g = Graph(detectors, 1, [((0, 1), 0, 1)] * edges)
    assert most_fired(g, matching().turns(g)) == 64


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


@pytest.mark.parametrize("k", [0, 2, 8, 64])
def test_the_turns_of_the_lines(k):
    """What the derivation says about the turns of each line is together the number that is proved for the whole program."""
    g = Graph(24, 1, [((0, 1), 0, 1)] * 90)
    text = str.__str__(decoders.blossom().derived)
    names = {"g": SimpleNamespace(edges=90, detectors=24), "k": k}
    for name, says in re.findall(r"^    (\w+) = ([^,]*), ", text, re.MULTILINE):
        names[name] = says.replace("·", "*").replace("/", "//")
    for name in ("sweep", "lap", "beat", "reach"):  # each one needs only those before it
        names[name] = eval(names[name], names)
    each = re.findall(r"^    line (\d): (.*)$", text, re.MULTILINE)
    assert [n for n, _ in each] == ["1", "2", "3", "4", "5"]
    turns = [eval(x.replace("·", "*").replace("/", "//"), names) for _, x in each]
    assert sum(turns) == matching_turns(g, k)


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
