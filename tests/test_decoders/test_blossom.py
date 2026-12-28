"""Minimum-weight matching as one program (``written/blossom.decoder``) against all sets of edges and PyMatching."""

import random
from functools import cache
from pathlib import Path

import numpy as np
import pymatching
import pytest
import stim

import scalerqec.decoder_language as language
from scalerqec.decoder_language import (
    Graph,
    WrittenDecoder,
    WrittenProgram,
    decoder,
    most_fired,
)
from scalerqec.decoder_lean import CircuitProof
from scalerqec.specified import EVERY_GRAPH

TEXT = Path(language.__file__).with_name("written") / "blossom.decoder"
SUM = ("out ← out ⊕ flips[(64·i) + j]", "out ← out + cost[(64·i) + j] + (0·flips[(64·i) + j])")


@cache
def matching(weight: bool = False) -> WrittenDecoder:
    """The decoder, or a copy whose answer is the weight of its correction."""
    text = TEXT.read_text(encoding="utf-8")
    if weight:
        assert SUM[0] in text
        text = text.replace(*SUM).replace("⊨ total, explains, lightest", "⊨ total")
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
    for name in ("gives_lightest", "gives_answer", "corrects_half"):
        assert f"theorem {name} " in text and f"#print axioms {name}" in text
    changed = TEXT.read_text(encoding="utf-8").replace("least < 0xffffffff", "least < 0xfffffffe")
    other = decoder(changed).compile(unproved=True)
    assert not other.matched
    assert "gives_lightest" not in str(other.lean)


def test_one_circuit_has_enough_turns():
    circuit = stim.Circuit.generated(
        "repetition_code:memory", distance=3, rounds=1, before_round_data_depolarization=0.01
    )
    built = matching()(circuit.detector_error_model(decompose_errors=True))
    claims = CircuitProof(built).claims
    assert {"program_lightest", "program_answers", "program_corrects_half"} <= {*claims}
    turns = matching().turns(built.graph)
    assert most_fired(built.graph, turns) == 64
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


@pytest.mark.parametrize("d", [3, 17])
def test_one_basis_of_a_surface_code_fits(d):
    # the numbers of detectors and edges for d rounds with circuit-level noise
    detectors, edges = {3: (16, 55), 17: (2592, 13873)}[d]
    g = Graph(detectors, 1, [((0, 1), 0, 1)] * edges)
    assert most_fired(g, matching().turns(g)) == 64
