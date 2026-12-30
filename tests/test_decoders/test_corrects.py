"""``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``: what it says for a graph, how it is checked, and what is proved about union-find."""

import itertools
import math
import random
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import stim

from scalerqec import Decoder, decoders
from scalerqec.corrects import Corrects, distance
from scalerqec.decoder_language import Graph, WrittenProgram, decoder, union_find
from scalerqec.hypergraph import Hypergraph
from scalerqec.language.source import LanguageError
from scalerqec.promised import PromiseBroken
from scalerqec.specified import EACH_GRAPH, EVERY_GRAPH
from tests.test_decoders.in_lean import Refused as NotAccepted
from tests.test_decoders.in_lean import compiled
from tests.test_decoders.small import about, surface, tried

HALF = about("2·weight(T) < g.distance")
INF = math.inf
UNION_FIND = union_find()


def corrects(condition: str) -> Corrects:
    text = f"decoder Some (g : Graph₂, s : Syndrome) ⊨ corrects T | {condition} ≔ {{ return s[0] & 0 }}"
    return Corrects(decoder(text).promises[0])


def all_sets(g: Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What each set of edges flips, detectors and observables, and its weight."""
    chosen = np.arange(1 << len(g.edges))[:, None] >> np.arange(len(g.edges)) & 1
    detectors, flips, weight = np.zeros((3, len(chosen)), np.int64)
    for e, (ends, f, w) in enumerate(g.edges):
        detectors ^= chosen[:, e] * sum(1 << d for d in ends)
        flips ^= chosen[:, e] * f
        weight += chosen[:, e] * w
    return detectors, flips, weight


def by_hand(g: Graph) -> float:
    """The distance, from its definition."""
    detectors, flips, weight = all_sets(g)
    return min(weight[(detectors == 0) & (flips != 0)].tolist(), default=INF)


def union_find_is_right(g: Graph) -> int:
    """The machine code of union-find answers right for all sets of errors that weigh less than half of the
    distance. This is what the promise says, in the simplest words, and without the code that checks it. How many
    these sets are.
    """
    detectors, flips, weight = all_sets(g)
    few = 2 * weight < by_hand(g)
    width = (g.detectors + 7) // 8
    rows = [list(d.to_bytes(width, "little")) for d in detectors[few].tolist()]
    predicted, silent = WrittenProgram(UNION_FIND, g).attempt(
        np.array(rows, np.uint8).reshape(len(rows), width)
    )
    assert not silent.any(), g
    answers = [int.from_bytes(bytes(row), "little") for row in predicted]
    assert answers == flips[few].tolist(), g
    return int(few.sum())


def ends_of(detectors: int, most: int = 2) -> list[tuple[int, ...]]:
    """All ends that an edge can have, also none."""
    some = range(detectors)
    return [e for k in range(most + 1) for e in itertools.combinations(some, k)]


# ---------------------------------------------------------------- the text


def test_the_text():
    text = (
        "2·weight(T) < g.distance ∧ g.edges + g.detectors < 65526 ∧ "
        "∀ e < g.edges, |g.ends[e]| ≤ 2 ∧ g.weight[e] < 2³¹"
    )
    found = corrects(text)
    assert str(found.promise) == about(text) and found.times == 2
    assert UNION_FIND.half == found.promise
    assert str(corrects("|T| ≤ 3").promise) == about("|T| ≤ 3")
    same = decoder(
        "decoder A (g : Graph₂, s : Syndrome) |= corrects T | |T| <= 3 := { return s[0] & 0 }"
    )
    assert same.promises[0] == corrects("|T| ≤ 3").promise


@pytest.mark.parametrize(
    "condition",
    [
        "2·weight(U) < g.distance",
        "2·weight(T) ≤ g.distance",
        "g.distance < 2·weight(T)",
        "g.edges·weight(T) < g.distance",
        "7 < weight(T)",
        "weight(T) + 1 < 7",
        "|T| < 2·|T|",
        "|∂U| ≤ 3",
        "|∂T| ≤ |T|",
        "|∂g.ends[0]| ≤ 2",
        "g.edges < |T|",
        "0·|T| < 3",
        "|T| ≤ 2 ∨ g.edges < 3",
        "g.weight[0] < 3",
        "g.flips < 3",
        "∀ e < g.detectors, g.weight[e] < 3",
        "∀ e < g.edges, |g.near[e]| ≤ 3",
        "∀ e < g.edges, g.weight[e] − 1 < 3",
        "∃ e < g.edges, g.weight[e] < 3",
        "g.near[0] = {1}",
        "∀ e < g.edges, g.near[e] = ∅",
        "∀ e < g.edges, g.ends[e] < 3",
        "∀ e < g.edges, g.ends[e] = 3",
        "∀ e < g.edges, g.ends[e] = {T}",
        "h.edges < 3",
        "T[0] = 2",
        "T[0] ≤ 0",
        "T[0] ≠ 1",
        "U[0] = 0",
        "s[0] = 0",
        "T[g.edges] = 0",
        "T[0] = g.edges",
        "∀ e < g.edges, T[e] = 0",
    ],
)
def test_a_condition_without_a_meaning(condition):
    """Also those that Lean would understand as no condition."""
    with pytest.raises(LanguageError, match="line 1, column 5.*(has no meaning here|parentheses)"):
        corrects(condition)


CHAIN = Graph(2, 1, [((0,), 1, 5), ((0, 1), 0, 6), ((1,), 0, 5)])


@pytest.mark.parametrize(
    ("condition", "true"),
    [
        ("∀ d < g.detectors, g.near[d] = {d, d + 1}", True),
        ("∀ d < g.detectors, g.near[d] = {d + 1, d}", True),
        ("∀ d < g.detectors, g.near[d] = {d}", False),
        ("∀ e < g.edges, g.ends[e] ≠ ∅", True),
        ("∀ e < g.edges, g.ends[e] = ∅", False),
        ("∀ e < g.edges, ∀ f < e, g.ends[e] ≠ g.ends[f]", True),
        ("∀ e < g.edges, g.flips[e] = (e = 0)", True),
        ("∀ e < g.edges, g.flips[e] = (e = 1)", False),
        ("∀ 1 ≤ e < g.edges, g.flips[e] = 0", True),
        ("g.edges = g.detectors + 1", True),
        ("(g.detectors + 1)·(g.detectors + g.edges) < 2⁴", True),
        ("(g.detectors + 1)·(g.detectors + g.edges) < 2³", False),
        ("∀ e < g.edges, g.flips[e] < 2^g.observables", True),
        ("∀ e < g.edges, g.flips[e] + 1 < 2^g.observables", False),
    ],
)  # fmt: skip
def test_conditions_about_the_graph(condition, true):
    """Lists are compared as sets, and a comparison in parentheses is 0 or 1."""
    found = corrects(f"|T| ≤ 1 ∧ {condition}")
    assert (found.false(CHAIN) == "") == true
    assert found.few == "|T| ≤ 1" and [*map(str, found.about)] == [condition]


def test_how_many_errors_a_condition_allows():
    for condition, most in {
        "2·|T| < g.edges": 1, "2·|T| ≤ g.edges + 1": 2, "|T| ≤ 7": 3, "|T| < 0": -1,
        "|T| ≤ 1 ∧ g.edges < 3": -1, "|T| ≤ 1 ∧ 2·weight(T) < g.distance": None,
    }.items():  # fmt: skip
        assert corrects(condition).most(CHAIN) == most
    assert len(corrects("2·|T| < g.edges").sets(CHAIN, 100)) == 4
    assert corrects("|T| < 0").sets(CHAIN, 100) == []
    assert corrects("T[0] = 0 ∧ |T| ≤ 1").most(CHAIN) is None  # not all sets with so many edges


def test_what_is_wrong_in_the_text():
    text = "decoder A (g : Graph₂, s : Syndrome) ⊨ corrects {} ≔ {{ return 0 }}"
    for part, said in {
        "T": "which sets of edges are meant",
        "g | |g| ≤ 1": "'g' has a meaning here already",
        "2": "the number of edges, or a name",
        "T | |T| ≤ 1, corrects T | |T| ≤ 1": "is promised twice",
    }.items():
        with pytest.raises(LanguageError, match=said):
            decoder(text.format(part))


# ---------------------------------------------------------------- the distance


def test_the_distance_is_that_of_its_definition():
    """Also with parallel edges, edges without detectors, weights of 0, and several observables."""
    r, finite = random.Random(1), 0
    for _ in range(1500):
        n, k = r.randint(0, 4), r.randint(0, 3)
        edges = [
            (r.choice(ends_of(n)), r.randrange(1 << k), r.randint(0, 5))
            for _ in range(r.randint(0, 7))
        ]
        g = Graph(n, k, edges)
        assert distance(g) == by_hand(g), g
        finite += distance(g) < INF
    assert finite > 500


def test_the_distance_with_more_than_two_detectors():
    pytest.importorskip("numba")
    r = random.Random(2)
    for _ in range(20):
        ends = [(0, 1, 2), *(r.choice(ends_of(4, 4)[1:]) for _ in range(6))]
        g = Graph(4, 2, [(e, r.randrange(4), r.randint(1, 5)) for e in ends])
        assert distance(g) == by_hand(g), g


def test_the_sets():
    """The sets are those that satisfy the condition, and each one stands there with what it flips."""
    r = random.Random(3)
    for condition, k, most in (
        ("2·weight(T) < g.distance", 2, 9),
        ("weight(T) < g.distance ∧ |T| ≤ 2", 1, 2),
        ("|T| ≤ 1", 0, 1),
        ("weight(T) < 5", 0, 9),
        ("2·weight(T) < g.distance ∧ weight(T) < 5", 2, 9),
        ("|∂T| ≤ 1", 0, 9),
        ("2·weight(T) < g.distance ∧ |∂T| ≤ 1", 2, 9),
    ):
        for _ in range(100):
            g = Graph(
                3, 1, [(r.choice(ends_of(3)), r.randint(0, 1), r.randint(0, 4)) for _ in range(6)]
            )
            detectors, flips, weight = all_sets(g)
            right = [
                (int(detectors[s]), int(flips[s]), s)
                for s in range(64)
                if s.bit_count() <= most
                and (not k or k * weight[s] < by_hand(g))
                and ("< 5" not in condition or weight[s] < 5)
                and ("∂T" not in condition or int(detectors[s]).bit_count() <= 1)
            ]
            found = corrects(condition).sets(g, 64)
            assert found is not None and sorted(found) == sorted(right)
            if "∂T" in condition:  # all sets are made first, also those with more detectors
                continue
            assert corrects(condition).sets(g, len(right)) is not None
            if len(right) > 1:
                assert corrects(condition).sets(g, len(right) - 1) is None


@pytest.mark.parametrize(
    ("condition", "true"),
    [
        ("T[2] = 0", lambda s, w, far: not s >> 2 & 1),
        ("T[2] = 1", lambda s, w, far: s >> 2 & 1),
        ("T[4] = 1 ∧ T[0] = 1 ∧ T[1] = 0", lambda s, w, far: s & 19 == 17),
        ("T[4] = 1 ∧ T[0] = 1 ∧ |T| ≤ 1", lambda s, w, far: False),
        ("|T| ≤ 3 ∧ T[1] = 1 ∧ T[3] = 0 ∧ T[3] = 0", lambda s, w, far: s & 10 == 2 and s.bit_count() <= 3),
        ("T[1] = 1 ∧ 2·weight(T) < g.distance", lambda s, w, far: s & 2 and 2 * w < far),
        ("T[9] = 0 ∧ |T| ≤ 1", lambda s, w, far: s.bit_count() <= 1),  # there is no edge 9
        ("T[9] = 1", lambda s, w, far: False),
    ],
)  # fmt: skip
def test_the_sets_with_and_without_an_edge(condition, true):
    r = random.Random(4)
    for _ in range(20):
        g = Graph(
            3, 1, [(r.choice(ends_of(3)), r.randint(0, 1), r.randint(0, 4)) for _ in range(6)]
        )
        detectors, flips, weight = all_sets(g)
        far = by_hand(g)
        right = [
            (int(detectors[s]), int(flips[s]), s) for s in range(64) if true(s, int(weight[s]), far)
        ]
        found = corrects(condition).sets(g, 64)
        assert found is not None and sorted(found) == sorted(right)


def test_a_condition_about_an_edge_needs_this_edge():
    """Otherwise it speaks of a bit that is no error, and then nothing is promised."""
    assert corrects("T[2] = 0 ∧ T[0] = 1").false(CHAIN) == ""
    assert corrects("T[2] = 0 ∧ T[3] = 1").false(CHAIN) == "3 < g.edges"


def test_an_edge_cannot_be_there_and_not_there():
    with pytest.raises(LanguageError, match=r"no set T has both 'T\[2\] = 1' and what stands"):
        corrects("T[2] = 0 ∧ |T| ≤ 1 ∧ T[2] = 1")


# ---------------------------------------------------------------- union-find


@pytest.mark.parametrize(
    "g, far, sets",
    [
        (Graph(0, 0, []), INF, 1),
        (Graph(0, 1, []), INF, 1),
        (Graph(3, 1, []), INF, 1),  # detectors without edges
        (Graph(1, 0, [((0,), 0, 3)]), INF, 2),  # no observable
        (Graph(1, 1, [((0,), 0, 3), ((0,), 1, 2)]), 5, 2),  # parallel edges: the sum of both
        (Graph(1, 1, [((0,), 0, 0), ((0,), 1, 1)]), 1, 2),  # an edge with weight 0
        (Graph(1, 1, [((0,), 0, 0), ((0,), 1, 0)]), 0, 0),  # nothing is below a distance of 0
        (Graph(0, 1, [((), 1, 7)]), 7, 1),  # an edge without detectors: its own weight
        (Graph(1, 1, [((), 1, 7), ((0,), 0, 3)]), 7, 2),
        (Graph(2, 1, [((0,), 1, 2), ((0, 1), 0, 2), ((1,), 0, 2)]), 6, 4),  # two boundaries
        (Graph(2, 2, [((0,), 1, 2), ((0,), 2, 2), ((1,), 0, 9)]), 4, 1),  # two observables
        (Graph(2, 1, [((0, 1), 0, 1), ((0, 1), 1, 2)]), 3, 2),  # no boundary at all
        (Graph(1, 1, [((0,), 0, 2**31 - 1), ((0,), 1, 2**31 - 1)]), 2**32 - 2, 1),
    ],
)
def test_graphs_at_the_edge(g, far, sets):
    """The number of sets is counted by hand."""
    assert distance(g) == by_hand(g) == far
    assert union_find_is_right(g) == sets


@pytest.mark.parametrize("detectors, most", [(1, 3), (2, 2)])
def test_union_find_on_all_small_graphs(detectors, most):
    """All graphs with so many edges at most, in every order, with weights 0, 1 and 2."""
    some = [*itertools.product(ends_of(detectors), (0, 1), (0, 1, 2))]
    for m in range(most + 1):
        for edges in itertools.product(some, repeat=m):
            union_find_is_right(Graph(detectors, 1, list(edges)))


def test_union_find_on_random_graphs():
    r, sets = random.Random(4), 0
    for _ in range(4000):
        n, k, top = r.randint(1, 4), r.randint(1, 3), r.choice((1, 2, 5, 2**31 - 1))
        edges = [
            (r.choice(ends_of(n)[1:]), r.choice((0, 0, r.randrange(1 << k))), r.randint(0, top))
            for _ in range(r.randint(4, 6))
        ]
        sets += union_find_is_right(Graph(n, k, edges))
    assert sets > 40_000


def test_an_erased_edge_is_one_with_weight_0():
    """In the theorem of Delfosse and Nickerson, t erasures and s errors are corrected if t + 2s < d. Here it is
    tried for a repetition code with 5 qubits, and a graph with parallel edges.
    """
    for ends in ([(0,), (0, 1), (1, 2), (2, 3), (3,)], [(0,), (0,), (0, 1), (0, 1), (1,)]):
        edges = [(e, int(k == 0), 1) for k, e in enumerate(ends)]
        d, tried = distance(Graph(4, 1, edges)), 0
        for lost in range(32):
            g = Graph(4, 1, [(e, f, 1 - (lost >> k & 1)) for k, (e, f, _) in enumerate(edges)])
            covered = {row[2] for row in Corrects(UNION_FIND.half).sets(g, 32) or ()}
            few = {T for T in range(32) if lost.bit_count() + 2 * (T & ~lost).bit_count() < d}
            assert few <= covered
            tried += len(few)
            union_find_is_right(g)
        assert tried > 10


def test_the_limit_for_the_turns_is_enough():
    """What is proved in Lean as `UnionFind.enough`: the turns that union-find may need are never more than those
    that it gets.
    """
    for m, d, ends in itertools.product(range(12), range(12), range(3)):
        if (m and d >= ends) or not ends:
            g = Graph(d, 1, [(tuple(range(ends)), 0, 1)] * m)
            needs = m * (ends + 1) + d + 1 + d + d * (2 * m + 1) + d * d
            needs += d + (ends + 1) * min(d, m) + d
            assert needs <= UNION_FIND.turns(g)


# ---------------------------------------------------------------- the promise of a decoder


def outside(promise: str, given: str = "pymatching") -> decoders.OutsideDecoder:
    text = f"decoder Theirs (g : Graph₂, s : Syndrome) ⊨ {promise} ≔ outside"
    return decoders.outside(text, given)


def test_every_set_is_tried_once():
    circuit = surface(3, 1, 0.001)
    built = Decoder(circuit, outside(HALF))
    assert not built.warnings
    g = Graph.of(circuit.detector_error_model(decompose_errors=True))
    sets = Corrects(built.specified.promises[0]).sets(g, 10**6)
    assert f"{HALF}: true for all {len(sets):,} sets T" in built.review
    assert f"g.distance = {distance(g):,}, in the units of g.weight" in built.review
    assert "64·ln((1 − p)/p), rounded" in outside(HALF).review
    with pytest.raises(PromiseBroken, match=r"promises ∀ T, \|T\| ≤ 2: .*, but for the set T of"):
        Decoder(circuit, outside("corrects T | |T| ≤ 2"))
    assert f"{about('|T| ≤ 1')}: true for all " in Decoder(circuit, outside("corrects(1)")).review
    nothing = tried(f"decoder Zero (g : Graph₂, s : Syndrome) ⊨ {HALF} ≔ {{ return s[0] & 0 }}")
    with pytest.raises(PromiseBroken, match="Zero promises ∀ T, .*, but for .* it returns c = 0"):
        Decoder(circuit, nothing)


def test_what_is_not_tried(monkeypatch):
    many = Decoder(surface(5, 5, 0.001), outside(HALF))
    (warning,) = many.warnings
    assert warning == (
        f"Theirs promises {HALF}. Nobody has tried it here: there are more than 50,000 such sets of edges."
    )
    assert "g.distance = " not in many.review
    pytest.importorskip("numba")
    monkeypatch.setattr(
        Hypergraph, "lightest_batch", lambda *_, **__: SimpleNamespace(finished=[False])
    )
    model = stim.DetectorErrorModel("error(0.1) D0 D1 D2 L0\nerror(0.1) D0 D1 D2")
    (warning,) = Decoder(model, outside(HALF, "bposd")).warnings
    assert "tried it here: the search for the distance of this graph takes too long." in warning
    other = Decoder(surface(3, 1, 0.001), outside("corrects T | |T| ≤ 7 ∧ g.edges < 9"))
    assert "It says nothing for this circuit, because 'g.edges < 9' is not true." in str(
        other.warnings
    )


WITHOUT_NUMBA = """
import sys
sys.modules["numba"] = None
import stim
from scalerqec import Decoder, decoders
model = stim.DetectorErrorModel("error(0.1) D0 D1 D2 L0\\nerror(0.1) D0 D1 D2")
text = "decoder Theirs (g : Graph, s : Syndrome) ⊨ assume corrects T | 2·weight(T) < g.distance ≔ outside"
built = Decoder(model, decoders.outside(text, "bposd"))
print(built.review)
print(built.specified.proof.status)
"""


def test_a_review_without_the_distance(monkeypatch):
    """A number that nobody can find here is no error: the review says why it is missing, and the promise stays."""
    run = subprocess.run(
        [sys.executable, "-X", "utf8", "-c", WITHOUT_NUMBA],
        capture_output=True,
        text=True,
        timeout=300,
        encoding="utf-8",
    )
    assert run.stderr == "" and HALF in run.stdout
    assert (
        "• g.distance is not known here: the distance of a graph with more than two detectors at an edge needs the "
        'package numba: pip install "scalerqec[search]"\n'
    ) in run.stdout

    stopped = []
    monkeypatch.setattr("scalerqec.hypergraph.needs_numba", lambda _: None)
    monkeypatch.setattr(
        Hypergraph,
        "lightest_batch",
        lambda *_, **__: stopped.append(1) or SimpleNamespace(finished=[False]),
    )
    model = stim.DetectorErrorModel("error(0.1) D0 D1 D2 L0\nerror(0.1) D0 D1 D2")
    text = f"decoder Theirs (g : Graph, s : Syndrome) ⊨ assume {HALF} ≔ outside"
    built = Decoder(model, decoders.outside(text, "bposd"))
    for _ in range(2):
        assert (
            "• g.distance is not known here: the search for the distance of this graph takes too long"
            in built.review
        )
    assert stopped == [1]  # it is not searched for again with each print
    with pytest.raises(ValueError, match="takes too long"):
        distance(Graph.whole(model))


def test_the_distance_of_a_circuit():
    """It is in the review if a promise is about it."""
    built = Decoder(surface(3, 2, 0.001), UNION_FIND)
    assert not [w for w in built.warnings if "promises" in w]
    g = built._decoder.graph
    weights = sorted(w for _, _, w in g.edges)
    line = next(line for line in built.review.split("\n") if "g.distance = " in line)
    assert f"g.distance = {distance(g):,}," in line and f"weighs {weights[-1]:,}" in line
    most = int(line.split("at most ")[1].split()[0])
    assert 2 * most * weights[-1] < distance(g) <= 2 * (most + 1) * weights[-1]
    assert (
        "g.distance"
        not in Decoder(surface(3, 2, 0.001), decoders.matching()).review.split("For")[-1]
    )

    chain = "R 0 1\nX_ERROR(0.01) 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nDETECTOR"
    no = Decoder(stim.Circuit(chain), UNION_FIND)
    assert "so every number is below g.distance" in no.review


def test_where_the_proof_is_used():
    """Only for this program with these promises."""
    text = UNION_FIND.program
    renamed = decoder(text.replace("UnionFind", "Mine").replace("total,", "total, corrects(1),"))
    for same in UNION_FIND, renamed:
        assert same.half == same.promises[-1] and same.way(same.half) == EVERY_GRAPH
        assert "theorem corrects_half" in same.proof.lean
    for old, new in [
        ("2·weight(T)", "weight(T)"),
        ("65526", "65527"),
        ("300·", "3·"),
        ("      { any s } ↦ { c = ⊥ ∨ ∃ C, ∂C = s ∧ c = L(C) },\n", ""),
        ("link[a] ⊕ e", "link[a] | e"),
    ]:
        assert old in text
        other = decoder(text.replace(old, new))
        assert other.half is None and "corrects_half" not in other.proof.lean
        assert other.way(other.promises[-1]) == EACH_GRAPH


# ---------------------------------------------------------------- Lean


def test_lean_proves_it_and_nothing_wrong(library, monkeypatch, tmp_path):
    """For every graph, and for one. A wrong condition, a smaller limit and another program are refused."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    proof = UNION_FIND(surface(3, 1, 0.001).detector_error_model(decompose_errors=True)).proof
    assert {"corrects_half", "program_corrects_half"} <= {*proof.claims}
    assert proof.check().startswith("✓ proved for this circuit, checked by Lean")
    every, one = UNION_FIND.proof.lean, proof.lean
    assert "2 * board.graph.weight T" in one
    for lean, old, new in [
        (every, "(some (.mul (.num 300)", "(some (.mul (.num 3)"),
        (every, "Right B.graph (written.corrected 3 B)", "Right B.graph fun _ => True"),
        (one, "(2 * board.graph.weight T)", "(board.graph.weight T)"),
    ]:
        assert old in lean
        with pytest.raises(NotAccepted, match="corrects|corrected|mismatch"):
            compiled(library, tmp_path, "Wrong", lean.replace(old, new, 1))
