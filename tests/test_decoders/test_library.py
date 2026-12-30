"""The decoders with a derivation in the library: what they promise, how this is known, and tests against all sets of edges."""

import functools
import re
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import Decoder, decoder_lean, decoder_library, decoders
from scalerqec.decoder_language import Graph, WrittenProgram, decoder
from scalerqec.decoder_library import LIBRARY, WRITTEN
from scalerqec.language.checked import Unproved
from scalerqec.logicalq._files import gather
from scalerqec.specified import EACH_SHOT, EVERY_GRAPH, LOGIC, RULES
from tests.test_decoders.small import steane, tried

OURS = {
    "Lightest": decoders.lightest(),
    "Likeliest": decoders.likeliest(),
    "Elimination": decoders.elimination(),
    "OneTurn": decoders.one_turn(),
    "OneTurnSweep": decoders.one_turn_sweep(),
    "Fewest": decoders.fewest(),
}


def test_the_library_has_every_file():
    """What it does not import is not compiled by ``scalerqec lean --build decoders``."""
    lean = WRITTEN / "lean"
    root = (lean / "DecoderProof.lean").read_text(encoding="utf-8")
    files = {f.stem for f in (lean / "DecoderProof").glob("*.lean")}
    assert files == {*re.findall(r"^import DecoderProof\.(\w+)$", root, re.MULTILINE)}
    assert {x.lean for x in LIBRARY} <= {*RULES.files}


def test_theorems_about_error_rates_can_use_every_decoder():
    """`verified/prob` has an older Lean. All files have to compile with both, and its `lake build` tries it."""
    lake = (Path(__file__).parents[2] / "verified/prob/lakefile.toml").read_text(encoding="utf-8")
    targets = re.search(r"^defaultTargets = (.*)$", lake, re.MULTILINE)
    assert targets is not None and '"DecoderProof"' in targets[1] and '"LerProof"' in targets[1]
    text = Path(decoder_lean.__file__).read_text(encoding="utf-8")
    imports = {*re.findall(r"import DecoderProof\.(\w+)", text), *(x.lean for x in LIBRARY)}
    assert {"Blossom", "Sized", "UnionFind", "Elimination"} <= imports
    found = gather(Path(__file__).parents[2] / "verified")
    assert {f"DecoderProof/{name}.lean" for name in imports} <= {*found}


def graphs(count: int, seed: int, most: int) -> Iterator[Graph]:
    """Random graphs, where an edge can have any number of detectors, also none. ``most`` bounds the last column."""
    rng = np.random.default_rng(seed)
    for _ in range(count):
        n, m = int(rng.integers(0, 6)), int(rng.integers(0, 8))
        ends = [
            tuple(np.flatnonzero(rng.integers(0, 2, n)).tolist()) if n else () for _ in range(m)
        ]
        yield Graph(n, 2, [(e, int(rng.integers(0, 4)), int(rng.integers(0, most))) for e in ends])


def flipped(g: Graph) -> list[tuple[int, int]]:
    """What each set of edges flips: the detectors and the observables, as numbers."""
    found = [(0, 0)]
    for ends, flips, _ in g.edges:
        s = sum(1 << d for d in ends)
        found += [(a ^ s, b ^ flips) for a, b in found]
    return found


def answers(ours: decoders.WrittenDecoder, g: Graph) -> list[int | None]:
    """What the machine code returns for each syndrome."""
    built = WrittenProgram(ours, g)
    det = (np.arange(2**g.detectors, dtype="<u4")[:, None]).view(np.uint8)
    det = det[:, : (g.detectors + 7) // 8]
    out, verdict, _ = built._run(det, 1)
    rows = [int.from_bytes(row.tobytes(), "little") for row in out]
    return [None if none else row for row, none in zip(rows, verdict, strict=True)]


# ---------------------------------------------------------------- what is said


@pytest.mark.parametrize("which", LIBRARY, ids=lambda x: x.lean)
def test_the_derivation_is_about_the_text(which):
    """Its term in Lean is the text with its invariants, and the text is written as it is printed."""
    if which.numbers:
        ours = decoders.fewest(5)  # here every number of the text is another one
    else:
        written = decoder_library.text(which.file)
        ours = decoder(written)
        lines = [x for x in written.split("\n") if not x.startswith("--")]
        assert "\n".join(lines) == f"{ours.tree}\n"
        assert ours.by_hand == which
    path = WRITTEN / f"lean/DecoderProof/{which.lean}Text.lean"
    assert path.read_text(encoding="utf-8") == decoder_library.lean(
        ours.by_hand, ours.named, ours.correction
    )


@pytest.mark.parametrize("ours", OURS.values(), ids=OURS)
def test_all_promises_are_proved(ours):
    assert all(ours.way(p) == EVERY_GRAPH for p in ours.promises) and ours.logic == LOGIC
    assert ours.right is ours.derivation is ours.half is None
    for p in ours.promises[1:]:
        assert f"theorem proved_{p.name} " in ours.lean
    assert f"import DecoderProof.{ours.by_hand.lean}\n" in ours.lean
    goal = ours.derived.split("\n")[-1]
    assert re.fullmatch(
        r"  ∴  \{ .* \} \w+ \{ .* \}   by H-seq, lines 1 to \d+, and H-weaken", goal
    )
    assert "||" not in goal and "∂ " not in goal  # the correction has a name
    names = [r.name for r in ours.rules]
    assert "every_set" in names and f"{ours.by_hand.lean}.answered" in names


def test_another_program_has_no_proof():
    """The name can be another one, and there can be other promises. But the program must be the same."""
    text = decoders.elimination().program
    mine = decoder(text.replace("decoder Elimination", "decoder Mine"))
    assert mine.by_hand is not None and all(mine.way(p) == EVERY_GRAPH for p in mine.promises)
    for old, new in [
        ("g.weight[i] ≤ least", "g.weight[i] < least"),
        ("invariant ∀ v < d, t[v] = 0 {", "invariant ∀ v < d, 0 = t[v] {"),
        ("< 2³⁰ ;", "< 2³¹ ;"),
    ]:
        assert old in text
        other = decoder(text.replace(old, new))
        assert other.by_hand is None and other.way(other.promises[1]) == "NOT PROVED"
        assert "proved_" not in other.lean
        with pytest.raises(Unproved, match="NOT PROVED"):
            other(steane(0.01).detector_error_model())
    more = decoder(text.replace("⊨ total,", "⊨ total, lightest,"))
    assert more.way(more.promises[1]) == EACH_SHOT and more.way(more.promises[2]) == EVERY_GRAPH


def test_the_steps_can_be_too_few():
    """With few steps the loops cannot take all their turns. Then an answer is as good as before, but there may be none."""
    text, circuit = decoders.lightest().program, steane(0.01)
    few = tried(text.replace("⊨ total,", "⊨ total, steps ≤ 3000,"))
    built = few(circuit.detector_error_model())
    assert decoders.lightest().enough(built.graph) and not few.enough(built.graph)
    claims = {*built.proof.claims}
    assert "program_lightest" in claims and not claims & {"program_answers", "program_corrects"}
    assert Decoder(circuit, few).review.count("It is not known for this circuit") == 2


# ---------------------------------------------------------------- tests on all syndromes


def test_lightest_on_random_graphs():
    """The lightest set for each syndrome that has one, and no answer for the others."""
    for g in graphs(60, 1, 6):
        weigh = functools.reduce(lambda a, e: a + [x + e[2] for x in a], g.edges, [0])
        some: dict[int, list[tuple[int, int]]] = {}
        for (s, o), w in zip(flipped(g), weigh, strict=True):
            some.setdefault(s, []).append((w, o))
        for s, c in enumerate(answers(OURS["Lightest"], g)):
            assert (c is None) == (s not in some)
            assert c is None or min(some[s])[0] == min(w for w, o in some[s] if o == c), (g, s)


def test_likeliest_on_random_graphs():
    """No answer is more likely by more than the promise allows. The probabilities are exact."""
    for g in graphs(60, 2, 2**32):
        whole = 1 << 32 * len(g.edges)
        chance = [1]
        for *_, p in g.edges:
            chance = [x * (2**32 - p) for x in chance] + [x * p for x in chance]
        some: dict[tuple[int, int], int] = {}
        for at, p in zip(flipped(g), chance, strict=True):
            some[at] = some.get(at, 0) + p
        for s, c in enumerate(answers(OURS["Likeliest"], g)):
            assert c is not None
            most = max(some.get((s, o), 0) for o in range(4))
            assert (most - some.get((s, c), 0)) * 2**30 <= len(g.edges) * whole, (g, s)


def last(g: Graph, places: list[int]) -> list[int]:
    """The last place of an edge in each set of edges."""
    return functools.reduce(lambda a, p: a + [max(x, p) for x in a], places, [-1])


@pytest.mark.parametrize("name", ["Elimination", "OneTurn"])
def test_elimination_on_random_graphs(name):
    """No edge of its set comes later than all edges of another one. After one turn the order depends on the syndrome."""
    for g in graphs(60, 3, 6):
        sets = flipped(g)
        for s, c in enumerate(answers(OURS[name], g)):
            places = [w for *_, w in g.edges]
            if name == "OneTurn":
                places = [g.detectors + sum(1 - 2 * (s >> d & 1) for d in e) for e, *_ in g.edges]
            some = [(x, o) for (t, o), x in zip(sets, last(g, places), strict=True) if t == s]
            assert (c is None) == (not some)
            assert c is None or min(some)[0] == min(x for x, o in some if o == c), (g, s)


def test_one_turn_and_one_error():
    """The promise is about graphs where no two errors flip the same detectors: Steane's code, and the five-qubit code."""
    ours = OURS["OneTurn"]
    assert ours.promises[-1] == decoder(ours.program.replace("OneTurn", "Mine")).certain
    five = Graph(
        4,
        2,
        [
            ((*np.flatnonzero([k >> i & 1 for i in range(4)]).tolist(),), k % 4, 1)
            for k in range(1, 16)
        ],
    )
    for g in five, Graph.whole(steane(0.01).detector_error_model()):
        found = answers(ours, g)
        assert all(found[sum(1 << d for d in ends)] == flips for ends, flips, _ in g.edges)
    twins = (
        "R 0 1\nX_ERROR(0.1) 0 1\nM 0 1\nDETECTOR rec[-1] rec[-2]\nOBSERVABLE_INCLUDE(0) rec[-1]"
    )
    assert "It says nothing for this circuit" in Decoder(stim.Circuit(twins), ours).review


def test_the_search_is_one_program_for_all_numbers():
    """One term in Lean, with two numbers in it. A program where only one of them is changed is another one."""
    for errors, near in ((0, 4), (1, 4), (4, 6), (8, 8), (6, 9)):
        ours = decoders.fewest(errors, near)
        K, q = ours.by_hand.numbers
        assert K == errors and 2 ** (q - 1) < near <= 2**q
        assert f"|T| ≤ {errors} " in str(ours.promises[-1])
        assert f"|g.near[d]| ≤ {2**q}" in str(ours.promises[-1])
        assert f"(Named.Fewest.text {K} {q})" in ours.lean and ours.logic == LOGIC
    term = decoder_library.lean(ours.by_hand, ours.named, ours.correction)
    ours = decoders.fewest(8, 16)
    assert decoder_library.lean(ours.by_hand, ours.named, ours.correction) == term
    text = decoders.fewest().program
    for old, new in [("while ¬ found ∧ m ≤ 4", "while ¬ found ∧ m ≤ 3"), ("ways[8]", "ways[16]")]:
        assert old in text
        assert decoder(text.replace(old, new)).by_hand is None
    for wrong in (-1, 14, 3000):
        with pytest.raises(ValueError, match=rf"fewest\(errors={wrong}, near=8\): "):
            decoders.fewest(wrong)


@pytest.mark.parametrize("most", [0, 1, 2, 4])
def test_fewest_on_random_graphs(most):
    """The fewest edges for each syndrome. There is an answer up to four edges, if no detector has more than four."""
    missed = 0
    ours = decoders.fewest(most, 4).compile(unproved=True)
    for g in graphs(60, 4, 6):
        some: dict[int, list[tuple[int, int]]] = {}
        for k, (s, o) in enumerate(flipped(g)):
            some.setdefault(s, []).append((k.bit_count(), o))
        wide = any(sum(d in e for e, *_ in g.edges) > 4 for d in range(g.detectors))
        for s, c in enumerate(answers(ours, g)):
            least = min(some.get(s, [(most + 1, 0)]))[0]
            missed += c is None
            assert (c is None) == (least > most) or (c is None and wide), (g, s)
            assert c is None or (least, c) in some[s], (g, s)
    assert missed > 100


def taken(ends: list[tuple[int, ...]], s: int, C: int) -> list[int]:
    """The edges of `C` in the order of a search: at the first detector that is still lit, the edge with the smallest number."""
    order = []
    while s:
        d = (s & -s).bit_length() - 1
        a = next(i for i, e in enumerate(ends) if C >> i & 1 and d in e)
        order.append(a)
        C ^= 1 << a
        s ^= sum(1 << d for d in ends[a])
    return order


def test_fewest_finds_the_first_smallest_set():
    """Here each edge has an observable of its own, so the answer says which set it is: `C ≼ T` compares the lists of `taken`."""
    several = 0
    ours = decoders.fewest(4, 8).compile(unproved=True)
    for g in graphs(160, 7, 6):
        ends = [e for e, *_ in g.edges]
        own = Graph(g.detectors, len(ends) or 1, [(e, 1 << i, 1) for i, e in enumerate(ends)])
        some: dict[int, list[int]] = {}
        for T, (s, _) in enumerate(flipped(own)):
            some.setdefault(s, []).append(T)
        for s, c in enumerate(answers(ours, own)):
            sets = some.get(s, [])
            sets = [T for T in sets if T.bit_count() == min(map(int.bit_count, sets))]
            if c is not None:
                several += len(sets) > 1
                assert taken(ends, s, c) == min(taken(ends, s, T) for T in sets), (own, s)
                assert c in sets
    assert several > 100


def test_the_size_of_the_graph_is_a_condition():
    """Elimination gives no answer for a graph whose rows are too long, and says so."""
    g = Graph(1, 1, [((0,), 0, 1)] * 3)
    promise = OURS["Elimination"].promises[-1]
    assert "(g.detectors + 1)·(g.detectors + g.edges) < 2³⁰" in str(promise)
    assert answers(OURS["Elimination"], g) == [0, 0]


# ---------------------------------------------------------------- Lean


def test_lean_proves_them_for_a_circuit(library, monkeypatch, tmp_path):
    """Steane's code, where an error flips up to three detectors."""
    monkeypatch.setenv("SCALERQEC_LEAN", str(library.project))
    monkeypatch.setenv("SCALERQEC_PROOFS", str(tmp_path / "proofs"))
    for ours in OURS.values():
        proof = ours(steane(0.01).detector_error_model()).proof
        assert {f"program_{p.name}" for p in ours.promises[1:]} <= {*proof.claims}
        assert proof.check().startswith("✓ proved for this circuit, checked by Lean"), proof.text
