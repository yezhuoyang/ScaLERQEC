"""Decoders with a table for all syndromes, and what their language needs: arrays with rows, and powers of two."""

import re
from pathlib import Path

import numpy as np
import pytest
import stim

from scalerqec import decoder_language, decoder_proof
from scalerqec.decoder_language import WrittenProgram, decoder
from scalerqec.decoder_names import Fact, Graph, Size
from scalerqec.language.source import LanguageError

LIGHTEST = Path(decoder_language.__file__).with_name("written") / "lightest.decoder"
LIKELIEST = LIGHTEST.with_name("likeliest.decoder")


def some(body: str) -> str:
    return f"decoder D (g : Graph, s : Syndrome) ⊨ total ≔ {{ {body} }}"


def run(text: str, g: Graph) -> tuple[list[int], list[bool]]:
    """What the decoder answers for every syndrome, and for which it has no answer."""
    one = decoder(text)
    one.doubt = "a test"
    width = (g.detectors + 7) // 8
    rows = [[*s.to_bytes(width, "little")] for s in range(1 << g.detectors)]
    found, none, _ = WrittenProgram(one, g)._run(np.array(rows, np.uint8), 1)
    return [int.from_bytes(r.tobytes(), "little") for r in found], (none != 0).tolist()


def test_rows_of_an_array():
    rows = "array a[3 × 4] ; for i < 3 { for j < 4 { a[i, j] ← (10·i) + j } } ; return a[2, 1] + a[1, 3] + s[0]"
    flat = "array a[12] ; for i < 3 { for j < 4 { a[(4·i) + j] ← (10·i) + j } } ; return a[9] + a[7] + s[0]"
    g = Graph(1, 6, [((0,), 1, 5)])
    assert run(some(rows), g) == run(some(flat), g) == ([34, 35], [False, False])
    one = decoder(some(rows))
    assert decoder(str(one.tree)).tree == one.tree and "a[i, j]" in str(one.tree)


def test_a_place_outside_of_the_rows_has_no_answer():
    g = Graph(1, 6, [((0,), 1, 5)])
    text = some("array a[3 × 4] ; r ← 2 + s[0] ; a[r, 0] ← 7 ; return a[2, 0]")
    assert run(text, g)[1] == [False, True]


def test_powers_of_two_as_sizes():
    g = Graph(3, 8, [((0,), 1, 5)])
    text = some("n ← 0 ; for t < 2^g.detectors { n ← n + t } ; return n + s[0]")
    assert run(text, g) == ([28, 29] * 4, [False] * 8)
    assert "2^g.detectors" in str(decoder(text).tree)


@pytest.mark.parametrize(
    ("body", "says"),
    [
        ("array a[4] ; return a[1, 2]", "this array has no rows"),
        (
            "array a[2 × 3] ; for i < 4 invariant a[i, 0] = 0 { a[0, 0] ← 0 } ; return a[0, 0]",
            "the formula has to say that i is less than 2",
        ),
    ],
)
def test_mistakes(body, says):
    with pytest.raises(LanguageError, match=re.escape(says)):
        decoder(some(body))


def any_graph(seed: int) -> Graph:
    """A few edges with any number of detectors, in every third graph with weights near 2^30."""
    r = np.random.default_rng(seed)
    detectors, edges, observables = r.integers(1, 7), r.integers(1, 11), r.integers(1, 4)
    low, high = (1, 6) if seed % 3 else (2**29, 2**30)
    rows = [
        (
            tuple(sorted(r.permutation(detectors)[: r.integers(0, detectors + 1)].tolist())),
            int(r.integers(0, 1 << observables)),
            int(r.integers(low, high)),
        )
        for _ in range(edges)
    ]
    return Graph(int(detectors), int(observables), rows)


def lightest(g: Graph) -> dict[int, tuple[int, set[int]]]:
    """For each syndrome of a set of edges the least weight, and what the sets with this weight flip."""
    best = {0: (0, {0})}
    for ends, flips, w in g.edges:
        fired = sum(1 << d for d in ends)
        for s in [*best]:
            best.setdefault(s ^ fired, (1 << 60, set()))
        old = {s: (weight, {*f}) for s, (weight, f) in best.items()}
        for s, (weight, all_flips) in old.items():
            other, its = old[s ^ fired]
            least = min(weight, other + w)
            keep = all_flips if weight == least else set()
            best[s] = least, keep | ({f ^ flips for f in its} if other + w == least else set())
    return {s: x for s, x in best.items() if x[0] < 1 << 60}


@pytest.mark.parametrize("seed", range(40))
def test_the_table_has_a_lightest_correction(seed):
    g = any_graph(seed)
    best = lightest(g)
    answers, none = run(LIGHTEST.read_text(encoding="utf-8"), g)
    for s, (answer, silent) in enumerate(zip(answers, none, strict=True)):
        weight, flips = best.get(s, (1 << 60, set()))
        assert silent == (weight >= 2**32 - 1)
        assert silent or answer in flips


@pytest.mark.parametrize("seed", range(30))
def test_the_table_has_the_most_likely_answer(seed):
    r, unit = np.random.default_rng(seed), 1 << 32
    detectors, observables = int(r.integers(1, 6)), int(r.integers(1, 4))
    low, high = [(1, unit), (1, 1 << 24), (unit - (1 << 20), unit)][seed % 3]
    rows = [
        (
            tuple(sorted(r.permutation(detectors)[: r.integers(0, detectors + 1)].tolist())),
            int(r.integers(0, 1 << observables)),
            int(r.integers(low, high)),
        )
        for _ in range(r.integers(1, 9))
    ]
    likely = {
        (0, 0): 1
    }  # how likely each pair of a syndrome and an answer is, in units of 2^(-32·|E|)
    for ends, flips, q in rows:
        fired, before = sum(1 << d for d in ends), [*likely.items()]
        likely = dict.fromkeys(likely, 0)
        for (s, o), x in before:
            likely[s, o] += x * (unit - q)
            likely[s ^ fired, o ^ flips] = likely.get((s ^ fired, o ^ flips), 0) + x * q
    answers, none = run(LIKELIEST.read_text(encoding="utf-8"), Graph(detectors, observables, rows))
    assert not any(none)
    for s, answer in enumerate(answers):
        best = max(likely.get((s, o), 0) for o in range(1 << observables))
        assert (best - likely.get((s, answer), 0)) << 30 <= len(rows) * unit ** len(rows)


def test_a_probability_for_each_edge():
    model = stim.DetectorErrorModel("error(0.25) D0\nerror(0.001) D0 L0\nerror(1) D0 L1")
    one = decoder(some("return s[0] + g.chance[0]"))
    assert [q for _, _, q in one.graph(model).edges] == [1 << 30, 4294967, (1 << 32) - 1]
    with pytest.raises(LanguageError, match="either weight"):
        decoder(some("return s[0] + g.chance[0] + g.weight[0]"))
    pairs = decoder("decoder D (g : Graph₂, s : Syndrome) ⊨ total ≔ { return s[0] + g.chance[0] }")
    with pytest.raises(ValueError, match="only possible for a Graph"):
        pairs.graph(model)


@pytest.mark.parametrize(("text", "proof"), [(LIGHTEST, "TableText"), (LIKELIEST, "LikeliestText")])
def test_the_proof_in_the_library_is_about_this_text(text, proof):
    one = decoder(text.read_text(encoding="utf-8"))
    v = Fact("bit", (0, Fact("var", (1 << 32,))))
    same = Fact("eq", (v, Fact("old", (v,))))
    always = Fact(
        "all", (1 << 32, Fact("num", (0,)), Fact("size", (Size(name="detectors"),)), same)
    )
    p = decoder_proof.derive(
        one.named,
        frozenset([("var", 0), *([("bit", one.correction)] if one.correction else [])]),
        always=(always,),
    )
    file = text.with_name("lean") / "DecoderProof" / f"{proof}.lean"
    assert decoder_proof.lean(p) in file.read_text(encoding="utf-8")
