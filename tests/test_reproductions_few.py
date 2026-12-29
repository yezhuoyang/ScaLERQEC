"""Both ends of a rate from the cases with two errors at most, for the memory of arXiv:2604.21472 with d = 3."""

import json
import sys
from fractions import Fraction
from itertools import combinations
from pathlib import Path

import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
sys.path.insert(0, str(FOLDER))

from p2604_21472_memory import FEW, code  # noqa: E402

from scalerqec.claims.schemes import few, parts  # noqa: E402
from scalerqec.claims.schemes.whole import whole  # noqa: E402

LABELS = ("Z", 3, 0.002)
CHECKED = {
    ("Z", 3, 0.001): ("7.069139e-4", "1.5625065e-3"),
    ("Z", 3, 0.002): ("2.378744e-3", "7.99954e-3"),
    ("X", 3, 0.001): ("6.556853e-4", "1.822272e-3"),
    ("X", 3, 0.002): ("2.154453e-3", "9.880433e-3"),
}
"""The ends that Lean has checked."""


@pytest.fixture(scope="module")
def published():
    text = (FOLDER / "published" / "2604.21472.json").read_text(encoding="utf-8")
    (item,) = [x for x in json.loads(text)["items"] if x["name"].startswith("Memory")]
    return {(x["basis"], x["d"], x["p"]): x["value"] for x in item["points"]}


@pytest.fixture(scope="module")
def one():
    return FEW[LABELS]


def test_the_ends_are_those_that_lean_has_checked(one):
    assert set(FEW) == set(CHECKED)
    assert (one.low, one.high) == tuple(Fraction(x) for x in CHECKED[LABELS])


@pytest.mark.parametrize("labels", CHECKED)
def test_every_published_number_is_between_its_ends(published, labels):
    low, high = map(float, CHECKED[labels])
    assert low <= published[labels] <= high < 10 * low


def test_the_search_finds_the_lightest_of_all_small_sets(one):
    found = one.pairs
    best = {0: 0}
    for size in (1, 2, 3):
        for some in combinations(found.edges, size):
            weight, flips = sum(w for w, _ in some), 0
            for _, e in some:
                flips ^= e
            best[flips] = min(best.get(flips, weight), weight)
    # four edges weigh more than this, so such a set cannot be lighter
    most = 4 * min(w for w, _ in found.edges) - 1
    light = {v: w for v, w in best.items() if w <= most}
    assert len(light) > 1000
    lightest = few._Lightest(found.table)
    for v in list(light)[:: len(light) // 500]:
        assert lightest(v, most) == light[v]


def test_the_weights_are_those_of_pymatching(one):
    """An error with more than two detectors is several edges, and Stim looks at the whole circuit to say which ones."""
    pymatching = pytest.importorskip("pymatching")
    circuit = one.trial.circuit(noise=one.noise)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    theirs = {}
    for a, b, edge in matching.edges():
        ends = tuple(sorted(d for d in (a, b) if d is not None and d < one.graph.detectors))
        theirs[ends, sum(1 << k for k in edge["fault_ids"])] = edge["weight"]
    mine = {(tuple(at), f): w / one.scale for (at, f, _), w in zip(one.edges, one.fine)}
    assert mine.keys() == theirs.keys()
    assert max(abs(mine[e] - theirs[e]) for e in mine) < 1 / 1000


def test_pymatching_is_one_of_these_decoders(one):
    """Tested with samples: its edges are at most 1/100 heavier than a lightest set. Its weights are rounded, so this is not clear without a look."""
    pymatching = pytest.importorskip("pymatching")
    circuit = one.trial.circuit(noise=one.noise)
    matching = pymatching.Matching.from_detector_error_model(
        circuit.detector_error_model(decompose_errors=True)
    )
    detectors, scale = one.graph.detectors, one.scale
    edges = [(w, sum(1 << d for d in at)) for (at, _, _), w in zip(one.edges, one.fine)]
    weight = {}
    for w, v in edges:
        weight[v] = min(w, weight.get(v, w))
    lightest = few._Lightest(
        [sorted((w, v) for w, v in edges if v >> d & 1) for d in range(detectors)]
    )
    shots = circuit.compile_detector_sampler(seed=7).sample(20_000)
    patterns = {tuple(map(bool, x)): x for x in shots if x.any()}
    assert len(patterns) > 500
    for x in patterns.values():
        flips = sum(1 << d for d in x.nonzero()[0].tolist())
        pairs = matching.decode_to_edges_array(x).tolist()
        mine = sum(weight[sum(1 << d for d in pair if d >= 0)] for pair in pairs)
        # each weight here is rounded to 1/10000
        assert mine - lightest(flips, mine) <= scale / 100 + len(pairs)


def test_the_text_has_all_layers_and_nothing_without_a_proof(one):
    text = whole(one, code(LABELS))
    by = {x.name or "layers": x for x in parts.divided(text, one.name, fine=True)}
    assert {"Code", "Program", "Decoder", "Noise", "Assertion", "Text", "Sum", "Lines"} <= {*by}
    assert "Few.few_sound" in by["Sum"].body
    assert not any(x in text for x in ("sorry", "axiom ", "native_decide"))
