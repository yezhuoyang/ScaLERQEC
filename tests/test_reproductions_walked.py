"""Both ends of a rate from tables about chains of errors, for patches where a sum over all patterns of detectors is not possible."""

import dataclasses
import math
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

FOLDER = Path(__file__).parents[1] / "reproductions"
if not FOLDER.exists():
    pytest.skip("the folder reproductions is not part of the package", allow_module_level=True)
pytest.importorskip("numba")
sys.path.insert(0, str(FOLDER))

from p2307_10147 import THEOREMS, code  # noqa: E402

from scalerqec.claims.schemes import parts  # noqa: E402
from scalerqec.claims.schemes.walked import Walked  # noqa: E402
from scalerqec.claims.schemes.whole import whole  # noqa: E402

LABELS = ("X", 3, 3)
SMALL = THEOREMS[LABELS]
"""The smallest patch. Its ends are known from the sum over all patterns, so both ways can be compared."""
FIELDS = {x.name: getattr(SMALL, x.name) for x in dataclasses.fields(SMALL) if x.init}


@pytest.fixture(scope="module")
def walked():
    return Walked(**FIELDS, ends=("0.000226460746", "0.000383"))


def test_the_ends_are_around_those_of_the_sum(walked):
    assert walked.low <= SMALL.low <= SMALL.high <= walked.high < 2 * walked.low


def test_the_assertion_is_the_same_but_for_its_ends(walked):
    lines = [x.spec.splitlines() for x in (walked, SMALL)]
    apart = [(x, y) for x, y in zip(*lines, strict=True) if x != y]
    assert len(apart) == 1 and all("≤ ℙ[ c ≠ L ] ≤" in x for x in apart[0])
    assert walked.tolerance == SMALL.tolerance


def test_the_text_has_the_files_of_both_tables_behind_it(walked):
    text = whole(walked, code(LABELS))
    by = {x.name or "layers": x for x in parts.divided(text, walked.name, fine=True)}
    assert {"Above", "WalksProof", "Sum", "Lines", "layers"} <= {*by}
    assert {"Above", "WalksProof"} <= {*by["Sum"].needs}
    assert [x for x, _ in by["Above"].reads] == ["certificate.txt", "circuit.stim"]
    # the link between the circuit of a table and the program is Lean's own comparison of what their errors flip
    assert by["Sum"].body.count("LerProof.sameLaw") == 2
    # no part says something without a proof
    assert not any(x in text for x in ("sorry", "axiom ", "native_decide"))


def test_a_larger_patch_has_the_quicker_checks_of_the_weights():
    larger = THEOREMS["X", 5, 3]
    assert larger.large and not SMALL.large
    for text, quick in ((larger.lean, True), (SMALL.lean, False)):
        for word in ("import LogicalQ.WeighsFast", "Weighs.sharp_of", "Weighs.fits_of"):
            assert (word in text) == quick


@pytest.mark.parametrize("ends", [("0.00022", "0.000383"), ("0.000226460746", "0.0003")])
def test_ends_that_the_search_does_not_find_are_refused(ends):
    with pytest.raises(ValueError, match="the search has the"):
        _ = Walked(**FIELDS, ends=ends).files


def _lightest(near, out, fired):
    """How much a lightest set of edges weighs that flips these detectors, from the distances to each other and to the boundary."""
    nx = pytest.importorskip("networkx")
    pairs = nx.Graph()
    pairs.add_edges_from(((("end", a), ("end", b)) for a, b in combinations(fired, 2)), weight=0)
    pairs.add_weighted_edges_from((a, ("end", a), out[a]) for a in fired)
    pairs.add_weighted_edges_from(
        (a, b, near[a][b]) for a, b in combinations(fired, 2) if b in near[a]
    )
    chosen = nx.min_weight_matching(pairs)
    assert len(chosen) == len(fired)
    return sum(pairs.edges[pair]["weight"] for pair in chosen)


@pytest.mark.parametrize("labels", [x for x in THEOREMS if x[1:] != (3, 3)])
def test_pymatching_is_close_to_a_lightest_set_for_samples_of_patterns(labels):
    """The larger patches have too many patterns to look at each. Half of these have every detector with 1/2, the others only few."""
    pymatching, nx = pytest.importorskip("pymatching"), pytest.importorskip("networkx")
    of, size = THEOREMS[labels], 10**9
    found, graph = of._errors, nx.Graph()
    weight = {
        ends: round(size * math.log((1 - p) / p))
        for (ends, _), p in zip(found.ends, found.chances, strict=True)
        if ends
    }
    for ends, w in weight.items():
        graph.add_edge(*(ends if len(ends) == 2 else (-1, *ends)), weight=w)
    inside = graph.subgraph(x for x in graph if x >= 0)
    near = dict(nx.all_pairs_dijkstra_path_length(inside))
    out = nx.single_source_dijkstra_path_length(graph, -1)
    circuit = of.trial.circuit(noise=of.noise)
    matching = pymatching.Matching(circuit.detector_error_model(decompose_errors=True))
    chance = np.random.default_rng(1).random
    n = found.detectors
    patterns = np.concatenate([chance((30, n)) < 1 / 2, chance((200, n)) < 3 / n])
    heavier = 0
    for pattern in patterns.astype(np.uint8):
        taken = matching.decode_to_edges_array(pattern).tolist()
        mine = sum(weight[tuple(sorted(d for d in pair if d >= 0))] for pair in taken)
        heavier = max(
            heavier, mine - _lightest(near, out, [int(d) for d in np.flatnonzero(pattern)])
        )
    assert 0 <= heavier <= of.delta * size
