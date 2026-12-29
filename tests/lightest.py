"""How much heavier than a lightest set of edges is what PyMatching takes."""

import math
from itertools import combinations

import numpy as np
import pytest

SIZE = 10**9
"""The unit of the weights"""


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


def heavier(of, matching, patterns):
    """The largest difference for these patterns, where the edges and their weights are those of the theorem. The patterns can have more detectors than the
    theorem. These come last, and no edge may connect them with the others."""
    nx = pytest.importorskip("networkx")
    found, graph = of._errors, nx.Graph()
    weight = {
        ends: round(SIZE * math.log((1 - p) / p))
        for (ends, _), p in zip(found.ends, found.chances, strict=True)
        if ends
    }
    for ends, w in weight.items():
        graph.add_edge(*(ends if len(ends) == 2 else (-1, *ends)), weight=w)
    inside = graph.subgraph(x for x in graph if x >= 0)
    near = dict(nx.all_pairs_dijkstra_path_length(inside))
    out = nx.single_source_dijkstra_path_length(graph, -1)
    n, most = found.detectors, 0
    for pattern in patterns.astype(np.uint8):
        taken = [
            tuple(sorted(d for d in pair if d >= 0))
            for pair in matching.decode_to_edges_array(pattern).tolist()
        ]
        mine = sum(weight[ends] for ends in taken if min(ends) < n)
        fired = [int(d) for d in np.flatnonzero(pattern[:n])]
        most = max(most, mine - _lightest(near, out, fired))
    return most / SIZE
