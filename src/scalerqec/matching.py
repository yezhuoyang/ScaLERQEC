"""The matching graph of a detector error model, with the integer weights that decoders use."""

from __future__ import annotations

import itertools
import math
from collections import defaultdict
from typing import NamedTuple

import pymatching
import stim

from .confidence import DECIBEL


class Unsupported(ValueError):
    """There is no answer for this input. The message says why."""


class Edge(NamedTuple):
    """An edge of a matching graph with the integer weight that the decoder uses."""

    weight: int
    detectors: tuple[int, ...]
    observables: tuple[int, ...]


class Rule(NamedTuple):
    """Of matching in two passes: if the first pass has found the edge number ``cause``, the edge
    number ``edge`` costs at most ``weight`` in the second pass.
    """

    cause: int
    edge: int
    weight: int


TOP_WEIGHT = 2**24 - 1
"""The weight of the heaviest edge, as in PyMatching."""


def nearest(x: float) -> int:
    """Round half away from zero, as in C."""
    whole = math.floor(abs(x))
    return int(math.copysign(whole + (abs(x) - whole >= 0.5), x))


def matching_graph(model: stim.DetectorErrorModel) -> list[Edge]:
    """The integer-weighted graph on which ``pymatching.Matching.from_detector_error_model(model)``
    finds a perfect matching of minimum weight (PyMatching 2.3, ``enable_correlations=False``).

    PyMatching merges parallel edges, keeps the observables of the first one, and rounds the weights
    to 24 bits. Components with no or more than two detectors are dropped, and so are errors that
    flip one detector twice. The edges are derived here by these rules, because PyMatching does not
    tell its integers, and then compared with the edges that it reports.

    Raises:
        Unsupported: if there is no such graph, or if the installed PyMatching works on another one.
    """
    return _derive(model)[0]


def correlated_graph(model: stim.DetectorErrorModel) -> tuple[list[Edge], list[Rule]]:
    """The graph and the rules with which PyMatching matches in two passes
    (``enable_correlations=True``, PyMatching 2.4), as integers.

    The first pass uses the weights of the graph. An error with several parts, such as a Y error,
    has an edge for each part. If the first pass has found one of them, the second pass takes the
    other one for more likely: its weight is that of the probability of both, divided by the
    probability of the first one, if this is less than its own weight.

    PyMatching does not tell the rules. That these are the right ones is tested: the answers are
    those of PyMatching.

    Raises:
        Unsupported: as :func:`matching_graph`, and if a part of an error is no edge.
    """
    return _derive(model, two_passes=True)[:2]


def gap_in_units(model: stim.DetectorErrorModel, gap: float) -> int:
    """A gap in dB in the integer units of the weights of :func:`matching_graph`, rounded up. The
    weights of two corrections differ by a whole number of units, so the difference is below
    ``gap`` if and only if it is below this number.
    """
    return math.ceil(gap / DECIBEL * _derive(model)[2])


def _derive(
    model: stim.DetectorErrorModel, two_passes: bool = False
) -> tuple[list[Edge], list[Rule], float]:
    """The graph and the rules of :func:`correlated_graph`, or no rules for one pass, and how many
    units of the weights are 1 in ``log((1 - p) / p)``.
    """

    def merge(a: float, b: float) -> float:
        s = math.copysign(1, a) * math.copysign(1, b) * min(abs(a), abs(b))
        return s + math.log(1 + math.exp(-abs(a + b))) - math.log(1 + math.exp(-abs(a - b)))

    graph: dict[tuple[int, ...], list] = {}
    # the probability that an odd number of errors with both parts happen
    joint: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = defaultdict(float)
    for ins in stim.DetectorErrorModel(str(model)).flattened():
        if ins.type != "error" or ins.args_copy()[0] <= 0:
            continue
        p = ins.args_copy()[0]
        if p >= 1:
            raise Unsupported("an error with probability one")
        w = math.log((1 - p) / p)
        dets: list[int] = []
        obs: list[int] = []
        parts: list[tuple[int, ...]] = []
        for t in [*ins.targets_copy(), stim.target_separator()]:
            if t.is_relative_detector_id():
                dets.append(t.val)
            elif t.is_logical_observable_id():
                obs.append(t.val)
            else:
                parts.append(tuple(sorted(dets)))
                if len(dets) in (1, 2):
                    key = parts[-1]
                    if key in graph:
                        graph[key][0] = merge(w, graph[key][0])
                    else:
                        graph[key] = [w, tuple(sorted(o for o in set(obs) if obs.count(o) % 2))]
                dets, obs = [], []
        if two_passes:
            for pair in [(a, a) for a in parts] + list(itertools.permutations(parts, 2)):
                joint[pair] += p - 2 * p * joint[pair]
    implied = {
        (a, b): math.log(1 / min(0.5, q / joint[a, a]) - 1) for (a, b), q in joint.items() if a != b
    }
    if not all(len(set(a)) == len(a) in (1, 2) for a, _ in joint):
        raise Unsupported("an error with a part that is no edge, for matching in two passes")
    weights = [w for w, _ in graph.values()] + list(implied.values())
    whole = all(float(w).is_integer() for w in weights)
    scale = 1.0 if whole else TOP_WEIGHT / max(map(abs, weights))
    edges = [Edge(nearest(w * scale), d, o) for d, (w, o) in graph.items() if len(set(d)) == len(d)]
    if not edges:
        raise Unsupported("a detector error model without graph-like errors")
    if min(e.weight for e in edges) <= 0:
        raise Unsupported(
            "errors with probability one half or more, whose edges have no positive weight"
        )
    if not _same_as_pymatching(edges, scale, model):
        raise Unsupported(
            f"PyMatching {pymatching.__version__} works on another graph than the one derived for version 2.3"
        )
    number = {e.detectors: i for i, e in enumerate(edges)}
    rules = [Rule(number[a], number[b], nearest(w * scale)) for (a, b), w in implied.items()]
    return edges, sorted(r for r in rules if r.weight < edges[r.edge].weight), scale


def _same_as_pymatching(edges: list[Edge], scale: float, model: stim.DetectorErrorModel) -> bool:
    """Whether PyMatching reports these edges, with the same observables and, up to rounding, the
    same weights.
    """
    theirs = pymatching.Matching.from_detector_error_model(model)
    reported = {}
    for a, b, data in theirs.edges():
        ends = tuple(sorted(x for x in (a, b) if x is not None and x not in theirs.boundary))
        if a != b:
            reported[ends] = float(data["weight"]) * scale, tuple(sorted(data["fault_ids"]))
    ours = {e.detectors: e for e in edges}
    return reported.keys() == ours.keys() and all(
        observables == ours[k].observables and abs(weight - ours[k].weight) <= 0.5 + 1e-6
        for k, (weight, observables) in reported.items()
    )
