"""How sure matching is of its answer: the complementary gap."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import stim
from numpy.typing import NDArray
from pymatching import Matching

# of a difference of 1 between the natural logarithms of two probabilities
DECIBEL = 10 / np.log(10)
MOST = 64  # matchings for one syndrome

# a detector, another one or None for the boundary, the observables that it flips as the bits of a
# number, and its weight
Edge = tuple[int, "int | None", int, float]


class Gap:
    """For every syndrome, how much worse the best explanation with another logical outcome is than
    the best explanation of all, in dB: 10 dB means that it is 10 times less likely.

    An explanation is a set of errors, and errors are the edges of a matching graph: between the two
    detectors that they flip, or between one detector and the boundary. Every detector gets a label,
    a set of observables, such that every edge between two detectors flips what their labels do not
    have in common. Then the logical outcome depends only on which sides of the boundary an
    explanation uses, and for how many times: a side is formed by the edges that flip the same
    observables apart from the label of their detector. The first side stays the boundary, and every
    other one becomes a node of the graph that can be told to be used an even or an odd number of
    times. So matching finds the best explanation for each of these cases.

    This is the complementary gap of Gidney et al. (arXiv:2312.04522), for any number of
    observables.
    """

    def __init__(self, edges: Iterable[Edge], detectors: int, observables: int):
        inner: dict[int, list[tuple[int, int, float]]] = defaultdict(list)
        outer: dict[int, list[tuple[int, float]]] = defaultdict(list)
        for a, b, flips, weight in edges:
            if b is None:
                outer[a].append((flips, weight))
            else:
                inner[a].append((b, flips, weight))
                inner[b].append((a, flips, weight))
        self.observables = observables
        # PyMatching merges such edges, although their outcomes differ, and may predict the wrong
        # one
        self.crossed = any(len(some) > 1 for some in outer.values())
        # detectors, their labels, the sides that are nodes
        self._parts: list[
            tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64], Matching | None]
        ] = []
        labels: dict[int, int] = {}
        for first in range(detectors):
            if first in labels:
                continue
            labels[first], nodes = 0, [first]
            for a in nodes:  # the list grows: all that is connected
                for b, flips, _ in inner[a]:
                    if b not in labels:
                        labels[b] = labels[a] ^ flips
                        nodes.append(b)
                    elif labels[b] != labels[a] ^ flips:
                        raise ValueError(
                            "the gap between the logical outcomes is known only if they differ at "
                            "the boundary of the matching graph. Here errors that no detector "
                            "sees change them without the boundary, as on a torus"
                        )
            sides = sorted({labels[a] ^ flips for a in nodes for flips, _ in outer[a]}) or [0]
            relative, mine = (
                _bits([label ^ sides[0] for label in some], observables)
                for some in (sides[1:], [labels[a] for a in nodes])
            )
            if len(sides) == 1:  # all explanations have the same outcome
                if mine.any():
                    self._parts.append((np.array(nodes), mine, relative, None))
                continue
            if 2 ** (len(sides) - 1) > MOST:
                raise ValueError(
                    f"the boundary of the matching graph has {len(sides)} sides with different "
                    f"logical outcomes, and the gap would need {2 ** (len(sides) - 1)} matchings "
                    "for every shot"
                )
            place = {a: i for i, a in enumerate(nodes)}
            matching = Matching()
            for a in nodes:
                for b, _, weight in inner[a]:
                    if a < b:
                        matching.add_edge(place[a], place[b], weight=weight)
                for flips, weight in outer[a]:
                    if side := sides.index(labels[a] ^ flips):
                        matching.add_edge(place[a], len(nodes) + side - 1, weight=weight)
                    else:
                        matching.add_boundary_edge(place[a], weight=weight)
            self._parts.append((np.array(nodes), mine, relative, matching))

    @classmethod
    def of_model(cls, model: stim.DetectorErrorModel) -> Gap:
        """For the graph that PyMatching makes of an error model: equal parts of errors count as one
        error.
        """
        chances: dict[tuple[int, int | None, int], float] = defaultdict(float)
        for error in model.flattened():
            if error.type != "error" or not (p := error.args_copy()[0]):
                continue
            for part in error.target_groups():
                ends = sorted(t.val for t in part if t.is_relative_detector_id())
                if ends:  # matching ignores the others
                    key = (
                        ends[0],
                        ends[1] if len(ends) == 2 else None,
                        sum(1 << t.val for t in part if t.is_logical_observable_id()),
                    )
                    chances[key] += p - 2 * p * chances[key]
        return cls(
            ((*key, np.log((1 - p) / p)) for key, p in chances.items()),
            model.num_detectors,
            model.num_observables,
        )

    @classmethod
    def of_matching(cls, matching: Matching) -> Gap:
        """For a graph of the user.

        Its weights should be log((1 - p) / p) for an error of probability p.
        """
        outside = {None, *matching.boundary}
        edges = []
        for a, b, edge in matching.edges():
            a, b = (b, None) if a in outside else (a, None) if b in outside else (a, b)
            if a not in outside:
                edges.append((a, b, sum(1 << k for k in edge["fault_ids"]), edge["weight"]))
        return cls(edges, matching.num_detectors, matching.num_fault_ids)

    def __call__(self, det: NDArray[np.uint8]) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
        """The gap for every bit-packed syndrome, and the outcome of the best explanation: one bool
        for every observable.
        """
        gap, outcome = np.full(len(det), np.inf), np.zeros((len(det), self.observables), bool)
        for nodes, labels, sides, matching in self._parts:
            packed = np.packbits(det[:, nodes >> 3] >> (nodes & 7) & 1, axis=1)
            rows, back = np.unique(packed, axis=0, return_inverse=True)
            events, back = np.unpackbits(rows, axis=1, count=len(nodes)), back.reshape(-1)
            outcome ^= (events.astype(np.int64) @ labels % 2).astype(bool)[back]
            if matching is None:
                continue
            best: dict[bytes, NDArray[np.float64]] = {}  # the least weight for every outcome
            for case in range(2 ** len(sides)):
                odd = (case >> np.arange(len(sides)) & 1).astype(np.uint8)
                weight = matching.decode_batch(
                    np.hstack([events, np.tile(odd, (len(events), 1))]), return_weights=True
                )[1]
                flips = (odd @ sides % 2).astype(bool).tobytes()
                best[flips] = np.minimum(best.get(flips, np.inf), weight)
            weights, outcomes = (
                np.array([*best.values()]),
                np.array([np.frombuffer(flips, bool) for flips in best]),
            )
            order = np.sort(weights, axis=0)
            gap = np.minimum(gap, (DECIBEL * (order[1] - order[0]))[back])
            outcome ^= outcomes[weights.argmin(axis=0)][back]
        return gap, outcome


def _bits(numbers: list[int], size: int) -> NDArray[np.int64]:
    """One row for every number, with its lowest bits."""
    return np.array(
        [[number >> k & 1 for k in range(size)] for number in numbers], np.int64
    ).reshape(len(numbers), size)
