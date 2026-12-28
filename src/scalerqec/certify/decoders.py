"""Decoders, and the contract that the theorems about matching ask of them.

A decoder keeps the *matching contract* with the tolerance ``k`` if its answer always belongs to a
correction whose weight is at most the minimum plus ``k``. Weights are the integers that PyMatching
uses. Ties may be broken in any way.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable
from typing import Any

import networkx
import numpy as np
import pymatching
import stim
from scipy.sparse import csr_array
from scipy.sparse.csgraph import dijkstra

from .. import decoding
from ..certified import CertifiedMatching
from ..sampling import unpack
from .chain import Strip, find_strip
from .lightest import PROPOSERS, Conformance, Hypergraph
from .model import Unsupported, matching_graph

NAMES = ("matching", "matching on one basis", "pymatching", "correlated", "bposd", "relay-bp")

Predictor = Callable[[np.ndarray], np.ndarray]
"""Maps detection events, one row per shot, to flips of the observables, one row per shot."""


def _from_package(model: stim.DetectorErrorModel, decoder: Any) -> Predictor:
    """A decoder that :class:`scalerqec.Decoder` knows: a name, one of sinter, or an object."""
    try:
        inner = decoding.Decoder(model, decoder)
    except ValueError as e:
        raise Unsupported(str(e)) from e
    return lambda x: unpack(inner(np.packbits(x, axis=1, bitorder="little")), model.num_observables)


def _from_pymatching(model: stim.DetectorErrorModel) -> Predictor:
    try:
        matching = pymatching.Matching.from_detector_error_model(model)
    except ValueError as e:
        raise Unsupported(f"PyMatching does not accept the error model: {e}") from e
    matching.ensure_num_fault_ids(model.num_observables)
    return matching.decode_batch


def _on_one_basis(model: stim.DetectorErrorModel) -> Predictor:
    """The decoder ``matching``, which never sees a detector outside the part of the graph that the
    observable crosses.
    """
    keep = find_strip(matching_graph(model)).detectors
    decode = CertifiedMatching(model).decode_batch

    def predict(x: np.ndarray) -> np.ndarray:
        given = np.zeros_like(x)
        given[:, keep] = x[:, keep]
        return decode(given)

    return predict


def _from_proposer(name: str, model: stim.DetectorErrorModel) -> Predictor:
    graph = Hypergraph.from_model(model)
    propose = PROPOSERS[name](graph)
    return lambda x: graph.outcomes(propose(x))[1]


def compile_decoder(decoder: Any, model: stim.DetectorErrorModel) -> Predictor:
    """Prepare a decoder for a detector error model.

    The result gives the decoder a copy of the syndromes, and checks that it answers with one bit
    for each shot and observable.

    Args:
        decoder: ``"matching"``, which is :func:`scalerqec.decoders.matching`, or ``"matching on one
            basis"``, the same decoder, which is given only the checks that see the observable. And
            everything that :class:`scalerqec.Decoder` takes: ``"pymatching"``, ``"correlated"``,
            ``"bposd"``, a decoder of sinter, an object with ``decode_batch``, or a function that
            builds one from the model. The function can also return a predictor. And
            ``"relay-bp"``, from the package of this name.
        model: The error model that the decoder is made for.

    Raises:
        Unsupported: if the decoder does not accept the model.
        ValueError: if there is no decoder with this name.
        TypeError: if it is no decoder.
    """
    if isinstance(decoder, str) and decoder not in NAMES:
        hint = "" if decoder != "lightest" else "; 'lightest' is for the cluster route"
        raise ValueError(
            f"unknown decoder {decoder!r}: the names are {', '.join(map(repr, NAMES))}{hint}"
        )
    if decoder is None:
        raise TypeError("a decoder is a name, a decoder of sinter or a function, not None")
    if isinstance(decoder, str) and decoder == "pymatching":
        predict = _from_pymatching(model)  # on the graph of the theorems, without another split
    elif isinstance(decoder, str) and decoder == "matching":
        predict = CertifiedMatching(model).decode_batch
    elif isinstance(decoder, str) and decoder == "matching on one basis":
        predict = _on_one_basis(model)
    elif isinstance(decoder, str) and decoder == "relay-bp":
        predict = _from_proposer(decoder, model)
    elif callable(decoder) and not isinstance(decoder, type) and not _ready(decoder):
        built = decoder(model)
        predict = built if callable(built) and not _ready(built) else _from_package(model, built)
    else:
        predict = _from_package(model, decoder)
    count = model.num_observables

    def checked(x: np.ndarray) -> np.ndarray:
        out = np.asarray(predict(np.array(x, dtype=np.uint8)))
        if out.size != len(x) * count:
            raise ValueError(
                f"the decoder answered with the shape {out.shape} for {len(x)} shots and {count} "
                "observables"
            )
        if not np.isin(out, (0, 1)).all():
            raise ValueError("the decoder answered with something else than the bits 0 and 1")
        return out.reshape(len(x), count).astype(np.uint8)

    return checked


def _ready(decoder: Any) -> bool:
    """Whether it is a decoder and no function that builds one."""
    return hasattr(decoder, "decode_batch") or hasattr(decoder, "compile_decoder_for_dem")


def matchable(model: stim.DetectorErrorModel, syndromes: np.ndarray) -> np.ndarray:
    """For which syndromes PyMatching finds a perfect matching. Rows are syndromes on all detectors.

    A component of its graph that has no boundary can only match an even number of detection events.
    """
    boundary = model.num_detectors
    parent = list(range(boundary + 1))

    def root(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for ins in model.flattened():
        if ins.type == "error" and ins.args_copy()[0] > 0:
            for part in ins.target_groups():
                ends = [t.val for t in part if t.is_relative_detector_id()]
                if len(ends) in (1, 2):
                    parent[root(ends[0])] = root(ends[1] if len(ends) == 2 else boundary)
    roots = np.array([root(a) for a in range(boundary)], dtype=np.int64)
    good = np.ones(len(syndromes), dtype=bool)
    for r in set(roots.tolist()) - {root(boundary)}:
        good &= syndromes[:, roots == r].sum(1) % 2 == 0
    return good


class ClassWeights:
    """For a syndrome, the weights of the lightest corrections without and with a flip of the
    observable.
    """

    def __init__(self, strip: Strip):
        self.strip = strip
        self.side = np.array(strip.side, dtype=np.uint8)
        self.matching = pymatching.Matching()
        lightest: dict[tuple[int, int], int] = {}
        for u, v, w in strip.links:
            lightest[u, v] = min(w, lightest.get((u, v), w))
        for (u, v), w in lightest.items():
            if v == strip.far:
                self.matching.add_boundary_edge(u, weight=w)
            else:  # the near boundary is an ordinary node here
                self.matching.add_edge(u, min(v, strip.n), weight=w)

    def __call__(self, syndromes: np.ndarray) -> np.ndarray:
        """``syndromes``: one row per shot, for all detectors. Returns one row ``(without, with)``
        per shot.
        """
        s = np.array(np.asarray(syndromes)[:, self.strip.detectors], dtype=np.uint8)
        out = np.zeros((len(s), 2), dtype=np.int64)
        turned = (s.astype(np.int64) @ self.side) % 2
        for near in (0, 1):
            full = np.c_[s, np.full(len(s), near, dtype=np.uint8)]
            weights = self.matching.decode_batch(full, return_weights=True)[1]
            out[np.arange(len(s)), turned ^ near] = np.rint(weights).astype(np.int64)
        return out


class OtherWeights:
    """The same weights as from :class:`ClassWeights`, but without PyMatching: shortest paths, and
    the matching algorithm of networkx. This is slower. It is what decoders are tested with, since
    PyMatching is one of them.
    """

    def __init__(self, strip: Strip):
        self.strip = strip
        self.side = np.array(strip.side, dtype=np.uint8)
        lightest: dict[tuple[int, int], int] = {}
        for u, v, w in strip.links:
            lightest[u, v] = lightest[v, u] = min(w, lightest.get((u, v), w))
        rows, columns = zip(*lightest)
        graph = csr_array(
            (np.array(list(lightest.values()), dtype=float), (rows, columns)),
            (strip.n + 2, strip.n + 2),
        )
        self.distance = np.rint(dijkstra(graph)).astype(np.int64).tolist()

    def _least(self, nodes: list[int]) -> int:
        """Weight of the lightest set of edges that ends exactly in ``nodes``, and in the far
        boundary if necessary.
        """
        if len(nodes) % 2:
            nodes = [*nodes, self.strip.far]
        distance = self.distance
        pairs = [(a, b, distance[a][b]) for a, b in itertools.combinations(nodes, 2)]
        if len(pairs) < 2:
            return sum(w for _, _, w in pairs)
        graph = networkx.Graph()
        graph.add_weighted_edges_from(pairs)
        return sum(distance[a][b] for a, b in networkx.min_weight_matching(graph))

    def __call__(self, syndromes: np.ndarray) -> np.ndarray:
        """The same rows ``(without, with)`` as from :class:`ClassWeights`."""
        s = np.array(np.asarray(syndromes)[:, self.strip.detectors], dtype=np.uint8)
        turned = (s.astype(np.int64) @ self.side) % 2
        rows, place = np.unique(s, axis=0, return_inverse=True)
        found = np.zeros((len(rows), 2), dtype=np.int64)
        for k, row in enumerate(rows):
            nodes = np.nonzero(row)[0].tolist()
            found[k] = self._least(nodes), self._least([*nodes, self.strip.near])
        out = found[place.reshape(-1)]
        return np.where(turned[:, None] == 1, out[:, ::-1], out)


def _one_column(answers: np.ndarray, shots: int) -> np.ndarray:
    answers = np.asarray(answers)
    if answers.size != shots:
        raise ValueError(
            f"the contract is about one observable, but the answers have the shape {answers.shape}"
        )
    return answers.reshape(shots).astype(np.int64)


def conformance(weights: np.ndarray, answers: np.ndarray, tolerance: int = 0) -> Conformance:
    """Compare a decoder's answers for one observable with the weights of both classes."""
    answers = _one_column(answers, len(weights))
    excess = weights[np.arange(len(weights)), answers] - weights.min(1)
    return Conformance(
        len(weights), int((excess > tolerance).sum()), int(excess.max(initial=0)), tolerance
    )


def guarded(predict: Predictor, strip: Strip, tolerance: int = 0) -> Predictor:
    """Make a decoder keep the contract: an answer outside the tolerance is replaced by the one of
    minimum weight.

    The minimum weights come from PyMatching. `guarded` in Lean needs a packing of cuts for each
    answer instead.
    """
    weigh = ClassWeights(strip)

    def wrapped(x: np.ndarray) -> np.ndarray:
        weights = weigh(x)
        answers = _one_column(predict(np.array(x)), len(x))
        bad = weights[np.arange(len(x)), answers] > weights.min(1) + tolerance
        return np.where(bad, weights.argmin(1), answers).astype(np.uint8)[:, None]

    return wrapped
