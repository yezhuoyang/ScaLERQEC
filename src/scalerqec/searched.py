"""Decoding on hypergraphs with a proof for each answer.

:class:`scalerqec.certified.CertifiedMatching` works on graphs whose edges have at most two
detectors. Here an edge may have any number of them, as in quantum LDPC codes. A decoder proposes a
correction, and a search lists why there is no lighter one: questions whether the explanation
contains some edge, and at the end of each branch payments of the detectors that are still violated.
A program in RV32IM machine code checks both. It is proved in ``lean/DecoderProof/SearchChecker.lean``.
"""

from __future__ import annotations

from functools import cached_property, partial

import numpy as np
import stim

from . import _engine
from .certified import MOST, Refused, _fired, _OnProcessor, machine_code
from .hypergraph import Hypergraph, Proposer, _chunk
from .matching import Unsupported


class CertifiedHypergraph(_OnProcessor):
    """Decoding with the fewest errors, with a proof for each answer.

    Every answer belongs to a correction that has the fewest errors, and this is proved for each
    shot. Errors with the same effect count as one. If several corrections have the fewest errors,
    the default is to take the most likely one, and no proof says so. The logical error rate is
    close to that of a most likely correction then.

    Attributes:
        graph: The hypergraph. The proof of an answer is about its weights.
    """

    name = "certified search"
    _ours = "search"
    longest: int = 1 << 22
    """The largest number of words of a proposal."""

    def __init__(
        self,
        model: stim.DetectorErrorModel,
        propose: Proposer | None = None,
        *,
        steps: float | None = None,
    ):
        """Prepare the decoder for a detector error model.

        Args:
            model: Every error may flip any number of detectors.
            propose: A decoder of your own. It gets rows of detection events and returns rows of
                edges of :attr:`graph`, with a one for each edge of the correction. An answer that
                is too heavy is replaced.
            steps: By default all edges have the weight 1. With a number, the weight of an edge is
                ``steps`` times ``log((1 - p) / p)``, rounded, and the proof is about these weights.

        Raises:
            Unsupported: if the model has more than 32 observables.
        """
        self._made = model, propose, steps
        self.graph = Hypergraph.from_model(model, steps)
        self.num_detectors, self.num_observables = self.graph.detectors, self.graph.observables
        if self.num_observables > MOST:
            raise Unsupported(
                f"the proved program knows at most {MOST} observables, not {self.num_observables}"
            )
        self._propose = propose or self._likely
        self.code = machine_code("Search")
        self._processor = _engine.Processor(self.code)
        self._tables = self._image()

    @property
    def fewest(self) -> bool:
        """Whether all edges have the weight 1."""
        return self._made[2] is None

    def __reduce__(self) -> tuple:
        model, propose, steps = self._made
        return partial(type(self), steps=steps), (model, propose)

    @cached_property
    def _weighted(self) -> Hypergraph:
        """The same edges with weights that follow their probabilities."""
        return Hypergraph.from_model(self._made[0], 16)

    def _likely(self, syndromes: np.ndarray) -> np.ndarray:
        """The most likely corrections, which nearly always have the fewest errors."""
        return self._weighted.lightest_batch(syndromes, ties=False).corrections

    @cached_property
    def _refined(self) -> Hypergraph:
        """The weights of the graph, and smaller ones that only decide between equal corrections."""
        more = [w for w, _, _ in self._weighted.edges]
        unit = sum(more) + 1
        edges = [(unit * w + r, d, o) for r, (w, d, o) in zip(more, self.graph.edges)]
        return Hypergraph(edges, self.num_detectors, self.num_observables)

    def _image(self) -> np.ndarray:
        """The memory before the syndrome: ``Searched.image`` in ``Searched.lean``, part by part."""
        n, m, scale = self.num_detectors, len(self.graph.edges), self.graph.scale
        ends = [d for _, d, _ in self.graph.edges]
        near: list[list[int]] = [[] for _ in range(n)]
        for i, detectors in enumerate(ends):
            for d in detectors:
                near[d].append(i)
        size = sum(map(len, ends))
        weight = [scale * w for w, _, _ in self.graph.edges]
        if max(weight, default=0) >= 2**32 - 1:
            raise Unsupported("the weights of the edges are too large for the proved program")
        lists = 17 + n + 3 * m
        limit = lists + 2 * size
        stack = limit + 2 * m + n
        head = [n, m, scale - 1, 15, 16 + m, 17 + m + n, 17 + 2 * m + n]
        head += [limit, limit + m, limit + 2 * m, stack, stack + 3 * m]
        return np.array(
            [
                *(
                    *head,
                    2**32 - 1,
                    0,
                    0,
                ),  # the turns of all loops in two words, the size of the memory
                *np.cumsum([lists, *map(len, ends)]).tolist(),
                *np.cumsum([lists + size, *map(len, near)]).tolist(),
                *weight,
                *(sum(1 << k for k in flips) for _, _, flips in self.graph.edges),
                *(d for row in ends for d in row),
                *(i for row in near for i in row),
                *weight,
                *weight,
            ],
            dtype=np.uint32,
        )

    def propose(self, syndromes: np.ndarray) -> list[np.ndarray]:
        """For each row of detection events the words that the program checks. There are none if no
        errors explain the row, or if the search needs too much room.
        """
        words = [
            self.graph.proof(row, edges, self.longest)
            for row, edges in zip(syndromes, self._propose(syndromes), strict=True)
        ]
        # corrections that are too heavy, or that explain another syndrome
        heavy = np.array([k for k, found in enumerate(words) if not len(found)], dtype=np.int64)
        if len(heavy):
            best = self._refined.lightest_batch(syndromes[heavy], ties=False)
            for k, edges, weight in zip(heavy, best.corrections, best.weight):
                if weight >= 0:
                    words[k] = self.graph.proof(syndromes[k], edges, self.longest)
        return words

    def _start(self, syndrome: np.ndarray, words: np.ndarray) -> np.ndarray:
        stack = np.zeros(3 * len(self.graph.edges), dtype=np.uint32)
        memory = np.concatenate(
            [self._tables, syndrome, stack, words], dtype=np.uint32, casting="unsafe"
        )
        memory[14] = len(memory)
        return memory

    def _run(self, det: np.ndarray, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        # equal syndromes have equal answers
        rows, back = np.unique(det, axis=0, return_inverse=True)
        back = back.reshape(-1)
        bits = np.unpackbits(rows, axis=1, count=self.num_detectors, bitorder="little")
        answers, verdict, steps = (
            np.zeros(len(rows), "<u4"),
            np.ones(len(rows), np.uint8),
            np.zeros(len(rows), np.uint64),
        )
        size = _chunk(self.graph)
        for first in range(0, len(rows), size):
            some = bits[first : first + size]
            for k, (row, words) in enumerate(zip(some, self.propose(some)), first):
                end, registers, _, steps[k] = self._processor.run(self._start(row, words))
                verdict[k] = 2 if end != "stopped" else 1 - registers[1]
                answers[k] = registers[24] if verdict[k] == 0 else 0
        out = answers.view(np.uint8).reshape(-1, 4)[:, : (self.num_observables + 7) // 8]
        return out[back], verdict[back], steps[back]

    def _memory(self, det: np.ndarray) -> list[int]:
        bits = np.unpackbits(det, count=self.num_detectors, bitorder="little")
        return self._start(bits, self.propose(bits[None])[0]).tolist()

    def _refused(self, det: np.ndarray, shot: int) -> Exception:
        bits = np.unpackbits(det, count=self.num_detectors, bitorder="little")[None]
        if not self.graph.possible(bits)[0]:
            return ValueError(f"no errors of the model explain the detectors of shot {shot}")
        return Refused(
            f"there is no proof for shot {shot} that the proved program accepts, so there is no "
            f"answer. A proof may have at most {self.longest} words. The detectors that fired are "
            f"{' '.join(map(str, _fired(det)))}"
        )
