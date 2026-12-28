"""Checks promises while a decoder runs: for decoders that nobody can prove, such as PyMatching.

What is checked is the answer, which says only what happens to the observables, and not the
correction behind it:

* ``∃ C, ∂C = s ∧ c = L(C)``: some set of errors flips these detectors and these observables. If an undetected
  error can flip each observable, as in most codes, then this is true for every ``c`` and every syndrome that
  can occur. It says more for circuits with detectors that belong together.
* The same with ``weight(C) ≤ weight(T)``, or with ``+ k dB``: some set of errors with this effect weighs at most ``k``
  dB more than the lightest one for the detectors. A proved program finds the lightest one. Only if its answer is
  another one, a search has to show that both have the same weight, or that they do not.
* ``∀ T, φ: { s = ∂T } ↦ { c = L(T) }``: every set of edges that satisfies the condition is tried once, when
  the decoder is made for a circuit. If there are too many, a warning says that this was not done.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import cached_property
from typing import TYPE_CHECKING, Any

import numpy as np
import stim

from .language.shown import listed
from .matching import Edge, Unsupported, gap_in_units
from .promises import AFTER, BEFORE, Promise

if TYPE_CHECKING:
    from .decoder_language import Graph
    from .hypergraph import Hypergraph

Run = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
"""Packed syndromes in, packed predictions out, and which of them have no answer."""


class PromiseBroken(RuntimeError):
    """A decoder promises ``c = L(T)`` for some set ``T`` of errors, and returns something else. The message names both."""


Sums = tuple[int, int, int]
"""What a set of edges flips, detectors and observables, and the set itself, all as bits."""


def sums(errors: Sequence[tuple[int, int]], most: int) -> Iterator[Sums]:
    """What each set of at most ``most`` errors flips, in the order of ``Tabled.sums`` in Lean, and
    the set as bits.
    """
    if not errors or not most:
        yield 0, 0, 0
        return
    (detectors, flips), rest = errors[0], errors[1:]
    for d, f, s in sums(rest, most):
        yield d, f, s << 1
    for d, f, s in sums(rest, most - 1):
        yield d ^ detectors, f ^ flips, s << 1 | 1


def count(edges: int, most: int) -> int:
    """How many sets of at most so many edges there are."""
    return sum(math.comb(edges, k) for k in range(most + 1))


def packed(numbers: Iterable[int], bits: int) -> np.ndarray:
    """Numbers as rows of packed bits."""
    width, rows = (bits + 7) // 8, list(numbers)
    data = b"".join(n.to_bytes(width, "little") for n in rows)
    return np.frombuffer(data, np.uint8).reshape(len(rows), width)


def try_few(name: str, g: Graph, most: int, run: Run) -> list[tuple[int, int]]:
    """Runs a decoder on every set ``T`` of at most ``most`` edges, in the order of `sums`.

    Returns:
        For each set ``∂T`` and ``L(T)``.

    Raises:
        PromiseBroken: if the decoder returns something else than ``L(T)``.
    """
    errors = [(sum(1 << d for d in ends), flips) for ends, flips, _ in g.edges]
    sets = list(sums(errors, most))
    try_sets(name, f"∀ T, |T| ≤ {most}: {BEFORE} ↦ {AFTER}", g, sets, run)
    return [(d, flips) for d, flips, _ in sets]


def try_sets(
    name: str, promise: str, g: Graph, sets: Sequence[Sums], run: Run, any_answer: bool = False
) -> None:
    """Runs a decoder on some sets of edges.

    Args:
        name: The decoder.
        promise: What it promises.
        g: The graph.
        sets: What each set flips, and the set (`scalerqec.corrects.Corrects.sets`).
        run: What runs it.
        any_answer: Whether it only has to return something.

    Raises:
        PromiseBroken: if it returns something else than what one of the sets flips, or nothing.
    """
    if not sets:
        return
    predicted, silent = run(packed((d for d, _, _ in sets), g.detectors))
    other = silent
    if not any_answer:
        other = other | (predicted != packed((f for _, f, _ in sets), g.observables)).any(axis=1)
    if other.any():
        k = int(np.flatnonzero(other)[0])
        fired, flips, chosen = sets[k]
        given = int.from_bytes(predicted[k].tobytes(), "little")
        some = [
            f"{{{', '.join(f'D{d}' for d in ends)}}}"
            for e, (ends, _, _) in enumerate(g.edges)
            if chosen >> e & 1
        ]
        at = ", ".join(f"D{d}" for d in range(g.detectors) if fired >> d & 1)
        errors = "T = ∅"
        if some:
            errors = (
                f"the set T of the edges with the detectors {', '.join(some)}, with s = {{{at}}},"
            )
        raise PromiseBroken(
            f"{name} promises {promise}, but for {errors} it returns c = {'⊥' if silent[k] else given}, and "
            f"L(T) = {flips} (as bits)"
        )


class Checks:
    """The promises of one decoder that are checked in every shot, for one circuit."""

    def __init__(
        self,
        promises: Iterable[Promise],
        g: Graph,
        model: stim.DetectorErrorModel | None = None,
    ):
        """Prepare the checks.

        Args:
            promises: ``explains``, ``lightest`` or ``within k``.
            g: The graph.
            model: The error model from which the decoder was made. Then the weights are those that
                PyMatching makes of it, if it can. Without a model they are ``g.weight``.
        """
        self.promises = tuple(promises)
        self._model, self._g = model, g
        others = [p for p in self.promises if p.name != "explains"]
        if others:
            from .hypergraph import needs_numba

            needs_numba(f"checking the promise `{others[0]}` in every shot")
        self._most = min(map(self._limit, others), default=None)

    def _limit(self, p: Promise) -> int:
        """What a correction may weigh more than the lightest one."""
        if p.name == "lightest":
            return 0
        number, *decibel = str(p.number).split()
        if not decibel:
            return int(number)
        if self._certified is not None and self._model is not None:
            return gap_in_units(self._model, float(number))
        return math.ceil(64 * float(number) * math.log(10) / 10)

    @cached_property
    def _certified(self) -> Any:
        """The proved decoder, if the errors make a matching graph."""
        from .certified import CertifiedMatching

        g, edges = self._g, None
        model = self._model
        if model is None:
            lightest: dict[tuple[int, ...], Edge] = {}
            for w, ends, flips in sorted(self._all):
                lightest.setdefault(ends, Edge(w, ends, flips))
            edges = list(lightest.values())
            if any(len(e.detectors) > 2 for e in edges):
                return None
            model = stim.DetectorErrorModel(
                f"detector D{g.detectors - 1}\nlogical_observable L{g.observables - 1}"
            )
        try:
            return CertifiedMatching(model, edges=edges)
        except (Unsupported, ValueError):
            return None

    @cached_property
    def _weighed(self) -> list[tuple[int, tuple[int, ...], tuple[int, ...]]]:
        """The edges with their weights: those of PyMatching, or 64 times the logarithm of the odds."""
        if self._certified is not None and self._model is not None:
            return [(e.weight, e.detectors, e.observables) for e in self._certified.edges]
        return self._all

    @property
    def _all(self) -> list[tuple[int, tuple[int, ...], tuple[int, ...]]]:
        """All edges of the graph."""
        n = self._g.observables
        return [
            (w, ends, tuple(k for k in range(n) if flips >> k & 1))
            for ends, flips, w in self._g.edges
        ]

    def _joint(self, edges: list) -> Hypergraph:
        """The graph in which each observable is a detector, too."""
        from .hypergraph import Hypergraph

        n = self._g.detectors
        rows = [(w, (*ends, *(n + k for k in flips)), ()) for w, ends, flips in edges]
        return Hypergraph(rows, n + self._g.observables, 0)

    @cached_property
    def _effects(self) -> Hypergraph:
        return self._joint(self._all)

    @cached_property
    def _pairs(self) -> Hypergraph:
        return self._joint(self._weighed)

    @cached_property
    def _plain(self) -> Hypergraph:
        from .hypergraph import Hypergraph

        return Hypergraph(self._weighed, self._g.detectors, self._g.observables)

    @cached_property
    def seen(self) -> list[int]:
        """The observables that no errors flip alone, without a detector and without another observable.
        An answer that differs only in one of them breaks ``∃ C, ∂C = s ∧ c = L(C)``. If there are none, this
        says nothing.
        """
        n, k = self._g.detectors, self._g.observables
        alone = np.c_[np.zeros((k, n), np.uint8), np.eye(k, dtype=np.uint8)]
        return np.flatnonzero(~self._effects.possible(alone)).tolist()

    @property
    def empty(self) -> dict[Promise, str]:
        """The promises whose check says nothing for this circuit, each with the reason."""
        why = (
            "The check of `{}` says NOTHING for this circuit: for each observable there are errors "
            "that flip it and no detector, so this is true for every c."
        )
        return {p: why.format(p) for p in self.promises if p.name == "explains" and not self.seen}

    @property
    def review(self) -> list[str]:
        """What the checks can see for this circuit."""
        lines = []
        for p in self.promises:
            if p.name != "explains":
                how = "that of a proved program, and with a search if it is not the same"
                if self._certified is None:
                    how = "the result of a search"
                lines.append(f"{p}: each answer is compared with {how}")
            elif self.seen:
                some = ("one of " if len(self.seen) > 1 else "") + listed(
                    f"L{k}" for k in self.seen
                )
                lines.append(
                    f"{p}: a c that differs only in {some} is seen, because no errors flip only "
                    "this and no detector"
                )
        return lines

    def __call__(self, det: np.ndarray, predicted: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """For packed syndromes and predictions: which answers break a promise, and for which this is
        not known, because the search took too long.
        """
        rows, back = np.unique(np.c_[det, predicted], axis=0, return_inverse=True)
        syndromes, answers = np.split(rows, [det.shape[1]], axis=1)
        bits = np.c_[
            np.unpackbits(syndromes, axis=1, count=self._g.detectors, bitorder="little"),
            np.unpackbits(answers, axis=1, count=self._g.observables, bitorder="little"),
        ]
        broken, unknown = ~self._effects.possible(bits), np.zeros(len(rows), bool)
        if self._most is not None and (left := self._others(syndromes, answers) & ~broken).any():
            some = bits[left]
            best = self._plain.lightest_batch(some[:, : self._g.detectors], ties=False)
            pair = self._pairs.lightest_batch(some, best.weight + self._most, ties=False)
            found = pair.weight >= 0
            broken[left] = ~found & pair.finished & best.finished
            unknown[left] = ~best.finished | ~found & ~pair.finished
        back = back.reshape(-1)
        return broken[back], unknown[back]

    def _others(self, syndromes: np.ndarray, answers: np.ndarray) -> np.ndarray:
        """Which answers are not the one of the proved decoder. This one has minimum weight."""
        if self._certified is None:
            return np.ones(len(syndromes), bool)
        same, verdict, _ = self._certified._run(syndromes, 1)
        return (same != answers).any(axis=1) | (verdict != 0)

    def __str__(self) -> str:
        return listed(self.promises)
