"""The mechanisms of a detector error model, sorted by the edge of the strip that they flip."""

from __future__ import annotations

import numpy as np
import stim
from scipy.sparse import csr_array

from .chain import Strip
from .model import Unsupported


class Faults:
    """Independent faults. ``on[i]`` lists the mechanisms on edge ``i`` of the strip, ``odd[i]`` is
    the probability that an odd number of them occurs, and ``flips`` has a row of detectors and the
    observable for each mechanism.

    Sets of mechanisms are the rows of sparse matrices, since at distance 17 there are more than
    100,000 mechanisms. The entries are bytes. Sums of them may overflow, but they keep their
    parity.
    """

    def __init__(self, model: stim.DetectorErrorModel, strip: Strip):
        nd = model.num_detectors
        inside = set(strip.detectors)
        index = {(frozenset(e.detectors), len(e.observables)): i for i, e in enumerate(strip.edges)}
        self.p: list[float] = []
        self.on: list[list[int]] = [[] for _ in strip.edges]
        flips: list[tuple[int, int]] = []
        edge: list[int] = []
        for ins in stim.DetectorErrorModel(str(model)).flattened():
            if ins.type != "error":
                continue
            j = len(self.p)
            self.p.append(ins.args_copy()[0])
            dets: set[int] = set()
            observable = 0
            for t in ins.targets_copy():
                if t.is_relative_detector_id():
                    dets ^= {t.val}
                elif t.is_logical_observable_id():
                    observable ^= 1
            flips += [(j, d) for d in dets] + [(j, nd)] * observable
            key = (frozenset(dets & inside), observable)
            edge.append(index.get(key, -1))
            if key in index:
                self.on[index[key]].append(j)
            elif key != (frozenset(), 0):
                raise Unsupported("a fault that does not flip a single edge of the matching graph")
        self.probability = np.array(self.p)
        self._edge = np.array(edge)
        rows, columns = zip(*flips) if flips else ((), ())
        self.flips = csr_array(
            (np.ones(len(rows), dtype=np.uint8), (rows, columns)), (len(self.p), nd + 1)
        )
        self.odd = [self._odd(m) for m in self.on]

    def _odd(self, mechanisms: list[int]) -> float:
        out = 0.0
        for j in mechanisms:
            out += self.p[j] - 2 * out * self.p[j]
        return out

    def draw(self, forced: list[int], rng: np.random.Generator) -> np.ndarray:
        """A random set of mechanisms, given that they flip each of the ``forced`` edges an odd
        number of times.
        """
        out = rng.random(len(self.p)) < self.probability
        for i in forced:
            mechanisms = self.on[i]
            odd = True
            for k, j in enumerate(mechanisms):
                rest = self._odd(mechanisms[k + 1 :])
                yes = self.p[j] * (1 - rest if odd else rest)
                no = (1 - self.p[j]) * (rest if odd else 1 - rest)
                out[j] = rng.random() * (yes + no) < yes
                odd ^= bool(out[j])
        return out

    @property
    def something(self) -> float:
        """The probability that there is a fault at all."""
        return float(-np.expm1(np.log1p(-self.probability).sum()))

    def edges(self, mechanisms: np.ndarray) -> list[int]:
        """The edges of the strip that an odd number of the given mechanisms flips."""
        edge = self._edge[mechanisms]
        found, times = np.unique(edge[edge >= 0], return_counts=True)
        odd: list[int] = found[times % 2 == 1].tolist()
        return odd

    def ordinary(self, shots: int, rng: np.random.Generator) -> csr_array:
        """Random sets of mechanisms, given that at least one of them occurs."""
        # none of the mechanisms 0 ... j
        none_so_far = np.exp(np.cumsum(np.log1p(-self.probability)))
        first = np.searchsorted(-none_so_far, -1 + rng.random(shots) * self.something, side="right")
        first = np.minimum(first, len(self.p) - 1)
        sets = []
        for j in first:
            later = rng.random(len(self.p) - j - 1) < self.probability[j + 1 :]
            sets.append(np.r_[j, j + 1 + later.nonzero()[0]])
        return self.sets(sets)

    def sets(self, sets: list[np.ndarray]) -> csr_array:
        """A matrix with one row for each of the given sets of mechanisms."""
        ends = np.cumsum([0, *map(len, sets)])
        columns = np.concatenate(sets) if sets else np.zeros(0, np.int64)
        return csr_array(
            (np.ones(len(columns), dtype=np.uint8), columns, ends), (len(sets), len(self.p))
        )

    def outcomes(self, patterns: csr_array) -> tuple[np.ndarray, np.ndarray]:
        """Detection events and flips of the observable for sets of mechanisms."""
        out = (patterns @ self.flips).toarray() % 2
        return out[:, :-1], out[:, -1]


def strip_model(model: stim.DetectorErrorModel, strip: Strip) -> stim.DetectorErrorModel:
    """The part of a detector error model that concerns the observable, with the detectors numbered
    as in the strip.

    An error keeps its decomposition, but the components outside of the strip are left out. Many
    errors become equal by this. They are merged, as Stim does it for a whole circuit: two equal
    columns can trap belief propagation.
    """
    number = {d: i for i, d in enumerate(strip.detectors)}
    total: dict[tuple[tuple[tuple[int, ...], tuple[int, ...]], ...], float] = {}
    for ins in stim.DetectorErrorModel(str(model)).flattened():
        if ins.type != "error":
            continue
        parts = []
        for part in ins.target_groups():
            seen = sorted(number[t.val] for t in part if _is_detector(t) and t.val in number)
            flipped = sorted(t.val for t in part if t.is_logical_observable_id())
            if seen or (flipped and not any(map(_is_detector, part))):
                parts.append((tuple(seen), tuple(flipped)))
        if parts:
            key = tuple(sorted(parts))
            p, q = ins.args_copy()[0], total.get(key, 0.0)
            total[key] = p * (1 - q) + q * (1 - p)
    out = stim.DetectorErrorModel()
    for key, p in total.items():
        targets: list[stim.DemTarget] = []
        for detectors, observables in key:
            targets += [stim.target_relative_detector_id(d) for d in detectors]
            targets += [stim.target_logical_observable_id(o) for o in observables]
            targets.append(stim.target_separator())
        out.append("error", p, targets[:-1])
    for i in range(strip.n):  # also detectors that no fault flips
        out.append("detector", [], [stim.target_relative_detector_id(i)])
    return out


def _is_detector(target: stim.DemTarget) -> bool:
    return bool(target.is_relative_detector_id())


def visible_model(model: stim.DetectorErrorModel, look: list[int]) -> stim.DetectorErrorModel:
    """The error model for a decoder that sees the detectors ``look`` only, numbered in this
    order.
    """
    number = {d: i for i, d in enumerate(look)}
    total: dict[tuple[tuple[int, ...], tuple[int, ...]], float] = {}
    for ins in stim.DetectorErrorModel(str(model)).flattened():
        if ins.type != "error":
            continue
        p = ins.args_copy()[0]
        detectors: set[int] = set()
        observables: set[int] = set()
        for t in ins.targets_copy():
            if t.is_relative_detector_id() and t.val in number:
                detectors ^= {number[t.val]}
            elif t.is_logical_observable_id():
                observables ^= {t.val}
        if detectors or observables:
            key = tuple(sorted(detectors)), tuple(sorted(observables))
            q = total.get(key, 0.0)
            total[key] = p * (1 - q) + q * (1 - p)
    out = stim.DetectorErrorModel()
    for (seen, flipped), p in total.items():
        targets = [stim.target_relative_detector_id(d) for d in seen]
        out.append("error", p, targets + [stim.target_logical_observable_id(o) for o in flipped])
    for i in range(len(look)):  # also detectors that no fault flips
        out.append("detector", [], [stim.target_relative_detector_id(i)])
    for o in range(model.num_observables):
        out.append("logical_observable", [], [stim.target_logical_observable_id(o)])
    return out
