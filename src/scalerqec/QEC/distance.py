"""Distance of a noisy circuit: the smallest number of faults that is a logical error.

A fault is one error mechanism of Stim's detector error model, for example one of the 15
errors of a DEPOLARIZE2. A set of faults is a logical error if it flips an observable and no
detector. This *circuit distance* can be smaller than the distance of the code, because one
fault on an ancilla can spread to several data qubits.
"""

from __future__ import annotations

import warnings
from collections import Counter
from collections.abc import Iterable, Iterator

import numpy as np
import stim
from numpy.typing import NDArray

from ..bp_osd import BpOsd
from ..sampling import CircuitLike, clifford_circuit

# The search through all sets of faults has a table of all pairs: 4000 faults give 8 million.
_MOST_FAULTS_FOR_PAIRS = 4000
# It ends before a step with more sets than this. So many take about 10 seconds.
_MOST_SETS = 20_000_000

Fault = tuple[frozenset[int], frozenset[int]]  # the detectors and the observables that it flips


def circuit_distance(circuit: CircuitLike) -> int:
    """The smallest number of faults that flips an observable and no detector.

    The result is exact if the circuit can be decoded by matching (for example repetition
    and surface codes), or if the distance is at most 4 and the circuit has at most 4000
    different faults. For quantum LDPC codes of this size it is usually exact up to 6. In other
    cases there may be a warning that it is only an upper bound; :func:`distance_bounds` then
    gives both bounds.

    Args:
        circuit: A circuit with noise, as a stim.Circuit, a text or a path. Only the places
            and kinds of the noise matter, not its strength.

    Raises:
        ValueError: If the circuit has no noise, no observable, no logical error, or gates
            that are not Clifford gates, such as T.
    """
    lower, upper = distance_bounds(circuit)
    if upper is None:
        raise ValueError(
            f"No logical error found. If there is one, it takes at least {lower} faults."
        )
    if lower < upper:
        warnings.warn(
            f"The circuit distance is between {lower} and {upper}. The result {upper} is the "
            "size of the smallest logical error found; there may be a smaller one.",
            stacklevel=2,
        )
    return upper


def distance_bounds(circuit: CircuitLike) -> tuple[int, int | None]:
    """Proven bounds ``(lower, upper)`` of :func:`circuit_distance`.

    ``upper`` is the size of a logical error that was found, or None if none was found. The
    search is exact if matching can decode the circuit. Otherwise BP+OSD, a decoder for all
    kinds of errors, looks for a light one.

    ``lower`` is the better one of two proofs:

    * Some detectors are left out, so that matching can decode the rest. This can only make
      the distance smaller, and then it is known exactly.
    * All sets of 2, 3, ... faults that can be a logical error are looked at, one size after
      the other, as long as this does not take more than about 10 seconds. It always includes 4
      faults if the circuit has at most 4000 different ones.
    """
    circuit = clifford_circuit(circuit, "the distance")
    if circuit.num_observables == 0:
        raise ValueError("The circuit has no observable (OBSERVABLE_INCLUDE).")
    faults = _faults(circuit)
    if not faults:
        raise ValueError(
            "The circuit has no noise that a detector or an observable sees. Apply a noise "
            "model first, for example NoiseModel(0.001).apply(circuit)."
        )
    if any(not detectors for detectors, _ in faults):
        return 1, 1
    upper = _shortest_path([f for f in faults if len(f[0]) <= 2])
    projected = _project(faults)
    lower = _shortest_path(_thin_out(projected))
    if lower is None:
        raise ValueError("No combination of the faults is a logical error.")
    if lower != upper:
        light = _light_logical_error(faults, lower)
        upper = min((w for w in (upper, light and len(light)) if w), default=None)
    for some in [projected] * (projected != faults) + [faults]:
        if lower != upper:
            excluded, more = _excluded(some, upper - 1 if upper else len(faults))
            lower = max(lower, excluded + 1)
            if more and some is faults:
                upper = lower  # one more fault makes a logical error
    if lower > len(faults):
        raise ValueError("No combination of the faults is a logical error.")
    return lower, upper


def _faults(circuit: stim.Circuit) -> list[Fault]:
    """The different faults."""
    faults: set[Fault] = set()
    for error in circuit.detector_error_model(flatten_loops=True, approximate_disjoint_errors=True):
        if error.type == "error":
            detectors: set[int] = set()
            observables: set[int] = set()
            for t in error.targets_copy():
                (detectors if t.is_relative_detector_id() else observables).add(t.val)
            faults.add((frozenset(detectors), frozenset(observables)))
    return _sorted(faults)


def _sorted(faults: set[Fault]) -> list[Fault]:
    faults = faults - {(frozenset(), frozenset())}
    return sorted(faults, key=lambda f: (sorted(f[0]), sorted(f[1])))


def _shortest_path(faults: Iterable[Fault]) -> int | None:
    """Smallest logical error if every fault flips one or two detectors, else None.

    The detectors are the vertices of a graph and the faults its edges.
    """
    model = stim.DetectorErrorModel()
    for detectors, observables in faults:
        targets = [stim.target_relative_detector_id(d) for d in sorted(detectors)]
        targets += [stim.target_logical_observable_id(k) for k in sorted(observables)]
        model.append("error", 0.1, targets)
    try:
        return len(model.shortest_graphlike_error())
    except ValueError:
        return None


def _project(faults: list[Fault]) -> list[Fault]:
    """The same faults, seen only by the detectors that the observables depend on.

    A logical error stays one if detectors are left out, so the result has at most the
    distance of the circuit. The choice of the detectors makes it a good bound: in a CSS
    code some detectors see the bit flips and others the phase flips, and a Y error is the
    sum of both. So leave out every fault that is the sum of two others on separate
    detectors, and keep the detectors that the remaining faults connect to an observable.
    """
    known = set(faults)
    seen_by: dict[int, list[Fault]] = {}
    parent: dict[int, int] = {}
    for fault in faults:
        for d in fault[0]:
            seen_by.setdefault(d, []).append(fault)

    def root(d: int) -> int:
        while parent.setdefault(d, d) != d:
            parent[d] = d = parent[parent[d]]
        return d

    logical = []
    for detectors, observables in faults:
        first = min(detectors)
        if any(
            part < detectors and (detectors - part, observables ^ flips) in known
            for part, flips in seen_by[first]
        ):
            continue
        for d in detectors:
            parent[root(d)] = root(first)
        if observables:
            logical.append(first)
    keep = {root(d) for d in logical}
    return _sorted({(frozenset(d for d in ds if root(d) in keep), obs) for ds, obs in faults})


def _thin_out(faults: list[Fault]) -> list[Fault]:
    """Leave out detectors until every fault flips at most two of them.

    First go those that mostly see faults with more detectors, such as flags. The result is
    again at most the distance of the circuit, and now the shortest path is exact.
    """
    left = set(faults)
    seen_by: dict[int, set[Fault]] = {}
    all_: Counter[int] = Counter()  # how many faults a detector sees
    many: Counter[int] = Counter()  # those of them that flip more than two detectors

    def add(fault: Fault, sign: int = 1) -> None:
        for d in fault[0]:
            seen_by.setdefault(d, set()).add(fault)
            all_[d] += sign
            many[d] += sign * (len(fault[0]) > 2)

    for fault in faults:
        add(fault)
    while any(many.values()):
        worst = max((d for d in many if many[d]), key=lambda d: (many[d] / all_[d], many[d], d))
        for fault in seen_by[worst] & left:
            left.remove(fault)
            add(fault, -1)
            rest = fault[0] - {worst}, fault[1]
            if rest not in left:
                left.add(rest)
                add(rest)
    return _sorted(left)


def _light_logical_error(faults: list[Fault], size: int) -> list[Fault] | None:
    """The smallest logical error that a decoder finds, as a list of faults, or None.

    The decoder is told the detectors of one fault, and that a random combination of the
    observables flips differently from this fault. So its answer and this fault together are a
    logical error. It is asked about up to 1024 faults, but not after an answer with `size`
    faults. With one order of its messages it can miss the same rare solutions again and again,
    so every question goes to two decoders with different orders.
    """
    random = np.random.default_rng(1)
    last = max(max(detectors) for detectors, _ in faults) + 1
    observables = max(max(flips, default=0) for _, flips in faults) + 1
    best: list[Fault] | None = None
    answers = 0
    for _ in range(20):
        chosen = random.integers(0, 2, observables)
        chosen[random.integers(observables)] = 1
        odd = [bool(chosen[list(flips)].sum() % 2) for _, flips in faults]
        lines = [f"detector D{last}"]
        for j, (detectors, _) in enumerate(faults):
            seen = [f"D{d}" for d in detectors] + [f"D{last}"] * odd[j]
            lines.append(f"error(0.003) {' '.join(seen)} L{j}")
        start = random.integers(0, len(faults), min(256, max(8, 500_000 // len(faults))))
        shots = np.zeros((len(start), last + 1), bool)
        for shot, j in zip(shots, start.tolist()):
            shot[list(faults[j][0])] = True
            shot[last] = not odd[j]
        dem = stim.DetectorErrorModel("\n".join(lines))
        try:
            found = np.vstack(
                [BpOsd(dem, schedule=order).decode_batch(shots) for order in ("serial", "parallel")]
            )
        except ValueError:  # no logical error flips this combination
            continue
        found[np.arange(len(found)), np.tile(start, 2)] ^= 1
        light = found[np.argmin(found.sum(axis=1))]
        if best is None or light.sum() < len(best):
            best = [faults[j] for j in np.flatnonzero(light)]
        answers += 1
        if answers == 4 or len(best) == size:
            break
    return best


def _excluded(faults: list[Fault], most: int) -> tuple[int, bool]:
    """How far a search through all sets of faults comes: the largest number w <= most for
    which no w faults are a logical error, and whether w + 1 faults are one.

    The faults of a smallest logical error can be put into this order: first two that flip the
    lowest of all their detectors, and then always one that flips the lowest detector that the
    ones before it leave flipped. (They leave one, because otherwise they or the rest would be a
    smaller logical error.) So it is enough to look at all beginnings of this kind. The last
    fault, or the last two, come from a sorted table.
    """
    if not all(detectors for detectors, _ in faults):
        return 0, True
    result = _search(faults, most, seed=1)
    # Two sets of detectors can have the same hash by accident, but not for both seeds.
    return max(result, _search(faults, most, seed=2)) if result[1] else result


def _search(faults: list[Fault], most: int, seed: int) -> tuple[int, bool]:
    if most < 2:
        return most, False
    random = np.random.default_rng(seed)
    n = len(faults)

    # Sets are compared by linear hashes of 64 bits of their detectors and of their observables.
    def hashes(kind: int) -> NDArray[np.uint64]:
        size = 1 + max((i for fault in faults for i in fault[kind]), default=0)
        keys = random.integers(0, 2**64, size, dtype=np.uint64)
        found = np.zeros(n, np.uint64)
        owner = np.repeat(np.arange(n), [len(fault[kind]) for fault in faults])
        np.bitwise_xor.at(found, owner, keys[[i for fault in faults for i in fault[kind]]])
        return found

    def table(
        seen: NDArray[np.uint64], flips: NDArray[np.uint64]
    ) -> tuple[NDArray[np.uint64], NDArray[np.uint64], bool]:
        """Sorted, and whether two of these sets are a logical error together.

        If not, all that flip the same detectors flip the same observables.
        """
        order = np.argsort(seen)
        seen, flips = seen[order], flips[order]
        return seen, flips, bool(np.any((seen[1:] == seen[:-1]) & (flips[1:] != flips[:-1])))

    seen, flips = hashes(0), hashes(1)
    known, known_flips, logical = table(seen, flips)
    if logical:
        return 1, True

    # The detectors of every fault as bits, and the faults of every detector.
    fault = np.repeat(np.arange(n), [len(f[0]) for f in faults])
    detector = np.array([d for f in faults for d in f[0]])
    lowest = np.array([min(f[0]) for f in faults])
    order = np.argsort(detector, kind="stable")
    members, begin = fault[order], np.append(0, np.cumsum(np.bincount(detector)))
    words = np.zeros((n, len(begin) // 64 + 1), np.uint64)
    bits = np.uint64(1) << (detector % 64).astype(np.uint64)
    np.bitwise_or.at(words, (fault, detector // 64), bits)
    degree = np.diff(begin)
    block = max(1, 4_000_000 // (degree.max() * words.shape[1]))  # sets with 32 MB of bits

    def faults_at(d: NDArray[np.int64]) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """All pairs (i, j) of an index i of the array and a fault j that flips detector d[i]."""
        i = np.repeat(np.arange(len(d)), degree[d])
        return i, members[np.arange(len(i)) + (begin[d] + degree[d] - np.cumsum(degree[d]))[i]]

    def longer(
        left: NDArray[np.uint64],
        first: NDArray[np.int64],
        seen_: NDArray[np.uint64],
        flips_: NDArray[np.uint64],
        more: int,
    ) -> Iterator[tuple[NDArray[np.uint64], NDArray[np.uint64]]]:
        """The given beginnings with so many more faults, in blocks: both hashes."""
        if more == 0:
            yield seen_, flips_
            return
        for k in range(0, len(first), block):
            some = k + np.flatnonzero(left[k : k + block].any(axis=1))
            word = (left[some] != 0).argmax(axis=1)
            value = left[some, word]
            bit = np.frexp((value & (~value + np.uint64(1))).astype(float))[1] - 1
            i, j = faults_at(64 * word + bit)
            keep = lowest[j] >= first[some[i]]
            i, j = some[i[keep]], j[keep]
            rest = left[i] ^ words[j] if more > 1 else left
            yield from longer(rest, first[i], seen_[i] ^ seen[j], flips_[i] ^ flips[j], more - 1)

    if degree[lowest].sum() > _MOST_SETS:
        return 2, False
    a, b = faults_at(lowest)
    keep = (lowest[a] == lowest[b]) & (a < b)
    a, b = a[keep], b[keep]
    before, count, end = n, len(a), 1  # end: faults that come from the table
    for weight in range(3, most + 1):
        if weight == 4 and n <= _MOST_FAULTS_FOR_PAIRS:
            i, j = np.triu_indices(n, 1)
            known, known_flips, logical = table(seen[i] ^ seen[j], flips[i] ^ flips[j])
            if logical:
                return 3, True
            end = 2
            continue
        size = weight - end
        if count == 0:
            return most, False
        if size > 2:
            if count * count / before > _MOST_SETS:  # a forecast
                return weight - 1, False
            before, count = count, 0
        for k in range(0, len(a), block):
            i, j = a[k : k + block], b[k : k + block]
            two = seen[i] ^ seen[j], flips[i] ^ flips[j]
            for sets in longer(words[i] ^ words[j], lowest[i], *two, size - 2):
                order = np.argsort(sets[0])
                here, flipped = (x[order] for x in sets)
                at = np.minimum(np.searchsorted(known, here), len(known) - 1)
                if np.any((known[at] == here) & (known_flips[at] != flipped)):
                    return weight - 1, True
                count += len(order) * (size > 2)
                if count > 2 * _MOST_SETS:
                    return weight - 1, False
    return most, False
