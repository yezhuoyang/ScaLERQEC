"""The edges below the noise of a circuit, for a decoder that matches.

An error of a circuit is some edges together. Stim says which ones, and it looks at the whole circuit for that: two errors that flip the
same at different places can be different edges. An edge flips if an odd number of errors with it happen, so its probability is exact.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property

import stim

from ..logicalq._noise_on import NoisyCircuit
from ..logicalq._noise_rules import exact, number
from .rates import _Flips

NOISE = frozenset(["DEPOLARIZE1", "DEPOLARIZE2", "X_ERROR", "Y_ERROR", "Z_ERROR"])
RESULTS = frozenset(["M", "MX", "MY", "MR", "MRX", "MRY"])

Edge = tuple[tuple[int, ...], int]
"""The detectors that an edge flips, and its observables as bits."""


@dataclass(frozen=True)
class Edges:
    """The edges of a circuit with noise, and what they have to do with its errors.

    Attributes:
        ends: What each edge flips.
        shares: For each place of an error: what its errors flip, and their probabilities. The detectors are the first bits of
            the number, and the observables come after them.
        split: For each of these errors the edges that it is, as the bits of a number.
        detectors: How many detectors there are.
    """

    ends: tuple[Edge, ...]
    shares: tuple[tuple[tuple[int, Fraction], ...], ...]
    split: tuple[tuple[int, ...], ...]
    detectors: int

    @cached_property
    def chances(self) -> tuple[Fraction, ...]:
        """The probability of each edge: ``(1 − ∏(1 − 2q))/2``, where q is the probability of the errors with it at one place."""
        most = [Fraction(1)] * len(self.ends)
        for errors, masks in zip(self.shares, self.split, strict=True):
            here: dict[int, Fraction] = {}
            for (_, p), mask in zip(errors, masks, strict=True):
                for e in range(mask.bit_length()):
                    if mask >> e & 1:
                        here[e] = here.get(e, Fraction(0)) + p
            for e, q in here.items():
                most[e] *= 1 - 2 * q
        return tuple((1 - x) / 2 for x in most)

    def weights(self, scale: int) -> tuple[int, ...]:
        """``round(scale·ln((1 − P)/P))`` for each edge."""
        return tuple(round(scale * math.log((1 - p) / p)) for p in self.chances)

    def model(self) -> stim.DetectorErrorModel:
        """One error for each edge, with its probability."""
        out = stim.DetectorErrorModel()
        for (ends, flips), p in zip(self.ends, self.chances, strict=True):
            targets = [stim.target_relative_detector_id(d) for d in ends]
            targets += [
                stim.target_logical_observable_id(k)
                for k in range(flips.bit_length())
                if flips >> k & 1
            ]
            out.append("error", float(p), targets)
        return out


def shares_of(circuit: NoisyCircuit) -> tuple[tuple[tuple[int, Fraction], ...], ...]:
    """For each place of an error: what its errors flip, and their probabilities, as in `Edges.shares`.

    Raises:
        ValueError: if there is no table of its errors.
    """
    found = _Flips(circuit)
    if found.why:
        raise ValueError(found.why)
    scope = circuit.noise.rules.scope
    return tuple(
        tuple((v, Fraction(exact(number(p.of, scope))) / p.parts) for v, p in row.sets)
        for row in found.rows
    )


def edges_of(circuit: NoisyCircuit) -> Edges:
    """The edges of a circuit with the noise of a model, where every parameter has a value.

    Raises:
        ValueError: if there is no table of its errors, or if Stim cannot write one of them as edges.
    """
    shares, size = shares_of(circuit), circuit.without.num_detectors
    named, places = _named(circuit.circuit)
    if places != len(shares):
        raise ValueError(
            f"the circuit has {places} places with an error and its table has {len(shares)}"
        )
    whole = [*_errors(named.detector_error_model(decompose_errors=True))]
    ends = tuple(sorted({part for _, error in whole for part in error if any(part)}))
    numbers = {end: 1 << i for i, end in enumerate(ends)}
    found: list[dict[int, int]] = [{0: 0} for _ in shares]
    for place, error in whole:
        flipped = mask = 0
        for dets, flips in filter(any, error):
            flipped ^= sum(1 << d for d in dets) | flips << size
            mask ^= numbers[dets, flips]
        if found[place].setdefault(flipped, mask) != mask:
            raise ValueError(f"Stim divides two errors of place {place} that flip the same")
    # Stim divides errors with the same detectors in the same way, also if only one of them flips L
    unseen = [(flips << size, edge) for (dets, flips), edge in numbers.items() if not dets]
    split = []
    for masks, errors in zip(found, shares, strict=True):
        for (v, _), (flips, edge) in itertools.product(errors, unseen):
            if v not in masks and v ^ flips in masks:
                masks[v] = masks[v ^ flips] ^ edge
        if missing := [v for v, _ in errors if v not in masks]:
            raise ValueError(f"Stim does not have the error that flips {missing[0]:b}")
        split.append(tuple(masks[v] for v, _ in errors))
    return Edges(ends, shares, tuple(split), size)


def _errors(model: stim.DetectorErrorModel) -> Iterator[tuple[int, list[Edge]]]:
    """The place of each error, which is its tag, and its parts."""
    for error in model.flattened():
        if error.type != "error":
            continue
        parts: list[tuple[list[int], int]] = [([], 0)]
        for target in error.targets_copy():
            dets, flips = parts[-1]
            if target.is_separator():
                parts.append(([], 0))
            elif target.is_relative_detector_id():
                dets.append(target.val)
            else:
                parts[-1] = dets, flips ^ 1 << target.val
        yield int(error.tag), [(tuple(sorted(dets)), flips) for dets, flips in parts]


def _named(circuit: stim.Circuit) -> tuple[stim.Circuit, int]:
    """The circuit where each place of an error has its number as a tag, and how many there are.

    Stim then keeps the errors of different places apart, but still divides them as in the whole circuit.
    """
    out, places = stim.Circuit(), 0
    for line in circuit.flattened():
        name, rates = line.name, line.gate_args_copy()
        if name in NOISE or (name in RESULTS and rates):
            for group in line.target_groups():
                out.append(name, group, rates, tag=str(places))
                places += 1
        else:
            out.append(line)
    return out, places
