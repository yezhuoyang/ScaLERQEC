"""The edges below the noise of a circuit, for a decoder that matches.

An error of a circuit is some edges together. Stim says which ones, for each place of an error alone. An edge flips if an odd number
of errors with it happen, so its probability is exact.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from fractions import Fraction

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

    @property
    def chances(self) -> tuple[Fraction, ...]:
        """The probability of each edge: ``(1 − ∏(1 − 2q))/2``, where q is the probability of the errors with it at one place."""
        out = []
        for e in range(len(self.ends)):
            most = Fraction(1)
            for errors, masks in zip(self.shares, self.split, strict=True):
                q = sum(p for (_, p), mask in zip(errors, masks, strict=True) if mask >> e & 1)
                most *= 1 - 2 * q
            out.append((1 - most) / 2)
        return tuple(out)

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
    whole = circuit.circuit.detector_error_model(decompose_errors=True)
    parts = {part for error in _errors(whole) for part in error if any(part)}
    ends = tuple(sorted(parts))
    numbers = {end: 1 << i for i, end in enumerate(ends)}
    split = []
    places = [*_alone(circuit.circuit)]
    if len(places) != len(shares):
        raise ValueError(
            f"the circuit has {len(places)} places with an error and its table has {len(shares)}"
        )
    for alone, errors in zip(places, shares, strict=True):
        masks = {0: 0}
        for error in _errors(alone.detector_error_model(decompose_errors=True)):
            flipped = mask = 0
            for dets, flips in error:
                flipped ^= sum(1 << d for d in dets) | flips << size
                if (dets, flips) not in numbers:
                    raise ValueError(f"an error alone has an edge {dets} that the circuit has not")
                mask ^= numbers[dets, flips]
            masks[flipped] = mask
        # Stim divides errors with the same detectors in the same way, also if only one of them flips L
        unseen = [(flips << size, edge) for (dets, flips), edge in numbers.items() if not dets]
        for (v, _), (flips, edge) in itertools.product(errors, unseen):
            if v not in masks and v ^ flips in masks:
                masks[v] = masks[v ^ flips] ^ edge
        if missing := [v for v, _ in errors if v not in masks]:
            raise ValueError(f"Stim does not have the error that flips {missing[0]:b}")
        split.append(tuple(masks[v] for v, _ in errors))
    return Edges(ends, shares, tuple(split), size)


def _errors(model: stim.DetectorErrorModel) -> Iterator[list[Edge]]:
    """The parts of each error."""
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
        yield [(tuple(sorted(dets)), flips) for dets, flips in parts]


def _alone(circuit: stim.Circuit) -> Iterator[stim.Circuit]:
    """The circuit with only one place of an error, for each of them."""
    parts: list[tuple[str, Sequence[stim.GateTarget], list[float]]] = []
    noisy = []
    for line in circuit.flattened():
        name, rates = line.name, line.gate_args_copy()
        if name in NOISE or (name in RESULTS and rates):
            for group in line.target_groups():
                noisy.append(len(parts))
                parts.append((name, group, rates))
        else:
            parts.append((name, line.targets_copy(), rates))
    places = set(noisy)
    for own in noisy:
        out = stim.Circuit()
        for i, (name, targets, rates) in enumerate(parts):
            if i in places and i != own:
                if name in RESULTS:
                    out.append(name, targets, [])
            else:
                out.append(name, targets, rates)
        yield out
