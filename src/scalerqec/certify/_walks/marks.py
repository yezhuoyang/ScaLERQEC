"""What the flips of a circuit show: an edge of the strip, an *event* outside of it, or both.

An event is a set of detectors outside the strip that flip together. A decoder of all detectors sees
it, so a fault with an event is of use for the lower end only if another fault has the same event and
something else in the strip. The two are *partners*: the walk has one of them on each of its parts,
and the decoder cannot tell which of the two parts happened. The Lean file is ``ToldCircuit``.
"""

from __future__ import annotations

from collections import defaultdict
from fractions import Fraction
from math import floor
from typing import NamedTuple

import stim

from .._model import Unsupported, effects, read_circuit
from .._strip import Strip

NONE = -1  # no edge of the strip


class Symptom(NamedTuple):
    """What some faults of a circuit flip."""

    detectors: int
    """The detectors, with one bit for each."""
    observable: bool
    edge: int
    """The number of the edge of the strip, or ``NONE``."""
    event: int
    """The number of the event, or 0."""


def edge_masks(strip: Strip, sets: int) -> dict[int, int]:
    """The edges of the strip by what they flip, with the bit ``sets`` for the observable."""
    return {
        sum(1 << d for d in e.detectors) | (len(e.observables) << sets): i
        for i, e in enumerate(strip.edges)
    }


class Marks:
    """The symptoms of a circuit with independent flips, and how likely each of them is.

    Args:
        strip: The part of the matching graph that the observable crosses.
        text: The circuit, whose noisy operations have one fault each.
        bits: The rates are multiples of ``2 ** -bits``.

    Raises:
        Unsupported: if a flip shows neither an edge of the strip nor an event of one.
    """

    def __init__(self, strip: Strip, text: str, bits: int) -> None:
        program = read_circuit(stim.Circuit(text))
        sets = len(program.detectors)
        inside = sum(1 << d for d in strip.detectors) | 1 << sets
        total: dict[int, Fraction] = defaultdict(Fraction)
        names = [1 << d for d in range(sets)] + [1 << sets] * len(program.observables)
        for p, effect in effects(program, names):
            if effect:
                total[effect] += p
        edges, numbers = edge_masks(strip, sets), {0: 0}
        self.symptoms: list[Symptom] = []
        self.rates: list[int] = []
        """For each symptom ``S * (1 - S)``, where ``S`` is the sum of the probabilities of its flips."""
        for effect in sorted(total, key=lambda e: (e & ~inside, e)):
            shown = effect & inside
            if shown and shown not in edges:
                raise Unsupported("a flip that does not show a single edge of the matching graph")
            event = numbers.setdefault(effect & ~inside, len(numbers))
            seen = effect & (1 << sets) - 1
            edge = edges[shown] if shown else NONE
            self.symptoms.append(Symptom(seen, bool(effect >> sets), edge, event))
            s = total[effect]
            self.rates.append(floor(s * (1 - s) * (1 << bits)))
        self.events = list(numbers)
        """The detectors of each event. The event 0 is no event."""
        self.price = [Fraction(0)] * len(strip.edges)
        """For each edge of the strip the sum of the rates of its symptoms."""
        for symptom, rate in zip(self.symptoms, self.rates):
            if symptom.edge != NONE:
                self.price[symptom.edge] += Fraction(rate, 1 << bits)
