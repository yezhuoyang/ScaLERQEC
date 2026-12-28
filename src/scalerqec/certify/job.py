"""What all routes of :func:`scalerqec.certify.certify` start from."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import stim

from . import chain, exact
from .model import Program
from .programs import BpOsdProgram, RelayBpProgram, ViterbiProgram

CHECKED = ("matching", "matching on one basis")
PROGRAMS = (BpOsdProgram, RelayBpProgram, ViterbiProgram)


@dataclass
class Job:
    """A circuit, a decoder, and where the proof goes."""

    folder: Path
    circuit: stim.Circuit
    weights: stim.Circuit  # the decoder is made for the noise of this circuit
    program: Program
    noise: stim.DetectorErrorModel  # what happens in the circuit
    model: stim.DetectorErrorModel  # what the decoder is made for
    strip: chain.Strip | None  # the part of PyMatching's graph that the observable crosses
    missing: str  # why there is no strip
    decoder: Any
    tolerance: int
    guard: bool
    second: bool
    tell: Callable[[str], None]

    @property
    def other(self) -> bool:
        """Whether the decoder has the weights for another circuit."""
        return self.weights is not self.circuit

    @property
    def matching(self) -> bool:
        """Whether the decoder is minimum-weight matching."""
        return isinstance(self.decoder, str) and self.decoder in ("pymatching", *CHECKED)

    @property
    def checked(self) -> bool:
        """Whether a proved program checks each answer of the decoder."""
        return isinstance(self.decoder, str) and self.decoder in CHECKED

    @property
    def is_program(self) -> bool:
        """Whether the decoder is a word program."""
        return isinstance(self.decoder, PROGRAMS)

    def own_look(self) -> list[int]:
        """The detectors that the decoder sees in the exact route if nobody chooses them."""
        detectors, observables = len(self.program.detectors), len(self.program.observables)
        if self.strip and (
            self.matching or self.is_program or detectors + observables > exact.MOST_BITS
        ):
            return self.strip.detectors
        return list(range(detectors))
