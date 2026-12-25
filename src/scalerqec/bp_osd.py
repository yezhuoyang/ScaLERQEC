"""BP+OSD, a decoder for errors that flip any number of detectors, as in quantum LDPC codes and color codes.

    decoder = BpOsd(circuit.detector_error_model())
    predicted = decoder.decode_batch(detectors)      # as with pymatching.Matching

It is part of the C++ engine and decodes 16 shots at a time.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from functools import partial
from typing import Any

import numpy as np
import stim

from . import _engine

ERROR = re.compile(r"(?m)^error(?:\[[^]]*\])?\(([^)]*)\)(.*)$")  # probability and targets


def by_detectors(dem: stim.DetectorErrorModel) -> dict[tuple[int, ...], dict[tuple[int, ...], float]]:
    """The errors by the detectors and the observables that they flip: {detectors: {observables: probability}}. Errors that
    flip the same are one error here, which happens when an odd number of them happens."""
    if not isinstance(dem, stim.DetectorErrorModel):
        raise TypeError(f"expected a stim.DetectorErrorModel, such as circuit.detector_error_model(), not {type(dem).__name__}")
    found: dict[tuple[int, ...], dict[tuple[int, ...], float]] = {}
    for probability, targets in ERROR.findall(str(dem.flattened())):
        flipped: set[str] = set()
        for target in targets.split():  # it may occur in several parts of the error; twice is not at all
            flipped ^= {target}
        detectors, observables = (tuple(sorted(int(target[1:]) for target in flipped if target[0] == kind)) for kind in "DL")
        patterns = found.setdefault(detectors, {})
        p, q = float(probability), patterns.get(observables, 0.0)
        patterns[observables] = p + q - 2 * p * q
    return found


class BpOsd:
    """Belief propagation with ordered statistics decoding, for a stim.DetectorErrorModel. It looks for the most likely set of
    errors that explains the detectors:

    1. Belief propagation, at most `iterations` times (min-sum; the detectors send their messages one after another). If the
       errors that look likely then explain the detectors, they are the solution.
    2. Otherwise ordered statistics decoding. The errors are sorted by the belief in them, and the first ones that explain the
       detectors are the solution. It is improved as long as one more error, or two of the `order` best ones, make it more likely.
       With a single start all errors can join, as in other decoders of this kind. With several starts, only those that the first ones
       span, and with more than 800 detectors those that a tenth as many further ones span, too.
    3. Without a solution from step 1, both steps are repeated with the next number of `scale` and with the detectors in another
       order, until three starts have found the most likely solution, or one that is as likely and flips the same observables.

    * `iterations` of belief propagation: one number for every start, or one for all of them. The default is 5, but 20 from the
      fourth start on if there are more than 1000 detectors, or fewer than four errors per detector (without errors in gates).
      With it, the failures of [[288,12,18]] fall by more than a half, in 1.3 to 1.5 times the time. Smaller codes gain less,
      [[144,12,12]] 10 %, [[72,12,6]] and color codes 2 %. Without errors in the gates it takes no more time.
    * `scale`: factor of the messages, one number for every start, or one number for a single start. 0 means 1 - 2^-k in
      iteration k. (The same as ms_scaling_factor in the package ldpc.) Twice the six starts of the default gave up to 17 %
      fewer failures, most of all for large codes with much noise, and took up to 1.5 times as long.
    * `order` of the search in step 2, as osd_order in the package ldpc for "osd_cs".
    * `schedule`: "serial" (the default) or "parallel". In the parallel schedule all detectors send their messages at once. It needs more
      iterations. Most publications use it, with a single start, and their numbers depend on it: for [[144,12,12]] at p = 0.004,
      BpOsd(dem, schedule="parallel", scale=0, iterations=10_000, order=7) fails like the decoder of arXiv:2308.07915, several
      times as often as the default.

    One number as `scale` gives the usual BP+OSD with a single start.

    Errors that flip the same detectors count as one error, which flips the observables that are most likely then. The
    arithmetic is in integers, so the prediction depends on nothing but the detectors of the shot: neither on the processor nor
    on the number of threads or the other shots.
    """

    def __init__(
        self, dem: stim.DetectorErrorModel, *, iterations: int | Sequence[int] | None = None, scale: float | Sequence[float] = (0.6, 1.0, 0.8, 0.6, 1.0, 0.8), order: int = 20,
        schedule: str = "serial",
    ):  # fmt: skip
        found = by_detectors(dem)
        self._arguments: tuple[stim.DetectorErrorModel, dict[str, Any]] = dem, {"iterations": iterations, "scale": scale, "order": order, "schedule": schedule}
        if schedule not in ("serial", "parallel"):
            raise ValueError(f'schedule must be "serial" or "parallel", not {schedule!r}')
        self.num_detectors: int = dem.num_detectors
        self.num_observables: int = dem.num_observables
        self.sees = np.zeros(self.num_detectors, bool)  # the detectors that some error flips
        start: list[int] = [0]
        bits: list[int] = []
        probability: list[float] = []
        for detectors, patterns in sorted(found.items(), key=lambda item: item[0][:1]):  # as the engine wants them
            if max(patterns.values()) > 0.5:
                raise ValueError(f"an error with the detectors {detectors} has a probability above 1/2. scalerqec.Decoder accepts such models")
            p = 0.0
            for q in patterns.values():
                p = p + q - 2 * p * q
            if detectors and p > 0:
                self.sees[list(detectors)] = True
                bits += detectors
                bits += (self.num_detectors + k for k in max(patterns, key=patterns.__getitem__))
                start.append(len(bits))
                probability.append(p)
        # Methods with a time limit look at the clock after so many shots: they take some 10 ms, or 2 s if all of them have a hundred errors.
        self.batch = int(np.clip(8e6 / max(1, len(bits)), 128, 1000))
        scales = np.atleast_1d(np.asarray(scale, float)).tolist()
        size = int(self.sees.sum())
        if iterations is None:
            more = size > 1000 or len(probability) < 4 * size
            iterations = [20 if k > 2 and more else 5 for k in range(len(scales))]
        # With several starts, more of them hardly help small codes, but [[144,12,12]] has 144, 105 and 93 failures with 0, a tenth and 400.
        further = 2**32 - 1 if len(scales) == 1 else size // 10 if size > 800 else 0
        counts = np.atleast_1d(iterations).tolist()
        counts *= len(scales) if len(counts) == 1 else 1
        self._engine = _engine.BpOsd(self.num_detectors, self.num_observables, start, bits, probability, counts, scales, order, further, schedule == "parallel")

    def __reduce__(self) -> tuple:
        dem, options = self._arguments
        return partial(BpOsd, **options), (dem,)

    def decode_batch(self, shots: np.ndarray, *, bit_packed_shots: bool = False, bit_packed_predictions: bool = False, threads: int = 1) -> np.ndarray:
        """The predicted observables of each shot, for an array of detectors with one row for each shot; as in
        pymatching.Matching.decode_batch. threads=0 chooses the number of threads."""
        if not bit_packed_shots:
            shots = np.asarray(shots)
            if shots.ndim != 2 or shots.shape[1] != self.num_detectors:
                raise ValueError(f"expected an array of shape (shots, {self.num_detectors}), not {shots.shape}")
            shots = np.packbits(shots, axis=1, bitorder="little")
        predicted: np.ndarray = self._engine.decode(shots, threads)
        return predicted if bit_packed_predictions else np.unpackbits(predicted, axis=1, count=self.num_observables, bitorder="little")
