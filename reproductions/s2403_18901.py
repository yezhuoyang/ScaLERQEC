"""Low-latency decoding of bicycle codes under circuit noise (Gong, Cammerer and Renes,
arXiv:2403.18901).

Measured again: the numbers of failures of BP+OSD, for all rounds at once and in sliding windows, and
    with errors of the data qubits only.

The article says that all idle qubits have noise. The authors' program has one idle error for each data
qubit and round, and none for the right block in the last round; their notebook says that only one is
implemented (IBM.ipynb, linked in noises.py). The proved end is about this program, and so is the
circuit here. In the program of Bravyi et al. a data qubit is idle twice in a round, so the rates here
are lower than theirs.

Counted before with idle errors on both blocks in every round, ours / published was 0.989 (0.954 to
1.024) for all rounds at once and 0.956 (0.919 to 0.994) in windows, with the probabilities 0.61 and
0.22. With the circuit of the program it is 0.961 (0.928 to 0.996) and 0.946 (0.909 to 0.984), with
0.42 and 0.30. So the samples agree with both circuits, and this one does not fit better.

The decoder is min-sum belief propagation with the parallel schedule and ordered statistics decoding
(OSD-CS):

* all rounds at once: 1000 iterations, factor 1, order 10;
* windows of three rounds, of which one is kept: 200 iterations, factor 1, order 10;
* errors of data qubits: 100 iterations, and the factors and orders of the table.

With circuit noise, `BpOsd` with a single start replaces the package ldpc of the authors. On the
same 3000 shots, both have equally many failures (24 and 25 for all rounds, 26 and 26 in windows).
For the errors of data qubits, the study uses ldpc itself. There the two differ: `BpOsd` repeats the
search as long as it finds a more likely solution, also with order=0. With order 0 it has half as
many failures, and with order 10 and the factor 0.625 up to half.
"""

from collections import Counter
from functools import partial

import numpy as np
import stim
from compare import Item, Study
from ldpc import BpOsdDecoder
from noises import noise_of
from s2406_18655 import FromLdpc, bicycle_memory, idle_once

from scalerqec import BpOsd
from scalerqec.logicalq import Trial
from scalerqec.logicalq.library import bicycle
from scalerqec.logicalq.rounds import direct_round

PAPER = "2403.18901"
CODES = {
    72: "[[72,12,6]]",
    90: "[[90,8,10]]",
    108: "[[108,8,10]]",
    144: "[[144,12,12]]",
    288: "[[288,12,18]]",
}


def bp_osd(iterations, scale, order):
    """BP+OSD with the parallel schedule and a single start, as in the package ldpc; the search is
    "osd_cs" there.
    """
    return partial(BpOsd, schedule="parallel", iterations=iterations, scale=scale, order=order)


def bp_osd_of_ldpc(iterations, scale, order):
    """The same with the package ldpc. The order 0 means no search at all."""
    options = dict(
        max_iter=iterations,
        ms_scaling_factor=scale,
        osd_method="osd_cs" if order else "osd_0",
        osd_order=order,
    )
    return partial(FromLdpc, BpOsdDecoder, options)


class Windows:
    """Decode a few rounds, keep the faults that begin in the first ones, and go on with the rest.

    A window has the detectors of `width` rounds, and the last window has all faults that are left.
    In the others, faults can reach beyond the window. Either they count as wrong detectors of the
    last round (`flips`), or as faults with fewer detectors.

    The observables of the model of a window are all detectors and observables that the faults flip
    which are kept.
    """

    def __init__(self, width, commit, flips, bp_osd, model):
        places = model.get_detector_coordinates()
        layer = np.unique([places[d][1] for d in range(model.num_detectors)], return_inverse=True)[
            1
        ]
        faults = []
        for error in model.flattened():
            if error.type == "error":
                detectors = [
                    target.val
                    for target in error.targets_copy()
                    if target.is_relative_detector_id()
                ]
                logicals = [
                    model.num_detectors + target.val
                    for target in error.targets_copy()
                    if target.is_logical_observable_id()
                ]
                faults.append(
                    (
                        error.args_copy()[0],
                        detectors,
                        detectors + logicals,
                        layer[detectors].min(),
                        layer[detectors].max(),
                    )
                )
        self.detectors, self.size, self.windows = (
            model.num_detectors,
            model.num_detectors + model.num_observables,
            [],
        )
        for start in range(0, layer.max() + 2 - width, commit):
            end = start + width
            final = end > layer.max()
            seen = np.flatnonzero((layer >= start) & (layer < end))
            place, wrong = (
                {d: stim.target_relative_detector_id(i) for i, d in enumerate(seen)},
                Counter(),
            )
            window = stim.DetectorErrorModel(
                f"detector D{len(seen) - 1}\nlogical_observable L{self.size - 1}"
            )
            for p, detectors, effect, first, last in faults:
                inside = [d for d in detectors if d in place]
                if first < start or first >= end:
                    continue
                if flips and last >= end:
                    wrong.update({d: p for d in inside if layer[d] == end - 1})
                    continue
                kept = effect if final or first < start + commit else []
                window.append(
                    "error",
                    p,
                    [place[d] for d in inside]
                    + [stim.target_logical_observable_id(k) for k in kept],
                )
            if wrong:
                for d in seen[layer[seen] == end - 1]:
                    window.append("error", max(wrong.values()), [place[d]])
            self.windows.append((seen, bp_osd(window)))

    def decode_batch(self, shots):
        left = np.zeros((len(shots), self.size), np.uint8)
        left[:, : self.detectors] = shots
        for seen, decoder in self.windows:
            left ^= decoder.decode_batch(left[:, seen])
        return left[:, self.detectors :]


def one_layer_of_errors(code) -> Trial:
    """The errors of the data qubits, and perfect Z checks."""
    return direct_round(bicycle(CODES[code])).trial(observables="Z", unproved=True, detectors="Z")


def flips(p):
    return noise_of(PAPER, "data qubits")(p=p, q=0)


def all_rounds():
    return bp_osd(1000, 1.0, 10)


def windows(width, commit):
    return partial(Windows, width, commit, True, bp_osd(200, 1.0, 10))


def one_layer(scale, order):
    return bp_osd_of_ldpc(100, scale, order)


study = Study(
    paper=PAPER,
    title="Toward low-latency iterative decoding of QLDPC codes under circuit-level noise",
    authors="A. Gong, S. Cammerer, J. M. Renes",
    journal="arXiv:2403.18901 (2024)",
    items=[
        Item(
            "Circuit noise, all rounds at once",
            build=bicycle_memory,
            noise=idle_once,
            decoder=all_rounds,
            quick=dict(code=72, rounds=6, p=0.005),
        ),
        Item(
            "Circuit noise, sliding windows",
            build=bicycle_memory,
            noise=idle_once,
            decoder=windows,
            quick=dict(code=72, rounds=6, width=3, commit=1, p=0.005),
        ),
        Item(
            "Errors of data qubits",
            build=one_layer_of_errors,
            noise=flips,
            decoder=one_layer,
            quick=dict(code=144, scale=0.5, order=0, p=0.05),
        ),
    ],
)
